"""Check AMP overflow handling against the D1b training loop on CPU."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from h1_run import step_with_amp  # noqa: E402


def steps(checked):
    torch.manual_seed(190)
    net = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.ReLU(), torch.nn.Linear(7, 2))
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cpu", growth_interval=2)
    updates = []
    optimizer.register_step_post_hook(lambda *_: updates.append(True))
    snapshots = []
    for n in range(9):
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(net(torch.randn(16, 5)).square().sum()).backward()
        if n in (2, 6):
            next(net.parameters()).grad[0, 0] = float("inf") if n == 2 else float("nan")
        if checked:
            status = step_with_amp(net, optimizer, scaler)
            assert bool(status) == (n in (2, 6))
            if status:
                assert status["scale_after"] == status["scale_before"] / 2
                assert status["gradient_tensors"] == ["0.weight"]
        else:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
        snapshots.append((torch.cat([p.detach().ravel() for p in net.parameters()]),
                          scaler.get_scale(), len(updates)))
    return snapshots


def test_parity():
    a, b = steps(False), steps(True)
    assert all(torch.equal(i[0], j[0]) and i[1:] == j[1:] for i, j in zip(a, b, strict=True))
    assert a[-1][2] == 7


def test_finite_gradient_reduction_overflow():
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    scaler = torch.amp.GradScaler("cpu", init_scale=1.)
    scaler.scale(model(torch.ones(1, 4)).sum()).backward()
    model.weight.grad.fill_(1e36)
    before = [p.detach().clone() for p in model.parameters()]
    try:
        step_with_amp(model, optimizer, scaler)
    except ValueError as error:
        assert "without an AMP overflow" in str(error)
    else:
        raise AssertionError("Finite gradients with an overflowing norm must be rejected")
    assert all(torch.equal(p, q) for p, q in zip(before, model.parameters(), strict=True))


if __name__ == "__main__":
    test_parity()
    test_finite_gradient_reduction_overflow()
    print("D1b parity, Inf/NaN skips and norm-only overflow guard passed on CPU")
