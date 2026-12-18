"""Replay the four-depth example and apply the correction to a frozen output.

Run from any directory with Python 3.12, NumPy and PyTorch.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from boundary_correction import bounded_antitonic, correct, correction_basis, norm_majorizer  # noqa: E402


def example():
    a = np.ones(4)
    b = np.array([1.6, .4, 1.2, .2])
    caps = np.array([.9, .3, .7, .15])
    gains = bounded_antitonic(a, b, caps)
    np.testing.assert_allclose(gains, [.8, .3, .3, .1])
    # Batch, time, joint and coordinate dimensions. Frames 1 through 8
    # are missing. The two exterior differences are computed into the gap.
    observed = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.bool).view(1, -1, 1)
    positions = torch.tensor([0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 5., 4.],
                             dtype=torch.float64).view(1, -1, 1, 1)
    proposal = torch.tensor([0., 0., 5.5, 6., 6.4, 6.6, 6., 5., 3.8, 2.5, 0., 0.],
                            dtype=torch.float64).view_as(positions)
    padded = np.r_[0., gains, np.zeros(positions.shape[1] - 1 - len(gains))]
    depth, z0, z1 = correction_basis(proposal, positions, observed)
    result = correct(proposal, positions, observed, 1., padded)
    torch.testing.assert_close(result[observed], positions[observed])
    expected = proposal[~observed] + (z0 + z1)[~observed] * torch.tensor(padded)[depth[~observed], None]
    torch.testing.assert_close(result[~observed], expected)
    np.testing.assert_allclose((z0 + z1)[~observed].flatten(), np.arange(-3.5, 4.))
    np.testing.assert_allclose(result[~observed].flatten(), [2.7, 5.25, 5.95, 6.55, 6.05, 5.45, 4.55, 5.3])
    # Neither the hidden entries of the observation array nor the visible
    # entries of the predictor need to carry any private intermediate state.
    changed = proposal.clone()
    changed[observed] = 1.e6
    masked = positions.clone()
    masked[~observed] = -1.e6
    torch.testing.assert_close(correct(changed, masked, observed, 1., padded), result)
    # Check the contribution of an initially exact prediction and a
    # second residual aligned with the direction.
    residual = np.array([[0., 0.], [1., 0.]])
    direction = np.array([[0., .25], [1., 0.]])
    quadratic, linear = norm_majorizer(residual, direction)
    np.testing.assert_allclose([quadratic.sum(), linear.sum()], [.5, .75])
    return {"gains": gains.tolist(), "shifts": (z0 + z1)[~observed].flatten().tolist(),
            "corrected_hidden_positions": result[~observed].flatten().tolist()}


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
