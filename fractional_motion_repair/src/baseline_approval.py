"""Require the reviewed T3.3 approval in the current main checkout."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


APPROVAL = "fractional_motion_repair/protocols/approvals/T3.3_baseline_test.md"


def require_main_approval(repository: Path) -> dict[str, str]:
    """Return the committed approval identity, or fail before test I/O."""
    repository = repository.resolve()

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(repository), *args], capture_output=True, check=True,
        ).stdout

    try:
        root = Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve()
        branch = git("symbolic-ref", "--short", "HEAD").decode().strip()
        if root != repository or branch != "main":
            raise PermissionError("T3.3 requires the repository's checked-out main branch")
        commit = git("rev-parse", "HEAD").decode().strip()
        git("merge-base", "--is-ancestor", commit, "refs/remotes/origin/main")
        path = repository / APPROVAL
        if not path.is_file() or path.is_symlink():
            raise PermissionError(f"T3.3 requires Claude's approval at {APPROVAL}")
        content = git("cat-file", "blob", f"{commit}:{APPROVAL}")
        git("diff", "--quiet", commit, "--", APPROVAL)
    except (OSError, subprocess.CalledProcessError) as error:
        if isinstance(error, PermissionError):
            raise
        raise PermissionError(
            f"T3.3 requires a committed, clean {APPROVAL} on checked-out origin/main"
        ) from error
    if not content.strip():
        raise PermissionError(f"T3.3 approval is empty: {APPROVAL}")
    return {"path": APPROVAL, "sha256": hashlib.sha256(content).hexdigest(), "main_commit": commit}


def verify_frozen_approval(frozen: dict, approval: dict[str, str]) -> None:
    record = frozen.get("approval", {})
    if not isinstance(record, dict) or any(record.get(key) != approval[key] for key in ("path", "sha256")):
        raise PermissionError("The test freeze lacks the current committed T3.3 approval")
