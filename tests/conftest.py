"""Fixtures for the container-setup tests.

The na-shell tests drive real destructive code (na-rm deletes worktrees, Docker
volumes, conda environments and git branches), so every one of them runs against
a throwaway git repository with stubbed `docker` and `code` binaries and an
overridden HOME. Nothing here may touch the real worktrees, the real Docker
daemon, or the real ~/.claude.
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEVCONTAINER = REPO_ROOT / ".devcontainer"
NA_SHELL = DEVCONTAINER / "na-shell.sh"
VERIFY = DEVCONTAINER / "verify.sh"


def _git(*args, cwd):
    """Run git with a fixed identity so the sandbox works on any machine."""
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True
    )


# The docker stub logs every invocation and answers the three query forms
# na-shell.sh uses. `docker ps -a ... -q` reads its answer from a file the test
# controls, so "a container exists" and "no container exists" are both testable
# without a daemon.
_DOCKER_STUB = r"""#!/usr/bin/env bash
echo "docker $*" >> "$NA_TEST_LOG"
case "$1 $2" in
    "ps -a")
        if printf '%s' "$*" | grep -q -- '--format'; then
            cat "$NA_TEST_STUB/container_names" 2>/dev/null
        else
            cat "$NA_TEST_STUB/container_ids" 2>/dev/null
        fi
        ;;
    "volume ls") cat "$NA_TEST_STUB/volumes" 2>/dev/null ;;
esac
exit 0
"""

_CODE_STUB = r"""#!/usr/bin/env bash
echo "code $*" >> "$NA_TEST_LOG"
exit 0
"""


class Sandbox:
    """A throwaway neurons_and_arts-shaped repo plus stubbed binaries."""

    def __init__(self, root: Path):
        self.root = root
        self.main = root / "project" / "neurons_and_arts"
        self.worktrees = root / "project" / "neurons_and_arts.worktrees"
        self.env_root = root / "na-env"
        self.mem = root / "research-memory"
        self.home = root / "home"
        self.stub_dir = root / "stub"
        self.log = root / "calls.log"

    # -- queries -------------------------------------------------------
    @property
    def calls(self) -> list[str]:
        if not self.log.exists():
            return []
        return self.log.read_text().splitlines()

    def call_index(self, needle: str) -> int:
        """Index of the first logged call containing `needle`, or -1."""
        for i, line in enumerate(self.calls):
            if needle in line:
                return i
        return -1

    def set_container(self, present: bool) -> None:
        """Control what `docker ps -a ... -q` reports."""
        ids = self.stub_dir / "container_ids"
        names = self.stub_dir / "container_names"
        ids.write_text("deadbeef1234\n" if present else "")
        names.write_text("vsc-sandbox-abc\n" if present else "")

    def branches(self) -> list[str]:
        out = _git("branch", "--format=%(refname:short)", cwd=self.main)
        return out.stdout.split()

    def worktree_paths(self) -> list[str]:
        out = _git("worktree", "list", "--porcelain", cwd=self.main)
        return [
            line.split(" ", 1)[1]
            for line in out.stdout.splitlines()
            if line.startswith("worktree ")
        ]

    # -- running the code under test -----------------------------------
    def env(self) -> dict:
        return {
            **os.environ,
            "PATH": f"{self.stub_dir}:{os.environ['PATH']}",
            "HOME": str(self.home),
            "NA_MAIN": str(self.main),
            "NA_WT": str(self.worktrees),
            "NA_ENV": str(self.env_root),
            "NA_MEM": str(self.mem),
            "NA_LABEL": "devcontainer.local_folder",
            "NA_TEST_LOG": str(self.log),
            "NA_TEST_STUB": str(self.stub_dir),
        }

    def run(self, command: str, stdin: str = "") -> subprocess.CompletedProcess:
        """Source na-shell.sh and run one command in it."""
        return subprocess.run(
            ["bash", "-c", f". {NA_SHELL}\n{command}"],
            input=stdin,
            env=self.env(),
            capture_output=True,
            text=True,
        )


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    sb = Sandbox(tmp_path)

    sb.main.mkdir(parents=True)
    sb.worktrees.mkdir(parents=True)
    sb.stub_dir.mkdir()
    (sb.env_root / "envs").mkdir(parents=True)
    (sb.mem / "neurons_and_arts" / "claude-memory").mkdir(parents=True)
    sb.home.mkdir()

    # a repo with one commit and a .devcontainer/, so na-open's checks pass
    _git("init", "-b", "main", cwd=sb.main)
    (sb.main / ".devcontainer").mkdir()
    (sb.main / ".devcontainer" / "devcontainer.json").write_text("{}\n")
    (sb.main / "README.md").write_text("sandbox\n")
    _git("add", "-A", cwd=sb.main)
    _git("commit", "-m", "initial", cwd=sb.main)

    # one worktree to operate on
    _git("worktree", "add", "-b", "feature", str(sb.worktrees / "feature"), cwd=sb.main)
    (sb.env_root / "envs" / "feature").mkdir()

    for name, body in (("docker", _DOCKER_STUB), ("code", _CODE_STUB)):
        p = sb.stub_dir / name
        p.write_text(body)
        p.chmod(0o755)

    sb.set_container(present=True)
    return sb


@pytest.fixture
def verify_env(tmp_path: Path):
    """A baseline environment in which verify.sh's host-checkable checks pass.

    verify.sh cannot fully pass outside a container (V1b asserts the parent is
    read-only, which only a ro bind mount provides), so these tests assert on
    individual check IDs rather than on a zero-failure total.
    """
    parent = tmp_path / "project"
    workspace = parent / "neurons_and_arts"
    emimesh = workspace / "emimesh"
    (emimesh / "results").mkdir(parents=True)
    secret = tmp_path / "cave-secret.json"
    secret.write_text("{}\n")
    env_root = tmp_path / "na-env"
    env_root.mkdir()

    _git("init", "-b", "main", cwd=workspace)
    (workspace / "README.md").write_text("x\n")
    _git("add", "-A", cwd=workspace)
    _git("commit", "-m", "initial", cwd=workspace)

    return {
        **os.environ,
        "NA_PARENT": str(parent),
        "NA_WORKSPACE": str(workspace),
        "NA_EMIMESH": str(emimesh),
        "NA_CAVE_SECRET": str(secret),
        "NA_ENV_ROOT": str(env_root),
        "NA_ENV_PREFIX": str(env_root / "envs" / "neurons_and_arts" / "emimesh"),
    }


class VerifyRun:
    """Parsed output of one verify.sh run.

    `checks` collapses repeated ids (V5 runs three times) to their worst
    verdict; `n_failures` counts raw FAIL lines, which is what the exit-status
    contract is about.
    """

    def __init__(self, returncode: int, checks: dict[str, str], n_failures: int):
        self.returncode = returncode
        self.checks = checks
        self.n_failures = n_failures

    def __getitem__(self, check_id: str) -> str:
        assert check_id in self.checks, (
            f"verify.sh printed no line for {check_id}; got {sorted(self.checks)}"
        )
        return self.checks[check_id]


def run_verify(env: dict, args: list[str] | None = None) -> VerifyRun:
    """Run verify.sh in `env` and parse its per-check output."""
    proc = subprocess.run(
        ["bash", str(VERIFY), *(args or [])],
        cwd=env["NA_WORKSPACE"],
        env=env,
        capture_output=True,
        text=True,
    )
    checks: dict[str, str] = {}
    n_failures = 0
    for line in proc.stdout.splitlines():
        # "  PASS  V0     message" — strip the ANSI colour around the verdict
        plain = line
        for code in ("\033[32m", "\033[31m", "\033[33m", "\033[0m"):
            plain = plain.replace(code, "")
        parts = plain.strip().split(None, 2)
        if len(parts) >= 2 and parts[0] in ("PASS", "FAIL", "SKIP"):
            if parts[0] == "FAIL":
                n_failures += 1
            if checks.get(parts[1]) != "FAIL":
                checks[parts[1]] = parts[0]
    return VerifyRun(proc.returncode, checks, n_failures)
