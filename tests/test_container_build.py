"""Headless build smoke test for the dev container.

Opt in with `pytest -m container`. It is deselected by default because it
builds the real image and touches real host state.

Why it is NOT sandboxed, unlike tests/test_na_shell.py: every mount source in
devcontainer.json is an absolute host path. Pointing `devcontainer up` at a
throwaway workspace would still mount the real emimesh, the real
claude-research and the real research-memory, and postCreate.sh would then run
link-memory.sh against the sandbox path — writing a bogus branch entry into the
memory repo and leaving a stray ~/.claude/projects key. Mount sources cannot be
redirected by environment variables the way the na-shell paths can.

So it runs against the real main workspace, with NA_SYNC=0 so that no multi-GB
conda environment is built, and removes only the container it started.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEVCONTAINER = REPO_ROOT / ".devcontainer"
LABEL = "devcontainer.local_folder"

pytestmark = pytest.mark.container


def _have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def _devcontainer_cli() -> list[str]:
    if _have("devcontainer"):
        return ["devcontainer"]
    if _have("npx"):
        return ["npx", "--yes", "@devcontainers/cli"]
    pytest.skip("devcontainer CLI not installed (npm i -g @devcontainers/cli)")


@pytest.fixture
def docker_available():
    if not _have("docker"):
        pytest.skip("docker not installed")
    probe = subprocess.run(["docker", "info"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip("docker daemon not reachable")


@pytest.fixture
def running_container(docker_available):
    """Bring the real main workspace up, then remove only what we started."""
    cli = _devcontainer_cli()
    workspace = str(REPO_ROOT)

    up = subprocess.run(
        [*cli, "up", "--workspace-folder", workspace],
        # NA_SYNC=0: mounts and image only. The conda solve takes many minutes
        # and is covered by verify.sh --all, not by a build smoke test.
        env={**os.environ, "NA_SYNC": "0"},
        capture_output=True,
        text=True,
        timeout=3600,
    )
    try:
        assert up.returncode == 0, f"devcontainer up failed:\n{up.stdout}\n{up.stderr}"
        yield cli, workspace
    finally:
        ids = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"label={LABEL}={workspace}", "-q"],
            capture_output=True,
            text=True,
        ).stdout.split()
        for cid in ids:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def test_container_comes_up_and_verify_passes(running_container):
    cli, workspace = running_container

    result = subprocess.run(
        [*cli, "exec", "--workspace-folder", workspace,
         "bash", ".devcontainer/verify.sh"],
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 0, (
        "verify.sh reported failures inside the container:\n"
        f"{result.stdout}\n{result.stderr}"
    )


def test_container_label_key_is_what_na_rm_expects(running_container):
    """V18, the check that cannot run inside the container.

    na-rm finds containers by this label. If the key differs on this Docker
    version, na-rm would delete the worktree while orphaning its container.
    """
    cli, workspace = running_container

    ids = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"label={LABEL}={workspace}", "-q"],
        capture_output=True,
        text=True,
    ).stdout.split()

    assert ids, (
        f"no container carries {LABEL}={workspace}. "
        "Check `docker ps -a --format '{{.Names}}\\t{{.Labels}}'` and update "
        "NA_LABEL in .devcontainer/na-shell.sh to match."
    )


def test_conda_is_the_frontend_snakemake_needs(running_container):
    """The micromamba trap: snakemake --use-conda needs `conda` itself."""
    cli, workspace = running_container

    for tool in ("conda", "mamba"):
        result = subprocess.run(
            [*cli, "exec", "--workspace-folder", workspace, tool, "--version"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, f"{tool} not usable in the container"


# ------------------------------------------------- static config checks
# These need no Docker, so they are the cheap half of the file. They still
# carry the `container` marker because they are about the container config.

def _devcontainer_json() -> dict:
    raw = (DEVCONTAINER / "devcontainer.json").read_text()
    return json.loads(re.sub(r"^\s*//.*$", "", raw, flags=re.M))


def test_devcontainer_json_is_valid_jsonc():
    cfg = _devcontainer_json()
    assert cfg["name"] == "neurons_and_arts"


def test_readonly_mounts_use_the_string_form():
    """The object form's `readonly` key is silently dropped by the devcontainer
    CLI, so every such mount comes out read-write and the boundary is not
    enforced at all. Measured in the DDPINN project with `docker inspect`."""
    for mount in _devcontainer_json()["mounts"]:
        if isinstance(mount, dict):
            assert "readonly" not in mount, (
                f"mount {mount.get('source')} uses the object form with "
                "`readonly`, which the CLI drops — use the string form"
            )


def test_parent_mount_is_read_only():
    mounts = _devcontainer_json()["mounts"]
    parent = [
        m for m in mounts
        if isinstance(m, str) and "target=/home/sami/code/phd/courses/sscp/project," in m
    ]
    assert parent, "the read-only parent mount is missing"
    assert "readonly" in parent[0]


def test_emimesh_is_mounted_read_write():
    """emimesh/ exists only in main; without this mount no worktree container
    can run the pipeline at all."""
    mounts = _devcontainer_json()["mounts"]
    emimesh = [
        m for m in mounts
        if isinstance(m, dict) and m.get("target", "").endswith("/neurons_and_arts/emimesh")
    ]
    assert emimesh, "emimesh is not mounted read-write"


def test_workspace_is_mounted_at_its_own_path():
    cfg = _devcontainer_json()
    assert cfg["workspaceFolder"] == "${localWorkspaceFolder}"
    assert "source=${localWorkspaceFolder},target=${localWorkspaceFolder}" in cfg["workspaceMount"]


def test_env_prefix_is_per_worktree():
    """Without the basename, every worktree silently shares one environment."""
    env = _devcontainer_json()["containerEnv"]
    assert "${localWorkspaceFolderBasename}" in env["NA_ENV_PREFIX"]


def test_emimesh_env_var_is_absolute():
    env = _devcontainer_json()["containerEnv"]
    assert env["NA_EMIMESH"].startswith("/"), (
        "NA_EMIMESH must be absolute: worktrees have no emimesh/ of their own"
    )


def test_initialize_command_seeds_the_memory_store():
    """link-memory.sh exits 1 unless both claude-memory/ and MEMORY.md exist."""
    cmd = _devcontainer_json()["initializeCommand"]
    assert "claude-memory" in cmd
    assert "MEMORY.md" in cmd
