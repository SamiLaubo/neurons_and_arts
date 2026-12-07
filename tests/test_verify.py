"""Tests for .devcontainer/verify.sh.

A gate that always passes is worse than no gate, so each test sabotages exactly
one input and asserts that the corresponding check reports FAIL — paired with a
negative control showing the same check reports PASS when the input is sound.
That pairing is what catches a check hardwired to one verdict.

These run on the HOST, where verify.sh cannot fully pass: V1b asserts the parent
directory is read-only, which only the container's ro bind mount provides. So
nothing here asserts a zero-failure total.
"""

import os
from pathlib import Path

from conftest import run_verify


# ------------------------------------------------------------- the contract

def test_exit_status_equals_failure_count(verify_env):
    """verify.sh documents its exit status as the number of failures."""
    run = run_verify(verify_env)
    assert run.returncode == run.n_failures


def test_prints_a_line_for_every_documented_check(verify_env):
    run = run_verify(verify_env)
    for check in ("V0", "V0b", "V1a", "V1b", "V2a", "V2b", "V3a", "V3b", "V13", "V14"):
        assert check in run.checks, f"{check} missing from verify.sh output"


# ----------------------------------------------------- V13: per-worktree env

def test_v13_passes_with_a_matching_prefix(verify_env):
    assert run_verify(verify_env)["V13"] == "PASS"


def test_v13_fails_when_the_prefix_does_not_carry_the_worktree_name(verify_env):
    """If ${localWorkspaceFolderBasename} fails to interpolate, every worktree
    silently shares one environment. V13 is the only thing that notices."""
    env = {**verify_env, "NA_ENV_PREFIX": "/home/sami/.local/share/na-env/envs/wrong/emimesh"}

    run = run_verify(env)

    assert run["V13"] == "FAIL"
    assert run["V0"] == "PASS", "sabotaging V13 should not disturb V0"


def test_v13_fails_when_unset(verify_env):
    env = {k: v for k, v in verify_env.items() if k != "NA_ENV_PREFIX"}
    assert run_verify(env)["V13"] == "FAIL"


# --------------------------------------------------------------- V3: emimesh

def test_v3_passes_when_emimesh_is_writable(verify_env):
    run = run_verify(verify_env)
    assert run["V3a"] == "PASS"
    assert run["V3b"] == "PASS"


def test_v3a_fails_when_emimesh_is_read_only(verify_env, tmp_path):
    """A read-only emimesh mount means the pipeline cannot write results/."""
    ro = tmp_path / "ro-emimesh"
    (ro / "results").mkdir(parents=True)
    ro.chmod(0o555)
    try:
        run = run_verify({**verify_env, "NA_EMIMESH": str(ro)})
        assert run["V3a"] == "FAIL"
    finally:
        ro.chmod(0o755)


def test_v3a_fails_when_emimesh_is_not_mounted(verify_env, tmp_path):
    """The worktree case: emimesh/ exists only in main, so a missing mount is
    exactly what a mis-specified devcontainer.json would produce."""
    run = run_verify({**verify_env, "NA_EMIMESH": str(tmp_path / "nope")})
    assert run["V3a"] == "FAIL"


def test_v3b_fails_without_results(verify_env, tmp_path):
    empty = tmp_path / "empty-emimesh"
    empty.mkdir()
    run = run_verify({**verify_env, "NA_EMIMESH": str(empty)})
    assert run["V3b"] == "FAIL"


# ------------------------------------------------------------ V14: CAVE token

def test_v14_passes_when_the_secret_is_readable(verify_env):
    assert run_verify(verify_env)["V14"] == "PASS"


def test_v14_fails_without_the_secret(verify_env, tmp_path):
    """Without the token caveclient cannot query CAVE and the pipeline dies at
    the download step — a slow, confusing failure if it is not caught here."""
    run = run_verify({**verify_env, "NA_CAVE_SECRET": str(tmp_path / "absent.json")})
    assert run["V14"] == "FAIL"


def test_v14_fails_when_the_secret_is_unreadable(verify_env, tmp_path):
    secret = tmp_path / "locked.json"
    secret.write_text("{}\n")
    secret.chmod(0o000)
    try:
        run = run_verify({**verify_env, "NA_CAVE_SECRET": str(secret)})
        assert run["V14"] == "FAIL"
    finally:
        secret.chmod(0o644)


# --------------------------------------------- V0/V0b: identical-path mounting

def test_v0_fails_when_the_workspace_is_outside_the_parent_mount(verify_env, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    run = run_verify({**verify_env, "NA_WORKSPACE": str(elsewhere)})
    assert run["V0"] == "FAIL"


def test_v0b_fails_on_an_uninterpolated_variable(verify_env):
    """The specific disaster V0b exists for: devcontainer.json variables that
    did not interpolate, leaving a literal ${...} in the mount path."""
    parent = Path(verify_env["NA_PARENT"])
    bad = parent / "neurons_and_arts${localWorkspaceFolderBasename}"
    bad.mkdir()

    run = run_verify({**verify_env, "NA_WORKSPACE": str(bad)})

    assert run["V0b"] == "FAIL"


def test_v0b_passes_on_a_clean_path(verify_env):
    assert run_verify(verify_env)["V0b"] == "PASS"


# ------------------------------------------------------------ V1: nested rw-in-ro

def test_v1b_fails_when_the_parent_is_writable(verify_env):
    """On the host the parent is always writable, so V1b must fail here.

    If this ever passes on the host, V1b is not testing anything.
    """
    assert run_verify(verify_env)["V1b"] == "FAIL"


def test_v1a_passes_on_a_writable_workspace(verify_env):
    assert run_verify(verify_env)["V1a"] == "PASS"


# ------------------------------------------------------------------ V15: conda

def test_v15_passes_when_conda_and_mamba_are_on_path(verify_env, tmp_path):
    """V15 is the check that would have caught a micromamba-only image, in which
    snakemake --use-conda cannot work at all.

    Stubs rather than the real binaries: the host deliberately has no conda (the
    container is the only place it exists), so this is the only way to exercise
    the PASS branch here.
    """
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    for name in ("conda", "mamba"):
        p = stub_bin / name
        p.write_text(f"#!/usr/bin/env bash\necho '{name} 99.0.0'\n")
        p.chmod(0o755)

    run = run_verify({**verify_env, "PATH": f"{stub_bin}:{verify_env['PATH']}"})

    assert run["V15a"] == "PASS"
    assert run["V15b"] == "PASS"


def test_v15_fails_without_conda_on_path(verify_env):
    """The negative half. Skipped rather than faked if the host does have conda,
    so this never reports a false pass on a different machine."""
    import shutil

    if shutil.which("conda"):
        import pytest

        pytest.skip("host has conda on PATH; the PASS branch is covered above")

    run = run_verify(verify_env)
    assert run["V15a"] == "FAIL"


# ---------------------------------------------------------------- --all mode

def test_all_mode_skips_rather_than_fails_without_an_environment(verify_env):
    """No conda env yet is a 'not built' state, not a broken container."""
    run = run_verify(verify_env, ["--all"])
    assert run["V4"] == "SKIP"
    assert run["CI-1"] == "SKIP"
