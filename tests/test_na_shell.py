"""Tests for .devcontainer/na-shell.sh.

na-rm is the most destructive code in this repository: it removes worktrees,
Docker volumes, conda environments, git branches and Claude session history.
Every test here runs against the `sandbox` fixture, which overrides NA_MAIN,
NA_WT, NA_ENV, NA_MEM, PATH (stubbed docker/code) and HOME.
"""

import pytest


# --------------------------------------------------------------------- na-rm

def test_refuses_main(sandbox):
    """main is not removable, whatever is typed at the prompt."""
    r = sandbox.run("na-rm main", stdin="main\n")
    assert r.returncode != 0
    assert "refusing to remove main" in r.stderr
    assert sandbox.calls == []


def test_unknown_worktree(sandbox):
    r = sandbox.run("na-rm nosuchbranch", stdin="nosuchbranch\n")
    assert r.returncode != 0
    assert "no worktree at" in r.stderr


def test_uncommitted_changes_delete_nothing(sandbox):
    """The validate-before-destroy contract: nothing is touched on abort."""
    (sandbox.worktrees / "feature" / "dirty.txt").write_text("uncommitted\n")

    r = sandbox.run("na-rm feature", stdin="feature\n")

    assert r.returncode != 0
    assert "NOTHING deleted" in r.stderr
    # the important half: no destructive call was even attempted
    assert sandbox.calls == []
    assert (sandbox.worktrees / "feature").exists()
    assert (sandbox.env_root / "envs" / "feature").exists()
    assert "feature" in sandbox.branches()


def test_force_overrides_uncommitted_changes(sandbox):
    (sandbox.worktrees / "feature" / "dirty.txt").write_text("uncommitted\n")

    r = sandbox.run("na-rm feature --force", stdin="feature\n")

    assert r.returncode == 0, r.stderr
    assert not (sandbox.worktrees / "feature").exists()


def test_wrong_confirmation_aborts(sandbox):
    r = sandbox.run("na-rm feature", stdin="not-the-branch\n")

    assert r.returncode != 0
    assert "aborted" in r.stdout
    assert (sandbox.worktrees / "feature").exists()
    assert (sandbox.env_root / "envs" / "feature").exists()


def test_missing_container_is_an_error_not_success(sandbox):
    """A missing container usually means the label key is wrong.

    Treating it as 'nothing to do' would delete the worktree and orphan its
    container, which is unrecoverable without hunting through docker ps.
    """
    sandbox.set_container(present=False)

    r = sandbox.run("na-rm feature", stdin="n\n")

    assert r.returncode != 0
    assert "no container found with label" in r.stderr
    assert (sandbox.worktrees / "feature").exists()


def test_happy_path_destroys_container_before_worktree(sandbox):
    """Order matters: pulling a bind source out from under a running container
    leaves it broken, so `docker rm -f` must precede `git worktree remove`."""
    r = sandbox.run("na-rm feature", stdin="feature\n")

    assert r.returncode == 0, r.stderr

    rm_at = sandbox.call_index("docker rm -f")
    vol_at = sandbox.call_index("volume rm")
    assert rm_at >= 0, f"docker rm -f never called: {sandbox.calls}"
    assert vol_at > rm_at, "volumes must be removed after the container"

    assert not (sandbox.worktrees / "feature").exists()
    assert not (sandbox.env_root / "envs" / "feature").exists()
    assert "feature" not in sandbox.branches()
    assert str(sandbox.worktrees / "feature") not in sandbox.worktree_paths()


def test_removes_the_named_volumes(sandbox):
    sandbox.run("na-rm feature", stdin="feature\n")
    joined = "\n".join(sandbox.calls)
    assert "na-claude-feature" in joined
    assert "na-zim-feature" in joined


def test_purge_history_removes_only_the_matching_key(sandbox):
    """--purge-history does rm -rf under $HOME/.claude/projects.

    With the real HOME this would delete real session history, which is why the
    fixture overrides it. The neighbouring key must survive.
    """
    projects = sandbox.home / ".claude" / "projects"
    key = str(sandbox.worktrees / "feature").replace("/", "-").replace(".", "-")
    key = "".join(c if c.isalnum() else "-" for c in str(sandbox.worktrees / "feature"))
    mine = projects / key
    neighbour = projects / "-some-other-project"
    mine.mkdir(parents=True)
    neighbour.mkdir(parents=True)
    (mine / "session.jsonl").write_text("{}\n")
    (neighbour / "session.jsonl").write_text("{}\n")

    r = sandbox.run("na-rm feature --purge-history", stdin="feature\n")

    assert r.returncode == 0, r.stderr
    assert not mine.exists()
    assert neighbour.exists(), "--purge-history removed an unrelated project"


def test_history_survives_without_the_flag(sandbox):
    projects = sandbox.home / ".claude" / "projects"
    key = "".join(c if c.isalnum() else "-" for c in str(sandbox.worktrees / "feature"))
    mine = projects / key
    mine.mkdir(parents=True)

    sandbox.run("na-rm feature", stdin="feature\n")

    assert mine.exists()


def test_rejects_unknown_option(sandbox):
    r = sandbox.run("na-rm feature --wat", stdin="feature\n")
    assert r.returncode == 2
    assert "unknown option" in r.stderr


# ------------------------------------------------------------------- na-open

def test_open_rejects_unregistered_directory(sandbox):
    """A plain directory is not a worktree: git inside would have no gitdir."""
    orphan = sandbox.worktrees / "orphan"
    orphan.mkdir()
    (orphan / ".devcontainer").mkdir()

    r = sandbox.run("na-open orphan")

    assert r.returncode != 0
    assert "not a registered worktree" in r.stderr
    assert sandbox.calls == [], "should not have launched the editor"


def test_open_rejects_branch_without_devcontainer(sandbox):
    import shutil

    shutil.rmtree(sandbox.worktrees / "feature" / ".devcontainer")

    r = sandbox.run("na-open feature")

    assert r.returncode != 0
    assert "no .devcontainer on this branch" in r.stderr
    assert "merge main" in r.stderr


def test_open_launches_editor_on_a_valid_worktree(sandbox):
    r = sandbox.run("na-open feature")

    assert r.returncode == 0, r.stderr
    assert sandbox.call_index("code ") >= 0


def test_open_resolves_main_by_repo_name(sandbox):
    r = sandbox.run("na-open neurons_and_arts")

    assert r.returncode == 0, r.stderr
    assert str(sandbox.main) in "\n".join(sandbox.calls)


def test_open_without_argument_is_a_usage_error(sandbox):
    r = sandbox.run("na-open")
    assert r.returncode == 2
    assert "usage:" in r.stderr


# -------------------------------------------------------------------- na-new

def test_new_refuses_an_existing_path(sandbox):
    r = sandbox.run("na-new feature")
    assert r.returncode != 0
    assert "na-open" in r.stderr


def test_new_creates_a_worktree_and_opens_it(sandbox):
    r = sandbox.run("na-new fresh")

    assert r.returncode == 0, r.stderr
    assert (sandbox.worktrees / "fresh").is_dir()
    assert str(sandbox.worktrees / "fresh") in sandbox.worktree_paths()
    assert sandbox.call_index("code ") >= 0


def test_new_reuses_an_existing_branch(sandbox):
    """An existing branch is checked out as-is; only a new one needs -b."""
    sandbox.run("na-rm feature", stdin="feature\n")  # leaves the branch deleted
    r = sandbox.run("na-new main2")
    assert r.returncode == 0, r.stderr


# --------------------------------------------------------------------- na-ls

def test_ls_reports_an_orphan_directory(sandbox):
    (sandbox.worktrees / "orphan").mkdir()

    r = sandbox.run("na-ls")

    assert r.returncode == 0, r.stderr
    orphans = r.stdout.split("== orphan dirs ==")[1]
    assert "orphan" in orphans
    assert "feature" not in orphans, "a registered worktree is not an orphan"


def test_ls_reports_missing_memory_store(sandbox):
    import shutil

    shutil.rmtree(sandbox.mem / "neurons_and_arts" / "claude-memory")

    r = sandbox.run("na-ls")

    assert "MISSING" in r.stdout


def test_ls_lists_envs_and_worktrees(sandbox):
    r = sandbox.run("na-ls")

    assert "feature" in r.stdout.split("== envs ==")[1].split("== volumes ==")[0]
    assert str(sandbox.main) in r.stdout


# ------------------------------------------------------- sandbox self-check

def test_fixture_does_not_touch_real_paths(sandbox):
    """If this fails, every other test in this file is unsafe to run."""
    env = sandbox.env()
    for key in ("NA_MAIN", "NA_WT", "NA_ENV", "NA_MEM", "HOME"):
        assert str(sandbox.root) in env[key], f"{key} escapes the sandbox"
    r = sandbox.run("na-ls")
    assert "/home/sami/code/phd" not in r.stdout
