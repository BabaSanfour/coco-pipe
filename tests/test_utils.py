import json
import subprocess
from importlib.metadata import PackageNotFoundError
from unittest.mock import MagicMock, patch

import joblib
import pytest

from coco_pipe.utils import (
    get_environment_info,
    get_git_revision_hash,
    get_package_version,
    get_package_version_with_commit,
    import_optional_dependency,
    resolve_n_jobs,
    run_task_batch,
    slug,
    stable_hash,
)


def test_stable_hash():
    assert stable_hash({"b": 2, "a": 1}, length=16) == stable_hash(
        {"a": 1, "b": 2}, length=16
    )
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})
    with pytest.raises(ValueError, match="between 1 and 64"):
        stable_hash({}, length=0)


def test_import_optional_dependency():
    # Test successful import
    assert import_optional_dependency(lambda: "module", "Feature", "lib") == "module"

    # Test ImportError
    with pytest.raises(ImportError, match="demo-lib is required for DemoReducer"):
        import_optional_dependency(
            lambda: (_ for _ in ()).throw(ImportError("missing")),
            feature="DemoReducer",
            dependency="demo-lib",
            install_hint="pip install demo-lib",
        )

    # Test RuntimeError
    with pytest.raises(
        RuntimeError, match="demo-lib failed to initialize for DemoReducer"
    ):
        import_optional_dependency(
            lambda: (_ for _ in ()).throw(ValueError("boom")),
            feature="DemoReducer",
            dependency="demo-lib",
        )


@patch("subprocess.run")
def test_get_git_revision_hash_success(mock_run):
    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = "1a2b3c4\n"
    mock_run.return_value = mock_result

    assert get_git_revision_hash() == "1a2b3c4"
    mock_run.assert_called_once()
    assert mock_run.call_args[0][0] == ["git", "rev-parse", "--short", "HEAD"]


@patch("subprocess.run")
def test_get_git_revision_hash_full(mock_run):
    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = "a" * 40 + "\n"
    mock_run.return_value = mock_result

    assert get_git_revision_hash(short=False) == "a" * 40
    assert mock_run.call_args[0][0] == ["git", "rev-parse", "HEAD"]


@patch("subprocess.run")
def test_get_git_revision_hash_failure(mock_run):
    # Test non-zero exit
    mock_result = MagicMock()
    mock_result.returncode = 128
    mock_run.return_value = mock_result
    assert get_git_revision_hash() == "Unknown"

    # Test exception (e.g. git not found)
    mock_run.side_effect = FileNotFoundError()
    assert get_git_revision_hash() == "Unknown"


@patch("importlib.metadata.version")
def test_get_package_version_success(mock_version):
    mock_version.return_value = "1.2.3"
    assert get_package_version("pandas") == "1.2.3"


@patch("importlib.metadata.version")
def test_get_package_version_missing(mock_version):
    mock_version.side_effect = PackageNotFoundError()
    assert get_package_version("missing-lib") == "Unknown"


def _make_dist(tmp_path, name: str, version: str, direct_url: str | None = None):
    dist_info = tmp_path / f"{name.replace('-', '_')}-{version}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )
    if direct_url is not None:
        (dist_info / "direct_url.json").write_text(direct_url, encoding="utf-8")


def test_get_package_version_with_commit(tmp_path, monkeypatch):
    _make_dist(
        tmp_path,
        "fake-vcs",
        "1.2.3",
        json.dumps({"vcs_info": {"vcs": "git", "commit_id": "abcdef1234567890"}}),
    )
    _make_dist(tmp_path, "fake-wheel", "1.2.3")
    monkeypatch.syspath_prepend(str(tmp_path))

    assert get_package_version_with_commit("fake-vcs") == "1.2.3 (git abcdef1234567890)"
    assert get_package_version_with_commit("fake-wheel") == "1.2.3"
    assert get_package_version_with_commit("not-installed-coco-test-pkg") == "Unknown"


def test_get_environment_info(tmp_path, monkeypatch):
    _make_dist(
        tmp_path,
        "env-vcs",
        "2.0.0",
        json.dumps({"vcs_info": {"vcs": "git", "commit_id": "0123456789abcdef"}}),
    )
    _make_dist(tmp_path, "env-plain", "3.1.0")
    monkeypatch.syspath_prepend(str(tmp_path))

    info = get_environment_info(
        cwd=tmp_path, packages={"vcs": "env-vcs", "plain": "env-plain"}
    )

    assert "UTC" in info["timestamp_utc"]
    assert {"os_platform", "python_version", "command", "git_hash", "git_dirty"} <= set(
        info
    )
    assert info["git_dirty"] is None
    assert info["coco_pipe_version"] == get_package_version_with_commit("coco-pipe")
    assert info["versions"] == {
        "vcs": "2.0.0 (git 0123456789abcdef)",
        "plain": "3.1.0",
    }


def _init_git_repo(path):
    path.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=path, check=True, capture_output=True, text=True
        )

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test User")
    (path / "tracked.txt").write_text("v1\n", encoding="utf-8")
    git("add", "tracked.txt")
    git("commit", "-m", "init")
    return path


def test_get_environment_info_git_hash_and_dirty_state(tmp_path):
    repo = _init_git_repo(tmp_path / "repo")
    full_hash = get_git_revision_hash(cwd=repo, short=False)
    short_hash = get_git_revision_hash(cwd=repo, short=True)
    assert len(full_hash) == 40
    assert full_hash.startswith(short_hash)
    assert len(short_hash) < 40

    clean = get_environment_info(
        cwd=repo, packages={"numpy": "numpy"}, short_hash=False
    )
    assert clean["git_hash"] == full_hash
    assert clean["git_dirty"] is False

    # Untracked files do not mark a repository dirty.
    (repo / "untracked.txt").write_text("scratch\n", encoding="utf-8")
    with_untracked = get_environment_info(
        cwd=repo, packages={"numpy": "numpy"}, short_hash=True
    )
    assert with_untracked["git_hash"] == short_hash
    assert with_untracked["git_dirty"] is False

    # Modifying a tracked file marks git_dirty True.
    (repo / "tracked.txt").write_text("v2\n", encoding="utf-8")
    dirty = get_environment_info(
        cwd=repo, packages={"numpy": "numpy"}, short_hash=False
    )
    assert dirty["git_dirty"] is True


def test_get_environment_info_default_cache_separates_short_and_full():
    short_info = get_environment_info(short_hash=True)
    full_info = get_environment_info(short_hash=False)
    if full_info["git_hash"] != "Unknown":
        assert len(full_info["git_hash"]) == 40
        assert full_info["git_hash"].startswith(short_info["git_hash"])
        assert len(short_info["git_hash"]) < 40


def test_get_environment_info_returns_an_independent_copy():
    first = get_environment_info()
    first["tag"] = "mutated"
    first["versions"]["numpy"] = "mutated"
    second = get_environment_info()
    assert "tag" not in second
    assert second["versions"]["numpy"] != "mutated"


def test_slug():
    # Regular slugification
    assert slug("hello world") == "hello-world"
    assert slug("hello_world-1.0=2") == "hello_world-1.0=2"
    # Strips leading/trailing punctuation and handles empty case
    assert slug("!!!") == "none"
    assert slug("") == "none"
    assert slug("a" * 100, max_len=10) == "a" * 10


def test_resolve_n_jobs():
    # n_jobs = -1
    assert resolve_n_jobs(-1) == joblib.cpu_count()
    # n_jobs >= 1
    assert resolve_n_jobs(4) == 4
    # ValueError on < 1 (except -1)
    with pytest.raises(ValueError, match="n_jobs must be -1 or a positive integer"):
        resolve_n_jobs(0)
    with pytest.raises(ValueError, match="n_jobs must be -1 or a positive integer"):
        resolve_n_jobs(-2)


def test_run_task_batch():
    # Empty tasks
    assert run_task_batch([], lambda x: x, 4) == []
    # Sequential execution (max_workers = 1)
    assert run_task_batch([1, 2, 3], lambda x: x * 2, 1) == [2, 4, 6]
    # Parallel execution (max_workers > 1), in threads: joblib's worker
    # processes once hung here on a macOS runner until CI cancelled the job.
    with joblib.parallel_config(backend="threading"):
        assert run_task_batch([1, 2, 3], lambda x: x * 2, 2) == [2, 4, 6]
