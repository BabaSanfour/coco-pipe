import importlib.metadata
import json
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
        json.dumps(
            {
                "url": "https://example.com/fake-vcs.git",
                "vcs_info": {
                    "vcs": "git",
                    "commit_id": "abcdef1234567890abcdef1234567890abcdef12",
                },
            }
        ),
    )
    _make_dist(
        tmp_path,
        "fake-local-vcs",
        "1.2.3+cu124",
        json.dumps({"vcs_info": {"vcs": "git", "commit_id": "abcdef1234567890"}}),
    )
    _make_dist(
        tmp_path,
        "fake-scm-vcs",
        "1.2.3+gabcdef1",
        json.dumps({"vcs_info": {"vcs": "git", "commit_id": "abcdef1234567890"}}),
    )
    _make_dist(
        tmp_path,
        "fake-editable",
        "1.2.3",
        json.dumps({"url": "file:///tmp/pkg", "dir_info": {"editable": True}}),
    )
    _make_dist(tmp_path, "fake-wheel", "1.2.3")
    _make_dist(tmp_path, "fake-bad-json", "1.2.3", "{not-json")
    monkeypatch.syspath_prepend(str(tmp_path))

    assert get_package_version_with_commit("fake-vcs") == "1.2.3+abcdef1"
    assert get_package_version_with_commit("fake-local-vcs") == "1.2.3+cu124.abcdef1"
    assert get_package_version_with_commit("fake-scm-vcs") == "1.2.3+gabcdef1"
    assert get_package_version_with_commit("fake-editable") == "1.2.3"
    assert get_package_version_with_commit("fake-wheel") == "1.2.3"
    assert get_package_version_with_commit("fake-bad-json") == "1.2.3"
    assert get_package_version_with_commit("not-installed-coco-test-pkg") == "Unknown"
    assert get_package_version_with_commit("numpy").startswith(
        importlib.metadata.version("numpy")
    )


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
        cwd=tmp_path,
        packages={"vcs": "env-vcs", "plain": "env-plain"},
    )

    assert "UTC" in info["timestamp_utc"]
    assert "os_platform" in info
    assert "python_version" in info
    assert "command" in info
    assert isinstance(info["git_hash"], str)
    assert info["coco_pipe_version"] == get_package_version_with_commit("coco-pipe")
    assert info["versions"] == {"vcs": "2.0.0+0123456", "plain": "3.1.0"}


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
    import os

    # n_jobs = -1
    assert resolve_n_jobs(-1) == max(os.cpu_count() or 1, 1)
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
