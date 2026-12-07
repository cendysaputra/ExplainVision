import subprocess

from explainvision.utils.env import (
    device_description,
    git_is_clean,
    git_revision,
    library_versions,
)


def test_versions_include_python_and_torch():
    versions = library_versions()
    assert list(versions)[0] == "python"
    assert versions["torch"] != "not installed"
    assert "captum" in versions and "grad-cam" in versions


def test_git_revision_outside_a_repository(tmp_path):
    assert git_revision(tmp_path) is None
    assert git_is_clean(tmp_path) is False


def test_git_clean_and_dirty(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "a.txt").write_text("1")
    git("add", "a.txt")
    git("commit", "-q", "-m", "a")
    assert len(git_revision(tmp_path)) == 40
    assert git_is_clean(tmp_path)
    (tmp_path / "a.txt").write_text("2")
    assert not git_is_clean(tmp_path)


def test_device_description_names_the_device():
    assert device_description().split(":")[0] in {"cpu", "cuda", "mps"}


def test_device_description_names_the_cpu():
    import torch

    from explainvision.utils.env import device_description

    assert device_description(torch.device("cpu")).startswith("cpu: ")
    assert device_description("cpu").startswith("cpu: ")
