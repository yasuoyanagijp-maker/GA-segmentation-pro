from pathlib import Path

from flet_ui.desktop_boot import (
    DOWNLOAD_ERROR_JA,
    find_bundled_flet_view,
    is_flet_client_download_error,
    prepare_frozen_flet_view,
    report_launch_error,
)
from scripts.build_desktop import (
    bundled_flet_client_ok,
    copy_flet_view_beside_app,
    pyinstaller_cmd,
    windows_onefile_built,
)


def test_finds_flet_view_beside_app_bundle(tmp_path: Path):
    app = tmp_path / "GA Segmentation Optos.app" / "Contents" / "MacOS"
    app.mkdir(parents=True)
    view = tmp_path / "flet-view"
    (view / "Flet.app").mkdir(parents=True)
    assert find_bundled_flet_view([tmp_path]) == view


def test_finds_extracted_flet_app(tmp_path: Path):
    view = tmp_path / "flet-view"
    app = view / "Flet.app"
    app.mkdir(parents=True)
    (app / "Contents").mkdir()
    assert find_bundled_flet_view([tmp_path]) == view


def test_ignores_macos_archive_without_app(tmp_path: Path):
    bundled = tmp_path / "flet_desktop" / "app"
    bundled.mkdir(parents=True)
    (bundled / "flet-macos.tar.gz").write_bytes(b"x")
    assert find_bundled_flet_view([tmp_path]) is None


def test_finds_windows_exe(tmp_path: Path):
    bundled = tmp_path / "flet_desktop" / "app" / "flet"
    bundled.mkdir(parents=True)
    (bundled / "flet.exe").write_bytes(b"x")
    assert find_bundled_flet_view([tmp_path]) == tmp_path / "flet_desktop" / "app"


def test_prepare_sets_env(tmp_path: Path, monkeypatch):
    view = tmp_path / "flet-view"
    (view / "Flet.app").mkdir(parents=True)
    monkeypatch.setattr("flet_ui.desktop_boot.sys.frozen", True, raising=False)
    monkeypatch.setattr("flet_ui.desktop_boot.sys._MEIPASS", str(tmp_path), raising=False)
    monkeypatch.delenv("FLET_VIEW_PATH", raising=False)
    found = prepare_frozen_flet_view()
    assert found == view
    import os

    assert os.environ["FLET_VIEW_PATH"] == str(view)


def test_prepare_noop_when_not_frozen(monkeypatch):
    monkeypatch.setattr("flet_ui.desktop_boot.sys.frozen", False, raising=False)
    monkeypatch.delenv("FLET_VIEW_PATH", raising=False)
    assert prepare_frozen_flet_view() is None


def test_download_error_from_inoue_traceback():
    class Fake(Exception):
        pass

    exc = Fake("<urlopen error [Errno 8] nodename nor servname provided, or not known>")
    exc.__context__ = Fake("__download_flet_client")
    assert is_flet_client_download_error(exc)
    ssl_exc = Fake(
        "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: "
        "unable to get local issuer certificate (_ssl.c:1010)"
    )
    ssl_exc.__context__ = Fake("__download_flet_client")
    assert is_flet_client_download_error(ssl_exc)
    assert "GitHub" in DOWNLOAD_ERROR_JA


def test_other_errors_are_not_download():
    assert not is_flet_client_download_error(RuntimeError("mask is empty"))


def test_pyinstaller_collects_flet_desktop():
    cmd = pyinstaller_cmd(
        {
            "script": "optos_app.py",
            "name": "GA Segmentation Optos",
            "bundle_id": "jp.yanagi.ga-segmentation-optos",
            "dist": "dist/optos",
            "collect": ("optos_ui",),
            "paths": (),
        },
        system="Darwin",
        data_sep=":",
        arch=["--target-architecture", "arm64"],
        extra_data=None,
    )
    joined = " ".join(cmd)
    assert "--collect-all" in cmd
    assert "flet_desktop" in cmd
    assert "flet-view" not in joined
    assert "--copy-metadata" in cmd


def test_copy_flet_view_beside_app(tmp_path: Path):
    bundle = tmp_path / "GA Segmentation Optos.app"
    bundle.mkdir()
    src = tmp_path / "src-view"
    (src / "Flet.app").mkdir(parents=True)
    dest = copy_flet_view_beside_app(bundle, src)
    assert dest == tmp_path / "flet-view"
    assert (dest / "Flet.app").is_dir()


def test_bundled_client_ok_macos(tmp_path: Path):
    (tmp_path / "Flet.app").mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    tar_only = tmp_path / "tar-only"
    tar_only.mkdir()
    (tar_only / "flet-macos.tar.gz").write_bytes(b"x")
    assert bundled_flet_client_ok(tmp_path, "Darwin")
    assert not bundled_flet_client_ok(empty, "Darwin")
    assert not bundled_flet_client_ok(tar_only, "Darwin")


def test_report_launch_error_when_stdout_is_none(monkeypatch):
    monkeypatch.setattr("flet_ui.desktop_boot.sys.stdout", None)
    monkeypatch.setattr("flet_ui.desktop_boot.sys.stderr", None)
    monkeypatch.setattr("flet_ui.desktop_boot.sys.platform", "linux")
    report_launch_error(
        RuntimeError("<urlopen error [Errno 8] nodename nor servname provided, or not known>")
    )


def test_bundled_client_ok_windows(tmp_path: Path):
    exe = tmp_path / "flet" / "flet.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"x")
    assert bundled_flet_client_ok(tmp_path, "Windows")


def test_windows_onefile_dist_has_no_loose_flet_exe(tmp_path: Path):
    dist = tmp_path / "optos"
    dist.mkdir()
    (dist / "GA Segmentation Optos.exe").write_bytes(b"x")
    assert windows_onefile_built(dist, "GA Segmentation Optos")
    assert not bundled_flet_client_ok(dist, "Windows")
