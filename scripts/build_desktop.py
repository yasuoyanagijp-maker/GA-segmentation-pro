#!/usr/bin/env python3
"""今の OS 向けに、ブラウザではなくウィンドウで開くアプリを作る。

macOS では Apple Silicon (arm64) の .app、Windows では 64 bit の exe。
別の OS 向けの実行ファイルは、その OS の上でこのスクリプトを実行する。

Flet の画面部品（flet-desktop）は起動時に GitHub から取らない。
ビルド時に同梱する。大学ネットでは名前解決できず落ちるため。
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APPS = (
    {
        "script": "optos_app.py",
        "name": "GA Segmentation Optos",
        "bundle_id": "jp.yanagi.ga-segmentation-optos",
        "dist": "dist/optos",
        "collect": ("optos_ui", "engine", "flet_ui", "ga_reading"),
        "paths": (),
    },
    {
        "script": "main_app.py",
        "name": "GA Segmentation Pro",
        "bundle_id": "jp.yanagi.ga-segmentation-pro",
        "dist": "dist/pro",
        "collect": ("engine", "flet_ui", "ga_reading", "ga_roi_correction"),
        "paths": ("ga_roi_correction",),
    },
)


def _selected(only: str) -> tuple[dict, ...]:
    if only == "optos":
        return (APPS[0],)
    if only == "pro":
        return (APPS[1],)
    return APPS


def flet_desktop_app_dir() -> Path:
    import flet_desktop

    return Path(flet_desktop.__file__).resolve().parent / "app"


def stage_macos_flet_view(work: Path) -> Path:
    """flet-macos.tar.gz を展開し、FLET_VIEW_PATH 用のフォルダを返す。"""
    src = flet_desktop_app_dir() / "flet-macos.tar.gz"
    if not src.is_file():
        sys.exit(f"flet-macos.tar.gz がありません: {src}\npip install flet-desktop")
    dest = work / "flet-view"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(src, "r:gz") as archive:
        archive.extractall(dest)
    if not any(dest.glob("*.app")):
        sys.exit(f"Flet.app がアーカイブにありません: {src}")
    return dest


def bundled_flet_client_ok(root: Path, system: str) -> bool:
    if system == "Darwin":
        return any(path.is_dir() and path.name.endswith(".app") for path in root.rglob("*.app"))
    if system == "Windows":
        return bool(list(root.rglob("flet.exe")))
    return False


def windows_onefile_built(dist: Path, name: str) -> bool:
    # --onefile では flet.exe は exe の中に入り、dist には出ない。
    return (dist / f"{name}.exe").is_file()


def copy_flet_view_beside_app(bundle: Path, view: Path) -> Path:
    """展開済み Flet.app を .app の隣へ置く。PyInstaller に渡すと codesign が落ちる。"""
    dest = bundle.parent / "flet-view"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(view, dest)
    return dest


def pyinstaller_cmd(
    app: dict,
    *,
    system: str,
    data_sep: str,
    arch: list[str],
    extra_data: list[tuple[str, str]] | None = None,
) -> list[str]:
    layout = "--onedir" if system == "Darwin" else "--onefile"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        layout,
        *arch,
        "--name",
        app["name"],
        "--distpath",
        app["dist"],
        "--add-data",
        f"data{data_sep}data",
        "--hidden-import",
        "skimage.filters.rank",
        "--hidden-import",
        "skimage.morphology",
        "--hidden-import",
        "skimage.segmentation",
        "--hidden-import",
        "flet_desktop",
        "--collect-all",
        "flet",
        "--collect-all",
        "flet_desktop",
        "--copy-metadata",
        "flet",
        "--copy-metadata",
        "flet-desktop",
    ]
    if system == "Darwin":
        cmd.extend(["--osx-bundle-identifier", app["bundle_id"]])
    for src, dest in extra_data or ():
        cmd.extend(["--add-data", f"{src}{data_sep}{dest}"])
    for extra in app["paths"]:
        cmd.extend(["--paths", str(ROOT / extra)])
    for module in app["collect"]:
        cmd.extend(["--collect-submodules", module])
    cmd.append(app["script"])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("all", "optos", "pro"), default="all")
    args = parser.parse_args()

    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin":
        if machine != "arm64":
            sys.exit("macOS 版は Apple Silicon (arm64) でビルドしてください。")
        data_sep = ":"
        arch = ["--target-architecture", "arm64"]
        extra_data = None
        flet_view_src = stage_macos_flet_view(ROOT / "dist" / "flet-view-src")
    elif system == "Windows":
        data_sep = ";"
        arch = ["--target-architecture", "x86_64"]
        extra_data = None
        flet_view_src = None
        if not bundled_flet_client_ok(flet_desktop_app_dir(), system):
            sys.exit("flet.exe が flet-desktop にありません。\npip install flet-desktop")
    else:
        sys.exit(f"この OS ではビルドできません: {system}")

    for app in _selected(args.only):
        cmd = pyinstaller_cmd(
            app,
            system=system,
            data_sep=data_sep,
            arch=arch,
            extra_data=extra_data,
        )
        subprocess.check_call(cmd, cwd=ROOT)
        if system == "Darwin":
            bundle = ROOT / app["dist"] / f"{app['name']}.app"
            if flet_view_src is None:
                sys.exit("flet-view の展開に失敗しました。")
            view_dest = copy_flet_view_beside_app(bundle, flet_view_src)
            if not bundled_flet_client_ok(view_dest, system):
                sys.exit(f"Flet クライアントが {view_dest} に入っていません。")
            strip = ROOT / "scripts" / "strip_mac_codesign_poison.sh"
            subprocess.check_call(["bash", str(strip), str(bundle)])
            subprocess.check_call(["xattr", "-cr", str(bundle)])
            subprocess.check_call(
                ["codesign", "--force", "--deep", "--sign", "-", str(bundle)]
            )
            print(bundle)
        else:
            dist = ROOT / app["dist"]
            if not windows_onefile_built(dist, app["name"]):
                sys.exit(f"exe がありません: {dist / (app['name'] + '.exe')}")


if __name__ == "__main__":
    main()
