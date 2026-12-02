"""配布した .app / exe が、起動時に Flet クライアントをネット取得しないようにする。"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def frozen_roots() -> list[Path]:
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    exe = Path(sys.executable).resolve()
    roots.append(exe.parent)
    roots.append(exe.parent.parent / "Resources")
    # App.app/Contents/MacOS/exe → 隣の flet-view（PyInstaller には入れない）
    if exe.parent.name == "MacOS":
        app_bundle = exe.parent.parent.parent
        roots.append(app_bundle.parent)
        roots.append(app_bundle / "Contents" / "Resources")
    return roots


def find_bundled_flet_view(roots: list[Path] | None = None) -> Path | None:
    """FLET_VIEW_PATH に渡すディレクトリ（中に Flet.app または flet.exe）。"""
    for root in roots or frozen_roots():
        view = root / "flet-view"
        if _is_flet_view_dir(view):
            return view
        bundled = root / "flet_desktop" / "app"
        if _is_flet_view_dir(bundled):
            return bundled
    return None


def _is_flet_view_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if any(path.glob("*.app")):
        return True
    if (path / "flet" / "flet.exe").is_file():
        return True
    if (path / "flet.exe").is_file():
        return True
    return False


def prepare_frozen_flet_view() -> Path | None:
    if not getattr(sys, "frozen", False):
        return None
    found = find_bundled_flet_view()
    if found is None:
        return None
    os.environ.setdefault("FLET_VIEW_PATH", str(found))
    return found


def is_flet_client_download_error(exc: BaseException) -> bool:
    parts: list[str] = []
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(f"{type(cur).__name__}: {cur}")
        tb = getattr(cur, "__traceback__", None)
        if tb is not None:
            import traceback

            parts.append("".join(traceback.format_exception(type(cur), cur, tb)))
        cur = cur.__cause__ or cur.__context__
    blob = "\n".join(parts)
    markers = (
        "__download_flet_client",
        "flet-macos.tar.gz",
        "flet-windows.zip",
        "nodename nor servname",
        "CERTIFICATE_VERIFY_FAILED",
        "unable to get local issuer certificate",
        "SSLCertVerificationError",
        "Failed to execute script 'optos_app'",
        "Failed to execute script 'main_app'",
    )
    return any(marker in blob for marker in markers)


DOWNLOAD_ERROR_JA = (
    "画面を開く部品をネットから取ろうとして失敗しました。"
    "大学のネットワークや証明書の問題で GitHub に届かないことがあります。"
    "Flet.app を同梱した新しい ZIP（desktop-v0.4.0 以降）を入れ直してください。"
)


def _safe_print(message: object) -> None:
    # --windowed の exe では sys.stdout が None で、print 自体が落ちる。
    for stream in (sys.stderr, sys.stdout):
        if stream is None:
            continue
        try:
            print(message, file=stream, flush=True)
            return
        except Exception:
            continue


def _show_error_dialog(message: str) -> None:
    if sys.platform == "darwin":
        try:
            import subprocess

            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'display dialog "{message}" with title "GA Segmentation" buttons {{"OK"}} default button 1 with icon stop',
                ],
                check=False,
                capture_output=True,
            )
        except OSError:
            pass
        return
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, message, "GA Segmentation", 0x10)
        except Exception:
            pass


def report_launch_error(exc: BaseException) -> None:
    _safe_print(exc)
    if not is_flet_client_download_error(exc):
        return
    _safe_print(DOWNLOAD_ERROR_JA)
    _show_error_dialog(DOWNLOAD_ERROR_JA)


def launch_flet_app(target, *, port: int, use_web: bool) -> None:
    import flet as ft

    prepare_frozen_flet_view()
    try:
        ft.app(
            target=target,
            view=ft.AppView.WEB_BROWSER if use_web else ft.AppView.FLET_APP,
            port=port,
        )
    except Exception as exc:
        report_launch_error(exc)
        raise
