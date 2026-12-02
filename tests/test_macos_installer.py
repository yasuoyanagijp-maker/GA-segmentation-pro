"""Mac ZIP インストーラー: Finder のダブルクリックで起動できる配置にする。"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "インストール.command"


def _exe_from_run_sh(run_sh: Path) -> str:
    line = next(ln for ln in run_sh.read_text().splitlines() if ln.startswith("EXE="))
    return subprocess.check_output(
        ["bash", "-c", line + '; printf %s "$EXE"'],
        text=True,
    )


def _write_exec(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _fake_app(folder: Path, stem: str = "GA Segmentation Optos") -> Path:
    app = folder / f"{stem}.app"
    exe = app / "Contents" / "MacOS" / stem
    _write_exec(
        exe,
        "#!/bin/bash\necho launched > \"$(dirname \"$0\")/../../../../launched.stamp\"\n",
    )
    (app / "Contents" / "Info.plist").write_text(
        f'<?xml version="1.0"?><plist><dict>'
        f"<key>CFBundleExecutable</key><string>{stem}</string></dict></plist>\n"
    )
    return app


def _mock_codesign(bin_dir: Path, log: Path) -> None:
    _write_exec(
        bin_dir / "codesign",
        f"""#!/bin/bash
printf '%s\\n' "$*" >> "{log}"
exit 0
""",
    )


def _mock_osacompile(bin_dir: Path) -> None:
    _write_exec(
        bin_dir / "osacompile",
        """#!/bin/bash
dest=""
src=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o) dest="$2"; shift 2 ;;
    *) src="$1"; shift ;;
  esac
done
if [[ -z "$dest" || -z "$src" ]]; then
  echo "osacompile mock: missing -o or script" >&2
  exit 1
fi
mkdir -p "$dest/Contents/MacOS" "$dest/Contents/Resources"
cp "$src" "$dest/Contents/Resources/applet.applescript"
printf '%s\\n' '#!/bin/bash' 'echo applet' > "$dest/Contents/MacOS/applet"
chmod +x "$dest/Contents/MacOS/applet"
exit 0
""",
    )


def _run_installer(
    tmp: Path,
    *,
    with_osacompile: bool,
    extra_env: dict | None = None,
    stem: str = "GA Segmentation Optos",
) -> subprocess.CompletedProcess[str]:
    work = tmp / "zip"
    apps_dir = tmp / "Applications"
    support = tmp / "Support"
    logs = tmp / "Logs"
    bin_dir = tmp / "bin"
    work.mkdir()
    apps_dir.mkdir()
    support.mkdir()
    logs.mkdir()
    bin_dir.mkdir()
    _fake_app(work, stem)
    flet_view = work / "flet-view" / "Flet.app"
    flet_view.mkdir(parents=True)
    codesign_log = tmp / "codesign.log"
    _mock_codesign(bin_dir, codesign_log)
    if with_osacompile:
        _mock_osacompile(bin_dir)
    installer_copy = work / "インストール.command"
    installer_copy.write_text(INSTALLER.read_text())
    installer_copy.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["HOME"] = str(tmp / "home")
    env["GA_APPLICATIONS_DIR"] = str(apps_dir)
    env["GA_SUPPORT_DIR"] = str(support)
    env["GA_LOG_DIR"] = str(logs)
    env["GA_INSTALL_SKIP_OPEN"] = "1"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(installer_copy)],
        cwd=work,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_installer_script_is_valid_bash():
    subprocess.run(["bash", "-n", str(INSTALLER)], check=True)


def test_installer_creates_local_launcher_not_finder_copy(tmp_path: Path):
    result = _run_installer(tmp_path, with_osacompile=True)
    assert result.returncode == 0, result.stdout + result.stderr

    payload = tmp_path / "Support" / "GA Segmentation Optos.app"
    launcher = tmp_path / "Applications" / "GA Segmentation Optos.app"
    run_sh = tmp_path / "Support" / "GA Segmentation Optos.run.sh"
    applescript = launcher / "Contents" / "Resources" / "applet.applescript"

    assert payload.is_dir()
    assert (payload / "Contents" / "MacOS" / "GA Segmentation Optos").is_file()
    assert run_sh.is_file()
    assert launcher.is_dir()
    assert applescript.is_file()
    script = applescript.read_text()
    assert str(run_sh) in script
    assert "do shell script" in script
    assert "on error" in script
    subprocess.run(["bash", "-n", str(run_sh)], check=True)
    exe = _exe_from_run_sh(run_sh)
    assert exe.endswith("Contents/MacOS/GA Segmentation Optos")
    assert Path(exe).is_file()
    fallback = tmp_path / "Applications" / "GA Segmentation Optos 起動.command"
    assert fallback.is_file()
    assert "kill -0" in run_sh.read_text()
    assert "すぐ終了" in run_sh.read_text()
    assert (tmp_path / "Support" / "flet-view" / "Flet.app").is_dir()
    assert "FLET_VIEW_PATH" in run_sh.read_text()


def test_installer_falls_back_to_local_command_without_osacompile(tmp_path: Path):
    result = _run_installer(tmp_path, with_osacompile=False)
    assert result.returncode == 0, result.stdout + result.stderr
    fallback = tmp_path / "Applications" / "GA Segmentation Optos 起動.command"
    run_sh = tmp_path / "Support" / "GA Segmentation Optos.run.sh"
    assert fallback.is_file()
    assert run_sh.is_file()
    target = subprocess.check_output(
        ["bash", "-c", fallback.read_text().splitlines()[-1].replace("exec ", "printf %s ", 1)],
        text=True,
    )
    assert Path(target) == run_sh
    assert (tmp_path / "Support" / "GA Segmentation Optos.app").is_dir()


def test_installer_signs_payload(tmp_path: Path):
    result = _run_installer(tmp_path, with_osacompile=True)
    assert result.returncode == 0, result.stdout + result.stderr
    log = (tmp_path / "codesign.log").read_text()
    assert "--sign" in log
    assert str(tmp_path / "Support" / "GA Segmentation Optos.app") in log or ".installing" in log


def test_installer_errors_when_app_missing(tmp_path: Path):
    work = tmp_path / "empty"
    work.mkdir()
    installer_copy = work / "インストール.command"
    installer_copy.write_text(INSTALLER.read_text())
    installer_copy.chmod(0o755)
    env = os.environ.copy()
    env["GA_INSTALL_SKIP_OPEN"] = "1"
    env["GA_APPLICATIONS_DIR"] = str(tmp_path / "Applications")
    env["GA_SUPPORT_DIR"] = str(tmp_path / "Support")
    env["GA_LOG_DIR"] = str(tmp_path / "Logs")
    result = subprocess.run(
        ["bash", str(installer_copy)],
        cwd=work,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1
    assert ".app がありません" in result.stdout + result.stderr


def test_run_sh_reports_when_payload_dies_immediately(tmp_path: Path):
    result = _run_installer(tmp_path, with_osacompile=True)
    assert result.returncode == 0, result.stdout + result.stderr
    run_sh = tmp_path / "Support" / "GA Segmentation Optos.run.sh"
    env = os.environ.copy()
    env["GA_LAUNCH_WAIT_SECS"] = "1"
    launched = subprocess.run(
        ["bash", str(run_sh)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert launched.returncode == 1
    log = (tmp_path / "Logs" / "GA Segmentation Optos.log").read_text()
    assert "process died" in log


def test_run_sh_keeps_a_live_payload(tmp_path: Path):
    result = _run_installer(tmp_path, with_osacompile=True)
    assert result.returncode == 0, result.stdout + result.stderr
    exe = _exe_from_run_sh(tmp_path / "Support" / "GA Segmentation Optos.run.sh")
    Path(exe).write_text("#!/bin/bash\nexec sleep 98765\n")
    Path(exe).chmod(0o755)
    env = os.environ.copy()
    env["GA_LAUNCH_WAIT_SECS"] = "1"
    launched = subprocess.run(
        ["bash", str(tmp_path / "Support" / "GA Segmentation Optos.run.sh")],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert launched.returncode == 0, launched.stdout + launched.stderr
    subprocess.run(["pkill", "-f", "sleep 98765"], check=False)


def test_installer_handles_pro_app_name(tmp_path: Path):
    result = _run_installer(
        tmp_path, with_osacompile=True, stem="GA Segmentation Pro"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "Support" / "GA Segmentation Pro.app").is_dir()
    assert (tmp_path / "Applications" / "GA Segmentation Pro.app").is_dir()
    exe = _exe_from_run_sh(tmp_path / "Support" / "GA Segmentation Pro.run.sh")
    assert exe.endswith("Contents/MacOS/GA Segmentation Pro")
    assert Path(exe).is_file()
