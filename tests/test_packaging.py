from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_build_module():
    module_path = REPO_ROOT / "scripts" / "build_windows.py"
    spec = importlib.util.spec_from_file_location("build_windows", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_windows"] = module
    spec.loader.exec_module(module)
    return module


def _extract_flag_values(cmd: list[str], flag: str) -> list[str]:
    values: list[str] = []
    for idx, token in enumerate(cmd):
        if token == flag and idx + 1 < len(cmd):
            values.append(cmd[idx + 1])
    return values


def test_build_pyinstaller_command_windows() -> None:
    mod = _load_build_module()
    cmd = mod.build_pyinstaller_command(repo_root=REPO_ROOT, is_windows=True)

    assert cmd[:3] == [sys.executable, "-m", "PyInstaller"]
    assert "--onedir" in cmd
    assert "--onefile" not in cmd
    assert "--console" in cmd
    assert "--noconfirm" in cmd
    assert "--clean" in cmd

    name_idx = cmd.index("--name")
    assert cmd[name_idx + 1] == "war3-solo-coach"

    paths_values = _extract_flag_values(cmd, "--paths")
    assert str(REPO_ROOT / "src") in paths_values

    add_data = _extract_flag_values(cmd, "--add-data")
    assert len(add_data) == 5
    for entry in add_data:
        assert ";" in entry
        src_str, dest_str = entry.rsplit(";", 1)
        assert Path(src_str).exists()
        assert dest_str

    expected_assets = {
        f"{REPO_ROOT / 'profiles'};profiles",
        f"{REPO_ROOT / 'maps'};maps",
        f"{REPO_ROOT / 'playbooks'};playbooks",
        f"{REPO_ROOT / 'knowledge'};knowledge",
        f"{REPO_ROOT / 'config.example.yaml'};.",
    }
    assert set(add_data) == expected_assets

    hidden_imports = set(_extract_flag_values(cmd, "--hidden-import"))
    for required_mod in (
        "pynput.keyboard._win32",
        "pynput.mouse._win32",
        "pyttsx3.drivers",
        "pyttsx3.drivers.sapi5",
        "sounddevice",
        "soundfile",
        "edge_tts",
        "cv2",
        "mss",
        "yaml",
        "httpx",
    ):
        assert required_mod in hidden_imports

    entry_path = Path(cmd[-1])
    assert entry_path.is_file()
    assert entry_path.name == "pyinstaller_entry.py"


def test_build_pyinstaller_command_posix() -> None:
    mod = _load_build_module()
    cmd = mod.build_pyinstaller_command(repo_root=REPO_ROOT, is_windows=False)

    add_data = _extract_flag_values(cmd, "--add-data")
    assert len(add_data) == 5
    for entry in add_data:
        assert ":" in entry
        assert ";" not in entry
        src_str, _dest_str = entry.rsplit(":", 1)
        assert Path(src_str).exists()


def test_build_pyinstaller_command_onefile() -> None:
    mod = _load_build_module()
    cmd = mod.build_pyinstaller_command(
        repo_root=REPO_ROOT,
        onefile=True,
        is_windows=True,
    )

    assert "--onefile" in cmd
    assert "--onedir" not in cmd


def test_cli_dry_run_does_not_invoke_subprocess(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_build_module()

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("subprocess.run must not be invoked during --dry-run")

    monkeypatch.setattr(subprocess, "run", _fail_if_called)

    exit_code = mod.main(["--dry-run"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "PyInstaller" in captured.out
    assert "--onedir" in captured.out
    assert "war3-solo-coach" in captured.out
    assert "pyinstaller_entry.py" in captured.out
    assert captured.err == ""


def test_missing_required_asset_fails_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_build_module()

    # Empty repo root is missing src, entry script, and all runtime assets.
    with pytest.raises(FileNotFoundError, match="Missing required build asset"):
        mod.build_pyinstaller_command(repo_root=tmp_path, is_windows=True)

    exit_code = mod.main(["--dry-run", "--repo-root", str(tmp_path)])
    captured = capsys.readouterr()

    assert exit_code != 0
    assert "Missing required build asset" in captured.err


def test_missing_pyinstaller_prints_hint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_build_module()
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    exit_code = mod.main([])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "uv sync --extra windows-build" in captured.err


def test_readme_documents_cli_subcommands_and_quick_response_keys() -> None:
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file()
    content = readme_path.read_text(encoding="utf-8")

    for subcommand in (
        "run",
        "replay",
        "calibrate",
        "map-from-image",
        "cache-voices",
        "analyze-replays",
    ):
        assert f"war3-solo-coach {subcommand}" in content

    for key in ("5", "6", "7", "a", "s", "d"):
        assert re.search(rf"\b{re.escape(key)}\s*[×x]\s*2\b", content, re.IGNORECASE)
