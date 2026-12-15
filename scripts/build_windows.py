"""Build a standalone Windows PyInstaller bundle for war3-solo-coach."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_APP_NAME = "war3-solo-coach"
DEFAULT_ENTRY_SCRIPT = Path("scripts/pyinstaller_entry.py")

ASSET_BUNDLES: tuple[tuple[str, str], ...] = (
    ("profiles", "profiles"),
    ("maps", "maps"),
    ("playbooks", "playbooks"),
    ("knowledge", "knowledge"),
    ("config.example.yaml", "."),
)

HIDDEN_IMPORTS: tuple[str, ...] = (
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
)


def validate_assets(
    repo_root: Path,
    *,
    entry_script: Path | None = None,
) -> Path:
    """Validate that required source, entry script, and runtime assets exist."""
    root = repo_root.resolve()
    resolved_entry = (
        entry_script if entry_script is not None else root / DEFAULT_ENTRY_SCRIPT
    )
    if not resolved_entry.is_absolute():
        resolved_entry = root / resolved_entry

    missing: list[str] = []
    if not (root / "src").is_dir():
        missing.append(str(root / "src"))
    if not resolved_entry.is_file():
        missing.append(str(resolved_entry))
    for src_rel, _dest in ASSET_BUNDLES:
        asset_path = root / src_rel
        if not asset_path.exists():
            missing.append(str(asset_path))

    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(f"Missing required build asset(s): {joined}")

    return resolved_entry


def build_pyinstaller_command(
    *,
    repo_root: Path = REPO_ROOT,
    name: str = DEFAULT_APP_NAME,
    dist_dir: Path | str = Path("dist"),
    work_dir: Path | str = Path("build"),
    onefile: bool = False,
    is_windows: bool | None = None,
    add_data_sep: str | None = None,
    python_executable: str | None = None,
    entry_script: Path | None = None,
) -> list[str]:
    """Construct the exact PyInstaller CLI invocation."""
    root = repo_root.resolve()
    resolved_entry = validate_assets(root, entry_script=entry_script)

    if add_data_sep is not None:
        sep = add_data_sep
    else:
        windows = (os.name == "nt") if is_windows is None else is_windows
        sep = ";" if windows else ":"

    dist_path = Path(dist_dir)
    if not dist_path.is_absolute():
        dist_path = root / dist_path

    work_path = Path(work_dir)
    if not work_path.is_absolute():
        work_path = root / work_path

    cmd: list[str] = [
        python_executable or sys.executable,
        "-m",
        "PyInstaller",
        "--onefile" if onefile else "--onedir",
        "--console",
        "--noconfirm",
        "--clean",
        "--name",
        name,
        "--distpath",
        str(dist_path),
        "--workpath",
        str(work_path),
        "--specpath",
        str(work_path),
        "--paths",
        str(root / "src"),
    ]

    for src_rel, dest in ASSET_BUNDLES:
        cmd.extend(["--add-data", f"{root / src_rel}{sep}{dest}"])

    for hidden_import in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", hidden_import])

    cmd.append(str(resolved_entry))
    return cmd


def copy_example_config_to_dist(
    repo_root: Path,
    dist_dir: Path,
    name: str,
    *,
    onefile: bool = False,
) -> Path | None:
    """Copy config.example.yaml alongside the built executable for quick editing."""
    root = repo_root.resolve()
    src = root / "config.example.yaml"
    if not src.is_file():
        return None

    resolved_dist = dist_dir if dist_dir.is_absolute() else root / dist_dir
    target_dir = resolved_dist if onefile else resolved_dist / name
    if not target_dir.is_dir():
        return None

    dest = target_dir / "config.example.yaml"
    shutil.copy2(src, dest)
    return dest


def format_command(cmd: Sequence[str]) -> str:
    """Render a shell-readable command string."""
    return shlex.join(cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_windows.py",
        description="Build a standalone Windows PyInstaller bundle for war3-solo-coach.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the PyInstaller command without executing it and exit 0.",
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=Path("dist"),
        help="Output directory for built bundle (default: dist).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("build"),
        help="Temporary build/spec directory (default: build).",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_APP_NAME,
        help=f"Executable/bundle name (default: {DEFAULT_APP_NAME}).",
    )
    parser.add_argument(
        "--onefile",
        action="store_true",
        help="Build a single-file executable instead of the default --onedir bundle.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cmd = build_pyinstaller_command(
            repo_root=args.repo_root,
            name=args.name,
            dist_dir=args.dist_dir,
            work_dir=args.work_dir,
            onefile=args.onefile,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(format_command(cmd))
        return 0

    if importlib.util.find_spec("PyInstaller") is None:
        print(
            "Error: PyInstaller is not installed. "
            "Install build dependencies with: uv sync --extra windows-build",
            file=sys.stderr,
        )
        return 1

    result = subprocess.run(cmd, cwd=str(args.repo_root.resolve()), check=False)
    if result.returncode != 0:
        return result.returncode

    copied = copy_example_config_to_dist(
        args.repo_root,
        args.dist_dir,
        args.name,
        onefile=args.onefile,
    )
    if copied is not None:
        print(f"Copied config template to: {copied}")
        print(
            f"Next step: copy {copied.name} to config.yaml beside {args.name}.exe "
            "and edit your settings."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
