"""Thin PyInstaller entry point for war3-solo-coach."""

from __future__ import annotations

from war3_solo_coach.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
