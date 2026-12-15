from __future__ import annotations

import argparse
import asyncio
import math
from pathlib import Path
import sys
from typing import Literal

from war3_solo_coach.app import CoachApp, render_calibrate_frame, run_calibrate_on_image
from war3_solo_coach.capture.base import FrameSource, load_hud_profile
from war3_solo_coach.capture.replay import ImageDirFrameSource, VideoFrameSource
from war3_solo_coach.capture.screen import WindowsScreenFrameSource
from war3_solo_coach.config import AppConfig, load_config, resolve_resource_path
from war3_solo_coach.perception.map_detector import extract_map_profile_from_image
from war3_solo_coach.replays.miner import PLAYABLE_RACES, ReplayCorpusMiner
from war3_solo_coach.replays.parser import ParsedReplay, parse_w3g
from war3_solo_coach.replays.report import export_draft_playbook, render_markdown_report
from war3_solo_coach.state.playbook import load_playbook
from war3_solo_coach.voice.tts import (
    TTSBackend,
    collect_cacheable_phrases,
    create_tts_backend,
)

_TTS_CHOICES: tuple[Literal["edge", "pyttsx3", "console"], ...] = ("edge", "pyttsx3", "console")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="war3-solo-coach",
        description="Warcraft III 1v1 replay analyzer and AI voice coach CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------
    # run: Live Windows/desktop coaching loop
    # ------------------------------------------------------------------
    run_p = subparsers.add_parser(
        "run",
        help="Run the live screen-only Warcraft III voice coach.",
    )
    run_p.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to YAML configuration file (default: config.yaml).",
    )
    run_p.add_argument(
        "--map",
        type=Path,
        default=None,
        help="Optional pinned map creep camp profile YAML (omit for automatic per-match map detection).",
    )
    run_p.add_argument(
        "--no-vlm",
        action="store_true",
        help="Disable Tier 2 VLM strategist calls (Tier 1 local CV/reflex only).",
    )
    run_p.add_argument(
        "--tts",
        choices=list(_TTS_CHOICES),
        default=None,
        help="Override configured TTS backend (edge, pyttsx3, console).",
    )
    run_p.add_argument(
        "--race",
        choices=list(PLAYABLE_RACES),
        default=None,
        help="Override configured player race.",
    )
    run_p.add_argument(
        "--patch",
        choices=["1.27", "2.0+"],
        default=None,
        help="Override configured Warcraft III patch ('1.27' for KK Classic or '2.0+' for Reforged/W3C).",
    )

    # ------------------------------------------------------------------
    # replay: Offline image-dir or video runner
    # ------------------------------------------------------------------
    replay_p = subparsers.add_parser(
        "replay",
        help="Run the coaching pipeline offline over an image directory or video file.",
    )
    replay_p.add_argument(
        "source_path",
        type=Path,
        help="Directory of screenshots or path to a video file.",
    )
    replay_p.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to YAML configuration file (default: config.yaml).",
    )
    replay_p.add_argument(
        "--map",
        type=Path,
        default=None,
        help="Optional pinned map creep camp profile YAML (omit for automatic map detection).",
    )
    replay_p.add_argument(
        "--no-vlm",
        action="store_true",
        help="Disable Tier 2 VLM strategist calls.",
    )
    replay_p.add_argument(
        "--tts",
        choices=list(_TTS_CHOICES),
        default=None,
        help="Override configured TTS backend (console, edge, pyttsx3).",
    )
    replay_p.add_argument(
        "--race",
        choices=list(PLAYABLE_RACES),
        default=None,
        help="Override configured player race.",
    )
    replay_p.add_argument(
        "--patch",
        choices=["1.27", "2.0+"],
        default=None,
        help="Override configured Warcraft III patch ('1.27' or '2.0+').",
    )
    replay_p.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Override sampling FPS / simulated step rate (default: config capture.fps).",
    )

    # ------------------------------------------------------------------
    # calibrate: HUD ROI overlay preview
    # ------------------------------------------------------------------
    cal_p = subparsers.add_parser(
        "calibrate",
        help="Draw HUD profile ROI bounding boxes onto a screenshot or live War3 frame.",
    )
    cal_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML configuration file (used for default profile & window keywords).",
    )
    cal_p.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Input screenshot path. When omitted, grabs a live Warcraft III window frame.",
    )
    cal_p.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="HUD profile YAML path (overrides config.profile).",
    )
    cal_p.add_argument(
        "--output",
        type=Path,
        default=Path("calibration_preview.png"),
        help="Output PNG path (default: calibration_preview.png).",
    )

    # ------------------------------------------------------------------
    # map-from-image: Pixel-exact map creep camp YAML extractor
    # ------------------------------------------------------------------
    map_img_p = subparsers.add_parser(
        "map-from-image",
        help="Extract a pixel-exact map creep camp YAML profile from a Warcraft III screenshot.",
    )
    map_img_p.add_argument(
        "image_path",
        type=Path,
        help="Input Warcraft III screenshot path.",
    )
    map_img_p.add_argument(
        "--name",
        required=True,
        help="Map name to store in map_name (e.g. Amazonia).",
    )
    map_img_p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output map profile YAML path (e.g. maps/amazonia.yaml).",
    )
    map_img_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML configuration file (used for default HUD profile).",
    )
    map_img_p.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="HUD profile YAML path (overrides config.profile; default: profiles/classic_16x9.yaml).",
    )
    map_img_p.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="Optional output PNG path showing detected creep camp circles on the minimap.",
    )

    # ------------------------------------------------------------------
    # cache-voices: Pre-warm TTS cache for Tier 1 + Playbook + QR acks
    # ------------------------------------------------------------------
    cache_p = subparsers.add_parser(
        "cache-voices",
        help="Pre-synthesize and cache Tier 1 alerts, playbook checkpoints, and Quick-Response acks.",
    )
    cache_p.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to YAML configuration file (default: config.yaml).",
    )
    cache_p.add_argument(
        "--race",
        choices=list(PLAYABLE_RACES),
        default=None,
        help="Override configured player race.",
    )
    cache_p.add_argument(
        "--tts",
        choices=list(_TTS_CHOICES),
        default=None,
        help="Override configured TTS backend.",
    )
    cache_p.add_argument(
        "--all-languages",
        action="store_true",
        help="Pre-cache both English and Chinese phrases instead of only config.language.",
    )

    # ------------------------------------------------------------------
    # analyze-replays: Classic .w3g corpus miner (Milestone 0)
    # ------------------------------------------------------------------
    analyze_p = subparsers.add_parser(
        "analyze-replays",
        help="Analyze a directory of Classic 1.26-1.28 .w3g replays and generate a matchup report + draft playbook.",
    )
    analyze_p.add_argument(
        "replay_dir",
        type=Path,
        help="Directory containing .w3g replay files (scanned recursively).",
    )
    analyze_p.add_argument(
        "--race",
        default="undead",
        choices=list(PLAYABLE_RACES),
        help="Target race to analyze (default: undead).",
    )
    analyze_p.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Output Markdown report path (default: reports/<race>_replay_report.md).",
    )
    analyze_p.add_argument(
        "--draft",
        type=Path,
        default=None,
        help="Output draft YAML playbook path (default: playbooks/<race>.draft.yaml).",
    )

    return parser


def _load_app_config(config_path: Path) -> tuple[AppConfig, Path] | None:
    if not config_path.is_file():
        print(f"Error: config file not found: {config_path}", file=sys.stderr)
        return None
    try:
        cfg = load_config(config_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: failed to load config {config_path}: {exc}", file=sys.stderr)
        return None
    return cfg, config_path.resolve().parent


def _apply_common_overrides(
    cfg: AppConfig,
    *,
    map_path: Path | None = None,
    no_vlm: bool = False,
    tts_engine: Literal["edge", "pyttsx3", "console"] | None = None,
    race: str | None = None,
    patch: Literal["1.27", "2.0+"] | None = None,
) -> AppConfig:
    updates: dict[str, object] = {}
    if map_path is not None:
        updates["map_profile"] = str(map_path)
    if race is not None:
        updates["race"] = race
    if patch is not None:
        updates["patch"] = patch
    if no_vlm:
        updates["vlm"] = cfg.vlm.model_copy(update={"enabled": False})
    if tts_engine is not None:
        updates["speech"] = cfg.speech.model_copy(update={"tts_engine": tts_engine})
    return cfg.model_copy(update=updates) if updates else cfg


async def _run_live_async(
    cfg: AppConfig,
    *,
    base_dir: Path,
    enable_vlm: bool,
) -> dict[str, object]:
    enable_hotkeys = bool(
        cfg.quick_response.enabled
        or cfg.speech.ptt_hotkey.strip()
        or cfg.speech.scout_hotkey.strip()
    )
    async with CoachApp(
        cfg,
        base_dir=base_dir,
        enable_hotkeys=enable_hotkeys,
        enable_vlm=enable_vlm,
        enable_trace_log=True,
    ) as app:
        return await app.run_live()


def _cmd_run(args: argparse.Namespace) -> int:
    loaded = _load_app_config(args.config)
    if loaded is None:
        return 1
    cfg, base_dir = loaded
    cfg = _apply_common_overrides(
        cfg,
        map_path=args.map,
        no_vlm=args.no_vlm,
        tts_engine=args.tts,
        race=args.race,
        patch=args.patch,
    )
    try:
        summary = asyncio.run(
            _run_live_async(cfg, base_dir=base_dir, enable_vlm=cfg.vlm.enabled)
        )
    except KeyboardInterrupt:
        print("Live coach stopped.")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"Error: failed to run live coach: {exc}", file=sys.stderr)
        return 1

    print(
        f"Live session complete: frames={summary['frames_processed']}, "
        f"alerts={summary['alerts_emitted']}, "
        f"quick_responses={summary['quick_responses']}, "
        f"vlm_calls={summary['vlm_calls']}"
    )
    return 0


async def _run_replay_async(
    cfg: AppConfig,
    *,
    base_dir: Path,
    source: FrameSource,
    step_seconds: float,
    enable_vlm: bool,
) -> dict[str, object]:
    async with CoachApp(
        cfg,
        base_dir=base_dir,
        frame_source=source,
        enable_hotkeys=False,
        enable_vlm=enable_vlm,
    ) as app:
        return await app.run_until_eof(step_seconds=step_seconds, drain_background=True)


def _cmd_replay(args: argparse.Namespace) -> int:
    source_path: Path = args.source_path
    if not source_path.exists():
        print(f"Error: replay source not found: {source_path}", file=sys.stderr)
        return 1

    loaded = _load_app_config(args.config)
    if loaded is None:
        return 1
    cfg, base_dir = loaded

    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0.0):
        print(f"Error: --fps must be a finite positive number, got {args.fps}", file=sys.stderr)
        return 1

    fps = float(args.fps) if args.fps is not None else float(cfg.capture.fps)
    cfg = _apply_common_overrides(
        cfg,
        map_path=args.map,
        no_vlm=args.no_vlm,
        tts_engine=args.tts,
        race=args.race,
        patch=args.patch,
    )

    try:
        if source_path.is_dir():
            source: FrameSource = ImageDirFrameSource(source_path, fps=fps)
        elif source_path.is_file():
            source = VideoFrameSource(source_path, sample_fps=fps)
        else:
            print(f"Error: unsupported replay source path: {source_path}", file=sys.stderr)
            return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Error: failed to open replay source {source_path}: {exc}", file=sys.stderr)
        return 1

    try:
        summary = asyncio.run(
            _run_replay_async(
                cfg,
                base_dir=base_dir,
                source=source,
                step_seconds=1.0 / fps,
                enable_vlm=cfg.vlm.enabled,
            )
        )
    except Exception as exc:  # noqa: BLE001
        source.close()
        print(f"Error: replay run failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Replay complete: frames={summary['frames_processed']}, "
        f"alerts={summary['alerts_emitted']}, "
        f"quick_responses={summary['quick_responses']}, "
        f"vlm_calls={summary['vlm_calls']}, "
        f"match_id={summary['match_id']}"
    )
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    cfg: AppConfig | None = None
    base_dir: Path | None = None
    if args.config is not None:
        loaded = _load_app_config(args.config)
        if loaded is None:
            return 1
        cfg, base_dir = loaded

    if args.profile is not None:
        profile_path = resolve_resource_path(args.profile, base_dir=base_dir)
    elif cfg is not None:
        profile_path = resolve_resource_path(cfg.profile, base_dir=base_dir)
    else:
        profile_path = resolve_resource_path("profiles/classic_16x9.yaml")

    if not profile_path.is_file():
        print(f"Error: HUD profile not found: {profile_path}", file=sys.stderr)
        return 1

    out_path: Path = args.output
    try:
        if args.image is not None:
            saved = run_calibrate_on_image(args.image, profile_path, out_path)
        else:
            keywords = (
                cfg.capture.window_title_keywords
                if cfg is not None
                else ["Warcraft III", "War3"]
            )
            with WindowsScreenFrameSource(
                window_title_keywords=keywords,
                enable_dpi=True,
            ) as source:
                frame = source.grab()
            if frame is None:
                print(
                    "Error: could not capture a live Warcraft III window frame "
                    "(is the game running and visible? Or pass --image <path>).",
                    file=sys.stderr,
                )
                return 1
            profile = load_hud_profile(profile_path)
            saved = render_calibrate_frame(frame, profile, out_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: calibration failed: {exc}", file=sys.stderr)
        return 1

    print(f"Calibration preview saved: {saved}")
    return 0


def _cmd_map_from_image(args: argparse.Namespace) -> int:
    image_path: Path = args.image_path
    if not image_path.is_file():
        print(f"Error: screenshot file not found: {image_path}", file=sys.stderr)
        return 1

    cfg: AppConfig | None = None
    base_dir: Path | None = None
    if args.config is not None:
        loaded = _load_app_config(args.config)
        if loaded is None:
            return 1
        cfg, base_dir = loaded

    if args.profile is not None:
        profile_path = resolve_resource_path(args.profile, base_dir=base_dir)
    elif cfg is not None:
        profile_path = resolve_resource_path(cfg.profile, base_dir=base_dir)
    else:
        profile_path = resolve_resource_path("profiles/classic_16x9.yaml")

    if not profile_path.is_file():
        print(f"Error: HUD profile not found: {profile_path}", file=sys.stderr)
        return 1

    try:
        profile = extract_map_profile_from_image(
            image_path,
            profile_path,
            map_name=args.name,
            out_yaml=args.output,
            preview_path=args.preview,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error: failed to extract map profile: {exc}", file=sys.stderr)
        return 1

    green_count = sum(1 for c in profile.camps if c.tier == "green")
    orange_count = sum(1 for c in profile.camps if c.tier == "orange")
    red_count = sum(1 for c in profile.camps if c.tier == "red")
    print(
        f"Extracted map profile '{profile.map_name}' ({len(profile.camps)} camps: "
        f"green={green_count}, orange={orange_count}, red={red_count}) -> {args.output}"
    )
    if args.preview is not None:
        print(f"Preview image saved: {args.preview}")
    return 0


async def _warm_tts_cache(tts: TTSBackend, phrases: list[tuple[str, str]]) -> int:
    try:
        return await tts.pre_cache(phrases)
    finally:
        tts.close()


def _cmd_cache_voices(args: argparse.Namespace) -> int:
    loaded = _load_app_config(args.config)
    if loaded is None:
        return 1
    cfg, base_dir = loaded
    cfg = _apply_common_overrides(cfg, tts_engine=args.tts, race=args.race)

    playbook_path = resolve_resource_path(
        Path(cfg.playbook_dir) / f"{cfg.race.strip().lower()}.yaml",
        base_dir=base_dir,
    )
    if not playbook_path.is_file():
        print(f"Error: playbook file not found: {playbook_path}", file=sys.stderr)
        return 1

    try:
        playbook = load_playbook(playbook_path)
        phrases = collect_cacheable_phrases(
            playbook,
            language=None if args.all_languages else cfg.language,
        )
        speech_cfg = cfg.speech
        if speech_cfg.tts_engine == "edge" and not Path(speech_cfg.cache_dir).is_absolute():
            speech_cfg = speech_cfg.model_copy(
                update={"cache_dir": str(base_dir / speech_cfg.cache_dir)}
            )
        tts = create_tts_backend(speech_cfg)
        newly_cached = asyncio.run(_warm_tts_cache(tts, phrases))
    except Exception as exc:  # noqa: BLE001
        print(f"Error: failed to cache voices: {exc}", file=sys.stderr)
        return 1

    lang_desc = "all languages" if args.all_languages else cfg.language
    print(
        f"Voice cache ready for {playbook.race} ({lang_desc}): "
        f"cached {newly_cached} new / {len(phrases)} total phrases."
    )
    return 0


def _cmd_analyze_replays(args: argparse.Namespace) -> int:
    replay_dir: Path = args.replay_dir
    if not replay_dir.exists():
        print(f"Error: replay directory not found: {replay_dir}", file=sys.stderr)
        return 1
    if not replay_dir.is_dir():
        print(f"Error: replay path is not a directory: {replay_dir}", file=sys.stderr)
        return 1

    race: str = args.race
    report_path: Path = args.report or Path("reports") / f"{race}_replay_report.md"
    draft_path: Path = args.draft or Path("playbooks") / f"{race}.draft.yaml"

    w3g_files = [
        p for p in sorted(replay_dir.rglob("*")) if p.is_file() and p.suffix.lower() == ".w3g"
    ]

    parsed_replays: list[ParsedReplay] = []
    parse_errors = 0
    for path in w3g_files:
        try:
            parsed_replays.append(parse_w3g(path))
        except Exception as exc:  # noqa: BLE001
            parse_errors += 1
            print(f"[warn] Skipping unreadable replay {path}: {exc}", file=sys.stderr)

    miner = ReplayCorpusMiner(target_race=race)
    summary = miner.analyze(parsed_replays)
    if parse_errors > 0:
        summary = summary.model_copy(
            update={
                "total_replays": summary.total_replays + parse_errors,
                "skipped_replays": summary.skipped_replays + parse_errors,
            }
        )

    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_markdown_report(summary), encoding="utf-8")
        export_draft_playbook(summary, draft_path)
    except OSError as exc:
        print(f"Error: failed to write output files: {exc}", file=sys.stderr)
        return 1

    matchup_list = ", ".join(
        f"{opp} ({stats.games})" for opp, stats in sorted(summary.matchups.items())
    ) or "none"
    print(
        f"Analyzed {summary.analyzed_1v1_games}/{summary.total_replays} replays for {race} "
        f"(skipped: {summary.skipped_replays}, parse errors: {parse_errors})."
    )
    print(f"Matchups: {matchup_list}")
    print(f"Report: {report_path}")
    print(f"Draft playbook: {draft_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "replay":
        return _cmd_replay(args)
    if args.command == "calibrate":
        return _cmd_calibrate(args)
    if args.command == "map-from-image":
        return _cmd_map_from_image(args)
    if args.command == "cache-voices":
        return _cmd_cache_voices(args)
    if args.command == "analyze-replays":
        return _cmd_analyze_replays(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
