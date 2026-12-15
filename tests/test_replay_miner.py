from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest
import yaml

from war3_solo_coach import cli
from war3_solo_coach.replays.miner import ReplayCorpusMiner
from war3_solo_coach.replays.parser import ParsedAction, ParsedPlayer, ParsedReplay
from war3_solo_coach.replays.report import export_draft_playbook, fmt_mmss, render_markdown_report


def _make_ud_vs_orc_replay(idx: int, orc_rush: bool, *, winner_id: int | None = 1) -> ParsedReplay:
    actions = [
        ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="uaod", x=500, y=500),
        ParsedAction(time_ms=18_000, player_id=1, kind="build", object_id="usep", x=600, y=500),
        ParsedAction(time_ms=65_000, player_id=1, kind="build", object_id="utom", x=550, y=600),
        ParsedAction(time_ms=120_000, player_id=1, kind="train", object_id="Udea"),
        ParsedAction(time_ms=195_000, player_id=1, kind="tech", object_id="unp1"),
    ]
    if orc_rush:
        actions += [
            ParsedAction(time_ms=15_000, player_id=2, kind="build", object_id="obar", x=4500, y=4500),
            ParsedAction(time_ms=25_000, player_id=2, kind="build", object_id="oalt", x=4600, y=4500),
            ParsedAction(time_ms=70_000, player_id=2, kind="train", object_id="Ofar"),
            ParsedAction(
                time_ms=135_000, player_id=2, kind="build", object_id="owtw", x=1100, y=1000
            ),  # forward tower near UD
            ParsedAction(time_ms=140_000, player_id=1, kind="upgrade", object_id="uzg2"),  # UD Nerubian response
        ]
    else:
        actions += [
            ParsedAction(time_ms=20_000, player_id=2, kind="build", object_id="oalt", x=4500, y=4500),
            ParsedAction(time_ms=30_000, player_id=2, kind="build", object_id="obar", x=4600, y=4500),
            ParsedAction(time_ms=75_000, player_id=2, kind="train", object_id="Obla"),
            ParsedAction(time_ms=240_000, player_id=2, kind="tech", object_id="ostr"),
        ]

    return ParsedReplay(
        file=f"rep_{idx}.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=720_000,
        players=[
            ParsedPlayer(player_id=1, name="Happy", race="undead"),
            ParsedPlayer(player_id=2, name="Lyn", race="orc"),
        ],
        actions=actions,
        winner_player_id=winner_id,
    )


def _wrap_synthetic_w3g(
    *,
    p1_name: str,
    p1_race_flag: int,
    p2_name: str,
    p2_race_flag: int,
    events: list[tuple[int, int, str, float | None, float | None]],
    leaver_id: int | None = 2,
    duration_ms: int = 300_000,
) -> bytes:
    """Build a valid Classic 1.26 .w3g binary with build/train/tech/upgrade actions."""
    body = bytearray()
    body += b"\x00\x00\x00\x00"
    body += b"\x00" + b"\x01" + p1_name.encode("utf-8") + b"\x00" + b"\x01\x00"
    body += b"1v1 Ladder\x00\x00"
    body += b"\x00"  # empty encoded settings
    body += struct.pack("<I", 2) + b"\x01\x00\x00\x00" + b"\x00\x00\x00\x00"
    body += b"\x16" + b"\x02" + p2_name.encode("utf-8") + b"\x00" + b"\x01\x00" + b"\x00\x00\x00\x00"

    slot1 = bytes([1, 100, 2, 0, 0, 0, p1_race_flag, 1, 100])
    slot2 = bytes([2, 100, 2, 0, 1, 1, p2_race_flag, 1, 100])
    start_payload = bytes([2]) + slot1 + slot2 + b"\x00\x00\x00\x00\x00\x02"
    body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload

    prev_ms = 0
    for time_ms, pid, obj_code, x, y in sorted(events, key=lambda e: e[0]):
        delta = time_ms - prev_ms
        # Split large deltas into chunks <= 60000ms (uint16 time_inc)
        while delta > 60_000:
            ts_pad = struct.pack("<H", 60_000)
            body += b"\x1f" + struct.pack("<H", len(ts_pad)) + ts_pad
            delta -= 60_000
        prev_ms = time_ms

        raw_id = obj_code.encode("ascii")[::-1]
        if x is not None and y is not None:
            act = b"\x11" + b"\x00\x00" + raw_id + b"\x00" * 8 + struct.pack("<ff", x, y)
        else:
            act = b"\x10" + b"\x00\x00" + raw_id + b"\x00" * 8
        cmd = bytes([pid]) + struct.pack("<H", len(act)) + act
        ts_payload = struct.pack("<H", delta) + cmd
        body += b"\x1f" + struct.pack("<H", len(ts_payload)) + ts_payload

    if leaver_id is not None:
        body += b"\x17" + struct.pack("<I", 1) + bytes([leaver_id]) + struct.pack("<II", 1, 0)

    uncompressed = bytes(body)
    compressed = zlib.compress(uncompressed)
    block_hdr = struct.pack("<HHI", len(compressed), len(uncompressed), 0)
    data = block_hdr + compressed

    header = bytearray(68)
    header[0:28] = b"Warcraft III recorded game\x1a\x00"
    struct.pack_into("<IIIIII", header, 28, 68, len(data) + 68, 1, len(uncompressed), 1, 0)
    header[48:52] = b"PX3W"
    struct.pack_into("<IHHI", header, 52, 26, 6059, 0, duration_ms)
    return bytes(header) + data


def test_miner_groups_matchups_detects_orc_rush_and_exports_report(tmp_path: Path):
    replays = [
        _make_ud_vs_orc_replay(0, orc_rush=True, winner_id=1),
        _make_ud_vs_orc_replay(1, orc_rush=False, winner_id=1),
    ]
    summary = ReplayCorpusMiner(target_race="undead").analyze(replays)

    assert summary.target_race == "undead"
    assert summary.total_replays == 2
    assert summary.analyzed_1v1_games == 2
    assert summary.skipped_replays == 0
    assert "orc" in summary.matchups

    orc_stats = summary.matchups["orc"]
    assert orc_stats.games == 2
    assert orc_stats.wins == 2
    assert orc_stats.losses == 0
    assert orc_stats.unknown_results == 0
    assert "tower_rush" in orc_stats.opponent_archetypes
    assert "bm_standard" in orc_stats.opponent_archetypes
    assert "nerubian_tower" in orc_stats.response_timings
    assert orc_stats.response_timings["nerubian_tower"].median_s == pytest.approx(140.0)
    assert "uaod" in orc_stats.building_timings
    assert "uaod" in orc_stats.win_timings
    assert orc_stats.loss_timings == {}

    md = render_markdown_report(summary)
    assert "UD vs ORC" in md
    assert "tower_rush" in md
    assert "nerubian_tower" in md
    assert "02:20" in md  # 140s Nerubian Tower timing

    draft_yaml = tmp_path / "undead.draft.yaml"
    out = export_draft_playbook(summary, draft_yaml)
    assert out == draft_yaml
    assert draft_yaml.exists()

    parsed_draft = yaml.safe_load(draft_yaml.read_text(encoding="utf-8"))
    assert parsed_draft["race"] == "undead"
    assert parsed_draft["supply_building_en"]
    assert parsed_draft["supply_building_zh"]
    assert parsed_draft["strategist_summary"]
    assert "orc" in parsed_draft["matchups"]
    assert isinstance(parsed_draft["checkpoints"], list)
    assert len(parsed_draft["checkpoints"]) >= 3


def test_miner_night_elf_distance_expo_tavern_mirror_and_unknown_winner():
    assert fmt_mmss(0) == "00:00"
    assert fmt_mmss(65.2) == "01:05"
    assert fmt_mmss(195.0) == "03:15"

    # 1) NE vs UD (fast_tech): NE opens Tavern hero (Nbst), loses, rebuilds near-base etol (<1800) AND expands (>=1800)
    ne_vs_ud = ParsedReplay(
        file="ne_vs_ud.w3g",
        patch_version=26,
        map_name="TurtleRock.w3x",
        duration_ms=600_000,
        players=[
            ParsedPlayer(player_id=1, name="Moon", race="night_elf"),
            ParsedPlayer(player_id=2, name="Happy", race="undead"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="eate", x=500, y=500),
            ParsedAction(time_ms=18_000, player_id=1, kind="build", object_id="emow", x=600, y=550),
            ParsedAction(time_ms=26_000, player_id=1, kind="build", object_id="eaom", x=700, y=500),
            ParsedAction(time_ms=95_000, player_id=1, kind="train", object_id="Nbst"),  # Tavern hero!
            # Near-base rebuild (distance ~250 < 1800) must NOT count as expansion
            ParsedAction(time_ms=150_000, player_id=1, kind="build", object_id="etol", x=800, y=600),
            # Distant expansion (distance ~2970 >= 1800) MUST count
            ParsedAction(time_ms=260_000, player_id=1, kind="build", object_id="etol", x=3000, y=2200),
            # UD fast tech
            ParsedAction(time_ms=12_000, player_id=2, kind="build", object_id="uaod", x=5000, y=5000),
            ParsedAction(time_ms=20_000, player_id=2, kind="build", object_id="usep", x=5100, y=5000),
            ParsedAction(time_ms=170_000, player_id=2, kind="tech", object_id="unp1"),
        ],
        winner_player_id=2,
    )

    # 2) NE vs HU (fast_expo + unknown winner): NE opens Altar hero (Edem), winner is None -> "unknown" (NOT "loss")
    ne_vs_hu = ParsedReplay(
        file="ne_vs_hu.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=540_000,
        players=[
            ParsedPlayer(player_id=1, name="Moon", race="night_elf"),
            ParsedPlayer(player_id=2, name="Infi", race="human"),
        ],
        actions=[
            ParsedAction(time_ms=12_000, player_id=1, kind="build", object_id="eate", x=500, y=500),
            ParsedAction(time_ms=20_000, player_id=1, kind="build", object_id="emow", x=600, y=500),
            ParsedAction(time_ms=85_000, player_id=1, kind="train", object_id="Edem"),
            # Human base around (5000, 5000)
            ParsedAction(time_ms=10_000, player_id=2, kind="build", object_id="halt", x=5000, y=5000),
            ParsedAction(time_ms=20_000, player_id=2, kind="build", object_id="hbar", x=5100, y=5000),
            # Near-base Town Hall rebuild (dist ~200) -> NOT an expo
            ParsedAction(time_ms=130_000, player_id=2, kind="build", object_id="htow", x=5200, y=5100),
            # Distant Fast Expo at 190s (dist ~2828 >= 1800) -> fast_expo!
            ParsedAction(time_ms=190_000, player_id=2, kind="build", object_id="htow", x=3000, y=3000),
        ],
        winner_player_id=None,
    )

    # 3) NE vs NE mirror with known winner -> 1 record (winner perspective)
    ne_mirror_known = ParsedReplay(
        file="ne_mirror_known.w3g",
        patch_version=26,
        map_name="LastRefuge.w3x",
        duration_ms=480_000,
        players=[
            ParsedPlayer(player_id=1, name="Moon", race="night_elf"),
            ParsedPlayer(player_id=2, name="LawLiet", race="night_elf"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="eate", x=500, y=500),
            ParsedAction(time_ms=80_000, player_id=1, kind="train", object_id="Edem"),
            ParsedAction(time_ms=12_000, player_id=2, kind="build", object_id="eate", x=5000, y=5000),
            ParsedAction(time_ms=85_000, player_id=2, kind="train", object_id="Edem"),
        ],
        winner_player_id=2,
    )

    # 4) NE vs NE mirror with unknown winner -> 2 records (both perspectives)
    ne_mirror_unknown = ParsedReplay(
        file="ne_mirror_unknown.w3g",
        patch_version=26,
        map_name="LastRefuge.w3x",
        duration_ms=480_000,
        players=[
            ParsedPlayer(player_id=1, name="Moon", race="night_elf"),
            ParsedPlayer(player_id=2, name="Foggy", race="night_elf"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="eate", x=500, y=500),
            ParsedAction(time_ms=12_000, player_id=2, kind="build", object_id="eate", x=5000, y=5000),
        ],
        winner_player_id=None,
    )

    # 5) Skipped: 3-player FFA & non-NE 1v1
    ffa = ParsedReplay(
        file="ffa.w3g",
        patch_version=26,
        map_name="FFA.w3x",
        duration_ms=300_000,
        players=[
            ParsedPlayer(player_id=1, name="A", race="night_elf"),
            ParsedPlayer(player_id=2, name="B", race="orc"),
            ParsedPlayer(player_id=3, name="C", race="human"),
        ],
        actions=[],
        winner_player_id=1,
    )
    orc_vs_hu = ParsedReplay(
        file="orc_vs_hu.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=300_000,
        players=[
            ParsedPlayer(player_id=1, name="Lyn", race="orc"),
            ParsedPlayer(player_id=2, name="TH000", race="human"),
        ],
        actions=[],
        winner_player_id=1,
    )

    summary = ReplayCorpusMiner(target_race="night_elf").analyze(
        [ne_vs_ud, ne_vs_hu, ne_mirror_known, ne_mirror_unknown, ffa, orc_vs_hu]
    )

    assert summary.total_replays == 6
    assert summary.analyzed_1v1_games == 4
    assert summary.skipped_replays == 2

    # Check NE vs UD
    ud_stats = summary.matchups["undead"]
    assert ud_stats.games == 1
    assert ud_stats.wins == 0
    assert ud_stats.losses == 1
    assert ud_stats.unknown_results == 0
    assert ud_stats.opponent_archetypes == {"fast_tech": 1}
    assert ud_stats.opponent_postures == {"fast_tech": 1}
    ud_rec = ud_stats.records[0]
    assert ud_rec.hero_order == ["Nbst"]
    assert ud_rec.hero_opener_type == "tavern"
    assert ud_rec.expansion_times_s == [260.0]
    assert "eate" in ud_stats.loss_timings
    assert ud_stats.win_timings == {}

    # Check NE vs HU
    hu_stats = summary.matchups["human"]
    assert hu_stats.games == 1
    assert hu_stats.wins == 0
    assert hu_stats.losses == 0
    assert hu_stats.unknown_results == 1
    hu_rec = hu_stats.records[0]
    assert hu_rec.result == "unknown"
    assert hu_rec.hero_opener_type == "altar"
    assert hu_rec.opponent_archetype == "fast_expo"
    assert hu_rec.opponent_posture == "fast_expand"
    assert hu_rec.opponent_expansion_times_s == [190.0]

    # Check NE vs NE mirrors
    ne_stats = summary.matchups["night_elf"]
    assert ne_stats.games == 3
    assert ne_stats.wins == 1
    assert ne_stats.losses == 0
    assert ne_stats.unknown_results == 2
    assert ne_stats.records[0].target_player == "LawLiet"
    assert ne_stats.records[0].result == "win"

    md = render_markdown_report(summary)
    assert "NE vs UD" in md
    assert "NE vs HU" in md
    assert "NE vs NE" in md
    assert "fast_expo" in md
    assert "fast_tech" in md


def test_miner_classifies_additional_race_archetypes():
    # Orc fs_hh_pressure, Human tower_rush, NE huntress_aow_rush, UD ghoul_push
    orc_fs_hh = ParsedReplay(
        file="fs_hh.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=400_000,
        players=[
            ParsedPlayer(player_id=1, name="Infi", race="human"),
            ParsedPlayer(player_id=2, name="Fly", race="orc"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="halt", x=500, y=500),
            ParsedAction(time_ms=15_000, player_id=2, kind="build", object_id="obar", x=5000, y=5000),
            ParsedAction(time_ms=70_000, player_id=2, kind="train", object_id="Ofar"),
            ParsedAction(time_ms=95_000, player_id=2, kind="train", object_id="ohun"),
            ParsedAction(time_ms=120_000, player_id=1, kind="upgrade", object_id="hgtw"),
        ],
        winner_player_id=1,
    )
    ne_hunt_rush = ParsedReplay(
        file="hunt_rush.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=400_000,
        players=[
            ParsedPlayer(player_id=1, name="Infi", race="human"),
            ParsedPlayer(player_id=2, name="Moon", race="night_elf"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="halt", x=500, y=500),
            ParsedAction(time_ms=15_000, player_id=2, kind="build", object_id="eate", x=5000, y=5000),
            ParsedAction(time_ms=90_000, player_id=2, kind="build", object_id="edob", x=5100, y=5000),
            ParsedAction(time_ms=145_000, player_id=2, kind="train", object_id="esen"),
            ParsedAction(time_ms=150_000, player_id=1, kind="upgrade", object_id="hatw"),
        ],
        winner_player_id=1,
    )
    ud_ghoul_push = ParsedReplay(
        file="ghoul_push.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=400_000,
        players=[
            ParsedPlayer(player_id=1, name="Infi", race="human"),
            ParsedPlayer(player_id=2, name="120", race="undead"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="halt", x=500, y=500),
            ParsedAction(time_ms=15_000, player_id=2, kind="build", object_id="uaod", x=5000, y=5000),
            *[
                ParsedAction(time_ms=40_000 + i * 20_000, player_id=2, kind="train", object_id="ugho")
                for i in range(6)
            ],
        ],
        winner_player_id=2,
    )

    summary = ReplayCorpusMiner(target_race="human").analyze([orc_fs_hh, ne_hunt_rush, ud_ghoul_push])
    assert summary.matchups["orc"].records[0].opponent_archetype == "fs_hh_pressure"
    assert summary.matchups["orc"].records[0].opponent_posture == "early_pressure"
    assert "guard_tower" in summary.matchups["orc"].response_timings

    assert summary.matchups["night_elf"].records[0].opponent_archetype == "huntress_aow_rush"
    assert summary.matchups["night_elf"].records[0].opponent_posture == "early_pressure"
    assert "arcane_tower" in summary.matchups["night_elf"].response_timings

    assert summary.matchups["undead"].records[0].opponent_archetype == "ghoul_push"
    assert summary.matchups["undead"].records[0].opponent_posture == "early_pressure"


def test_cli_analyze_replays_end_to_end_and_skips_corrupt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    replay_dir = tmp_path / "replays"
    nested_dir = replay_dir / "orc_set"
    nested_dir.mkdir(parents=True)

    # Valid replay 1: UD vs Orc tower rush
    (replay_dir / "game1.w3g").write_bytes(
        _wrap_synthetic_w3g(
            p1_name="Happy",
            p1_race_flag=0x08,
            p2_name="Lyn",
            p2_race_flag=0x02,
            events=[
                (10_000, 1, "uaod", 500.0, 500.0),
                (18_000, 1, "usep", 600.0, 500.0),
                (65_000, 1, "utom", 550.0, 600.0),
                (120_000, 1, "Udea", None, None),
                (15_000, 2, "obar", 4500.0, 4500.0),
                (70_000, 2, "Ofar", None, None),
                (130_000, 2, "owtw", 1000.0, 900.0),
                (140_000, 1, "uzg2", None, None),
                (195_000, 1, "unp1", None, None),
            ],
            leaver_id=2,
        )
    )

    # Valid replay 2 (in nested subdir): UD vs Orc standard
    (nested_dir / "game2.w3g").write_bytes(
        _wrap_synthetic_w3g(
            p1_name="Happy",
            p1_race_flag=0x08,
            p2_name="Focus",
            p2_race_flag=0x02,
            events=[
                (12_000, 1, "uaod", 500.0, 500.0),
                (20_000, 1, "usep", 600.0, 500.0),
                (125_000, 1, "Udea", None, None),
                (20_000, 2, "oalt", 4500.0, 4500.0),
                (75_000, 2, "Obla", None, None),
                (205_000, 1, "unp1", None, None),
            ],
            leaver_id=2,
        )
    )

    # Corrupt .w3g file that must be skipped gracefully without crashing
    (replay_dir / "corrupt.w3g").write_bytes(b"definitely-not-a-valid-w3g-file")

    report_path = tmp_path / "out" / "undead_report.md"
    draft_path = tmp_path / "out" / "undead.draft.yaml"

    rc = cli.main(
        [
            "analyze-replays",
            str(replay_dir),
            "--race",
            "undead",
            "--report",
            str(report_path),
            "--draft",
            str(draft_path),
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert "corrupt.w3g" in captured.err
    assert report_path.exists()
    assert draft_path.exists()

    report_text = report_path.read_text(encoding="utf-8")
    assert "UD vs ORC" in report_text
    assert "tower_rush" in report_text
    assert "nerubian_tower" in report_text

    draft_data = yaml.safe_load(draft_path.read_text(encoding="utf-8"))
    assert draft_data["race"] == "undead"
    assert "orc" in draft_data["matchups"]
    assert len(draft_data["checkpoints"]) >= 2


def test_timing_percentiles_invalid_race_and_cli_missing_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    with pytest.raises(ValueError, match="Unsupported target_race"):
        ReplayCorpusMiner(target_race="naga")

    # Verify linear interpolation percentiles on 4 games (uaod at 100, 120, 140, 180s)
    replays = [
        ParsedReplay(
            file=f"p_{i}.w3g",
            patch_version=26,
            map_name="EchoIsles.w3x",
            duration_ms=400_000,
            players=[
                ParsedPlayer(player_id=1, name="Happy", race="undead"),
                ParsedPlayer(player_id=2, name="Lyn", race="orc"),
            ],
            actions=[
                ParsedAction(time_ms=t_s * 1000, player_id=1, kind="build", object_id="uaod", x=500, y=500),
                ParsedAction(time_ms=15_000, player_id=2, kind="build", object_id="oalt", x=5000, y=5000),
                ParsedAction(time_ms=175_000, player_id=2, kind="tech", object_id="ostr"),
            ],
            winner_player_id=1,
        )
        for i, t_s in enumerate([100, 120, 140, 180])
    ]
    summary = ReplayCorpusMiner(target_race="undead").analyze(replays)
    orc_stats = summary.matchups["orc"]
    assert orc_stats.opponent_archetypes == {"fast_tech": 4}
    ts = orc_stats.building_timings["uaod"]
    assert ts.count == 4
    assert ts.p25_s == pytest.approx(115.0)
    assert ts.median_s == pytest.approx(130.0)
    assert ts.p75_s == pytest.approx(150.0)

    # Human tower_rush & am_tech check
    hu_tr = ParsedReplay(
        file="hu_tr.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=400_000,
        players=[
            ParsedPlayer(player_id=1, name="Happy", race="undead"),
            ParsedPlayer(player_id=2, name="TH000", race="human"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="uaod", x=500, y=500),
            ParsedAction(time_ms=15_000, player_id=2, kind="build", object_id="halt", x=5000, y=5000),
            ParsedAction(time_ms=140_000, player_id=2, kind="build", object_id="hwtw", x=1200, y=1000),
        ],
        winner_player_id=1,
    )
    hu_am = ParsedReplay(
        file="hu_am.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=400_000,
        players=[
            ParsedPlayer(player_id=1, name="Happy", race="undead"),
            ParsedPlayer(player_id=2, name="TH000", race="human"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="uaod", x=500, y=500),
            ParsedAction(time_ms=15_000, player_id=2, kind="build", object_id="halt", x=5000, y=5000),
            ParsedAction(time_ms=190_000, player_id=2, kind="tech", object_id="hkee"),
        ],
        winner_player_id=2,
    )
    hu_summary = ReplayCorpusMiner(target_race="undead").analyze([hu_tr, hu_am])
    assert hu_summary.matchups["human"].opponent_archetypes == {"tower_rush": 1, "am_tech": 1}

    # CLI missing directory returns non-zero exit code cleanly
    missing = tmp_path / "does_not_exist"
    rc = cli.main(["analyze-replays", str(missing)])
    assert rc == 1
    assert "not found" in capsys.readouterr().err

    # CLI file path (not a directory) returns non-zero exit code with distinct error
    not_a_dir = tmp_path / "single.w3g"
    not_a_dir.write_bytes(b"abc")
    rc_file = cli.main(["analyze-replays", str(not_a_dir)])
    assert rc_file == 1
    assert "not a directory" in capsys.readouterr().err


def test_empty_corpus_report_draft_and_cli(tmp_path: Path):
    summary = ReplayCorpusMiner(target_race="undead").analyze([])
    assert summary.total_replays == 0
    assert summary.analyzed_1v1_games == 0
    assert summary.skipped_replays == 0
    assert summary.matchups == {}

    md = render_markdown_report(summary)
    assert "No matching 1v1 games" in md

    draft_path = tmp_path / "empty.draft.yaml"
    export_draft_playbook(summary, draft_path)
    draft_data = yaml.safe_load(draft_path.read_text(encoding="utf-8"))
    assert draft_data["race"] == "undead"
    assert draft_data["matchups"] == {}
    assert draft_data["checkpoints"] == []

    # CLI on an empty directory succeeds cleanly
    empty_dir = tmp_path / "empty_replays"
    empty_dir.mkdir()
    cli_report = tmp_path / "empty_report.md"
    cli_draft = tmp_path / "empty_cli.draft.yaml"
    rc = cli.main(
        [
            "analyze-replays",
            str(empty_dir),
            "--race",
            "undead",
            "--report",
            str(cli_report),
            "--draft",
            str(cli_draft),
        ]
    )
    assert rc == 0
    assert cli_report.exists()
    assert cli_draft.exists()


def test_out_of_order_actions_dedup_expansions_and_coordless_fallback():
    # Out-of-order actions + rapid duplicate expansion click (within 5s & 400 units)
    out_of_order = ParsedReplay(
        file="ooo.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=500_000,
        players=[
            ParsedPlayer(player_id=1, name="Moon", race="night_elf"),
            ParsedPlayer(player_id=2, name="Infi", race="human"),
        ],
        actions=[
            # Late hero listed BEFORE early hero to verify chronological sorting
            ParsedAction(time_ms=300_000, player_id=1, kind="train", object_id="Nngs"),
            # Duplicate rapid click on the same expansion spot (2.5s later, 50 units away)
            ParsedAction(time_ms=202_500, player_id=1, kind="build", object_id="etol", x=3050, y=3000),
            ParsedAction(time_ms=200_000, player_id=1, kind="build", object_id="etol", x=3000, y=3000),
            # Second distinct expansion later
            ParsedAction(time_ms=340_000, player_id=1, kind="build", object_id="etol", x=4200, y=1000),
            ParsedAction(time_ms=80_000, player_id=1, kind="train", object_id="Edem"),
            ParsedAction(time_ms=20_000, player_id=1, kind="build", object_id="emow", x=600, y=500),
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="eate", x=500, y=500),
            # Human opponent with NO coordinates at all -> fallback expansion at t >= 120s after prior build
            ParsedAction(time_ms=180_000, player_id=2, kind="build", object_id="htow"),
            ParsedAction(time_ms=183_000, player_id=2, kind="build", object_id="htow"),  # dup within 5s
            ParsedAction(time_ms=15_000, player_id=2, kind="build", object_id="halt"),
        ],
        winner_player_id=1,
    )

    summary = ReplayCorpusMiner(target_race="night_elf").analyze([out_of_order])
    rec = summary.matchups["human"].records[0]
    assert rec.hero_order == ["Edem", "Nngs"]
    assert rec.hero_opener_type == "altar"
    assert rec.expansion_times_s == [200.0, 340.0]
    assert rec.opponent_expansion_times_s == [180.0]
    assert rec.opponent_archetype == "fast_expo"
    assert rec.opponent_posture == "fast_expand"


def test_orc_late_hh_normal_barracks_defensive_towers_and_md_escaping(tmp_path: Path):
    # 1) Orc opens oalt (10s) -> normal obar (30s) -> Ofar (70s) -> early ostr (175s) -> late ohun (900s = 15:00)
    # Must be classified as fast_tech, NOT fs_hh_pressure!
    # Also includes WC3 color-coded map name with literal '|' and a newline/pipe in file name.
    orc_fs_fast_tech = ParsedReplay(
        file="match|1\nfinal.w3g",
        patch_version=26,
        map_name="|cff00ff00(2)EchoIsles|r.w3x",
        duration_ms=960_000,
        players=[
            ParsedPlayer(player_id=1, name="Happy", race="undead"),
            ParsedPlayer(player_id=2, name="Lyn", race="orc"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="uzig", x=500, y=500),
            ParsedAction(time_ms=30_000, player_id=1, kind="build", object_id="utod", x=600, y=500),
            ParsedAction(time_ms=50_000, player_id=1, kind="build", object_id="ubon", x=650, y=500),
            ParsedAction(time_ms=10_000, player_id=2, kind="build", object_id="oalt", x=5000, y=5000),
            ParsedAction(time_ms=30_000, player_id=2, kind="build", object_id="obar", x=5100, y=5000),
            ParsedAction(time_ms=70_000, player_id=2, kind="train", object_id="Ofar"),
            ParsedAction(time_ms=175_000, player_id=2, kind="tech", object_id="ostr"),
            ParsedAction(time_ms=900_000, player_id=2, kind="train", object_id="ohun"),  # 15:00 late HH
        ],
        winner_player_id=2,  # 0 wins for UD -> exercises all-samples & <3 template fallback in draft export
    )

    # 2) Orc builds 2 defensive Watch Towers inside Orc's OWN base -> must NOT be tower_rush
    orc_defensive_towers = ParsedReplay(
        file="def_towers.w3g",
        patch_version=26,
        map_name="EchoIsles.w3x",
        duration_ms=420_000,
        players=[
            ParsedPlayer(player_id=1, name="Happy", race="undead"),
            ParsedPlayer(player_id=2, name="Focus", race="orc"),
        ],
        actions=[
            ParsedAction(time_ms=10_000, player_id=1, kind="build", object_id="uzig", x=500, y=500),
            ParsedAction(time_ms=10_000, player_id=2, kind="build", object_id="oalt", x=5000, y=5000),
            ParsedAction(time_ms=25_000, player_id=2, kind="build", object_id="obar", x=5100, y=5000),
            ParsedAction(time_ms=75_000, player_id=2, kind="train", object_id="Obla"),
            ParsedAction(time_ms=130_000, player_id=2, kind="build", object_id="owtw", x=4950, y=5050),
            ParsedAction(time_ms=160_000, player_id=2, kind="build", object_id="owtw", x=5050, y=4950),
        ],
        winner_player_id=2,
    )

    summary = ReplayCorpusMiner(target_race="undead").analyze([orc_fs_fast_tech, orc_defensive_towers])
    orc_stats = summary.matchups["orc"]
    assert orc_stats.records[0].opponent_archetype == "fast_tech"
    assert orc_stats.records[0].opponent_posture == "fast_tech"
    assert orc_stats.records[1].opponent_archetype == "bm_standard"
    assert orc_stats.records[1].opponent_posture == "standard"

    # Markdown escaping: '|' in map name and filename must be escaped, and newlines collapsed
    md = render_markdown_report(summary)
    assert r"\|cff00ff00(2)EchoIsles\|r.w3x" in md
    assert r"`match\|1 final.w3g`" in md
    evidence_lines = [line for line in md.splitlines() if "EchoIsles" in line and "fast_tech" in line]
    assert len(evidence_lines) == 1
    # Unescaped '|' count should match the 9-column table (10 unescaped pipes)
    unescaped_pipes = evidence_lines[0].replace(r"\|", "").count("|")
    assert unescaped_pipes == 10

    # Draft playbook with 0 wins + 0 curated template matches falls back cleanly to all-samples extra candidates
    draft_path = tmp_path / "zero_wins.draft.yaml"
    export_draft_playbook(summary, draft_path)
    draft = yaml.safe_load(draft_path.read_text(encoding="utf-8"))
    assert draft["race"] == "undead"
    assert len(draft["checkpoints"]) == 3
    ids = {cp["id"] for cp in draft["checkpoints"]}
    assert ids == {"timing_uzig", "timing_utod", "timing_ubon"}


