from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from war3_solo_coach.capture import (
    FrameSource,
    HUDProfile,
    ImageDirFrameSource,
    MapCampDef,
    MapCreepProfile,
    NormalizedROI,
    VideoFrameSource,
    load_hud_profile,
    load_map_profile,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_ROIS = (
    "gold",
    "lumber",
    "food",
    "upkeep",
    "clock",
    "minimap",
    "idle_worker",
    "hero_1_hp",
    "hero_1_mp",
    "hero_2_hp",
    "hero_2_mp",
    "hero_3_hp",
    "hero_3_mp",
    "viewport",
)


# ---------------------------------------------------------------------------
# NormalizedROI & HUDProfile Tests
# ---------------------------------------------------------------------------


def test_normalized_roi_validation_and_to_pixels():
    roi = NormalizedROI(x=0.1, y=0.2, w=0.5, h=0.4)
    x1, y1, x2, y2 = roi.to_pixels(1920, 1080)
    assert (x1, y1, x2, y2) == (192, 216, 1152, 648)
    assert 0 <= x1 < x2 <= 1920
    assert 0 <= y1 < y2 <= 1080

    # Tiny ROI on a small image still guarantees at least 1px width & height inside bounds
    tiny = NormalizedROI(x=0.999, y=0.999, w=0.001, h=0.001)
    tx1, ty1, tx2, ty2 = tiny.to_pixels(10, 10)
    assert 0 <= tx1 < tx2 <= 10
    assert 0 <= ty1 < ty2 <= 10

    # Invalid frame dimensions raise ValueError
    with pytest.raises(ValueError):
        roi.to_pixels(0, 1080)
    with pytest.raises(ValueError):
        roi.to_pixels(1920, -1)

    # Out-of-bounds x+w or y+h rejected
    with pytest.raises(ValidationError):
        NormalizedROI(x=0.8, y=0.1, w=0.3, h=0.1)
    with pytest.raises(ValidationError):
        NormalizedROI(x=0.1, y=0.9, w=0.1, h=0.2)
    with pytest.raises(ValidationError):
        NormalizedROI(x=0.1, y=0.1, w=0.0, h=0.1)


@pytest.mark.parametrize(
    ("profile_rel", "frame_size"),
    [
        ("profiles/classic_16x9.yaml", (1920, 1080)),
        ("profiles/classic_4x3.yaml", (1280, 960)),
        ("profiles/reforged_16x9.yaml", (1920, 1080)),
    ],
)
def test_real_hud_profiles_crop_all_14_rois_and_draw_overlay(
    profile_rel: str,
    frame_size: tuple[int, int],
):
    width, height = frame_size
    profile = load_hud_profile(PROJECT_ROOT / profile_rel)
    assert isinstance(profile, HUDProfile)
    assert profile.name

    for roi_name in REQUIRED_ROIS:
        assert roi_name in profile.rois, f"Missing ROI {roi_name!r} in {profile_rel}"

    frame = np.full((height, width, 3), (15, 25, 35), dtype=np.uint8)
    for roi_name in REQUIRED_ROIS:
        crop = profile.crop(frame, roi_name)
        assert crop.ndim == 3
        assert crop.shape[0] > 0
        assert crop.shape[1] > 0
        assert crop.shape[2] == 3
        assert crop.shape[0] <= height
        assert crop.shape[1] <= width

    # Missing ROI raises KeyError cleanly
    with pytest.raises(KeyError):
        profile.crop(frame, "nonexistent_roi")

    # Debug overlay returns same shape, does not mutate input, and draws pixels
    frame_before = frame.copy()
    overlay = profile.draw_debug_overlay(frame)
    assert overlay.shape == frame.shape
    assert overlay.dtype == frame.dtype
    assert np.array_equal(frame, frame_before)
    assert not np.array_equal(overlay, frame)


def test_load_hud_profile_rejects_empty_and_non_mapping_yaml(tmp_path: Path):
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_hud_profile(empty_file)

    list_file = tmp_path / "list.yaml"
    list_file.write_text("- gold\n- lumber\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_hud_profile(list_file)

    # UTF-8 with BOM should load cleanly
    bom_file = tmp_path / "bom.yaml"
    bom_file.write_bytes(
        "\ufeffname: bom_test\nrois:\n  gold:\n    x: 0.5\n    y: 0.0\n    w: 0.1\n    h: 0.05\n".encode(
            "utf-8"
        )
    )
    loaded = load_hud_profile(bom_file)
    assert loaded.name == "bom_test"
    assert "gold" in loaded.rois


# ---------------------------------------------------------------------------
# Map Creep Profile Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "map_rel",
    [
        "maps/amazonia.yaml",
        "maps/autumn_leaves.yaml",
        "maps/concealed_hill.yaml",
        "maps/echo_isles.yaml",
        "maps/hammerfall.yaml",
        "maps/last_refuge.yaml",
        "maps/northern_isles.yaml",
        "maps/terenas_stand.yaml",
        "maps/tidehunters.yaml",
        "maps/turtle_rock.yaml",
        "maps/twisted_meadows.yaml",
    ],
)
def test_real_map_profiles_have_valid_camps_across_tiers_and_quadrants(map_rel: str):
    profile = load_map_profile(PROJECT_ROOT / map_rel)
    assert isinstance(profile, MapCreepProfile)
    assert profile.map_name
    assert len(profile.camps) >= 8

    tiers = {camp.tier for camp in profile.camps}
    quadrants = {camp.quadrant for camp in profile.camps}
    assert tiers == {"green", "orange", "red"}
    assert quadrants == {"own_main", "natural", "center", "enemy_half"}

    camp_ids = [camp.camp_id for camp in profile.camps]
    assert len(camp_ids) == len(set(camp_ids))
    for camp in profile.camps:
        assert isinstance(camp, MapCampDef)
        assert 0.0 <= camp.x <= 1.0
        assert 0.0 <= camp.y <= 1.0
        assert 0.0 < camp.radius <= 0.25


def test_load_map_profile_rejects_empty_and_non_mapping_yaml(tmp_path: Path):
    empty_file = tmp_path / "empty_map.yaml"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_map_profile(empty_file)

    scalar_file = tmp_path / "scalar_map.yaml"
    scalar_file.write_text("just a string\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_map_profile(scalar_file)


# ---------------------------------------------------------------------------
# ImageDirFrameSource Tests
# ---------------------------------------------------------------------------


def test_image_dir_frame_source_reads_ordered_frames_and_eof(tmp_path: Path):
    # Create frames with distinct BGR colors and a non-image file that should be ignored
    colors = [(10, 20, 30), (40, 50, 60), (70, 80, 90)]
    names = ["003.bmp", "001.png", "002.jpg"]
    # Write out of sorted order to confirm deterministic filename sorting
    order_map = {"001.png": colors[0], "002.jpg": colors[1], "003.bmp": colors[2]}
    for name in names:
        img = np.full((60, 80, 3), order_map[name], dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / name), img)
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    with ImageDirFrameSource(tmp_path, fps=2.0) as src:
        assert isinstance(src, FrameSource)
        f1 = src.grab()
        f2 = src.grab()
        f3 = src.grab()
        f4 = src.grab()

    assert f1 is not None and f1.shape == (60, 80, 3)
    assert f2 is not None and f2.shape == (60, 80, 3)
    assert f3 is not None and f3.shape == (60, 80, 3)
    assert f4 is None

    # Exact values for PNG and BMP, approximate for JPEG compression
    assert tuple(int(c) for c in f1[30, 40]) == colors[0]
    assert np.allclose(f2[30, 40], colors[1], atol=5)
    assert tuple(int(c) for c in f3[30, 40]) == colors[2]


def test_image_dir_frame_source_errors_on_missing_or_non_directory(tmp_path: Path):
    with pytest.raises((FileNotFoundError, ValueError)):
        ImageDirFrameSource(tmp_path / "does_not_exist")

    not_a_dir = tmp_path / "file.png"
    not_a_dir.write_bytes(b"fake")
    with pytest.raises(ValueError):
        ImageDirFrameSource(not_a_dir)

    with pytest.raises(ValueError):
        ImageDirFrameSource(tmp_path, fps=0.0)


# ---------------------------------------------------------------------------
# VideoFrameSource Tests
# ---------------------------------------------------------------------------


def test_video_frame_source_samples_at_expected_stride(tmp_path: Path):
    video_path = tmp_path / "sample.avi"
    width, height = 160, 120
    src_fps = 10.0
    total_frames = 10  # indices 0..9; at sample_fps=2.0 -> stride=5 -> frames 0 and 5

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, src_fps, (width, height))
    assert writer.isOpened(), "Failed to initialize MJPG VideoWriter"
    try:
        for i in range(total_frames):
            # Distinct blue intensity per frame index: 20, 40, ..., 200
            frame = np.full((height, width, 3), (20 * (i + 1), 10, 10), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    with VideoFrameSource(video_path, sample_fps=2.0) as src:
        assert isinstance(src, FrameSource)
        sampled: list[np.ndarray] = []
        while True:
            frame = src.grab()
            if frame is None:
                break
            sampled.append(frame)

    assert len(sampled) == 2
    assert sampled[0].shape == (height, width, 3)
    assert sampled[1].shape == (height, width, 3)
    # Frame 0 had B=20, frame 5 had B=120 (allow MJPG compression tolerance)
    assert abs(float(sampled[0][:, :, 0].mean()) - 20.0) < 10.0
    assert abs(float(sampled[1][:, :, 0].mean()) - 120.0) < 10.0

    # Grabbing after close returns None cleanly
    assert src.grab() is None


def test_video_frame_source_errors_on_missing_invalid_or_bad_fps(tmp_path: Path):
    with pytest.raises((FileNotFoundError, ValueError)):
        VideoFrameSource(tmp_path / "missing.avi")

    corrupt = tmp_path / "corrupt.avi"
    corrupt.write_bytes(b"not a real video")
    with pytest.raises(ValueError):
        VideoFrameSource(corrupt)

    with pytest.raises(ValueError):
        VideoFrameSource(corrupt, sample_fps=0.0)
    with pytest.raises(ValueError):
        VideoFrameSource(corrupt, sample_fps=-2.0)


# ---------------------------------------------------------------------------
# Edge-Case & Strict Validation Tests
# ---------------------------------------------------------------------------


def test_strict_schema_validation_and_frame_edge_cases(tmp_path: Path):
    # 1x1 frame to_pixels always returns valid non-empty bounds
    roi = NormalizedROI(x=0.5, y=0.5, w=0.5, h=0.5)
    assert roi.to_pixels(1, 1) == (0, 0, 1, 1)

    # x == 1.0 or y == 1.0 rejected (lt=1.0)
    with pytest.raises(ValidationError):
        NormalizedROI(x=1.0, y=0.0, w=0.0001, h=0.1)
    with pytest.raises(ValidationError):
        NormalizedROI(x=0.0, y=1.0, w=0.1, h=0.0001)

    # Invalid frame ndim rejected by crop() and draw_debug_overlay()
    profile = HUDProfile(name="tiny", rois={"gold": roi})
    bad_frame = np.zeros((10,), dtype=np.uint8)
    with pytest.raises(ValueError):
        profile.crop(bad_frame, "gold")
    with pytest.raises(ValueError):
        profile.draw_debug_overlay(bad_frame)

    # Empty required fields rejected (min_length=1)
    with pytest.raises(ValidationError):
        HUDProfile(name="", rois={"gold": roi})
    with pytest.raises(ValidationError):
        HUDProfile(name="empty_rois", rois={})
    with pytest.raises(ValidationError):
        MapCampDef(camp_id="", tier="green", quadrant="own_main", x=0.1, y=0.1)
    with pytest.raises(ValidationError):
        MapCreepProfile(map_name="", camps=[MapCampDef(camp_id="c1", tier="green", quadrant="own_main", x=0.1, y=0.1)])
    with pytest.raises(ValidationError):
        MapCreepProfile(map_name="TestMap", camps=[])

    # Duplicate camp_id raises ValidationError
    with pytest.raises(ValidationError):
        MapCreepProfile(
            map_name="DupMap",
            camps=[
                MapCampDef(camp_id="dup", tier="green", quadrant="own_main", x=0.2, y=0.2),
                MapCampDef(camp_id="dup", tier="orange", quadrant="natural", x=0.4, y=0.4),
            ],
        )

    # Unknown YAML keys fail fast (extra="forbid")
    typo_hud = tmp_path / "typo_hud.yaml"
    typo_hud.write_text(
        "name: bad\nunknown_field: 123\nrois:\n  gold:\n    x: 0.1\n    y: 0.1\n    w: 0.1\n    h: 0.1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_hud_profile(typo_hud)

    typo_roi = tmp_path / "typo_roi.yaml"
    typo_roi.write_text(
        "name: bad_roi\nrois:\n  gold:\n    x: 0.1\n    y: 0.1\n    w: 0.1\n    h: 0.1\n    extra: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_hud_profile(typo_roi)

    typo_map = tmp_path / "typo_map.yaml"
    typo_map.write_text(
        "map_name: BadMap\nextra_key: true\ncamps:\n  - camp_id: c1\n    tier: green\n    quadrant: own_main\n    x: 0.2\n    y: 0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_map_profile(typo_map)


def test_image_dir_corrupt_advance_non_ascii_path_and_midstream_close(tmp_path: Path):
    # Non-ASCII Chinese subdirectory and filename + corrupt + empty + valid frames
    cn_dir = tmp_path / "测试"
    cn_dir.mkdir()

    ok_img1 = np.full((32, 48, 3), (11, 22, 33), dtype=np.uint8)
    ok_img2 = np.full((32, 48, 3), (44, 55, 66), dtype=np.uint8)
    ok_encoded1 = cv2.imencode(".png", ok_img1)[1].tobytes()
    ok_encoded2 = cv2.imencode(".png", ok_img2)[1].tobytes()

    (cn_dir / "001_损坏.png").write_bytes(b"not-a-valid-png")
    (cn_dir / "002_空文件.png").write_bytes(b"")
    (cn_dir / "003_正常.png").write_bytes(ok_encoded1)
    (cn_dir / "004_后续.png").write_bytes(ok_encoded2)

    src = ImageDirFrameSource(cn_dir, fps=2.0)
    # 1st file is corrupt -> raises ValueError, advances index
    with pytest.raises(ValueError, match="Failed to decode"):
        src.grab()
    # 2nd file is empty -> raises ValueError, advances index
    with pytest.raises(ValueError, match="Empty image file"):
        src.grab()
    # 3rd file is valid -> decoded properly from non-ASCII path
    f3 = src.grab()
    assert f3 is not None
    assert f3.shape == (32, 48, 3)
    assert tuple(int(c) for c in f3[10, 10]) == (11, 22, 33)

    # Mid-stream close stops further frames and double-close is idempotent
    src.close()
    assert src.grab() is None
    src.close()
    assert src.grab() is None


def test_video_frame_source_midstream_close_and_non_finite_stride(tmp_path: Path):
    video_path = tmp_path / "midstream.avi"
    width, height = 80, 60
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (width, height))
    assert writer.isOpened()
    try:
        for i in range(6):
            writer.write(np.full((height, width, 3), (30 * (i + 1), 10, 10), dtype=np.uint8))
    finally:
        writer.release()

    # Non-finite stride overflow releases capture cleanly and raises ValueError
    with pytest.raises(ValueError, match="Non-finite frame stride"):
        VideoFrameSource(video_path, sample_fps=1e-320)

    src = VideoFrameSource(video_path, sample_fps=5.0)
    first = src.grab()
    assert first is not None and first.shape == (height, width, 3)

    # Mid-stream close releases VideoCapture and double-close is idempotent
    src.close()
    assert not src._cap.isOpened()
    assert src.grab() is None
    src.close()
    assert not src._cap.isOpened()
    assert src.grab() is None
