from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

from war3_solo_coach.replays.objects import OBJECTS, _ALL_OBJECTS, lookup_object
from war3_solo_coach.replays.parser import parse_w3g


def _encode_war3_settings(raw: bytes) -> bytes:
    """Encode raw game settings using Warcraft III's 8-byte mask encoding."""
    out = bytearray()
    for i in range(0, len(raw), 7):
        chunk = raw[i : i + 7]
        mask = 0x01  # bit 0 is always 1 so mask is never 0x00
        encoded_chunk = bytearray()
        for j, byte in enumerate(chunk):
            if byte == 0:
                encoded_chunk.append(1)
            else:
                mask |= 1 << (j + 1)
                encoded_chunk.append(byte)
        out.append(mask)
        out.extend(encoded_chunk)
    return bytes(out)


def _wrap_classic_w3g(
    body: bytes,
    *,
    patch_version: int = 26,
    duration_ms: int = 15000,
    sync_flush: bool = False,
) -> bytes:
    if sync_flush:
        comp = zlib.compressobj(level=zlib.Z_DEFAULT_COMPRESSION, wbits=zlib.MAX_WBITS)
        compressed = comp.compress(body) + comp.flush(zlib.Z_SYNC_FLUSH)
    else:
        compressed = zlib.compress(body)

    block_hdr = struct.pack("<HHI", len(compressed), len(body), 0)
    data = block_hdr + compressed

    header = bytearray(68)
    header[0:28] = b"Warcraft III recorded game\x1a\x00"
    struct.pack_into("<IIIIII", header, 28, 68, len(data) + 68, 1, len(body), 1, 0)
    header[48:52] = b"PX3W"  # W3XP reversed
    struct.pack_into("<IHHI", header, 52, patch_version, 6059, 0, duration_ms)
    return bytes(header) + data


def _build_minimal_classic_w3g(path: Path) -> None:
    # Build minimal decompressed replay stream:
    # Host record (0x00) + GameName + EncodedSettings + PlayerCount + GameType + SlotRecord (0x19) + TimeSlot (0x1F)
    body = bytearray()
    body += b"\x00\x00\x00\x00"  # unknown 4 bytes
    body += b"\x00" + b"\x01" + b"Happy\x00" + b"\x01\x00"  # host player id=1, custom data len=1
    body += b"1v1 Test\x00\x00"  # game name + null byte
    body += b"\x00"  # empty encoded map settings terminator
    body += struct.pack("<I", 2) + b"\x01\x00\x00\x00" + b"\x00\x00\x00\x00"  # player count, type, lang
    # Additional player id=2 (Lyn)
    body += b"\x16" + b"\x02" + b"Lyn\x00" + b"\x01\x00" + b"\x00\x00\x00\x00"
    # GameStartRecord (0x19): num_data_bytes, num_slots=2, 2x 9-byte slot records, random_seed+select_mode+start_spots
    slot1 = bytes([1, 100, 2, 0, 0, 0, 0x08, 1, 100])  # player 1, Undead (0x08)
    slot2 = bytes([2, 100, 2, 0, 1, 1, 0x02, 1, 100])  # player 2, Orc (0x02)
    start_payload = bytes([2]) + slot1 + slot2 + b"\x00\x00\x00\x00\x00\x02"
    body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload
    # TimeSlot (0x1F) at +15000ms: Player 1 builds Altar of Darkness ('uaod') at (1000.0, 2000.0)
    # Action 0x11: ability_flags(2) + item_id(4, reversed LE) + unknownA(4) + unknownB(4) + x(float32) + y(float32)
    act_p1 = b"\x11" + b"\x00\x00" + b"doau" + b"\x00\x00\x00\x00\x00\x00\x00\x00" + struct.pack("<ff", 1000.0, 2000.0)
    cmd_p1 = bytes([1]) + struct.pack("<H", len(act_p1)) + act_p1
    # Player 2 builds Barracks ('obar') at (4000.0, 4000.0)
    act_p2 = b"\x11" + b"\x00\x00" + b"rabo" + b"\x00\x00\x00\x00\x00\x00\x00\x00" + struct.pack("<ff", 4000.0, 4000.0)
    cmd_p2 = bytes([2]) + struct.pack("<H", len(act_p2)) + act_p2
    ts_payload = struct.pack("<H", 15000) + cmd_p1 + cmd_p2
    body += b"\x1f" + struct.pack("<H", len(ts_payload)) + ts_payload
    body += b"\x17" + struct.pack("<I", 1) + bytes([2]) + struct.pack("<II", 1, 0)  # player 2 leaves

    path.write_bytes(_wrap_classic_w3g(bytes(body), patch_version=26, duration_ms=15000))


def test_parse_classic_w3g_extracts_players_races_and_build_actions(tmp_path: Path):
    assert lookup_object("uaod").name == "Altar of Darkness"
    assert lookup_object("obar").race == "orc"

    rep_path = tmp_path / "sample.w3g"
    _build_minimal_classic_w3g(rep_path)

    replay = parse_w3g(rep_path)
    assert replay.patch_version == 26
    assert replay.duration_ms == 15000
    assert len(replay.players) == 2
    by_name = {p.name: p for p in replay.players}
    assert by_name["Happy"].race == "undead"
    assert by_name["Lyn"].race == "orc"
    assert any(
        a.object_id == "uaod"
        and a.kind == "build"
        and a.time_ms == 15000
        and a.x == pytest.approx(1000.0)
        and a.y == pytest.approx(2000.0)
        for a in replay.actions
    )
    assert any(
        a.object_id == "obar"
        and a.kind == "build"
        and a.time_ms == 15000
        and a.x == pytest.approx(4000.0)
        and a.y == pytest.approx(4000.0)
        for a in replay.actions
    )
    assert replay.winner_player_id == 1


def test_parse_encoded_map_settings_train_tech_ping_random_race_and_observer(tmp_path: Path):
    body = bytearray()
    body += b"\x10\x01\x00\x00"  # startup unknown 4 bytes
    body += b"\x00" + b"\x01" + b"Happy\x00" + b"\x01\x00"
    body += b"Echo Isles 1v1\x00\x00"

    # Raw game settings: 13-byte header + null-terminated map path + creator
    raw_settings = (
        bytes([0x02, 0x00, 0x00, 0x00])
        + b"\x00\x00\x00\x00\x00"
        + b"\x12\x34\x56\x78"
        + b"Maps\\Download\\(2)EchoIsles.w3x\x00"
        + b"Happy\x00"
    )
    body += _encode_war3_settings(raw_settings) + b"\x00"

    body += struct.pack("<I", 3) + b"\x01\x00\x00\x00" + b"\x00\x00\x00\x00"
    # Player 2 (Orc) and Player 3 (Observer)
    body += b"\x16" + b"\x02" + b"Lyn\x00" + b"\x01\x00" + b"\x00\x00\x00\x00"
    body += b"\x16" + b"\x03" + b"Back2Warcraft\x00" + b"\x01\x00" + b"\x00\x00\x00\x00"

    # Slots: player 1 is Random (0x20 | 0x40), player 2 is Orc (0x02 | 0x40), player 3 is Observer (team=12)
    slot1 = bytes([1, 100, 2, 0, 0, 0, 0x60, 1, 100])
    slot2 = bytes([2, 100, 2, 0, 1, 1, 0x42, 1, 100])
    slot3 = bytes([3, 100, 2, 0, 12, 12, 0x20, 1, 100])
    start_payload = bytes([3]) + slot1 + slot2 + slot3 + b"\x00\x00\x00\x00\x00\x02"
    body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload

    # Startup markers 0x1A, 0x1B, 0x1C
    body += b"\x1a\x01\x00\x00\x00"
    body += b"\x1b\x01\x00\x00\x00"
    body += b"\x1c\x01\x00\x00\x00"

    # TimeSlot 1 (+12000ms):
    # - Player 1 selects unit (0x16), builds Altar of Darkness ('uaod', 0x11), then hits unknown opcode (0xFE)
    # - Player 2 sends minimap ping (0x68) and issues non-ASCII move (0x11)
    act_select = b"\x16" + b"\x01" + struct.pack("<H", 1) + b"\x01\x00\x00\x00\x02\x00\x00\x00"
    act_uaod = b"\x11" + b"\x00\x00" + b"doau" + b"\x00" * 8 + struct.pack("<ff", 512.0, -256.0)
    act_unknown = b"\xfe\xaa\xbb\xcc"
    cmd_p1 = bytes([1]) + struct.pack("<H", len(act_select + act_uaod + act_unknown)) + act_select + act_uaod + act_unknown

    act_ping = b"\x68" + struct.pack("<ffI", -1200.0, 3400.0, 0)
    act_move = b"\x11" + b"\x00\x00" + b"\x03\x00\x0d\x00" + b"\x00" * 8 + struct.pack("<ff", 100.0, 200.0)
    cmd_p2 = bytes([2]) + struct.pack("<H", len(act_ping + act_move)) + act_ping + act_move

    ts1 = struct.pack("<H", 12000) + cmd_p1 + cmd_p2
    body += b"\x1f" + struct.pack("<H", len(ts1)) + ts1

    # Chat block (0x20) and checksum block (0x22) between TimeSlots
    chat_msg = b"\x20" + b"\x00\x00\x00\x00" + b"gl hf\x00"
    body += b"\x20" + bytes([1]) + struct.pack("<H", len(chat_msg)) + chat_msg
    body += b"\x22" + bytes([4]) + b"\xde\xad\xbe\xef"

    # Advance time by 180000ms across 3 TimeSlots (+60000ms each -> t=192000ms):
    for _ in range(2):
        ts_idle = struct.pack("<H", 60000)
        body += b"\x1f" + struct.pack("<H", len(ts_idle)) + ts_idle

    # TimeSlot at t=192000ms:
    # - Player 1 trains Death Knight ('Udea', 0x10), techs Halls of the Dead ('unp1', 0x10),
    #   upgrades Nerubian Tower ('uzg2', 0x10), buys Rod of Necromancy ('rnec', 0x10)
    act_dk = b"\x10" + b"\x00\x00" + b"aedU" + b"\x00" * 8
    act_t2 = b"\x10" + b"\x00\x00" + b"1pnu" + b"\x00" * 8
    act_nerub = b"\x10" + b"\x00\x00" + b"2gzu" + b"\x00" * 8
    act_rod = b"\x10" + b"\x00\x00" + b"cenr" + b"\x00" * 8
    p1_t2_actions = act_dk + act_t2 + act_nerub + act_rod
    cmd_p1_t2 = bytes([1]) + struct.pack("<H", len(p1_t2_actions)) + p1_t2_actions
    ts2 = struct.pack("<H", 60000) + cmd_p1_t2
    body += b"\x1e" + struct.pack("<H", len(ts2)) + ts2

    # Observer leaves first, then Player 1 leaves -> Player 2 wins!
    body += b"\x17" + struct.pack("<I", 1) + bytes([3]) + struct.pack("<II", 0x0B, 0)
    body += b"\x17" + struct.pack("<I", 1) + bytes([1]) + struct.pack("<II", 0x07, 0)
    body += b"\x00\x00"  # trailing padding bytes like real War3 blocks

    rep_path = tmp_path / "echo_isles.w3g"
    rep_path.write_bytes(
        _wrap_classic_w3g(bytes(body), patch_version=27, duration_ms=192000, sync_flush=True)
    )

    replay = parse_w3g(rep_path)
    assert replay.patch_version == 27
    assert replay.map_name == "(2)EchoIsles.w3x"
    assert len(replay.players) == 2
    assert len(replay.observers) == 1
    assert replay.observers[0].name == "Back2Warcraft"
    assert replay.observers[0].is_observer is True

    by_id = {p.player_id: p for p in replay.players}
    assert by_id[1].race == "undead"  # resolved from random via uaod
    assert by_id[2].race == "orc"
    assert replay.winner_player_id == 2

    # Verify extracted actions and classifications
    assert any(a.player_id == 1 and a.kind == "build" and a.object_id == "uaod" and a.time_ms == 12000 for a in replay.actions)
    assert any(a.player_id == 1 and a.kind == "train" and a.object_id == "Udea" and a.time_ms == 192000 for a in replay.actions)
    assert any(a.player_id == 1 and a.kind == "tech" and a.object_id == "unp1" and a.time_ms == 192000 for a in replay.actions)
    assert any(a.player_id == 1 and a.kind == "upgrade" and a.object_id == "uzg2" and a.time_ms == 192000 for a in replay.actions)
    assert any(a.player_id == 1 and a.kind == "item" and a.object_id == "rnec" and a.time_ms == 192000 for a in replay.actions)
    assert any(
        a.player_id == 2
        and a.kind == "ping"
        and a.object_id is None
        and a.x == pytest.approx(-1200.0)
        and a.y == pytest.approx(3400.0)
        for a in replay.actions
    )
    assert any(
        a.player_id == 2
        and a.kind == "move_or_point"
        and a.object_id is None
        and a.x == pytest.approx(100.0)
        and a.y == pytest.approx(200.0)
        for a in replay.actions
    )


def test_parse_w3g_invalid_header_raises_value_error(tmp_path: Path):
    bad_magic = tmp_path / "not_a_replay.w3g"
    bad_magic.write_bytes(b"definitely not a warcraft 3 replay" * 4)
    with pytest.raises(ValueError):
        parse_w3g(bad_magic)

    truncated = tmp_path / "truncated.w3g"
    truncated.write_bytes(b"Warcraft III recorded game\x1a\x00" + b"\x00" * 10)
    with pytest.raises(ValueError):
        parse_w3g(truncated)

    wrong_version = bytearray(68)
    wrong_version[0:28] = b"Warcraft III recorded game\x1a\x00"
    struct.pack_into("<IIIII", wrong_version, 28, 68, 68, 0, 0, 0)
    wrong_ver_path = tmp_path / "roc_v0.w3g"
    wrong_ver_path.write_bytes(bytes(wrong_version))
    with pytest.raises(ValueError):
        parse_w3g(wrong_ver_path)


def test_object_registry_covers_all_races_and_categories():
    assert len(OBJECTS) >= 120
    assert len(OBJECTS) == len(_ALL_OBJECTS)
    assert all(len(code) == 4 for code in OBJECTS)
    assert lookup_object("Udea").race == "undead"
    assert lookup_object("Udea").category == "hero"
    assert lookup_object("unp1").category == "tech"
    assert lookup_object("uzg2").category == "upgrade"
    assert lookup_object("Ofar").race == "orc"
    assert lookup_object("ostr").category == "tech"
    assert lookup_object("Hamg").race == "human"
    assert lookup_object("hgtw").category == "upgrade"
    assert lookup_object("Edem").race == "night_elf"
    assert lookup_object("etoe").category == "tech"
    assert lookup_object("Nngs").race == "neutral"
    assert lookup_object("Nngs").category == "hero"
    assert lookup_object("Ruwb").name == "Web"
    assert lookup_object("Ruwu") is None
    assert lookup_object("tpres") is None
    assert lookup_object("hslv").race == "orc"
    assert lookup_object("sneg").race == "neutral"
    assert lookup_object("sneg").name == "Staff of Negation"
    assert lookup_object("ankh").race == "neutral"
    assert lookup_object("ankh").name == "Ankh of Reincarnation"
    assert lookup_object("pnvu").name == "Potion of Invulnerability"
    assert lookup_object("pnvl").name == "Potion of Lesser Invulnerability"
    assert lookup_object("stwp").category == "item"
    assert lookup_object("zzzz") is None


def test_parse_multi_block_with_trailing_incomplete_block_and_both_leave(tmp_path: Path):
    # Split a replay body across two zlib blocks + append a truncated 3rd block
    body = bytearray()
    body += b"\x00\x00\x00\x00"
    body += b"\x00" + b"\x01" + b"Moon\x00" + b"\x08" + b"\x00" * 8  # ladder extra_len=8
    body += b"Ladder 1v1\x00\x00"
    body += b"\x00"
    body += struct.pack("<I", 2) + b"\x01\x00\x00\x00" + b"\x00\x00\x00\x00"
    body += b"\x16" + b"\x02" + b"Grubby\x00" + b"\x08" + b"\x00" * 8 + b"\x00\x00\x00\x00"
    slot1 = bytes([1, 100, 2, 0, 0, 0, 0x04, 1, 100])  # Night Elf
    slot2 = bytes([2, 100, 2, 0, 1, 1, 0x02, 1, 100])  # Orc
    start_payload = bytes([2]) + slot1 + slot2 + b"\x00\x00\x00\x00\x00\x02"
    body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload
    act = b"\x11" + b"\x00\x00" + b"moae" + b"\x00" * 8 + struct.pack("<ff", 200.0, 300.0)
    cmd = bytes([1]) + struct.pack("<H", len(act)) + act
    ts = struct.pack("<H", 10000) + cmd
    body += b"\x1f" + struct.pack("<H", len(ts)) + ts
    # Both players leave: player 2 leaves first, player 1 leaves last -> player 1 wins
    body += b"\x17" + struct.pack("<I", 0x0C) + bytes([2]) + struct.pack("<II", 0x07, 0)
    body += b"\x17" + struct.pack("<I", 0x0C) + bytes([1]) + struct.pack("<II", 0x07, 0)

    split_idx = len(body) // 2
    part1, part2 = bytes(body[:split_idx]), bytes(body[split_idx:])
    c1, c2 = zlib.compress(part1), zlib.compress(part2)
    b1 = struct.pack("<HHI", len(c1), len(part1), 0) + c1
    b2 = struct.pack("<HHI", len(c2), len(part2), 0) + c2
    truncated_b3 = struct.pack("<HHI", 50, 100, 0) + b"\x78\x9c\x01\x02"  # truncated!
    data = b1 + b2 + truncated_b3

    header = bytearray(68)
    header[0:28] = b"Warcraft III recorded game\x1a\x00"
    struct.pack_into("<IIIIII", header, 28, 68, len(data) + 68, 1, len(body), 3, 0)
    header[48:52] = b"PX3W"
    struct.pack_into("<IHHI", header, 52, 28, 6061, 0, 10000)

    rep_path = tmp_path / "ladder_multiblock.w3g"
    rep_path.write_bytes(bytes(header) + data)

    replay = parse_w3g(rep_path)
    assert replay.patch_version == 28
    assert len(replay.players) == 2
    by_name = {p.name: p for p in replay.players}
    assert by_name["Moon"].race == "night_elf"
    assert by_name["Grubby"].race == "orc"
    assert any(a.object_id == "eaom" and a.kind == "build" for a in replay.actions)
    assert replay.winner_player_id == 1


def test_parse_0x14_ignores_fogged_order_id2_and_emits_order_id1(tmp_path: Path):
    body = bytearray()
    body += b"\x00\x00\x00\x00"
    body += b"\x00" + b"\x01" + b"Happy\x00" + b"\x01\x00"
    body += b"Fog Test\x00priv\x00"  # game_name + non-empty private_string
    body += b"\x00"
    body += struct.pack("<I", 2) + b"\x01\x00\x00\x00" + b"\x00\x00\x00\x00"
    body += b"\x16" + b"\x02" + b"Moon\x00" + b"\x01\x00" + b"\x00\x00\x00\x00"
    slot1 = bytes([1, 100, 2, 0, 0, 0, 0x08, 1, 100])  # Undead
    slot2 = bytes([2, 100, 2, 0, 1, 1, 0x04, 1, 100])  # Night Elf
    start_payload = bytes([2]) + slot1 + slot2 + b"\x00\x00\x00\x00\x00\x02"
    body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload

    # 1) 0x14: right-click (0x000D0003) on fogged enemy Tree of Life ('etol' -> b'lote')
    act_fog_click = (
        b"\x14"
        + b"\x00\x00"
        + b"\x03\x00\x0d\x00"  # orderId1: internal right-click
        + b"\x00" * 8
        + struct.pack("<ff", 3000.0, 3500.0)
        + b"lote"  # orderId2: fogged 'etol' target (must NOT be emitted as a build!)
        + b"\x00" * 9
        + struct.pack("<ff", 3000.0, 3500.0)
    )
    # 2) 0x14: Haunt Gold Mine ('ugol' -> b'logu') on a neutral gold mine ('ngol' -> b'logn')
    act_haunt = (
        b"\x14"
        + b"\x00\x00"
        + b"logu"  # orderId1: 'ugol' (Haunted Gold Mine)
        + b"\x00" * 8
        + struct.pack("<ff", 1200.0, -900.0)
        + b"logn"  # orderId2: target gold mine
        + b"\x00" * 9
        + struct.pack("<ff", 1200.0, -900.0)
    )
    # Also verify 0x1F (5B) and 0x63/0x64/0x65 (8B each) advance cleanly before a trailing 0x10 action
    act_misc = (
        b"\x1f" + b"\x00" * 5
        + b"\x63" + b"\x00" * 8
        + b"\x64" + b"\x00" * 8
        + b"\x65" + b"\x00" * 8
        + b"\x10" + b"\x00\x00" + b"aedU" + b"\x00" * 8
    )
    p1_chunk = act_fog_click + act_haunt + act_misc
    cmd_p1 = bytes([1]) + struct.pack("<H", len(p1_chunk)) + p1_chunk
    ts = struct.pack("<H", 25000) + cmd_p1
    body += b"\x1f" + struct.pack("<H", len(ts)) + ts

    rep_path = tmp_path / "fog_0x14.w3g"
    rep_path.write_bytes(_wrap_classic_w3g(bytes(body), patch_version=26, duration_ms=25000))

    replay = parse_w3g(rep_path)
    assert not any(a.object_id == "etol" for a in replay.actions)
    assert any(
        a.player_id == 1
        and a.kind == "build"
        and a.object_id == "ugol"
        and a.time_ms == 25000
        and a.x == pytest.approx(1200.0)
        and a.y == pytest.approx(-900.0)
        for a in replay.actions
    )
    assert any(a.player_id == 1 and a.kind == "train" and a.object_id == "Udea" for a in replay.actions)


def test_parse_w3g_malformed_headers_corrupt_zlib_and_truncated_startup(tmp_path: Path):
    def _make_header(
        *,
        header_size: int = 68,
        header_version: int = 1,
        num_blocks: int = 1,
        game_id: bytes = b"PX3W",
        payload: bytes = b"",
    ) -> bytes:
        hdr = bytearray(68)
        hdr[0:28] = b"Warcraft III recorded game\x1a\x00"
        struct.pack_into("<IIIII", hdr, 28, header_size, 68 + len(payload), header_version, len(payload), num_blocks)
        hdr[48:52] = game_id
        struct.pack_into("<IHHI", hdr, 52, 26, 6059, 0, 1000)
        return bytes(hdr) + payload

    # 1. Invalid game_id
    bad_game_id = tmp_path / "bad_game_id.w3g"
    bad_game_id.write_bytes(_make_header(game_id=b"XXXX"))
    with pytest.raises(ValueError, match="game identifier"):
        parse_w3g(bad_game_id)

    # 2. header_size > len(raw)
    oversized_hdr = tmp_path / "oversized_hdr.w3g"
    oversized_hdr.write_bytes(_make_header(header_size=256))
    with pytest.raises(ValueError, match="header version/size"):
        parse_w3g(oversized_hdr)

    # 3. num_blocks == 0 -> empty decompressed payload
    zero_blocks = tmp_path / "zero_blocks.w3g"
    zero_blocks.write_bytes(_make_header(num_blocks=0))
    with pytest.raises(ValueError, match="empty"):
        parse_w3g(zero_blocks)

    # 4. Corrupt first zlib block
    corrupt_chunk = b"\x78\x9c\xff\xff\xff\xff"
    corrupt_payload = struct.pack("<HHI", len(corrupt_chunk), 100, 0) + corrupt_chunk
    corrupt_zlib = tmp_path / "corrupt_zlib.w3g"
    corrupt_zlib.write_bytes(_make_header(num_blocks=1, payload=corrupt_payload))
    with pytest.raises(ValueError, match="decompress"):
        parse_w3g(corrupt_zlib)

    # 5. Truncated host extra_len overflowing buffer
    trunc_host_body = b"\x00\x00\x00\x00" + b"\x00\x01Happy\x00\x08\x00\x00"
    trunc_host = tmp_path / "trunc_host.w3g"
    trunc_host.write_bytes(_wrap_classic_w3g(trunc_host_body))
    with pytest.raises(ValueError, match="host player"):
        parse_w3g(trunc_host)

    # 6. Truncated startup game metadata (< 12 bytes after encoded settings)
    trunc_meta_body = (
        b"\x00\x00\x00\x00"
        + b"\x00\x01Happy\x00\x01\x00"
        + b"Game\x00\x00"
        + b"\x00"
        + b"\x01\x00\x00\x00"  # only 4 bytes instead of 12
    )
    trunc_meta = tmp_path / "trunc_meta.w3g"
    trunc_meta.write_bytes(_wrap_classic_w3g(trunc_meta_body))
    with pytest.raises(ValueError, match="metadata"):
        parse_w3g(trunc_meta)

    # 7. Truncated 0x16 additional player record
    trunc_p2_body = (
        b"\x00\x00\x00\x00"
        + b"\x00\x01Happy\x00\x01\x00"
        + b"Game\x00\x00"
        + b"\x00"
        + b"\x00" * 12
        + b"\x16\x02Lyn\x00\x01\x00\x00"  # missing 3 of 4 unknown bytes
    )
    trunc_p2 = tmp_path / "trunc_p2.w3g"
    trunc_p2.write_bytes(_wrap_classic_w3g(trunc_p2_body))
    with pytest.raises(ValueError, match="additional player"):
        parse_w3g(trunc_p2)

    # 8. Missing 0x19 GameStartRecord (ends cleanly right before 0x19)
    missing_start_body = (
        b"\x00\x00\x00\x00"
        + b"\x00\x01Happy\x00\x01\x00"
        + b"Game\x00\x00"
        + b"\x00"
        + b"\x00" * 12
    )
    missing_start = tmp_path / "missing_0x19.w3g"
    missing_start.write_bytes(_wrap_classic_w3g(missing_start_body))
    with pytest.raises(ValueError, match="GameStartRecord"):
        parse_w3g(missing_start)


def test_parse_secondary_opcodes_nan_coords_ai_slot_and_duration_fallback(tmp_path: Path):
    body = bytearray()
    body += b"\x00\x00\x00\x00"
    body += b"\x00" + b"\x01" + b"SoloPlayer\x00" + b"\x01\x00"
    body += b"Vs AI\x00\x00"
    body += b"\x00"
    body += struct.pack("<I", 2) + b"\x01\x00\x00\x00" + b"\x00\x00\x00\x00"

    # Slot 1: Human player (Human race), Slot 2: Computer Normal (Orc race)
    slot1 = bytes([1, 100, 2, 0, 0, 0, 0x01, 1, 100])
    slot2 = bytes([0, 100, 2, 1, 1, 1, 0x02, 1, 100])
    start_payload = bytes([2]) + slot1 + slot2 + b"\x00\x00\x00\x00\x00\x02"
    body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload

    # Exercise secondary opcodes in one chunk:
    # - 0x06 save game (null-terminated string)
    # - 0x17 assign hotkey (group 1, 1 unit)
    # - 0x60 map trigger chat (8B + cstr)
    # - 0x6B sync stored integer (3 cstrs + 4B)
    # - 0x12 targeted object ability with NaN coords ('hfoo' -> b'oofh')
    # - 0x13 give/drop item with Inf coords ('stwp' -> b'pwts')
    # - 0x10 trailing train ('Hamg' -> b'gmaH') to prove every opcode stepped exact length
    act_save = b"\x06" + b"autosave.w3z\x00"
    act_hotkey = b"\x17" + bytes([1]) + struct.pack("<H", 1) + b"\x01\x00\x00\x00\x02\x00\x00\x00"
    act_trigger = b"\x60" + b"\x00" * 8 + b"-cam 2000\x00"
    act_sync = b"\x6b" + b"cache.w3v\x00" + b"mission\x00" + b"key\x00" + struct.pack("<I", 42)
    act_0x12 = (
        b"\x12"
        + b"\x00\x00"
        + b"oofh"
        + b"\x00" * 8
        + struct.pack("<ff", float("nan"), 100.0)
        + b"\x00" * 8
    )
    act_0x13 = (
        b"\x13"
        + b"\x00\x00"
        + b"pwts"
        + b"\x00" * 8
        + struct.pack("<ff", float("inf"), float("-inf"))
        + b"\x00" * 16
    )
    act_am = b"\x10" + b"\x00\x00" + b"gmaH" + b"\x00" * 8
    chunk = act_save + act_hotkey + act_trigger + act_sync + act_0x12 + act_0x13 + act_am
    cmd = bytes([1]) + struct.pack("<H", len(chunk)) + chunk
    ts = struct.pack("<H", 34500) + cmd
    body += b"\x1f" + struct.pack("<H", len(ts)) + ts

    rep_path = tmp_path / "secondary_paths.w3g"
    # Header duration_ms=0 -> should fall back to current_time_ms (34500)
    rep_path.write_bytes(_wrap_classic_w3g(bytes(body), patch_version=26, duration_ms=0))

    replay = parse_w3g(rep_path)
    assert replay.duration_ms == 34500
    assert len(replay.players) == 2
    ai_players = [p for p in replay.players if p.is_computer]
    assert len(ai_players) == 1
    assert ai_players[0].name == "Computer (Normal)"
    assert ai_players[0].race == "orc"

    hfoo = next(a for a in replay.actions if a.object_id == "hfoo")
    assert hfoo.kind == "train"
    assert hfoo.x is None and hfoo.y is None

    stwp = next(a for a in replay.actions if a.object_id == "stwp")
    assert stwp.kind == "item"
    assert stwp.x is None and stwp.y is None

    assert any(a.object_id == "Hamg" and a.kind == "train" and a.time_ms == 34500 for a in replay.actions)


def test_decompress_blocks_caps_output_at_declared_decomp_size(tmp_path: Path):
    # Build a valid minimal body padded with 200 KiB of trailing zeros inside the compressed stream,
    # while declaring decomp_size == len(valid_body). Bounded decompression must cap at decomp_size.
    valid_body = bytearray()
    valid_body += b"\x00\x00\x00\x00"
    valid_body += b"\x00\x01Happy\x00\x01\x00"
    valid_body += b"Bounded\x00\x00\x00"
    valid_body += b"\x00" * 12
    slot1 = bytes([1, 100, 2, 0, 0, 0, 0x08, 1, 100])
    start_payload = bytes([1]) + slot1 + b"\x00\x00\x00\x00\x00\x01"
    valid_body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload

    inflated_payload = bytes(valid_body) + b"\x00" * 200_000
    compressed = zlib.compress(inflated_payload)
    block_hdr = struct.pack("<HHI", len(compressed), len(valid_body), 0)
    data = block_hdr + compressed

    header = bytearray(68)
    header[0:28] = b"Warcraft III recorded game\x1a\x00"
    struct.pack_into("<IIIII", header, 28, 68, len(data) + 68, 1, len(valid_body), 1)
    header[48:52] = b"PX3W"
    struct.pack_into("<IHHI", header, 52, 26, 6059, 0, 1000)

    rep_path = tmp_path / "bounded_zlib.w3g"
    rep_path.write_bytes(bytes(header) + data)

    replay = parse_w3g(rep_path)
    assert len(replay.players) == 1
    assert replay.players[0].name == "Happy"


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _encode_reforged_player_proto(player_id: int, battle_tag: str, portrait: str = "p042") -> bytes:
    tag_bytes = battle_tag.encode("utf-8")
    portrait_bytes = portrait.encode("utf-8")
    return (
        b"\x08" + _encode_varint(player_id)
        + b"\x12" + _encode_varint(len(tag_bytes)) + tag_bytes
        + b"\x22" + _encode_varint(len(portrait_bytes)) + portrait_bytes
    )


def _wrap_reforged_w3g(
    blocks: list[tuple[bytes, int]],
    *,
    patch_version: int = 10100,
    build_number: int = 6117,
    duration_ms: int = 20000,
    sync_flush: bool = True,
) -> bytes:
    data = bytearray()
    total_decomp = 0
    for body_part, declared_decomp in blocks:
        if declared_decomp == 0 or not body_part:
            comp_bytes = body_part
        elif sync_flush:
            comp = zlib.compressobj(level=zlib.Z_DEFAULT_COMPRESSION, wbits=zlib.MAX_WBITS)
            comp_bytes = comp.compress(body_part) + comp.flush(zlib.Z_SYNC_FLUSH)
        else:
            comp_bytes = zlib.compress(body_part)
        data += struct.pack("<H2xH6x", len(comp_bytes), declared_decomp)
        data += comp_bytes
        total_decomp += declared_decomp

    header = bytearray(68)
    header[0:28] = b"Warcraft III recorded game\x1a\x00"
    struct.pack_into("<IIIII", header, 28, 68, len(data) + 68, 1, total_decomp, len(blocks))
    header[48:52] = b"PX3W"
    struct.pack_into("<IHHI", header, 52, patch_version, build_number, 0, duration_ms)
    return bytes(header) + bytes(data)


def test_parse_reforged_12byte_blocks_0x38_protobuf_0x15_and_post202_shift(tmp_path: Path):
    body = bytearray()
    body += b"\x00\x00\x00\x00"
    body += b"\x00" + b"\x01" + b"ShortHost\x00" + b"\x01\x00"
    body += b"Reforged 2.0 1v1\x00\x00"
    raw_settings = (
        bytes([0x02, 0x00, 0x00, 0x00])
        + b"\x00\x00\x00\x00\x00"
        + b"\x12\x34\x56\x78"
        + b"Maps\\W3Champions\\5185_w3c_Hammerfall.w3x\x00"
        + b"FLO\x00"
    )
    body += _encode_war3_settings(raw_settings) + b"\x00"
    body += struct.pack("<I", 2) + b"\x01\x00\x00\x00" + b"\x00\x00\x00\x00"
    body += b"\x16" + b"\x02" + b"ShortOpp\x00" + b"\x01\x00" + b"\x00\x00\x00\x00"

    # Reforged 0x38 (post-2.0.2) chunks: subtype 0x04 skin stub + subtype 0x03 protobuf BattleTags + subtype 0x05
    skin_stub = b"\x08\x01"
    body += b"\x38\x04" + struct.pack("<I", len(skin_stub)) + skin_stub
    p1_proto = _encode_reforged_player_proto(1, "Happy#21337")
    p2_proto = _encode_reforged_player_proto(2, "峨眉峰#3254")
    body += b"\x38\x03" + struct.pack("<I", len(p1_proto)) + p1_proto
    body += b"\x38\x03" + struct.pack("<I", len(p2_proto)) + p2_proto
    sub5_stub = b"\x08\x01\x10\x01"
    body += b"\x38\x05" + struct.pack("<I", len(sub5_stub)) + sub5_stub

    # GameStartRecord (0x19)
    slot1 = bytes([1, 100, 2, 0, 0, 0, 0x08, 1, 100])  # Undead
    slot2 = bytes([2, 100, 2, 0, 1, 1, 0x04, 1, 100])  # Night Elf
    start_payload = bytes([2]) + slot1 + slot2 + b"\x00\x00\x00\x00\x00\x02"
    body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload

    # TimeSlot: exercise Reforged 0x15 (51B), post-2.0.2 shifted 0x77 (->0x78) and 0x7A (->0x7B) + trailing 0x10
    act_0x15_fog = (
        b"\x15"
        + b"\x00\x00"
        + b"\x03\x00\x0d\x00"  # orderId1: internal right-click
        + b"\x00" * 8
        + struct.pack("<ff", 2500.0, 2600.0)
        + b"lote"  # orderId2: fogged enemy Tree of Life ('etol') -> must NOT be emitted
        + b"\x00" * 9
        + struct.pack("<ff", 2500.0, 2600.0)
        + b"\x01\x00\x00\x00\x02\x00\x00\x00"  # 8B NetTag
    )
    act_0x15_haunt = (
        b"\x15"
        + b"\x00\x00"
        + b"logu"  # orderId1: Haunted Gold Mine ('ugol')
        + b"\x00" * 8
        + struct.pack("<ff", 900.0, -400.0)
        + b"logn"  # orderId2: neutral gold mine
        + b"\x00" * 9
        + struct.pack("<ff", 900.0, -400.0)
        + b"\x03\x00\x00\x00\x04\x00\x00\x00"  # 8B NetTag
    )
    act_post202_sync = b"\x77" + b"T\x00" + b"AAE==QUMm6A==\x00" + b"\x00\x00\x00\x00"
    act_post202_7b_then_train = (
        b"\x7a" + b"\x00" * 16  # shifted to 0x7B (16B) in post-2.0.2
        + b"\x10" + b"\x00\x00" + b"aedU" + b"\x00" * 8  # Death Knight ('Udea')
    )
    p1_chunk = act_0x15_fog + act_0x15_haunt + act_post202_sync + act_post202_7b_then_train
    cmd_p1 = bytes([1]) + struct.pack("<H", len(p1_chunk)) + p1_chunk
    ts = struct.pack("<H", 20000) + cmd_p1
    body += b"\x1f" + struct.pack("<H", len(ts)) + ts
    body += b"\x17" + struct.pack("<I", 1) + bytes([2]) + struct.pack("<II", 0x07, 0)

    # Split across 2 blocks with an empty padding block (decomp_size=0) in between
    mid = len(body) // 2
    part1, part2 = bytes(body[:mid]), bytes(body[mid:])
    rep_path = tmp_path / "reforged_post202.w3g"
    rep_path.write_bytes(
        _wrap_reforged_w3g(
            [(part1, len(part1)), (b"", 0), (part2, len(part2))],
            patch_version=10200,
            build_number=7000,
            duration_ms=20000,
        )
    )

    replay = parse_w3g(rep_path)
    assert replay.patch_version == 10200
    assert replay.map_name == "5185_w3c_Hammerfall.w3x"
    assert replay.winner_player_id == 1

    by_id = {p.player_id: p for p in replay.players}
    assert by_id[1].name == "Happy#21337"
    assert by_id[1].race == "undead"
    assert by_id[2].name == "峨眉峰#3254"
    assert by_id[2].race == "night_elf"

    # Fogged 0x15 orderId2 ('etol') must NOT be emitted; orderId1 ('ugol') and trailing 'Udea' MUST be emitted
    assert not any(a.object_id == "etol" for a in replay.actions)
    assert any(
        a.player_id == 1
        and a.kind == "build"
        and a.object_id == "ugol"
        and a.x == pytest.approx(900.0)
        and a.y == pytest.approx(-400.0)
        for a in replay.actions
    )
    assert any(
        a.player_id == 1 and a.kind == "train" and a.object_id == "Udea" and a.time_ms == 20000
        for a in replay.actions
    )


def test_parse_reforged_0x39_wrapped_protobuf_and_new_objects(tmp_path: Path):
    # Verify newly added objects in objects.py
    assert lookup_object("Npal").name == "Forsaken Paladin"
    assert lookup_object("Npal").race == "neutral"
    assert lookup_object("Npal").category == "hero"
    assert lookup_object("Rhsb").name == "Sundering Blades"
    assert lookup_object("Rhsb").race == "human"
    assert lookup_object("Rhsb").category == "upgrade"
    assert lookup_object("moon").name == "Moonstone"
    assert lookup_object("spre").name == "Staff of Preservation"
    assert lookup_object("stel").name == "Staff of Teleportation"
    assert lookup_object("pams").name == "Anti-magic Potion"
    assert lookup_object("sreg").name == "Scroll of Regeneration"
    assert lookup_object("pclr").race == "neutral"
    assert lookup_object("cnob").name == "Circlet of Nobility"
    assert lookup_object("cnob").race == "neutral"

    # Build a pre-2.0.2 Reforged replay (0x39) using wrapped repeated protobuf messages
    body = bytearray()
    body += b"\x00\x00\x00\x00"
    body += b"\x00" + b"\x01" + b"P1\x00" + b"\x01\x00"
    body += b"1.32 Ladder\x00\x00"
    body += b"\x00"
    body += struct.pack("<I", 2) + b"\x01\x00\x00\x00" + b"\x00\x00\x00\x00"
    body += b"\x16" + b"\x02" + b"P2\x00" + b"\x01\x00" + b"\x00\x00\x00\x00"

    inner1 = _encode_reforged_player_proto(1, "MoonBG#2918")
    inner2 = _encode_reforged_player_proto(2, "NightSix#21974")
    wrapped = (
        b"\x0a" + _encode_varint(len(inner1)) + inner1
        + b"\x0a" + _encode_varint(len(inner2)) + inner2
    )
    body += b"\x39\x03" + struct.pack("<I", len(wrapped)) + wrapped

    slot1 = bytes([1, 100, 2, 0, 0, 0, 0x04, 1, 100])
    slot2 = bytes([2, 100, 2, 0, 1, 1, 0x02, 1, 100])
    start_payload = bytes([2]) + slot1 + slot2 + b"\x00\x00\x00\x00\x00\x02"
    body += b"\x19" + struct.pack("<H", len(start_payload)) + start_payload

    # Pre-2.0.2: 0x7B is NOT shifted, followed by 0x10 train 'Npal'
    chunk = b"\x7b" + b"\x00" * 16 + b"\x10\x00\x00" + b"lapN" + b"\x00" * 8
    cmd = bytes([1]) + struct.pack("<H", len(chunk)) + chunk
    ts = struct.pack("<H", 12000) + cmd
    body += b"\x1f" + struct.pack("<H", len(ts)) + ts

    rep_path = tmp_path / "reforged_0x39.w3g"
    rep_path.write_bytes(
        _wrap_reforged_w3g([(bytes(body), len(body))], patch_version=10032, build_number=6112, duration_ms=12000)
    )

    replay = parse_w3g(rep_path)
    by_id = {p.player_id: p for p in replay.players}
    assert by_id[1].name == "MoonBG#2918"
    assert by_id[2].name == "NightSix#21974"
    assert any(a.object_id == "Npal" and a.kind == "train" for a in replay.actions)

    # Truncated 0x38 metadata payload must raise ValueError
    bad_body = bytearray()
    bad_body += b"\x00\x00\x00\x00"
    bad_body += b"\x00\x01P1\x00\x01\x00"
    bad_body += b"Game\x00\x00\x00"
    bad_body += b"\x00" * 12
    bad_body += b"\x38\x03" + struct.pack("<I", 500) + b"\x08\x01"
    bad_path = tmp_path / "reforged_trunc_meta.w3g"
    bad_path.write_bytes(
        _wrap_reforged_w3g([(bytes(bad_body), len(bad_body))], patch_version=10100, build_number=6117, duration_ms=1000)
    )
    with pytest.raises(ValueError, match="Reforged player metadata"):
        parse_w3g(bad_path)
