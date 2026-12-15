from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from war3_solo_coach.replays.objects import lookup_object

PlayerRace = Literal["undead", "orc", "human", "night_elf", "random", "unknown"]
ActionKind = Literal[
    "build",
    "train",
    "tech",
    "upgrade",
    "item",
    "move_or_point",
    "ping",
    "other",
]

_W3G_MAGIC = b"Warcraft III recorded game\x1a\x00"
_VALID_GAME_IDS = {b"PX3W", b"3RAW"}
_MAX_FALLBACK_BLOCK_SIZE = 65536

_RACE_MAP: dict[int, PlayerRace] = {
    0x01: "human",
    0x02: "orc",
    0x04: "night_elf",
    0x08: "undead",
    0x20: "random",
}

_CATEGORY_TO_KIND: dict[str, ActionKind] = {
    "building": "build",
    "unit": "train",
    "hero": "train",
    "tech": "tech",
    "upgrade": "upgrade",
    "item": "item",
}

_PLAYABLE_RACES: set[PlayerRace] = {"undead", "orc", "human", "night_elf"}

_TARGETED_ABILITY_SIZES: dict[int, int] = {
    0x11: 22,
    0x12: 30,
    0x13: 38,
    0x14: 43,
    0x15: 51,
}

_FIXED_OPCODE_SIZES: dict[int, int] = {
    0x01: 0,
    0x02: 0,
    0x03: 1,
    0x04: 0,
    0x05: 0,
    0x07: 4,
    0x18: 2,
    0x19: 12,
    0x1A: 0,
    0x1B: 9,
    0x1C: 9,
    0x1D: 8,
    0x1E: 5,
    0x1F: 5,
    0x20: 0,
    0x21: 8,
    0x22: 0,
    0x23: 0,
    0x24: 0,
    0x25: 0,
    0x26: 0,
    0x27: 5,
    0x28: 5,
    0x29: 0,
    0x2A: 0,
    0x2B: 0,
    0x2C: 0,
    0x2D: 5,
    0x2E: 4,
    0x2F: 0,
    0x30: 0,
    0x31: 0,
    0x32: 0,
    0x50: 5,
    0x51: 9,
    0x61: 0,
    0x62: 12,
    0x63: 8,
    0x64: 8,
    0x65: 8,
    0x66: 0,
    0x67: 0,
    0x69: 16,
    0x6A: 16,
    0x75: 1,
    0x76: 10,
    0x7A: 20,
    0x7B: 16,
    0xA0: 14,
    0xA1: 9,
}


class ParsedPlayer(BaseModel):
    player_id: int
    name: str
    race: PlayerRace
    team: int = 0
    is_computer: bool = False
    is_observer: bool = False


class ParsedAction(BaseModel):
    time_ms: int
    player_id: int
    kind: ActionKind
    object_id: str | None = None
    x: float | None = None
    y: float | None = None


class ParsedReplay(BaseModel):
    file: str
    patch_version: int
    map_name: str
    duration_ms: int
    players: list[ParsedPlayer]
    actions: list[ParsedAction]
    winner_player_id: int | None = None
    observers: list[ParsedPlayer] = Field(default_factory=list)


def _read_cstr_bytes(buf: bytes, pos: int, end: int | None = None) -> tuple[bytes, int]:
    limit = len(buf) if end is None else min(end, len(buf))
    if pos >= limit:
        return b"", limit
    nul = buf.find(b"\x00", pos, limit)
    if nul == -1:
        return buf[pos:limit], limit
    return buf[pos:nul], nul + 1


def _read_cstr(buf: bytes, pos: int, end: int | None = None) -> tuple[str, int]:
    raw, next_pos = _read_cstr_bytes(buf, pos, end)
    return raw.decode("utf-8", errors="replace"), next_pos


def _decode_war3_settings(encoded: bytes) -> bytes:
    """Decode Warcraft III's 8-byte mask-encoded game settings string."""
    decoded = bytearray()
    i = 0
    n = len(encoded)
    while i < n:
        mask = encoded[i]
        i += 1
        for bit in range(1, 8):
            if i >= n:
                break
            byte = encoded[i]
            i += 1
            if (mask & (1 << bit)) == 0:
                decoded.append((byte - 1) & 0xFF)
            else:
                decoded.append(byte)
    return bytes(decoded)


def _extract_map_name(encoded_settings: bytes) -> str:
    if not encoded_settings:
        return ""
    decoded = _decode_war3_settings(encoded_settings)
    if len(decoded) <= 13:
        return ""
    raw_map, _ = _read_cstr(decoded, 13)
    raw_map = raw_map.strip()
    if not raw_map:
        return ""
    normalized = raw_map.replace("\\", "/")
    return normalized.rsplit("/", 1)[-1].strip()


def _read_varint(buf: bytes, pos: int, end: int) -> tuple[int | None, int]:
    value = 0
    shift = 0
    while pos < end and shift < 64:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return value, pos
        shift += 7
    return None, end


def _decode_reforged_player_proto(buf: bytes) -> list[tuple[int, str]]:
    """Decode Reforged player metadata protobuf (direct or wrapped repeated messages)."""
    pos = 0
    end = len(buf)
    player_id: int | None = None
    battle_tag: str | None = None
    nested: list[tuple[int, str]] = []

    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        if tag is None:
            break
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos, end)
            if val is None:
                break
            if field_num == 1:
                player_id = val
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            if length is None or pos + length > end:
                break
            raw_val = buf[pos : pos + length]
            pos += length
            if field_num == 1:
                nested.extend(_decode_reforged_player_proto(raw_val))
            elif field_num == 2:
                battle_tag = raw_val.decode("utf-8", errors="replace").strip()
        elif wire_type == 1:
            if pos + 8 > end:
                break
            pos += 8
        elif wire_type == 5:
            if pos + 4 > end:
                break
            pos += 4
        else:
            break

    if player_id is not None and battle_tag:
        nested.append((player_id, battle_tag))
    return nested


def _decompress_blocks(
    raw: bytes,
    header_size: int,
    num_blocks: int,
    *,
    is_reforged: bool = False,
) -> bytes:
    out = bytearray()
    offset = header_size
    total = len(raw)
    block_hdr_size = 12 if is_reforged else 8
    block_hdr_fmt = "<H2xH6x" if is_reforged else "<HH4x"

    for _ in range(num_blocks):
        if offset + block_hdr_size > total:
            break
        comp_size, decomp_size = struct.unpack_from(block_hdr_fmt, raw, offset)
        offset += block_hdr_size
        if offset + comp_size > total:
            break
        if comp_size == 0 or decomp_size == 0:
            offset += comp_size
            continue
        comp_chunk = raw[offset : offset + comp_size]
        offset += comp_size
        max_len = min(decomp_size, _MAX_FALLBACK_BLOCK_SIZE)
        try:
            decomp = zlib.decompressobj(zlib.MAX_WBITS)
            chunk = decomp.decompress(comp_chunk, max_len)
            if len(chunk) < max_len:
                chunk += decomp.flush()
        except zlib.error as exc:
            if out:
                break
            raise ValueError(f"Failed to decompress .w3g zlib block: {exc}") from exc
        out.extend(chunk[:max_len])

    if not out:
        raise ValueError("Decompressed .w3g payload is empty")
    return bytes(out)


def _decode_item_id(raw4: bytes) -> str | None:
    if len(raw4) == 4 and all(0x20 <= b <= 0x7E for b in raw4):
        return raw4[::-1].decode("ascii")
    return None


def _clean_coords(x: float, y: float) -> tuple[float | None, float | None]:
    if math.isfinite(x) and math.isfinite(y):
        return x, y
    return None, None


def _classify_object(code: str) -> ActionKind:
    meta = lookup_object(code)
    if meta is None:
        return "other"
    return _CATEGORY_TO_KIND.get(meta.category, "other")


def _parse_command_chunk(
    buf: bytes,
    start: int,
    end: int,
    player_id: int,
    time_ms: int,
    actions: list[ParsedAction],
    *,
    is_post_202: bool = False,
) -> None:
    p = start
    while p < end:
        opcode = buf[p]
        p += 1
        if is_post_202 and opcode >= 0x77:
            opcode += 1

        if opcode == 0x10:
            if p + 14 > end:
                break
            code = _decode_item_id(buf[p + 2 : p + 6])
            p += 14
            if code is not None:
                actions.append(
                    ParsedAction(
                        time_ms=time_ms,
                        player_id=player_id,
                        kind=_classify_object(code),
                        object_id=code,
                    )
                )
            continue

        targeted_size = _TARGETED_ABILITY_SIZES.get(opcode)
        if targeted_size is not None:
            if p + targeted_size > end:
                break
            code = _decode_item_id(buf[p + 2 : p + 6])
            x, y = _clean_coords(*struct.unpack_from("<ff", buf, p + 14))
            p += targeted_size
            if code is not None:
                actions.append(
                    ParsedAction(
                        time_ms=time_ms,
                        player_id=player_id,
                        kind=_classify_object(code),
                        object_id=code,
                        x=x,
                        y=y,
                    )
                )
            elif opcode == 0x11:
                actions.append(
                    ParsedAction(
                        time_ms=time_ms,
                        player_id=player_id,
                        kind="move_or_point",
                        object_id=None,
                        x=x,
                        y=y,
                    )
                )
            continue

        if opcode in (0x16, 0x17):
            if p + 3 > end:
                break
            count = struct.unpack_from("<H", buf, p + 1)[0]
            size = 3 + 8 * count
            if p + size > end:
                break
            p += size
            continue

        if opcode == 0x68:
            if p + 12 > end:
                break
            x, y = _clean_coords(*struct.unpack_from("<ff", buf, p))
            p += 12
            actions.append(
                ParsedAction(
                    time_ms=time_ms,
                    player_id=player_id,
                    kind="ping",
                    object_id=None,
                    x=x,
                    y=y,
                )
            )
            continue

        if opcode == 0x06:
            _, p = _read_cstr_bytes(buf, p, end)
            continue

        if opcode == 0x60:
            if p + 8 > end:
                break
            p += 8
            _, p = _read_cstr_bytes(buf, p, end)
            continue

        if opcode in (0x6B, 0x6C):
            for _ in range(3):
                _, p = _read_cstr_bytes(buf, p, end)
            if p + 4 > end:
                break
            p += 4
            continue

        if opcode == 0x6D:
            for _ in range(3):
                _, p = _read_cstr_bytes(buf, p, end)
            if p + 1 > end:
                break
            p += 1
            continue

        if opcode in (0x70, 0x71, 0x72, 0x73):
            for _ in range(3):
                _, p = _read_cstr_bytes(buf, p, end)
            continue

        if opcode == 0x77:
            if p + 12 > end:
                break
            buff_len = struct.unpack_from("<I", buf, p + 8)[0]
            if p + 12 + buff_len > end:
                break
            p += 12 + buff_len
            continue

        if opcode == 0x78:
            _, p = _read_cstr_bytes(buf, p, end)
            _, p = _read_cstr_bytes(buf, p, end)
            if p + 4 > end:
                break
            p += 4
            continue

        if opcode == 0x79:
            if p + 16 > end:
                break
            p += 16
            _, p = _read_cstr_bytes(buf, p, end)
            continue

        fixed_size = _FIXED_OPCODE_SIZES.get(opcode)
        if fixed_size is not None:
            if p + fixed_size > end:
                break
            p += fixed_size
            continue

        # Unknown opcode: stop parsing only this CommandData chunk.
        break


def _resolve_random_races(players: list[ParsedPlayer], actions: list[ParsedAction]) -> None:
    random_by_id = {p.player_id: p for p in players if p.race == "random"}
    if not random_by_id:
        return
    for action in actions:
        if action.player_id not in random_by_id or action.object_id is None:
            continue
        meta = lookup_object(action.object_id)
        if meta is not None and meta.race in _PLAYABLE_RACES:
            random_by_id[action.player_id].race = meta.race
            del random_by_id[action.player_id]
            if not random_by_id:
                break


def _infer_winner(
    players: list[ParsedPlayer],
    leave_events: list[tuple[int, int]],
) -> int | None:
    active_ids = [p.player_id for p in players if not p.is_observer and not p.is_computer]
    active_set = set(active_ids)
    if len(active_ids) < 2:
        return None

    active_leaves: list[tuple[int, int]] = [
        (pid, result) for pid, result in leave_events if pid in active_set
    ]
    if not active_leaves:
        return None

    explicit_winners = [pid for pid, result in active_leaves if result == 0x09]
    if len(set(explicit_winners)) == 1:
        return explicit_winners[0]

    left_order: list[int] = []
    for pid, _ in active_leaves:
        if pid not in left_order:
            left_order.append(pid)

    remaining = [pid for pid in active_ids if pid not in left_order]
    if len(remaining) == 1:
        return remaining[0]

    if len(active_ids) == 2 and len(left_order) == 2:
        return left_order[-1]

    return None


def parse_w3g(path: str | Path) -> ParsedReplay:
    """Parse a Warcraft III Classic (1.26-1.30) or Reforged (1.32-2.0+) .w3g replay file."""
    replay_path = Path(path)
    raw = replay_path.read_bytes()

    if len(raw) < 68 or raw[:28] != _W3G_MAGIC:
        raise ValueError(f"Invalid .w3g header magic or truncated file: {replay_path}")

    header_size, _comp_file_size, header_version, _decomp_size, num_blocks = struct.unpack_from(
        "<IIIII", raw, 28
    )
    if header_version != 1 or header_size < 68 or header_size > len(raw):
        raise ValueError(
            f"Unsupported .w3g header version/size (version={header_version}, size={header_size})"
        )

    game_id = raw[48:52]
    if game_id not in _VALID_GAME_IDS:
        raise ValueError(f"Unsupported .w3g game identifier: {game_id!r}")

    patch_version, build_number, _flags, duration_ms = struct.unpack_from("<IHHI", raw, 52)
    is_reforged = build_number >= 6089

    stream = _decompress_blocks(raw, header_size, num_blocks, is_reforged=is_reforged)
    n = len(stream)
    if n < 8:
        raise ValueError("Decompressed .w3g startup header is too short")

    # 1. Startup header
    pos = 4  # skip 4 unknown bytes
    player_names: dict[int, str] = {}

    # Host player record (0x00)
    if pos >= n or stream[pos] not in (0x00, 0x16):
        raise ValueError(f"Expected host player record at offset {pos}")
    pos += 1
    if pos >= n:
        raise ValueError("Truncated host player record")
    host_id = stream[pos]
    pos += 1
    host_name, pos = _read_cstr(stream, pos)
    if pos >= n:
        raise ValueError("Truncated host player extra data")
    extra_len = stream[pos]
    if pos + 1 + extra_len > n:
        raise ValueError("Truncated host player extra data")
    pos += 1 + extra_len
    player_names[host_id] = host_name

    # Game name + private string (usually empty null-terminated string)
    if pos >= n:
        raise ValueError("Truncated startup game name")
    _game_name, pos = _read_cstr(stream, pos)
    if pos >= n:
        raise ValueError("Truncated startup private string")
    _, pos = _read_cstr_bytes(stream, pos)

    # Encoded settings string -> map_name
    if pos >= n:
        raise ValueError("Truncated startup encoded settings")
    encoded_settings, pos = _read_cstr_bytes(stream, pos)
    map_name = _extract_map_name(encoded_settings)

    # Skip player_count(4), game_type(4), lang_id(4)
    if pos + 12 > n:
        raise ValueError("Truncated startup game metadata")
    pos += 12

    # Additional player records (0x16)
    while pos < n and stream[pos] == 0x16:
        pos += 1
        if pos >= n:
            raise ValueError("Truncated additional player record")
        pid = stream[pos]
        pos += 1
        pname, pos = _read_cstr(stream, pos)
        if pos >= n:
            raise ValueError("Truncated additional player extra data")
        extra_len = stream[pos]
        if pos + 1 + extra_len + 4 > n:
            raise ValueError("Truncated additional player extra data")
        pos += 1 + extra_len + 4  # extra bytes + 4 unknown bytes
        player_names[pid] = pname

    # Reforged player metadata chunks (0x38 / 0x39)
    is_post_202 = False
    while pos < n and stream[pos] in (0x38, 0x39):
        if pos + 6 > n:
            raise ValueError("Truncated Reforged player metadata chunk header")
        tag = stream[pos]
        subtype = stream[pos + 1]
        payload_len = struct.unpack_from("<I", stream, pos + 2)[0]
        if tag == 0x38:
            is_post_202 = True
        pos += 6
        if pos + payload_len > n:
            raise ValueError("Truncated Reforged player metadata chunk payload")
        if subtype == 0x03:
            for ref_pid, battle_tag in _decode_reforged_player_proto(stream[pos : pos + payload_len]):
                player_names[ref_pid] = battle_tag
        pos += payload_len

    # GameStartRecord (0x19)
    players: list[ParsedPlayer] = []
    observers: list[ParsedPlayer] = []
    seen_player_ids: set[int] = set()

    if pos >= n or stream[pos] != 0x19:
        raise ValueError("Missing or truncated GameStartRecord (0x19)")
    pos += 1
    if pos + 2 > n:
        raise ValueError("Truncated GameStartRecord header")
    num_data_bytes = struct.unpack_from("<H", stream, pos)[0]
    pos += 2
    if pos + num_data_bytes > n:
        raise ValueError("Truncated GameStartRecord payload")
    record_end = pos + num_data_bytes
    if pos < record_end:
        num_slots = stream[pos]
        pos += 1
        for _ in range(num_slots):
            if pos + 9 > record_end:
                break
            (
                slot_pid,
                _dl_status,
                slot_status,
                is_comp_flag,
                team,
                _color,
                race_flags,
                ai_strength,
                _handicap,
            ) = stream[pos : pos + 9]
            pos += 9

            if slot_status != 2:
                continue

            race: PlayerRace = _RACE_MAP.get(race_flags & 0x3F, "unknown")
            is_computer = is_comp_flag != 0
            is_observer = team >= 12 or (not is_computer and slot_pid not in player_names)

            if is_computer:
                ai_label = {0: "Easy", 1: "Normal", 2: "Insane"}.get(ai_strength, "AI")
                name = f"Computer ({ai_label})"
            else:
                name = player_names.get(slot_pid, f"Player {slot_pid}")
                seen_player_ids.add(slot_pid)

            player = ParsedPlayer(
                player_id=slot_pid,
                name=name,
                race=race,
                team=team,
                is_computer=is_computer,
                is_observer=is_observer,
            )
            if is_observer:
                observers.append(player)
            else:
                players.append(player)
    pos = record_end

    # Any player record absent from active occupied slots is treated as an observer
    for pid, pname in player_names.items():
        if pid not in seen_player_ids:
            observers.append(
                ParsedPlayer(
                    player_id=pid,
                    name=pname,
                    race="unknown",
                    team=12,
                    is_computer=False,
                    is_observer=True,
                )
            )

    # 2. Replay action blocks
    actions: list[ParsedAction] = []
    leave_events: list[tuple[int, int]] = []
    current_time_ms = 0

    while pos < n:
        block_id = stream[pos]
        pos += 1

        if block_id == 0x00:
            break

        if block_id in (0x1A, 0x1B, 0x1C):
            pos += 4
            continue

        if block_id in (0x1E, 0x1F):
            if pos + 2 > n:
                break
            block_len = struct.unpack_from("<H", stream, pos)[0]
            pos += 2
            block_end = min(n, pos + block_len)
            if block_len >= 2 and pos + 2 <= block_end:
                time_inc_ms = struct.unpack_from("<H", stream, pos)[0]
                pos += 2
                current_time_ms += time_inc_ms

                while pos + 3 <= block_end:
                    cmd_pid = stream[pos]
                    cmd_len = struct.unpack_from("<H", stream, pos + 1)[0]
                    pos += 3
                    cmd_end = min(block_end, pos + cmd_len)
                    _parse_command_chunk(
                        stream,
                        pos,
                        cmd_end,
                        cmd_pid,
                        current_time_ms,
                        actions,
                        is_post_202=is_post_202,
                    )
                    pos = cmd_end
            pos = block_end
            continue

        if block_id == 0x17:
            if pos + 13 > n:
                break
            _reason, leave_pid, result, _unknown = struct.unpack_from("<IBII", stream, pos)
            pos += 13
            leave_events.append((leave_pid, result))
            continue

        if block_id == 0x20:
            if pos + 3 > n:
                break
            chat_len = struct.unpack_from("<H", stream, pos + 1)[0]
            pos += 3 + chat_len
            continue

        if block_id == 0x22:
            if pos + 1 > n:
                break
            chk_len = stream[pos]
            pos += 1 + chk_len
            continue

        if block_id == 0x23:
            pos += 10
            continue

        if block_id == 0x2F:
            pos += 8
            continue

        # Stop cleanly on unexpected trailing block ID
        break

    # 3. Post-processing
    _resolve_random_races(players, actions)
    winner_player_id = _infer_winner(players, leave_events)
    if duration_ms == 0 and current_time_ms > 0:
        duration_ms = current_time_ms

    return ParsedReplay(
        file=str(replay_path),
        patch_version=patch_version,
        map_name=map_name,
        duration_ms=duration_ms,
        players=players,
        actions=actions,
        winner_player_id=winner_player_id,
        observers=observers,
    )
