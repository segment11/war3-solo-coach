from __future__ import annotations

import heapq
import math

from war3_solo_coach.state.models import VoiceAlert


class SpeechQueue:
    """Priority speech queue with FIFO tie-breaking, per-rule cooldowns, and TTL expiration."""

    def __init__(self, ttl_seconds: float = 4.0, max_size: int = 32) -> None:
        if isinstance(ttl_seconds, bool) or not math.isfinite(ttl_seconds) or ttl_seconds <= 0.0:
            raise ValueError(f"ttl_seconds must be a finite number > 0, got {ttl_seconds}")
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise ValueError(f"max_size must be an integer >= 1, got {max_size}")

        self.ttl_seconds: float = float(ttl_seconds)
        self.max_size: int = max_size

        self._heap: list[tuple[int, int, VoiceAlert]] = []
        self._seq: int = 0
        self._last_now: float | None = None
        self._last_enqueued_by_rule: dict[str, float] = {}

    def _validate_now(self, now: float) -> float:
        if isinstance(now, bool) or not math.isfinite(now):
            raise ValueError(f"now must be finite, got {now}")
        return float(now)

    def _advance_clock(self, now: float) -> float:
        now_f = self._validate_now(now)
        if self._last_now is not None and now_f < self._last_now:
            now_f = self._last_now
        self._last_now = now_f
        return now_f

    def _effective_now_readonly(self, now: float) -> float:
        now_f = self._validate_now(now)
        if self._last_now is not None and now_f < self._last_now:
            return self._last_now
        return now_f

    def _is_expired(self, alert: VoiceAlert, effective_now: float) -> bool:
        return (effective_now - alert.created_at) > self.ttl_seconds

    @staticmethod
    def _validate_alert(alert: VoiceAlert) -> None:
        if (
            isinstance(alert.created_at, bool)
            or not math.isfinite(alert.created_at)
            or alert.created_at < 0.0
        ):
            raise ValueError(f"alert.created_at must be finite and >= 0, got {alert.created_at}")
        if (
            isinstance(alert.cooldown_seconds, bool)
            or not math.isfinite(alert.cooldown_seconds)
            or alert.cooldown_seconds < 0.0
        ):
            raise ValueError(
                f"alert.cooldown_seconds must be finite and >= 0, got {alert.cooldown_seconds}"
            )

    def enqueue(self, alert: VoiceAlert, now: float) -> bool:
        self._validate_now(now)
        self._validate_alert(alert)
        effective_now = self._advance_clock(now)

        if self._is_expired(alert, effective_now):
            return False

        last_ts = self._last_enqueued_by_rule.get(alert.rule_id)
        if last_ts is not None and (effective_now - last_ts) < alert.cooldown_seconds:
            return False

        seq = self._seq
        new_entry = (-int(alert.priority), seq, alert)

        if len(self._heap) >= self.max_size:
            self._heap = [
                entry for entry in self._heap if not self._is_expired(entry[2], effective_now)
            ]
            heapq.heapify(self._heap)

            if len(self._heap) >= self.max_size:
                victim_idx = min(
                    range(len(self._heap)),
                    key=lambda idx: (int(self._heap[idx][2].priority), self._heap[idx][1]),
                )
                victim = self._heap[victim_idx]
                # Reject incoming alert only if it has strictly lower priority than every
                # queued alert; on equal priority, prefer the fresher incoming alert by
                # evicting the oldest same-priority victim.
                if int(alert.priority) < int(victim[2].priority):
                    return False
                self._heap[victim_idx] = new_entry
                heapq.heapify(self._heap)
                self._seq += 1
                self._last_enqueued_by_rule[alert.rule_id] = effective_now
                return True

        self._seq += 1
        heapq.heappush(self._heap, new_entry)
        self._last_enqueued_by_rule[alert.rule_id] = effective_now
        return True

    def pop_next(self, now: float) -> VoiceAlert | None:
        effective_now = self._advance_clock(now)
        while self._heap:
            _, _, alert = heapq.heappop(self._heap)
            if not self._is_expired(alert, effective_now):
                return alert
        return None

    def pending_count(self, now: float | None = None) -> int:
        if now is None:
            return len(self._heap)
        effective_now = self._effective_now_readonly(now)
        return sum(1 for _, _, alert in self._heap if not self._is_expired(alert, effective_now))

    def clear(self) -> None:
        self._heap.clear()

    def rebase_clock(self, now: float) -> None:
        """Shift internal monotonic clock and deadlines backward after a clock snap/backdate."""
        now_f = self._validate_now(now)
        if now_f < 0.0:
            raise ValueError(f"now must be >= 0, got {now}")
        if self._last_now is None or now_f >= self._last_now:
            return

        delta = now_f - self._last_now
        self._last_now = now_f
        self._last_enqueued_by_rule = {
            rule_id: ts + delta for rule_id, ts in self._last_enqueued_by_rule.items()
        }
        if self._heap:
            self._heap = [
                (
                    neg_prio,
                    seq,
                    alert.model_copy(update={"created_at": max(0.0, alert.created_at + delta)}),
                )
                for neg_prio, seq, alert in self._heap
            ]
            heapq.heapify(self._heap)

    def reset(self) -> None:
        self._heap.clear()
        self._last_enqueued_by_rule.clear()
        self._last_now = None
        self._seq = 0
