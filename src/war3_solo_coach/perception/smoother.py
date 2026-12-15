from __future__ import annotations

from collections import Counter, deque
import statistics
from typing import TypeVar

from war3_solo_coach.state.models import GameState

T = TypeVar("T")

_NUMERIC_FIELDS: tuple[str, ...] = ("gold", "lumber", "food_used", "food_max")
_CATEGORICAL_FIELDS: tuple[str, ...] = ("in_game", "upkeep", "activity", "idle_worker")


def _majority_vote(values: list[T]) -> T:
    counts = Counter(values)
    max_count = max(counts.values())
    for value in reversed(values):
        if counts[value] == max_count:
            return value
    return values[-1]


class StateSmoother:
    """Sliding-window anti-flicker smoother for GameState streams."""

    def __init__(self, window: int = 3) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = window
        self._history: deque[GameState] = deque(maxlen=window)
        self._last_valid_numeric: dict[str, int] = {}

    def reset(self) -> None:
        self._history.clear()
        self._last_valid_numeric.clear()

    def update(self, state: GameState) -> GameState:
        self._history.append(state)

        updates: dict[str, object] = {}

        for field_name in _NUMERIC_FIELDS:
            valid_vals = [
                val
                for item in self._history
                if (val := getattr(item, field_name)) is not None
            ]
            if valid_vals:
                smoothed = int(round(statistics.median(valid_vals)))
                self._last_valid_numeric[field_name] = smoothed
                updates[field_name] = smoothed
            elif field_name in self._last_valid_numeric:
                updates[field_name] = self._last_valid_numeric[field_name]
            else:
                updates[field_name] = None

        for field_name in _CATEGORICAL_FIELDS:
            values = [getattr(item, field_name) for item in self._history]
            updates[field_name] = _majority_vote(values)

        return state.model_copy(update=updates)
