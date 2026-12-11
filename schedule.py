"""Deterministic schedule — one Event slot per turn, for any total length.

Adapted from ai-roguelite's schedule.py with the RPG removed: no gates,
no thresholds, no random pool, no stat roles. What survives is the core
idea — code owns the calendar. The run is split into 3 acts; every turn
gets exactly one slot with a fixed narrative purpose and mood hint; the
LLM fills title/location/mood/beats into those slots later.

Same total_turns -> same schedule. The length is a parameter: ask for
7 turns, 30 turns, or 60 and the shape (opening / settle / rise /
midpoint turn / escalation / climax / epilogue) scales with it.
"""

from dataclasses import dataclass

DEFAULT_TOTAL_TURNS = 30
MIN_TURNS = 3
MAX_TURNS = 365


@dataclass
class ScheduleSlot:
    """One fixed turn in the story calendar, waiting for its Event."""
    kind: str = "Event"
    slot_id: str = ""
    turn: int | None = None
    act: int = 1
    purpose: str = ""
    mood_hint: str = ""


def _purpose(turn: int, total: int) -> tuple[int, str, str]:
    act1_end = max(2, round(total * 0.23))
    act2_end = max(act1_end + 1, round(total * 0.77))
    midpoint = total // 2 + 1
    if turn == 1:
        return 1, "Opening turn — arrival, first impression, the story begins", "anticipation"
    if turn == total:
        return 3, "Final turn — epilogue: resolve the arc and land the ending", "quiet resolution"
    if turn == total - 1 and total >= 5:
        return 3, "Climax — the story's central question is answered in action", "release / cost"
    if turn <= min(3, act1_end):
        return 1, "Settle in — introduce the everyday world and the key person", "curiosity"
    if turn <= act1_end:
        return 1, "Familiarity deepens; a small complication or question appears", "warmth with unease"
    if turn < midpoint:
        return 2, "Rising complications — plans wobble, stakes quietly grow", "tension rising"
    if turn == midpoint:
        return 2, "Midpoint turn — a revelation or decision changes the story's course", "shock / resolve"
    if turn <= act2_end:
        return 2, "Escalation — consequences of the turn unfold, pressure peaks", "high tension"
    return 3, "Climax approach — everything comes to a head", "confrontation"


def design_schedule(total_turns: int = DEFAULT_TOTAL_TURNS) -> list[ScheduleSlot]:
    """One Event slot per turn, in order. e.g. design_schedule(12) -> 12 slots."""
    if not (MIN_TURNS <= total_turns <= MAX_TURNS):
        raise ValueError(f"total_turns must be {MIN_TURNS}..{MAX_TURNS}, got {total_turns}")
    slots = []
    for turn in range(1, total_turns + 1):
        act, purpose, mood = _purpose(turn, total_turns)
        slots.append(ScheduleSlot(kind="Event", slot_id=f"event_{turn:02d}",
                                  turn=turn, act=act, purpose=purpose, mood_hint=mood))
    return slots


def schedule_to_lines(slots: list[ScheduleSlot]) -> list[str]:
    return [
        f"Turn {s.turn} | Event | {s.purpose} | mood: {s.mood_hint} | {s.slot_id}"
        for s in slots
    ]
