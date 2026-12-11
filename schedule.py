"""Deterministic 30-day structure — RNG-free, LLM-free.

Code owns the calendar: which act a day belongs to, the narrative purpose
of the day, and a mood hint. The LLM only fills title/location/mood/beat
into these fixed slots, so the story arc's shape (setup -> complications ->
climax -> epilogue) survives whatever model is plugged in.
"""

from dataclasses import dataclass

TOTAL_DAYS = 30


@dataclass
class DaySlot:
    day: int
    act: int
    purpose: str
    mood_hint: str


def _slot(day: int, total: int) -> DaySlot:
    # Act boundaries scale with total, but the defaults are sized for 30.
    act1_end = max(3, round(total * 0.23))          # day 7 of 30
    act2_end = max(act1_end + 1, round(total * 0.77))  # day 23 of 30
    midpoint = total // 2 + 1                       # day 16 of 30

    if day == 1:
        return DaySlot(day, 1, "Opening day — arrival, first impression, the month begins", "anticipation")
    if day <= 3:
        return DaySlot(day, 1, "Settle in — introduce the everyday world and the key person", "curiosity")
    if day <= act1_end:
        return DaySlot(day, 1, "Familiarity deepens; a small complication or question appears", "warmth with unease")
    if day < midpoint:
        return DaySlot(day, 2, "Rising complications — plans wobble, stakes quietly grow", "tension rising")
    if day == midpoint:
        return DaySlot(day, 2, "Midpoint turn — a revelation or decision changes the month's course", "shock / resolve")
    if day <= act2_end:
        return DaySlot(day, 2, "Escalation — consequences of the turn unfold, pressure peaks", "high tension")
    if day < total - 1:
        return DaySlot(day, 3, "Climax approach — everything comes to a head", "confrontation")
    if day == total - 1:
        return DaySlot(day, 3, "Climax — the month's central question is answered in action", "release / cost")
    return DaySlot(day, 3, "Epilogue — the ending, and what the month changed", "quiet resolution")


def design_schedule(total_days: int = TOTAL_DAYS) -> list[DaySlot]:
    """The 30 fixed day slots, in order."""
    if total_days < 3:
        raise ValueError("a story needs at least 3 days")
    return [_slot(d, total_days) for d in range(1, total_days + 1)]


def slots_to_lines(slots: list[DaySlot]) -> str:
    """Prompt-facing rendering of the fixed slots."""
    return "\n".join(
        f"Day {s.day} (Act {s.act}) — purpose: {s.purpose}; mood hint: {s.mood_hint}"
        for s in slots
    )
