"""Parsers that turn loose LLM replies into strict Story objects.

Philosophy copied from ai-roguelite, minus the RPG: the schedule pins the
structure (one scene per day, correct act/purpose), the parser enforces it
after the fact, and anything the model failed to produce gets a sane
fallback instead of killing the build.
"""

import json
import re

from models import Character, DayScene
from schedule import DaySlot


def parse_labeled(text: str) -> dict[str, str]:
    """'KEY: value' lines -> {KEY.lower(): value}. Last value wins."""
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        m = re.match(r"\s*([A-Za-z ]{1,30}):\s*(.+?)\s*$", line)
        if m:
            out[m.group(1).strip().lower()] = m.group(2).strip()
    return out


def extract_character(text: str) -> Character:
    d = parse_labeled(text)
    traits = [t.strip() for t in re.split(r"[,;]", d.get("traits", "")) if t.strip()]
    return Character(
        name=d.get("name", "Unnamed") or "Unnamed",
        description=d.get("description", ""),
        personality=d.get("personality", ""),
        speech_style=d.get("speech", d.get("speech style", "")),
        appearance=d.get("appearance", ""),
        traits=traits,
        goal=d.get("goal", ""),
        flaw=d.get("flaw", ""),
    )


def extract_premise(text: str) -> dict[str, str]:
    """Labeled premise reply -> {title, premise, ending, genre, tone}."""
    d = parse_labeled(text)
    return {
        "title": d.get("title", ""),
        "premise": d.get("premise", ""),
        "ending": d.get("ending", ""),
        "genre": d.get("genre", ""),
        "tone": d.get("tone", ""),
    }


_DAY_LINE = re.compile(r"^\s*(?:day\s*)?(\d+)\s*(?:[|:.\-—–]\s*)(.+)$", re.I)


def _fallback_text(beat: str) -> str:
    return beat.strip()


def _scene_from_parts(slot: DaySlot, parts: list[str]) -> DayScene:
    title = parts[0].strip() if parts else ""
    location = parts[1].strip() if len(parts) > 1 else ""
    mood = parts[2].strip() if len(parts) > 2 else ""
    beat = " | ".join(p.strip() for p in parts[3:]) if len(parts) > 3 else ""
    if not beat and title:
        beat = title
    if not title:
        title = f"Day {slot.day}"
    return DayScene(
        day=slot.day, act=slot.act, purpose=slot.purpose,
        title=title, location=location, mood=mood or slot.mood_hint,
        beat=beat, fallback=_fallback_text(beat),
    )


def _missing_scene(slot: DaySlot) -> DayScene:
    beat = f"{slot.purpose}."
    return DayScene(
        day=slot.day, act=slot.act, purpose=slot.purpose,
        title=f"Day {slot.day} — {slot.purpose.split('—')[0].strip()}",
        location="", mood=slot.mood_hint, beat=beat, fallback=beat,
    )


def _parse_json_days(text: str) -> dict[int, list[str]] | None:
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except (ValueError, TypeError):
        return None
    if not isinstance(data, list):
        return None
    out: dict[int, list[str]] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            day = int(item.get("day"))
        except (TypeError, ValueError):
            continue
        out[day] = [
            str(item.get("title") or ""),
            str(item.get("location") or ""),
            str(item.get("mood") or ""),
            str(item.get("beat") or item.get("desc") or ""),
        ]
    return out or None


def parse_days(text: str, slots: list[DaySlot]) -> list[DayScene]:
    """Parse one batch reply into exactly one DayScene per slot, in slot order.

    Accepts pipe lines ('Day 4 | Title | Loc | Mood | beat') or a JSON array.
    Days outside the requested slice, duplicates, and junk lines are dropped;
    missing days get a schedule-derived fallback scene.
    """
    by_day: dict[int, list[str]] = _parse_json_days(text or "") or {}
    if not by_day:
        for line in (text or "").splitlines():
            m = _DAY_LINE.match(line)
            if not m:
                continue
            day = int(m.group(1))
            rest = m.group(2)
            parts = [p.strip() for p in rest.split("|")]
            if day not in by_day:  # first wins; later dupes are model noise
                by_day[day] = parts

    scenes = []
    for slot in slots:
        parts = by_day.get(slot.day)
        scenes.append(_scene_from_parts(slot, parts) if parts else _missing_scene(slot))
    return scenes
