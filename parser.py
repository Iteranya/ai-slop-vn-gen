"""Parse each pipeline step's simple format back into dataclasses.

Ported from ai-roguelite's parser.py with Stat/Gate/Random removed:
steps 1-2 speak labeled lines / numbered lists (easy for small models);
step 4 speaks JSON, rebuilt with models.from_dict. Slot fields (id,
turn, act, purpose) are enforced here, so the calendar decided by
schedule.py survives whatever the LLM wrote. The resolved-request
merge (builder output wins field-by-field, human ask is fallback) is
the original's, unchanged.
"""

import json
import re

from models import Event, Persona, StoryRequest, from_dict
from schedule import ScheduleSlot


def _labeled(text: str) -> dict[str, str]:
    """'Name: Aiko' lines -> {'name': 'Aiko'}. Continuation lines append."""
    data: dict[str, str] = {}
    current = None
    for raw in (text or "").splitlines():
        line = raw.strip().lstrip("-*•").strip()
        if not line:
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            current = key.strip().lower()
            data[current] = value.strip()
        elif current:
            data[current] += " " + line
    return data


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")


def extract_persona(result: str) -> Persona:
    f = _labeled(result)
    name = f.get("name") or None
    traits = [t.strip() for t in re.split(r"[,;]", f.get("traits", "")) if t.strip()]
    return Persona(
        id=_slug(name) if name else "",
        name=name,
        appearance=f.get("appearance") or None,
        speech_style=f.get("speech style") or f.get("speech") or None,
        traits=traits or None,
        goal=f.get("goal") or None,
        flaw=f.get("flaw") or None,
        base_prompt=f.get("base prompt") or None,
        short_desc=f.get("short desc") or f.get("description") or None,
    )


def extract_list(result: str) -> list[str]:
    items = []
    for raw in (result or "").splitlines():
        line = raw.strip()
        line = re.sub(r"^\d+\s*[.)\]:-]\s*", "", line)
        line = line.lstrip("-*•").strip()
        if line:
            items.append(line)
    return items


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM response."""
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    start, end = text.index("{"), text.rindex("}") + 1
    return json.loads(text[start:end])


def _fallback_story(ev: Event, slot: ScheduleSlot, persona: Persona) -> list[str]:
    """Last-resort beats when the model omits story. Thin, but the
    narrator always has concrete material to work with."""
    who = persona.name or "The character"
    return [
        ev.desc or f"{ev.name} unfolds.",
        f"Turn purpose: {slot.purpose}. {who} faces this moment head-on.",
    ]


def extract_events(result: str, slots: list[ScheduleSlot],
                   persona: Persona) -> tuple[list[Event], dict]:
    """Events-batch JSON -> ([Event], raw_data).

    One Event per slot, in slot order; id/turn/act/purpose are pinned
    from the slot. The raw data dict is returned too so the generator
    can harvest name/desc and the resolved request from the first batch.
    Matching is by slot id first, then by order (drifted ids don't lose
    content). Every event ships with non-empty story beats.
    """
    data = extract_json(result)
    raw = [from_dict(Event, e) for e in (data.get("events") or []) if isinstance(e, dict)]
    by_id = {e.id: e for e in raw if e.id}

    assigned: dict[int, Event] = {}
    used: set[int] = set()
    for i, slot in enumerate(slots):
        ev = by_id.get(slot.slot_id)
        if ev is not None and id(ev) not in used:
            assigned[i] = ev
            used.add(id(ev))
    for i in range(len(slots)):
        if i not in assigned:
            for ev in raw:
                if id(ev) not in used:
                    assigned[i] = ev
                    used.add(id(ev))
                    break

    events = []
    for i, slot in enumerate(slots):
        ev = assigned.get(i) or Event(id=slot.slot_id, name=slot.slot_id)
        ev.id = slot.slot_id
        ev.turn = slot.turn
        ev.act = slot.act
        ev.purpose = slot.purpose
        if not ev.mood:
            ev.mood = slot.mood_hint
        if not (ev.story and any((b or "").strip() for b in ev.story)):
            ev.story = _fallback_story(ev, slot, persona)
        if not ev.fallback:
            ev.fallback = "\n\n".join(ev.story)
        if not ev.name:
            ev.name = slot.slot_id
        events.append(ev)
    return events, data


def resolve_request(data: dict | None, request: StoryRequest | None) -> StoryRequest | None:
    """The builder AI resolves the human's REQUESTS into story data:
    its output request wins field by field, human ask is the fallback."""
    resolved = from_dict(StoryRequest, data or {})
    if request is not None:
        for f in ("player_role", "character_role", "relationship",
                  "campaign_request", "glossary_request", "premise", "ending_hint"):
            if not getattr(resolved, f):
                setattr(resolved, f, getattr(request, f))
        if not resolved.worldbuilding:
            resolved.worldbuilding = request.worldbuilding
    if not (resolved.player_role or resolved.character_role or resolved.relationship
            or resolved.campaign_request or resolved.worldbuilding):
        return request
    return resolved
