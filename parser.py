"""Parsers for the cumulative chain's simple formats.

Steps speak labeled lines and pipe lines (easy for tiny models); there is
no JSON anywhere in generation. Code stamps turn order/ids on the parsed
event lines and fills any missing turn from the act summary, so coverage
is exact no matter what the model returned.
"""

import re

from models import Event, Persona, StoryRequest, WorldTerm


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


def extract_premise(result: str) -> dict[str, str]:
    f = _labeled(result)
    return {"title": f.get("title", ""), "premise": f.get("premise", "")}


def extract_act_summaries(result: str) -> list[str]:
    """'ACT 1:' blocks -> [act1, act2, act3] (only the acts actually present)."""
    acts: dict[int, list[str]] = {}
    current = None
    for raw in (result or "").splitlines():
        line = raw.strip()
        m = re.match(r"act\s*(\d+)\s*:?\s*(.*)$", line, re.I)
        if m:
            current = int(m.group(1))
            acts[current] = []
            if m.group(2).strip():
                acts[current].append(m.group(2).strip())
            continue
        if current is not None and line:
            acts[current].append(line.lstrip("-*•").strip())
    return [" ".join(acts[n]).strip() for n in sorted(acts) if " ".join(acts[n]).strip()]


def parse_resolved_request(result: str, request: StoryRequest | None) -> StoryRequest | None:
    """Resolve-step reply (labeled lines + WORLD TERM blocks) merged over
    the human request: builder output wins field-by-field, human ask is
    the fallback, authored glossary wins over pre-supplied terms."""
    f = _labeled(result)
    terms: list[WorldTerm] = []
    current: dict[str, str] = {}
    for raw in (result or "").splitlines():
        line = raw.strip()
        m = re.match(r"(world term|term|definition)\s*:\s*(.*)$", line, re.I)
        if not m:
            continue
        key, value = m.group(1).lower(), m.group(2).strip()
        if key in ("world term", "term"):
            if current.get("term"):
                terms.append(WorldTerm(term=current["term"], definition=current.get("definition", "")))
            current = {"term": value}
        elif current is not None:
            current["definition"] = value
    if current.get("term"):
        terms.append(WorldTerm(term=current["term"], definition=current.get("definition", "")))

    resolved = StoryRequest(
        player_role=f.get("player role", ""),
        character_role=f.get("character role", ""),
        relationship=f.get("relationship", ""),
        campaign_request=f.get("campaign request", ""),
        glossary_request=f.get("glossary request", ""),
        worldbuilding=terms or None,
    )
    if request is not None:
        for fld in ("player_role", "character_role", "relationship",
                    "campaign_request", "glossary_request"):
            if not getattr(resolved, fld):
                setattr(resolved, fld, getattr(request, fld))
        if not resolved.worldbuilding:
            resolved.worldbuilding = request.worldbuilding
        resolved.premise = request.premise
        resolved.ending_hint = request.ending_hint
    if not (resolved.player_role or resolved.character_role or resolved.relationship
            or resolved.campaign_request or resolved.worldbuilding):
        return request
    return resolved


_TURN_LINE = re.compile(r"^\s*(?:turn\s*)?(\d+)\s*(?:[|:.\-—–]\s*)(.+)$", re.I)


def _event_from_parts(turn: int, act: int, act_summary: str, parts: list[str]) -> Event:
    name = parts[0].strip() if parts else ""
    location = parts[1].strip() if len(parts) > 1 else ""
    mood = parts[2].strip() if len(parts) > 2 else ""
    desc = " | ".join(p.strip() for p in parts[3:]) if len(parts) > 3 else ""
    if not desc and name:
        desc = name
    if not name:
        name = f"Turn {turn}"
    return Event(
        id=f"event_{turn:02d}", name=name, desc=desc,
        story=[desc] if desc else [act_summary],
        turn=turn, purpose=f"Act {act}", act=act,
        location=location, mood=mood,
        fallback=desc or act_summary,
    )


def parse_event_list(result: str, expected_turns: list[int], act: int,
                     act_summary: str) -> tuple[list[Event], list[int]]:
    """One act's event-list reply -> ([Event] for every expected turn, missing).

    Lines look like: 'Turn 4 | Name | Place | mood | what happens'.
    Turn numbers are matched by label when present, else by order.
    Missing turns get a fallback event built from the act summary —
    the generator retries once before accepting fallbacks.
    """
    by_turn: dict[int, list[str]] = {}
    unlabelled: list[list[str]] = []
    for line in (result or "").splitlines():
        m = _TURN_LINE.match(line.strip())
        if not m:
            continue
        turn = int(m.group(1))
        parts = [p.strip() for p in m.group(2).split("|")]
        if turn in expected_turns and turn not in by_turn:
            by_turn[turn] = parts
        else:
            unlabelled.append(parts)

    events: list[Event] = []
    missing: list[int] = []
    fill = iter(unlabelled)
    for turn in expected_turns:
        parts = by_turn.get(turn)
        if parts is None:
            parts = next(fill, None)
        if parts:
            events.append(_event_from_parts(turn, act, act_summary, parts))
        else:
            missing.append(turn)
            events.append(Event(
                id=f"event_{turn:02d}", name=f"Turn {turn}",
                desc=act_summary, story=[act_summary] if act_summary else [f"Turn {turn}."],
                turn=turn, purpose=f"Act {act}", act=act, mood="",
                fallback=act_summary,
            ))
    return events, missing


# ---------------------------------------------------------------------------
# Fractal-engine helpers: tolerant JSON extraction + cue-sheet parsing
# ---------------------------------------------------------------------------

import json as _json


def extract_json_object(text: str) -> dict:
    """First JSON object in a reply, fences tolerated. Raises ValueError."""
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines)
    start, end = t.index("{"), t.rindex("}") + 1
    data = _json.loads(t[start:end])
    if not isinstance(data, dict):
        raise ValueError("top-level JSON is not an object")
    return data


def parse_cue_sheet(text: str, labels: list[str]) -> dict[str, str]:
    """'- OBJECTIVE: ...' blocks -> {LABEL: value}. Continuations append."""
    out: dict[str, str] = {}
    current = None
    label_alt = "|".join(re.escape(x) for x in labels)
    for raw in (text or "").splitlines():
        line = raw.strip()
        m = re.match(rf"[-*•]?\s*({label_alt})\s*:\s*(.*)$", line, re.I)
        if m:
            current = m.group(1).upper()
            out[current] = m.group(2).strip()
        elif current and line:
            out[current] = (out[current] + " " + line).strip()
    return out


parse_labeled = _labeled


def plain_text_field(text: str) -> str:
    """Single-field plain-text reply: strip fences, reject empty."""
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    if not t:
        raise ValueError("empty plain-text reply")
    return t


def extract_numbered_list(text: str) -> list[str]:
    items = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        line = re.sub(r"^\d+\s*[.)\]:-]\s*", "", line)
        line = line.lstrip("-*•").strip()
        if line:
            items.append(line)
    return items


def split_blocks(text: str) -> list[str]:
    """Blank-line-separated blocks (cue cards), stripped, non-empty."""
    return [b.strip() for b in re.split(r"\n\s*\n", (text or "").strip()) if b.strip()]


def parse_cast_blocks(text: str) -> list[dict]:
    """04_cast_roster reply -> [{char_id, name, roster_details}].

    Block shape:
        CHAR_01
        Name: ...
        Details: ...
    IDs fall back to positional CHAR_NN when the label line is missing.
    """
    cast = []
    for i, block in enumerate(split_blocks(text), 1):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        m = re.match(r"(CHAR_\d+)\s*:?\s*(.*)$", lines[0], re.I)
        cid = m.group(1).upper() if m else f"CHAR_{i:02d}"
        rest = lines[1:] if m else lines
        if m and m.group(2).strip():
            rest = [m.group(2).strip()] + rest
        f = _labeled("\n".join(rest))
        details = f.get("details") or f.get("roster_details") or " ".join(rest)
        cast.append({"char_id": cid, "name": f.get("name", ""),
                     "roster_details": details})
    if not cast:
        raise ValueError("no cast blocks parsed")
    return cast


def parse_scene_blocks(text: str, valid_ids: set[str]) -> list[dict]:
    """09_scenes reply -> [{scene_details, present_characters}].

    Block shape: first line 'CHARACTERS: CHAR_01, CHAR_03', then cue lines.
    """
    scenes = []
    for block in split_blocks(text):
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        present: list[str] = []
        cue_lines = lines
        m = re.match(r"characters?\s*:\s*(.*)$", lines[0], re.I)
        if m:
            present = [c.upper() for c in re.findall(r"CHAR_\d+", m.group(1), re.I)]
            present = [c for c in present if c in valid_ids]
            cue_lines = lines[1:]
        scenes.append({"scene_details": "\n".join(cue_lines).strip(),
                       "present_characters": present})
    if not scenes:
        raise ValueError("no scene blocks parsed")
    return scenes
