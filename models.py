"""Domain models for a 30-day linear story.

Story  -> premise + ending + Character + request + list[DayScene] (len 30)
DayScene is one day: fixed slot (day/act/purpose from schedule.py) plus the
AI-filled title/location/mood/beat and a fallback prose used when live
narration is off or fails.
"""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Union, get_args, get_origin, get_type_hints


@dataclass
class Character:
    id: str = ""
    name: str = ""
    description: str = ""       # who they are (from the source card/text)
    personality: str = ""
    speech_style: str = ""
    appearance: str = ""
    traits: list[str] = field(default_factory=list)
    goal: str = ""
    flaw: str = ""


@dataclass
class DayScene:
    day: int = 0                # 1..30, pinned by schedule.py
    act: int = 1                # 1..3, pinned by schedule.py
    purpose: str = ""           # narrative job of this day, pinned by schedule.py
    title: str = ""
    location: str = ""
    mood: str = ""
    beat: str = ""              # one-sentence plot beat the narrator must honour
    fallback: str = ""          # prose shown when narration is off/fails


@dataclass
class StoryRequest:
    genre: str = ""
    tone: str = ""
    premise: str = ""           # human-supplied: what this month is about
    ending_hint: str = ""       # optional: how it should end
    user_notes: str = ""        # optional free-text musts/don'ts


@dataclass
class Story:
    id: str = ""
    title: str = ""
    premise: str = ""           # AI-resolved premise (built from the request)
    ending: str = ""            # AI-resolved ending, honoured on day 30
    character: Character | None = None
    request: StoryRequest | None = None
    days: list[DayScene] = field(default_factory=list)


# ---------------------------------------------------------------------------
# dict -> dataclass (used for story JSON files and /narrate payloads)
# ---------------------------------------------------------------------------

def from_dict(cls, data):
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__} expects a dict, got {type(data).__name__}")
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            kwargs[f.name] = _value(hints.get(f.name), data[f.name])
    return cls(**kwargs)


def _value(tp, value):
    if value is None or tp is None:
        return value
    origin = get_origin(tp)
    if origin is Union:
        non_none = [a for a in get_args(tp) if a is not type(None)]
        return _value(non_none[0], value) if non_none else value
    if origin is list:
        inner = get_args(tp)[0] if get_args(tp) else None
        return [_value(inner, v) for v in value]
    if origin is dict:
        args = get_args(tp)
        val_t = args[1] if len(args) == 2 else None
        return {k: _value(val_t, v) for k, v in value.items()}
    if isinstance(tp, type) and is_dataclass(tp):
        return from_dict(tp, value)
    return value


def story_from_dict(data) -> Story:
    return from_dict(Story, data)
