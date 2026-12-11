"""Domain models — ai-roguelite's, minus Stat.

Kept from the original: Persona (character facts), WorldTerm / StoryRequest
(the human's brief to the builder + the builder's resolved glossary),
Event (story beats on a turn). Removed: Stat, StatCheck, Condition —
there is nothing to train and no gate to pass in a linear story.
A Story is the VN container: persona + request + one Event per turn.
"""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Union, get_args, get_origin, get_type_hints

# Story length bounds — a parameter everywhere, never assumed.
DEFAULT_TOTAL_TURNS = 30
MIN_TURNS = 3
MAX_TURNS = 365


@dataclass
class Persona:
    """Character facts, extracted from card text (generation step 1)."""
    id: str = ""
    name: str | None = None
    nickname: str = ""
    short_desc: str | None = None
    long_desc: str | None = None
    base_prompt: str | None = None
    appearance: str | None = None
    speech_style: str | None = None
    traits: list[str] | None = None
    goal: str | None = None
    flaw: str | None = None
    full_picture: str | None = None


@dataclass
class Event:
    """One day's beat. In this version there is exactly one per turn."""
    id: str = ""
    name: str = ""
    desc: str = ""
    story: list[str] | None = None
    turn: int | None = None
    purpose: str = ""
    act: int = 1
    location: str = ""
    mood: str = ""
    fallback: str = ""


@dataclass
class WorldTerm:
    term: str = ""
    definition: str = ""


@dataclass
class StoryRequest:
    """HUMAN -> BUILDER input, resolved by the builder AI into the data
    the story/narrator consumes (same mechanism as ai-roguelite's
    CampaignRequest)."""
    player_role: str = ""
    character_role: str = ""
    relationship: str = ""
    campaign_request: str = ""
    glossary_request: str = ""
    worldbuilding: list[WorldTerm] | None = None
    premise: str = ""       # shorthand folded into campaign_request when brief empty
    ending_hint: str = ""   # shorthand, same


@dataclass
class Story:
    id: str = ""
    name: str = ""
    desc: str = ""
    persona: Persona | None = None
    events: list[Event] | None = None
    request: StoryRequest | None = None
    total_turns: int = DEFAULT_TOTAL_TURNS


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
