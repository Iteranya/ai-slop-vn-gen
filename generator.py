"""Fractal scene-tree engine — prompts.py stages 1-2, no rendering.

    Stage 1 (world & sandboxed cast):
      01_world -> world kernel + tone_compass
      02_glossary, 03_roles            (expand the kernel)
      04_cast_roster -> 4 people (seed-named cast pinned first)
      05_character_sandbox             (one isolated call per cast member)

    Stage 2 (fractal decomposition, telegraphic cue sheets):
      06_acts    seed -> exactly N act summaries (strict partition)
      07_beats   act -> beats_per_act Objective/Friction/Shift cards
      08_events  beat -> events_per_beat WHERE/ACTION/COUNTERPLAY/CONSEQUENCE
      09_scenes  event -> scenes_per_event FOCUS/DYNAMIC/TURN/END STATE cards

Each call expands ONE node into its children; previous siblings are
quoted back as DO-NOT-REPEAT context. Pacing is computed in code
(get_phase), never left to the model. Leaf count = product of the
BranchConfig factors. Stage 3 (10_image_prompt / 11_prose) is NOT run:
this engine stops at cue sheets.

generate_story() is a compatibility adapter: it flattens the tree's
leaves into the older Story/Event shape serve.py and the terminal
reader already play back (stored beats as fallback prose).
"""

import inspect
import json

from models import (
    ActNode, BeatNode, BranchConfig, CastMember, Event, EventNode,
    Persona, SceneNode, SceneTree, Story, StoryRequest, WorldSpec,
)
from parser import extract_json_object, parse_cue_sheet
from prompts import fill


class GenerationError(RuntimeError):
    def __init__(self, step: str, detail: str = ""):
        self.step = step
        super().__init__(f"{step}: {detail}" if detail else step)


def get_phase(act_idx: int, total_acts: int, beat_idx: int = 0, total_beats: int = 1) -> str:
    """Code-computed pacing directive for a node (see prompts.py design)."""
    if act_idx == 1 and total_acts > 1:
        return "SETUP & CATALYST: Establish dynamics and spark the central conflict. Do NOT resolve it yet."
    elif act_idx < total_acts:
        return "ESCALATION & COMPLICATION: Stakes rise and plans hit real friction. Avoid easy compromises."
    else:
        if beat_idx == total_beats:
            return "RESOLUTION & EARNED PAYOFF: Deliver the decisive emotional conclusion matching the Tone Compass. Show the aftermath."
        return "CLIMAX: Force opposing forces into their decisive turning point."


def act_ranges(total_turns: int) -> list[tuple[int, int, int]]:
    """Legacy helper kept for callers that still think in totals:
    split turns into 3 contiguous act ranges."""
    from models import MAX_TURNS, MIN_TURNS
    if not (MIN_TURNS <= total_turns <= MAX_TURNS):
        raise ValueError(f"total_turns must be {MIN_TURNS}..{MAX_TURNS}, got {total_turns}")
    base, extra = divmod(total_turns, 3)
    ranges, start = [], 1
    for act in (1, 2, 3):
        end = start + base + (1 if act <= extra else 0) - 1
        ranges.append((act, start, end))
        start = end + 1
    return ranges


def _snippet(text: str) -> str:
    t = (text or "").strip()
    return repr(t[:400]) + ("…" if len(t) > 400 else "")


def _complete(llm, prompt: str, on_chunk=None, on_reasoning=None) -> str:
    try:
        complete = getattr(llm, "complete", None)
        if callable(complete):
            params = inspect.signature(complete).parameters
            kwargs = {}
            if "on_chunk" in params:
                kwargs["on_chunk"] = on_chunk
            if "on_reasoning" in params:
                kwargs["on_reasoning"] = on_reasoning
            return complete(prompt, **kwargs)
        if callable(llm):
            return llm(prompt)
    except GenerationError:
        raise
    except Exception as e:
        raise GenerationError("llm call", f"{type(e).__name__}: {e}") from e
    raise GenerationError("llm call", f"unsupported llm object: {type(llm).__name__}")


def _query(step: str, prompt_key: str, variables: dict, llm, validate,
           on_chunk=None, on_thinking=None):
    """One structured call: fill -> complete -> tolerant JSON -> validate.

    Retries once with a correction note (tiny models drift format),
    then raises GenerationError naming the step with a reply snippet.
    """
    prompt = fill(prompt_key, **variables)
    last_err = None
    for attempt in range(2):
        try:
            text = _complete(llm, prompt, on_chunk=on_chunk, on_reasoning=on_thinking)
        except GenerationError as e:
            raise GenerationError(step, str(e)) from e
        try:
            return validate(extract_json_object(text)), text
        except Exception as e:  # JSON broken or shape wrong -> one corrected retry
            last_err = e
            prompt = (fill(prompt_key, **variables) +
                      "\n\nIMPORTANT: the previous reply was not usable "
                      f"({type(e).__name__}: {e}). Reply with ONLY valid JSON matching "
                      "the requested schema — no markdown, no commentary.")
    raise GenerationError(step, f"reply did not parse after retry ({last_err}); "
                                f"reply begins {_snippet(text)}")


def _field(data: dict, key: str) -> str:
    v = data.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"missing/empty {key!r}")
    return v.strip()


def _list_field(data: dict, key: str, expected: int | None = None) -> list:
    v = data.get(key)
    if not isinstance(v, list) or not v:
        raise ValueError(f"missing/empty list {key!r}")
    if expected is not None and len(v) != expected:
        raise ValueError(f"{key!r} has {len(v)} items, expected exactly {expected}")
    return v


def generate_scene_tree(seed: str, llm, premise: str = "", title: str = "",
                        config: BranchConfig | None = None, tone_override: str = "",
                        on_step=None, on_chunk=None, on_thinking=None) -> SceneTree:
    """Seed text (+ optional premise) -> fractal SceneTree of cue sheets.

    No prose rendering, no image prompts (prompts 10/11 are stage 3).
    """
    cfg = config or BranchConfig()
    for name, val in (("acts", cfg.acts), ("beats_per_act", cfg.beats_per_act),
                      ("events_per_beat", cfg.events_per_beat), ("scenes_per_event", cfg.scenes_per_event)):
        if not (1 <= int(val) <= 12):
            raise ValueError(f"branch factor {name} must be 1..12, got {val}")
    premise = (premise or "").strip() or (seed or "").strip()
    if not premise:
        raise GenerationError("01_world", "premise/seed is empty")

    def step(label):
        if on_step:
            on_step(label)

    def q(step_name, key, variables, validate):
        step(step_name)
        value, _text = _query(step_name, key, variables, llm, validate,
                              on_chunk=on_chunk, on_thinking=on_thinking)
        return value

    # --- Stage 1: world kernel, tone, glossary, roles ---------------------
    world_data = q("01_world", "01_world", {"premise": premise},
                   lambda d: (_field(d, "world_details"), _field(d, "tone_compass")))
    world_details, tone_compass = world_data
    tone = (tone_override or "").strip() or tone_compass or "Balanced dramatic storytelling."
    world = WorldSpec(world_details=world_details, tone_compass=tone)
    world.glossary_details = q("02_glossary", "02_glossary",
                               {"seed": seed, "tone": tone, "world_kernel": world_details},
                               lambda d: _field(d, "glossary_details"))
    world.roles_details = q("03_roles", "03_roles",
                            {"seed": seed, "tone": tone, "world_kernel": world_details},
                            lambda d: _field(d, "roles_details"))

    # --- Stage 1: cast roster + isolated sandbox per member ----------------
    def _cast_validate(d):
        raw = _list_field(d, "cast")
        cast = []
        for i, item in enumerate(raw, 1):
            if not isinstance(item, dict):
                raise ValueError("cast entry is not an object")
            cid = str(item.get("char_id") or f"CHAR_{i:02d}").strip()
            cast.append(CastMember(
                char_id=cid,
                name=str(item.get("name") or "").strip(),
                roster_details=str(item.get("roster_details") or "").strip(),
            ))
        return cast

    cast = q("04_cast_roster", "04_cast_roster",
             {"seed": seed, "tone": tone, "world_kernel": world_details,
              "roles": world.roles_details}, _cast_validate)
    for member in cast:
        single = f"{member.char_id} {member.name}: {member.roster_details}".strip()
        details = q("05_character_sandbox", "05_character_sandbox",
                    {"seed": seed, "tone": tone, "world_kernel": world_details,
                     "single_cast_entry": single},
                    lambda d: _field(d, "character_details"))
        member.character_details = details
    protagonist = cast[0]
    protagonist_card = (f"{protagonist.char_id} {protagonist.name}: "
                        f"{protagonist.character_details or protagonist.roster_details}").strip()
    all_char_ids = ", ".join(m.char_id for m in cast)

    # --- Stage 2: acts ------------------------------------------------------
    act_summaries = q("06_acts", "06_acts",
                      {"seed": premise, "tone": tone, "world_kernel": world_details,
                       "protagonist_card": protagonist_card, "branch_acts": cfg.acts},
                      lambda d: [str(s).strip() for s in _list_field(d, "acts", cfg.acts)])

    acts: list[ActNode] = []
    previous_beats: list[str] = []
    previous_events: list[str] = []
    previous_scenes: list[str] = []
    leaf = 0
    for act_idx, summary in enumerate(act_summaries, 1):
        act_phase = get_phase(act_idx, cfg.acts, beat_idx=0, total_beats=cfg.beats_per_act)
        beat_texts = q("07_beats", "07_beats",
                       {"tone": tone, "narrative_phase": act_phase, "act_data": summary,
                        "previous_beats": "\n\n".join(previous_beats) or "(none yet)",
                        "branch_beats": cfg.beats_per_act},
                       lambda d: [str(s).strip() for s in _list_field(d, "beats", cfg.beats_per_act)])
        act_node = ActNode(act_idx=act_idx, summary=summary)
        for beat_idx, beat_text in enumerate(beat_texts, 1):
            phase = get_phase(act_idx, cfg.acts, beat_idx=beat_idx, total_beats=cfg.beats_per_act)
            beat_node = BeatNode(
                beat_id=f"beat_{act_idx:02d}_{beat_idx:02d}", act_idx=act_idx, beat_idx=beat_idx,
                phase=phase, beat_details=beat_text,
                cue=parse_cue_sheet(beat_text, ["OBJECTIVE", "FRICTION", "SHIFT"]))
            event_texts = q("08_events", "08_events",
                            {"tone": tone, "narrative_phase": phase, "beat_data": beat_text,
                             "previous_events": "\n\n".join(previous_events) or "(none yet)",
                             "branch_events": cfg.events_per_beat},
                            lambda d: [str(s).strip() for s in _list_field(d, "events", cfg.events_per_beat)])
            for event_idx, event_text in enumerate(event_texts, 1):
                event_node = EventNode(
                    event_id=f"event_{act_idx:02d}_{beat_idx:02d}_{event_idx:02d}",
                    act_idx=act_idx, beat_idx=beat_idx, event_idx=event_idx,
                    phase=phase, event_details=event_text,
                    cue=parse_cue_sheet(event_text, ["WHERE", "ACTION", "COUNTERPLAY", "CONSEQUENCE"]))
                scene_objs = q("09_scenes", "09_scenes",
                               {"tone": tone, "narrative_phase": phase,
                                "all_char_ids": all_char_ids, "event_data": event_text,
                                "previous_scenes": "\n\n".join(previous_scenes) or "(none yet)",
                                "branch_scenes": cfg.scenes_per_event},
                               lambda d: _list_field(d, "scenes", cfg.scenes_per_event))
                for scene_idx, sobj in enumerate(scene_objs, 1):
                    if not isinstance(sobj, dict):
                        raise ValueError("scene entry is not an object")
                    leaf += 1
                    details = str(sobj.get("scene_details") or "").strip()
                    present = [str(c) for c in (sobj.get("present_characters") or [])]
                    present = [c for c in present if c in {m.char_id for m in cast}] \
                        or ([cast[0].char_id] if cast else [])
                    event_node.scenes.append(SceneNode(
                        scene_id=f"scene_{act_idx:02d}_{beat_idx:02d}_{event_idx:02d}_{scene_idx:02d}",
                        leaf_index=leaf, act_idx=act_idx, beat_idx=beat_idx,
                        event_idx=event_idx, scene_idx=scene_idx, phase=phase,
                        scene_details=details,
                        cue=parse_cue_sheet(details, ["FOCUS", "DYNAMIC", "TURN", "END STATE"]),
                        present_characters=present))
                    previous_scenes.append(details)
                beat_node.events.append(event_node)
                previous_events.append(event_text)
            act_node.beats.append(beat_node)
            previous_beats.append(beat_text)
        acts.append(act_node)

    return SceneTree(
        title=(title or "").strip(),
        premise=premise,
        seed=seed,
        world=world,
        cast=cast,
        acts=acts,
        branches=cfg,
    )


def generate_story(character_text: str, llm, request: StoryRequest | None = None,
                   title: str = "", total_turns: int | None = None,
                   config: BranchConfig | None = None, premise: str = "",
                   on_step=None, on_chunk=None, on_thinking=None) -> Story:
    """Compatibility adapter: fractal tree flattened into the older
    Story/Event shape (one playable Event per leaf scene, stored beats
    as fallback prose). Kept so serve.py / the terminal reader work."""
    cfg = config or BranchConfig()
    premise_text = (premise or (request.premise if request else "") or
                    (request.campaign_request if request else "") or character_text)
    tree = generate_scene_tree(
        seed=character_text, llm=llm, premise=premise_text,
        title=title, config=cfg,
        on_step=on_step, on_chunk=on_chunk, on_thinking=on_thinking)
    events: list[Event] = []
    for act in tree.acts:
        for beat in act.beats:
            for ev in beat.events:
                for scene in ev.scenes:
                    story_beats = [b for b in (
                        beat.cue.get("SHIFT", ""), ev.cue.get("ACTION", ""),
                        ev.cue.get("CONSEQUENCE", ""), scene.cue.get("TURN", "")) if b]
                    name = (ev.cue.get("ACTION", "") or scene.cue.get("FOCUS", "") or
                            f"Scene {scene.leaf_index}")[:64]
                    events.append(Event(
                        id=f"event_{scene.leaf_index:02d}", name=name,
                        desc=ev.cue.get("ACTION", ""),
                        story=story_beats or [ev.event_details],
                        turn=scene.leaf_index, purpose=scene.phase, act=scene.act_idx,
                        location=ev.cue.get("WHERE", ""), mood=scene.cue.get("TURN", "")[:40],
                        fallback="\n\n".join(story_beats) or ev.event_details))
    proto = tree.cast[0] if tree.cast else CastMember()
    return Story(
        name=(title or tree.title or proto.name or "Untitled").strip(),
        desc=tree.premise,
        persona=Persona(name=proto.name or None, short_desc=proto.character_details or None,
                        goal=None, flaw=None),
        events=events,
        request=request,
        total_turns=len(events),
    )


def clean_narration(text: str, fallback: str = "") -> str:
    """Strip code fences / markdown headings the model may wrap prose in."""
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`").strip()
    lines = [ln for ln in t.splitlines() if not ln.lstrip().startswith("#")]
    cleaned = "\n".join(lines).strip()
    return cleaned or (fallback or "").strip()
