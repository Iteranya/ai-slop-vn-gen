"""Story generation flow — the whole story, written upfront.

    raw character text
      -> (1) character facts    (labeled lines)   -> Persona
      -> (2) character arc      (numbered list)
      -> (3) schedule           (deterministic code — one Event slot/turn)
      -> (4) events per act     (JSON filling slots; first batch also
                                 carries name/desc + the RESOLVED request
                                 with authored worldbuilding glossary)

Ported from ai-roguelite's generator.py; steps 3/6 of the original
(stats, random pool) are gone, the scheduled-events JSON step became
the only event step — one unique Event per turn, `total_turns` of them.

Narration is NOT part of generation: turns are written live, one at a
time, by prompts.narration_prompt when the reader reaches them.

Failures raise GenerationError naming the step, with a snippet of what
the model actually replied. Never a bare None.
"""

import inspect

from models import Persona, Story, StoryRequest
from parser import extract_events, extract_list, extract_persona, resolve_request
from prompts import character_arc_prompt, character_prompt, scheduled_events_prompt
from schedule import DEFAULT_TOTAL_TURNS, design_schedule


class GenerationError(RuntimeError):
    def __init__(self, step: str, detail: str = ""):
        self.step = step
        super().__init__(f"{step}: {detail}" if detail else step)


def _snippet(text: str) -> str:
    t = (text or "").strip()
    return repr(t[:400]) + ("…" if len(t) > 400 else "")


def _complete(llm, prompt: str, on_chunk=None, on_reasoning=None) -> str:
    """Call any supported LLM shape: .complete(), or a bare callable."""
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


def generate_story(character_text: str, llm, request: StoryRequest | None = None,
                   title: str = "", total_turns: int = DEFAULT_TOTAL_TURNS,
                   on_step=None, on_chunk=None, on_thinking=None) -> Story:
    """Character text + brief -> complete Story with one Event per turn."""
    def step(label):
        if on_step:
            on_step(label)

    def call(step_name, prompt):
        try:
            return _complete(llm, prompt, on_chunk=on_chunk, on_reasoning=on_thinking)
        except GenerationError as e:
            raise GenerationError(step_name, str(e)) from e

    # 1. Character facts
    step("step 1 (character facts)")
    result = call("step 1 (character facts)", character_prompt(character_text))
    try:
        persona = extract_persona(result)
    except Exception as e:
        raise GenerationError(
            "step 1 (character facts)",
            f"reply did not parse ({type(e).__name__}: {e}); reply begins {_snippet(result)}") from e
    if not persona.short_desc and not persona.appearance:
        raise GenerationError(
            "step 1 (character facts)",
            f"reply had no usable facts; reply begins {_snippet(result)}")

    # 2. Character arc
    step("step 2 (character arc)")
    result = call("step 2 (character arc)",
                  character_arc_prompt(persona, total_turns, request))
    arc = extract_list(result)
    if not arc:
        raise GenerationError(
            "step 2 (character arc)",
            f"model returned no arc lines; reply begins {_snippet(result)}")

    # 3. Schedule (deterministic — no LLM call): one Event slot per turn
    step("step 3 (story schedule)")
    slots = design_schedule(total_turns)

    # 4. Events, one act batch at a time. The first batch's JSON also
    # carries name/desc + the resolved request (worldbuilding authored).
    events: list = []
    story_name = (title or "").strip()
    story_desc = ""
    resolved = request
    for act in sorted({s.act for s in slots}):
        act_slots = [s for s in slots if s.act == act]
        step_name = f"step 4 (events, act {act})"
        step(step_name)
        result = call(step_name, scheduled_events_prompt(
            persona, arc, act_slots, request, with_request=(act == min(s.act for s in slots))))
        try:
            batch, data = extract_events(result, act_slots, persona)
        except Exception as e:
            raise GenerationError(
                step_name,
                f"reply was not usable JSON ({type(e).__name__}: {e}); reply begins {_snippet(result)}") from e
        events.extend(batch)
        if act == min(s.act for s in slots):
            story_name = story_name or (data.get("name") or "").strip()
            story_desc = (data.get("desc") or "").strip()
            resolved = resolve_request(data.get("request"), request)

    events.sort(key=lambda e: e.turn or 0)
    if not story_name:
        story_name = f"{persona.name or 'Untitled'} — A Story"
    return Story(
        name=story_name,
        desc=story_desc,
        persona=persona,
        events=events,
        request=resolved,
        total_turns=total_turns,
    )


def clean_narration(text: str, fallback: str = "") -> str:
    """Strip code fences / markdown headings the model may wrap prose in."""
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`").strip()
    lines = [ln for ln in t.splitlines() if not ln.lstrip().startswith("#")]
    cleaned = "\n".join(lines).strip()
    return cleaned or (fallback or "").strip()
