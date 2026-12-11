"""Story generation flow — the whole month, written upfront.

    raw character text
      -> (1) character facts   (labeled lines)   -> Character
      -> (2) premise + ending  (labeled lines)
      -> (3) day beats         (one call per act, pipe lines or JSON)
      -> schedule.py slots     (day/act/purpose pinned by code throughout)

Narration is NOT part of generation: days are written live, one at a time,
by prompts.narration_prompt when the reader reaches them.

Failures raise GenerationError naming the step, with a snippet of what the
model actually replied. Never a bare None.
"""

import inspect

from models import Character, Story, StoryRequest
from parser import extract_character, extract_premise, parse_days
from prompts import character_prompt, days_prompt, premise_prompt
from schedule import DaySlot, design_schedule


class GenerationError(RuntimeError):
    def __init__(self, step: str, detail: str = ""):
        self.step = step
        super().__init__(f"{step}: {detail}" if detail else step)


def _snippet(text: str) -> str:
    t = (text or "").strip()
    return repr(t[:400]) + ("…" if len(t) > 400 else "")


def _complete(llm, prompt: str, on_chunk=None, on_reasoning=None) -> str:
    """Call any supported LLM shape: .complete(), .stream_send(), callable."""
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
                   title: str = "", total_days: int = 30,
                   on_step=None, on_chunk=None, on_thinking=None) -> Story:
    """Character text + brief -> complete Story with a beat for every day."""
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
    character = extract_character(result)
    if not character.description and not character.personality:
        raise GenerationError(
            "step 1 (character facts)",
            f"reply had no usable facts; reply begins {_snippet(result)}")

    # 2. Premise + ending (the whole arc in miniature)
    step("step 2 (premise and ending)")
    result = call("step 2 (premise and ending)", premise_prompt(character, request))
    parsed = extract_premise(result)
    premise = parsed["premise"] or (request.premise if request else "")
    if not premise:
        raise GenerationError(
            "step 2 (premise and ending)",
            f"reply had no premise; reply begins {_snippet(result)}")
    ending = parsed["ending"] or (request.ending_hint if request else "") or premise
    story_title = (title or parsed["title"] or f"{character.name} — Thirty Days").strip()
    if request is not None:
        if not request.genre and parsed["genre"]:
            request.genre = parsed["genre"]
        if not request.tone and parsed["tone"]:
            request.tone = parsed["tone"]

    # 3. Day beats, one act at a time (small models, manageable replies)
    slots = design_schedule(total_days)
    days = []
    for act in (1, 2, 3):
        act_slots = [s for s in slots if s.act == act]
        if not act_slots:
            continue
        step(f"step 3 (day beats, act {act})")
        result = call(f"step 3 (day beats, act {act})",
                      days_prompt(character, premise, ending, act_slots))
        days.extend(parse_days(result, act_slots))

    days.sort(key=lambda d: d.day)
    return Story(
        title=story_title,
        premise=premise,
        ending=ending,
        character=character,
        request=request,
        days=days,
    )


def clean_narration(text: str, fallback: str = "") -> str:
    """Strip code fences / markdown headings the model may wrap prose in."""
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`").strip()
    lines = [ln for ln in t.splitlines() if not ln.lstrip().startswith("#")]
    cleaned = "\n".join(lines).strip()
    return cleaned or (fallback or "").strip()
