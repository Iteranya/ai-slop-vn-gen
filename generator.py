"""Story generation — the cumulative-context chain, built for tiny models.

    raw character text
      -> (1) character facts        labeled lines        -> Persona
      -> (2) resolve request        labeled lines/blocks -> glossary authored
      -> (3) story premise          labeled lines
      -> (4) three act summaries    labeled blocks
      -> (5) Act 1 event list       pipe lines   (base + premise + Act 1)
      -> (6) Act 2 event list       pipe lines   (+ Act 2 summary)
      -> (7) Act 3 event list       pipe lines   (+ Act 3 summary)

Every step quotes the previous steps' text verbatim (the base block),
and event-list context accumulates act by act — Act 1's prompt never
sees Acts 2-3, Act 3's sees everything. No schedule: code only splits
total_turns into three contiguous act ranges and stamps turn order on
returned lines. One small job per call so a 4B model can keep up;
event lists retry once naming the missing turns before falling back.

Narration is NOT part of generation: turns are written live, one at a
time, by prompts.narration_prompt when the reader reaches them.

Failures raise GenerationError naming the step, with a snippet of what
the model actually replied. Never a bare None.
"""

import inspect

from models import DEFAULT_TOTAL_TURNS, MAX_TURNS, MIN_TURNS, Persona, Story, StoryRequest
from parser import (
    extract_persona,
    extract_premise,
    extract_act_summaries,
    parse_event_list,
    parse_resolved_request,
)
from prompts import (
    acts_prompt,
    base_block,
    character_prompt,
    events_prompt,
    premise_prompt,
    resolve_request_prompt,
)


class GenerationError(RuntimeError):
    def __init__(self, step: str, detail: str = ""):
        self.step = step
        super().__init__(f"{step}: {detail}" if detail else step)


def act_ranges(total_turns: int) -> list[tuple[int, int, int]]:
    """Split turns into 3 contiguous act ranges: [(act, first, last), ...].

    e.g. act_ranges(30) -> [(1,1,10),(2,11,20),(3,21,30)]
         act_ranges(12) -> [(1,1,4),(2,5,8),(3,9,12)]
    Remainder turns go to earlier acts. This is the only 'schedule'
    left: arithmetic, not a stage.
    """
    if not (MIN_TURNS <= total_turns <= MAX_TURNS):
        raise ValueError(f"total_turns must be {MIN_TURNS}..{MAX_TURNS}, got {total_turns}")
    base, extra = divmod(total_turns, 3)
    ranges = []
    start = 1
    for act in (1, 2, 3):
        end = start + base + (1 if act <= extra else 0) - 1
        ranges.append((act, start, end))
        start = end + 1
    return ranges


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
    """Character text + brief -> complete Story: one unique Event per turn."""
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

    # 2. Resolve the human request (roles + authored worldbuilding glossary)
    resolved = request
    if request is not None:
        step("step 2 (resolve request/worldbuilding)")
        result = call("step 2 (resolve request/worldbuilding)",
                      resolve_request_prompt(persona, request))
        resolved = parse_resolved_request(result, request)

    # The base block: steps 1-2 compiled once, quoted verbatim downstream.
    base = base_block(persona, resolved)

    # 3. Story premise
    step("step 3 (story premise)")
    result = call("step 3 (story premise)", premise_prompt(base))
    parsed = extract_premise(result)
    premise = parsed["premise"]
    if not premise:
        raise GenerationError(
            "step 3 (story premise)",
            f"reply had no premise; reply begins {_snippet(result)}")
    story_name = (title or parsed["title"] or
                  f"{persona.name or 'Untitled'} — A Story").strip()

    # 4. Three act summaries (the whole shape, in miniature)
    step("step 4 (three-act beat)")
    result = call("step 4 (three-act beat)", acts_prompt(base, premise))
    acts = extract_act_summaries(result)
    if len(acts) < 3:
        raise GenerationError(
            "step 4 (three-act beat)",
            f"reply had {len(acts)} act summaries, expected 3; reply begins {_snippet(result)}")
    acts = acts[:3]

    # 5-7. Event list per act — context accumulates act by act.
    events: list = []
    for act, first, last in act_ranges(total_turns):
        step_name = f"step {4 + act} (act {act} events)"
        step(step_name)
        expected = list(range(first, last + 1))
        prompt = events_prompt(base, premise, acts, act, first, last)
        batch, missing = [], expected
        for attempt in range(2):
            result = call(step_name, prompt)
            batch, missing = parse_event_list(result, expected, act, acts[act - 1])
            if not missing:
                break
            prompt = events_prompt(
                base, premise, acts, act, first, last,
                correction=(f"Your previous list was missing turns "
                            f"{', '.join(str(t) for t in missing)}. Return the COMPLETE list."))
        events.extend(batch)

    events.sort(key=lambda e: e.turn or 0)
    return Story(
        name=story_name,
        desc=premise,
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
