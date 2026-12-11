"""Read a story in the terminal, one turn at a time — however many turns
the story has.

    python play_terminal.py                                  # sample story, stored prose
    python play_terminal.py stories/my_story.json            # your story
    python play_terminal.py stories/my_story.json --llm      # live narration per turn

Controls: Enter = next turn · type a line = reader direction for today's
scene (needs --llm) · q = quit.
"""

import argparse
import json
from pathlib import Path

from generator import clean_narration
from llm import OpenAICompatibleLLM, load_api_key
from models import story_from_dict
from prompts import narration_prompt

ROOT = Path(__file__).resolve().parent


def _fallback(event) -> str:
    return event.fallback or "\n\n".join(event.story or []) or event.desc or ""


def _narrate(llm, story, event, previous_beats, recent_prose, direction=""):
    prompt = narration_prompt(story, event, previous_beats, recent_prose, direction)
    return clean_narration(llm.complete(prompt), _fallback(event))


def run(story, llm=None, input_fn=input, print_fn=print) -> int:
    """Read the whole story. Returns the last turn reached."""
    events = sorted(story.events or [], key=lambda e: e.turn or 0)
    if not events:
        print_fn("This story has no events in it.")
        return 0
    print_fn(f"\n=== {story.name} ===")
    if story.persona and story.persona.name:
        print_fn(f"Starring: {story.persona.name}")
    if story.desc:
        print_fn(story.desc)
    print_fn("")

    previous_beats: list[str] = []
    recent_prose: list[str] = []
    last_turn = 0
    for event in events:
        meta = " · ".join(x for x in [event.location, event.mood] if x)
        print_fn(f"— Turn {event.turn} · {event.name}" + (f" ({meta})" if meta else "") + " —")
        if llm is not None:
            try:
                prose = _narrate(llm, story, event, previous_beats, recent_prose)
            except Exception as e:
                print_fn(f"(narration failed: {e} — showing the beats instead)")
                prose = _fallback(event)
        else:
            prose = _fallback(event)
        print_fn(prose)
        print_fn("")
        recent_prose.append(prose)
        previous_beats.append(f"Turn {event.turn} — {event.name}: {event.desc}")
        last_turn = event.turn or 0

        if event is events[-1]:
            break
        try:
            answer = input_fn("[Enter] next turn · type a direction · q quit: ").strip()
        except EOFError:
            break
        if answer.lower() in ("q", "quit"):
            print_fn(f"Closed the book on turn {event.turn}.")
            break
        if answer and llm is not None:
            try:
                prose2 = _narrate(llm, story, event, previous_beats[:-1],
                                  recent_prose[:-1], direction=answer)
                print_fn(prose2)
                recent_prose[-1] = prose2
            except Exception as e:
                print_fn(f"(re-narration failed: {e})")
        elif answer:
            print_fn("(direction noted — no --llm narration to honour it with)")

    if last_turn == (events[-1].turn or 0):
        print_fn(f"\n=== The End — {story.name} ({len(events)} turns) ===")
    return last_turn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Linear VN — terminal reader")
    ap.add_argument("story", nargs="?", default=str(ROOT / "stories" / "sample_first_month.json"),
                    help="story JSON (default: stories/sample_first_month.json)")
    ap.add_argument("--llm", action="store_true", help="narrate each turn live with the configured LLM")
    args = ap.parse_args(argv)

    path = Path(args.story)
    if not path.exists():
        alt = ROOT / "stories" / path.name
        if alt.exists():
            path = alt
        else:
            print(f"story not found: {path}")
            return 2
    story = story_from_dict(json.loads(path.read_text(encoding="utf-8")))

    llm = None
    if args.llm:
        llm = OpenAICompatibleLLM(
            base_url="http://localhost:5001/v1", api_key=load_api_key(ROOT), model="koboldcpp")

    run(story, llm=llm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
