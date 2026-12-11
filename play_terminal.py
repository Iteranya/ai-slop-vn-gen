"""Read a story in the terminal, one day at a time.

    python play_terminal.py                                  # sample story, fallback prose
    python play_terminal.py stories/my_story.json            # your story
    python play_terminal.py stories/my_story.json --llm      # live narration per day

Controls: Enter = next day · type a line = reader direction for today's
scene (needs --llm) · q = quit (drafts are not saved; finishing day 30 ends it).
"""

import argparse
import json
from pathlib import Path

from generator import clean_narration
from llm import OpenAICompatibleLLM, load_api_key
from models import story_from_dict
from prompts import narration_prompt

ROOT = Path(__file__).resolve().parent


def _narrate(llm, story, scene, previous_beats, recent_prose, direction=""):
    prompt = narration_prompt(story, scene, previous_beats, recent_prose, direction)
    return clean_narration(llm.complete(prompt), scene.fallback or scene.beat)


def run(story, llm=None, input_fn=input, print_fn=print) -> int:
    """Play/read the whole story. Returns the last day reached."""
    days = sorted(story.days or [], key=lambda d: d.day)
    if not days:
        print_fn("This story has no days in it.")
        return 0
    print_fn(f"\n=== {story.title} ===")
    if story.character and story.character.name:
        print_fn(f"Starring: {story.character.name}")
    if story.premise:
        print_fn(story.premise)
    print_fn("")

    previous_beats: list[str] = []
    recent_prose: list[str] = []
    last_day = 0
    for scene in days:
        meta = " · ".join(x for x in [scene.location, scene.mood] if x)
        print_fn(f"— Day {scene.day} · {scene.title}" + (f" ({meta})" if meta else "") + " —")
        direction = ""
        if llm is not None:
            try:
                prose = _narrate(llm, story, scene, previous_beats, recent_prose)
            except Exception as e:
                print_fn(f"(narration failed: {e} — showing the beat instead)")
                prose = scene.fallback or scene.beat
        else:
            prose = scene.fallback or scene.beat
        print_fn(prose)
        print_fn("")
        recent_prose.append(prose)
        previous_beats.append(f"Day {scene.day} — {scene.title}: {scene.beat}")
        last_day = scene.day

        if scene.day == days[-1].day:
            break
        try:
            answer = input_fn("[Enter] next day · type a direction · q quit: ").strip()
        except EOFError:
            break
        if answer.lower() in ("q", "quit"):
            print_fn(f"Closed the book on day {scene.day}.")
            break
        if answer and llm is not None:
            # Re-narrate today with the reader's direction, then continue.
            try:
                prose2 = _narrate(llm, story, scene, previous_beats[:-1],
                                  recent_prose[:-1], direction=answer)
                print_fn(prose2)
                recent_prose[-1] = prose2
            except Exception as e:
                print_fn(f"(re-narration failed: {e})")
        elif answer:
            print_fn("(direction noted — no --llm narration to honour it with)")

    if last_day == days[-1].day:
        print_fn(f"\n=== The End — {story.title} ({len(days)} days) ===")
    return last_day


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="30-day linear VN — terminal reader")
    ap.add_argument("story", nargs="?", default=str(ROOT / "stories" / "sample_first_month.json"),
                    help="story JSON (default: stories/sample_first_month.json)")
    ap.add_argument("--llm", action="store_true", help="narrate each day live with the configured LLM")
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
