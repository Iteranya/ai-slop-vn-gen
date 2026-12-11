"""Stdlib unittest suite: schedule invariants, parser enforcement,
end-to-end generation with a fake LLM, story round-trip, serve path safety.

Run:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generator import GenerationError, generate_story
from models import StoryRequest, story_from_dict
from parser import parse_days
from schedule import design_schedule


class ScheduleTests(unittest.TestCase):
    def test_thirty_sequential_days(self):
        slots = design_schedule()
        self.assertEqual([s.day for s in slots], list(range(1, 31)))

    def test_shape_opening_midpoint_epilogue(self):
        slots = {s.day: s for s in design_schedule()}
        self.assertIn("Opening", slots[1].purpose)
        self.assertIn("Midpoint", slots[16].purpose)
        self.assertIn("Climax", slots[29].purpose)
        self.assertIn("Epilogue", slots[30].purpose)
        self.assertEqual([slots[1].act, slots[30].act], [1, 3])
        self.assertEqual(slots[16].act, 2)


class ParserTests(unittest.TestCase):
    def test_pipe_lines_fill_slots(self):
        slots = design_schedule()[:3]
        text = (
            "Day 1 | Arrival | Dock | hopeful | She arrives by ferry.\n"
            "Day 2 | The Regulars | Café | warm | She meets everyone.\n"
            "Day 3 | Inventory | Storeroom | uneasy | She finds the ledgers.\n"
        )
        scenes = parse_days(text, slots)
        self.assertEqual(len(scenes), 3)
        self.assertEqual(scenes[0].title, "Arrival")
        self.assertEqual(scenes[0].location, "Dock")
        self.assertEqual(scenes[0].beat, "She arrives by ferry.")
        self.assertEqual(scenes[0].fallback, "She arrives by ferry.")
        self.assertTrue(all(s.purpose for s in scenes))

    def test_missing_days_and_junk_get_fallbacks(self):
        slots = design_schedule()[:3]
        text = "nonsense line\nDay 2 | Only Day | Here | calm | Beat two.\nDay 99 | Nope | X | Y | Z\n"
        scenes = parse_days(text, slots)
        self.assertEqual([s.day for s in scenes], [1, 2, 3])
        self.assertEqual(scenes[1].title, "Only Day")
        self.assertTrue(scenes[0].beat)   # schedule-derived, not empty
        self.assertTrue(scenes[2].beat)
        self.assertNotIn("Nope", [s.title for s in scenes])

    def test_json_days_accepted(self):
        slots = design_schedule()[:2]
        text = ('[{"day": 1, "title": "JSON Day", "location": "Dock", '
                '"mood": "calm", "beat": "JSON beat."}]')
        scenes = parse_days(text, slots)
        self.assertEqual(scenes[0].title, "JSON Day")
        self.assertEqual(scenes[0].beat, "JSON beat.")
        self.assertTrue(scenes[1].beat)  # filled


def fake_llm(prompt: str) -> str:
    """Canned model: answers by the STEP marker in the prompt."""
    if "STEP 1" in prompt:
        return (
            "NAME: Test Person\n"
            "DESCRIPTION: A test character who tests things.\n"
            "PERSONALITY: Methodical.\n"
            "SPEECH: Flat, precise.\n"
            "APPEARANCE: Tall, grey coat.\n"
            "TRAITS: stubborn, dry\n"
            "GOAL: Finish the month.\n"
            "FLAW: Never asks for help.\n"
        )
    if "STEP 2" in prompt:
        return (
            "TITLE: The Test Month\n"
            "PREMISE: Test Person spends a month testing a lighthouse.\n"
            "ENDING: She signs the logbook and stays one more month.\n"
            "GENRE: test drama\n"
            "TONE: flat\n"
        )
    if "STEP 3" in prompt:
        # Echo a valid line for every day number mentioned in the slice,
        # in the exact pipe format, so the parser has real work to do.
        import re
        days = sorted({int(n) for n in re.findall(r"Day (\d+)", prompt)})
        return "\n".join(
            f"Day {d} | Title {d} | Place {d} | mood{d} | Beat for day {d} happens."
            for d in days
        )
    return ""


class GeneratorTests(unittest.TestCase):
    def test_end_to_end_with_fake_llm(self):
        steps = []
        story = generate_story(
            "whatever the card says", fake_llm,
            request=StoryRequest(premise="A month of testing."),
            on_step=steps.append)
        self.assertEqual(story.title, "The Test Month")
        self.assertEqual(story.character.name, "Test Person")
        self.assertEqual(len(story.days), 30)
        self.assertEqual([d.day for d in story.days], list(range(1, 31)))
        self.assertEqual(story.days[0].beat, "Beat for day 1 happens.")
        self.assertEqual(story.days[29].title, "Title 30")
        self.assertEqual(len([s for s in steps if s.startswith("step 3")]), 3)

    def test_garbage_reply_raises_named_error(self):
        with self.assertRaises(GenerationError) as ctx:
            generate_story("text", lambda prompt: "lol no")
        self.assertIn("step 1", str(ctx.exception))


class RoundTripTests(unittest.TestCase):
    def test_sample_story_loads_with_30_days(self):
        import json
        root = Path(__file__).resolve().parent.parent
        data = json.loads((root / "stories" / "sample_first_month.json").read_text(encoding="utf-8"))
        story = story_from_dict(data)
        self.assertEqual(len(story.days), 30)
        self.assertEqual(story.days[0].day, 1)
        self.assertEqual(story.days[-1].day, 30)
        self.assertTrue(all(d.beat and d.fallback for d in story.days))
        # asdict -> from_dict is a faithful round trip
        again = story_from_dict(asdict(story))
        self.assertEqual(again.days[15].title, story.days[15].title)


class ServeSafetyTests(unittest.TestCase):
    def test_story_path_rejects_traversal(self):
        import serve
        for bad in ("../serve.py", "sub/dir.json", "nope.txt", "", "..json"):
            with self.assertRaises(ValueError, msg=bad):
                serve._safe_story_path(bad)
        ok = serve._safe_story_path("sample_first_month.json")
        self.assertEqual(ok.name, "sample_first_month.json")


if __name__ == "__main__":
    unittest.main()
