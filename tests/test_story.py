"""Stdlib unittest suite: schedule invariants (any length), parser
enforcement + resolved-request merge, end-to-end generation with a fake
LLM at a non-default length, sample round-trip, serve safety/validation.

Run:  python -m unittest discover -s tests -v
"""

import json
import re
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generator import GenerationError, generate_story
from models import StoryRequest, WorldTerm, story_from_dict
from parser import extract_events, extract_list, extract_persona, resolve_request
from prompts import brief_block
from schedule import design_schedule


class ScheduleTests(unittest.TestCase):
    def test_any_length_one_slot_per_turn(self):
        for total in (3, 7, 12, 30, 45):
            slots = design_schedule(total)
            self.assertEqual([s.turn for s in slots], list(range(1, total + 1)))
            self.assertEqual(len({s.slot_id for s in slots}), total)  # unique ids
            self.assertTrue(all(s.purpose and s.mood_hint for s in slots))

    def test_shape_scales(self):
        slots = {s.turn: s for s in design_schedule(30)}
        self.assertIn("Opening", slots[1].purpose)
        self.assertIn("Midpoint", slots[16].purpose)
        self.assertIn("Climax", slots[29].purpose)
        self.assertIn("epilogue", slots[30].purpose)
        small = {s.turn: s for s in design_schedule(7)}
        self.assertIn("epilogue", small[7].purpose)
        self.assertEqual(small[7].act, 3)

    def test_length_bounds(self):
        with self.assertRaises(ValueError):
            design_schedule(2)
        with self.assertRaises(ValueError):
            design_schedule(366)


class ParserTests(unittest.TestCase):
    def test_persona_labeled_lines_with_continuation(self):
        persona = extract_persona(
            "Name: Test Person\n"
            "Appearance: Tall,\n"
            "grey coat and a hat.\n"
            "Speech style: Flat, precise.\n"
            "Traits: stubborn, dry, kind\n"
            "Goal: Finish the month.\n"
            "Flaw: Never asks for help.\n"
            "Base prompt: tall woman, grey coat\n"
            "Short desc: A tester who tests things.\n")
        self.assertEqual(persona.name, "Test Person")
        self.assertEqual(persona.appearance, "Tall, grey coat and a hat.")
        self.assertEqual(persona.traits, ["stubborn", "dry", "kind"])
        self.assertEqual(persona.id, "test_person")

    def test_extract_list_strips_numbering(self):
        arc = extract_list("1. (turns 1-3) Arrives somewhere.\n2. (turns 4-9) Everything breaks.\nplain line\n")
        self.assertEqual(len(arc), 3)
        self.assertTrue(arc[0].startswith("(turns 1-3)"))

    def test_events_json_enforced_and_filled(self):
        slots = design_schedule(12)[:3]
        persona = extract_persona("Name: T\nShort desc: Someone.\n")
        payload = json.dumps({
            "name": "Tale", "desc": "A premise.",
            "events": [
                {"id": "event_01", "name": "First", "desc": "She arrives.",
                 "story": ["beat a", "beat b"], "turn": 99, "location": "Dock", "mood": "calm"},
                {"id": "wrong_id", "name": "Second", "desc": "She settles.", "turn": 2},
            ]})
        events, data = extract_events(payload, slots, persona)
        self.assertEqual([e.turn for e in events], [1, 2, 3])          # pinned, 99 ignored
        self.assertEqual([e.id for e in events], ["event_01", "event_02", "event_03"])
        self.assertEqual(events[0].story, ["beat a", "beat b"])
        self.assertTrue(events[1].story)                                # fallback filled
        self.assertTrue(events[2].story)                                # missing filled
        self.assertEqual(events[2].purpose, slots[2].purpose)
        self.assertEqual(data["name"], "Tale")

    def test_resolved_request_wins_field_by_field(self):
        human = StoryRequest(player_role="H", character_role="C", relationship="R",
                             campaign_request="brief",
                             glossary_request="define things",
                             worldbuilding=[WorldTerm(term="Old", definition="human def")])
        resolved = resolve_request(
            {"player_role": "RESOLVED", "campaign_request": "resolved brief",
             "worldbuilding": [{"term": "New", "definition": "authored def"}]},
            human)
        self.assertEqual(resolved.player_role, "RESOLVED")       # builder wins
        self.assertEqual(resolved.character_role, "C")           # human fallback
        self.assertEqual(resolved.worldbuilding[0].term, "New")  # authored glossary wins

    def test_brief_block_output_vs_background(self):
        req = StoryRequest(player_role="P", glossary_request="define the ferry",
                           worldbuilding=[WorldTerm(term="Ferry", definition="")])
        bg = brief_block(req, for_output=False)
        out = brief_block(req, for_output=True)
        self.assertIn("background", bg)          # early steps: context only
        self.assertNotIn("AUTHOR the glossary", bg)
        self.assertIn("AUTHOR the glossary", out)  # events step: authoring instructions
        self.assertIn("- Ferry: (define this term", out)


def fake_llm(prompt: str) -> str:
    """Canned model: answers by which original template is in the prompt."""
    if "Extract character facts" in prompt:
        return (
            "Name: Test Person\n"
            "Appearance: Tall, grey coat.\n"
            "Speech style: Flat, precise.\n"
            "Traits: stubborn, dry\n"
            "Goal: Finish the month.\n"
            "Flaw: Never asks for help.\n"
            "Base prompt: tall woman, grey coat\n"
            "Short desc: A test character who tests things.\n"
        )
    if "Write this character's story arc" in prompt:
        return (
            "1. (turns 1-3) She arrives to test the lighthouse.\n"
            "2. (turns 4-8) The tests go wrong; her flaw bites.\n"
            "3. (turns 9-12) She passes the final test her own way.\n"
        )
    if "Fill in the events below" in prompt:
        # Slot lines look like: Turn 4 | Event | ... | event_04
        turns = sorted({int(n) for n in re.findall(r"Turn (\d+) \| Event", prompt)})
        events = [{
            "id": f"event_{t:02d}", "name": f"Event {t}",
            "desc": f"What happens on turn {t}.",
            "story": [f"Beat one of {t}.", f"Beat two of {t}."],
            "turn": t, "location": f"Place {t}", "mood": f"mood{t}",
        } for t in turns]
        payload = {"events": events}
        if "AUTHOR the glossary" in prompt:  # first (act 1) batch carries the resolved request
            payload.update({
                "name": "The Test Story", "desc": "A test premise in two sentences. It tests things.",
                "request": {
                    "player_role": "the inspector",
                    "character_role": "the tester",
                    "relationship": "inspector and tester, wary professionals",
                    "campaign_request": "resolved brief",
                    "worldbuilding": [{"term": "The Light", "definition": "the lighthouse being tested"}],
                }})
        return json.dumps(payload)
    return ""


FULL_REQUEST = StoryRequest(
    player_role="the inspector", character_role="the tester",
    relationship="wary professionals", campaign_request="test the lighthouse",
    glossary_request="define the lighthouse and its customs")


class GeneratorTests(unittest.TestCase):
    def test_end_to_end_variable_length(self):
        steps = []
        story = generate_story("card text", fake_llm, request=FULL_REQUEST,
                               total_turns=12, on_step=steps.append)
        self.assertEqual(story.name, "The Test Story")
        self.assertEqual(story.persona.name, "Test Person")
        self.assertEqual(story.total_turns, 12)
        self.assertEqual(len(story.events), 12)
        self.assertEqual([e.turn for e in story.events], list(range(1, 13)))
        self.assertEqual(len({e.id for e in story.events}), 12)  # unique event per turn
        self.assertTrue(all(e.story for e in story.events))
        self.assertEqual(story.events[0].name, "Event 1")
        # resolved request + authored glossary made it into the story
        self.assertEqual(story.request.worldbuilding[0].term, "The Light")
        self.assertEqual(story.request.player_role, "the inspector")
        self.assertEqual(len([s for s in steps if s.startswith("step 4")]), 3)

    def test_default_length_is_not_assumed_by_caller(self):
        story = generate_story("card", fake_llm, request=FULL_REQUEST, total_turns=7)
        self.assertEqual(len(story.events), 7)
        self.assertEqual(story.events[-1].turn, 7)
        self.assertIn("epilogue", story.events[-1].purpose)

    def test_garbage_reply_raises_named_error(self):
        with self.assertRaises(GenerationError) as ctx:
            generate_story("text", lambda prompt: "lol no", request=FULL_REQUEST)
        self.assertIn("step 1", str(ctx.exception))


class RoundTripTests(unittest.TestCase):
    def test_sample_story_schema(self):
        root = Path(__file__).resolve().parent.parent
        data = json.loads((root / "stories" / "sample_first_month.json").read_text(encoding="utf-8"))
        story = story_from_dict(data)
        self.assertEqual(story.total_turns, len(story.events))
        self.assertEqual([e.turn for e in story.events], list(range(1, len(story.events) + 1)))
        self.assertEqual(len({e.id for e in story.events}), len(story.events))
        self.assertTrue(all(e.story and e.fallback for e in story.events))
        self.assertTrue(story.request.worldbuilding)      # resolved glossary present
        self.assertEqual(story.persona.name, "Mara Venn")
        self.assertNotIn("stats", data)                    # Stat is gone, schema-level
        again = story_from_dict(asdict(story))
        self.assertEqual(again.events[15].name, story.events[15].name)


class ServeTests(unittest.TestCase):
    def test_story_path_rejects_traversal(self):
        import serve
        for bad in ("../serve.py", "sub/dir.json", "nope.txt", "", "..json"):
            with self.assertRaises(ValueError, msg=bad):
                serve._safe_story_path(bad)
        self.assertEqual(serve._safe_story_path("sample_first_month.json").name,
                         "sample_first_month.json")

    def test_prepare_build_validation_and_turns(self):
        import serve
        base = {"character_text": "card",
                "request": {"player_role": "p", "character_role": "c",
                            "relationship": "r", "campaign_request": "brief",
                            "glossary_request": "define things"}}
        text, req, title, turns, fname = serve._prepare_build({**base, "total_turns": 9})
        self.assertEqual(turns, 9)                       # length is a parameter
        with self.assertRaises(ValueError):              # missing roles rejected
            serve._prepare_build({"character_text": "card", "request": {"premise": "x"}})
        with self.assertRaises(ValueError):              # absurd length rejected
            serve._prepare_build({**base, "total_turns": 9999})


if __name__ == "__main__":
    unittest.main()
