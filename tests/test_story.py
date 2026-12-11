"""Stdlib unittest suite for the cumulative-context builder chain:

    facts -> resolve request/worldbuilding -> premise -> 3 act summaries
    -> Act 1 events -> Act 2 events (sees Acts 1-2) -> Act 3 events (sees all)

Run:  python -m unittest discover -s tests -v
"""

import json
import re
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generator import GenerationError, act_ranges, generate_story
from models import StoryRequest, WorldTerm, story_from_dict
from parser import (
    extract_act_summaries,
    extract_premise,
    parse_event_list,
    parse_resolved_request,
)


class ActRangeTests(unittest.TestCase):
    def test_partition_covers_exactly(self):
        for total in (3, 7, 12, 30, 45):
            ranges = act_ranges(total)
            covered = [t for _, a, b in ranges for t in range(a, b + 1)]
            self.assertEqual(covered, list(range(1, total + 1)))
            self.assertEqual([a for a, _, _ in ranges], [1, 2, 3])

    def test_bounds(self):
        with self.assertRaises(ValueError):
            act_ranges(2)


class ParserTests(unittest.TestCase):
    def test_premise_and_acts(self):
        premise = extract_premise("TITLE: The Test\nPREMISE: She tests things. Ending: she passes.\n")
        self.assertEqual(premise["title"], "The Test")
        self.assertIn("tests things", premise["premise"])
        acts = extract_act_summaries(
            "ACT 1:\n"
            "She arrives and sets up.\n"
            "ACT 2:\n"
            "Everything breaks.\n"
            "She improvises.\n"
            "ACT 3:\n"
            "She passes the final test.\n")
        self.assertEqual(len(acts), 3)
        self.assertEqual(acts[0], "She arrives and sets up.")
        self.assertEqual(acts[1], "Everything breaks. She improvises.")

    def test_resolved_request_terms_and_fallback(self):
        human = StoryRequest(player_role="H", character_role="C", relationship="R",
                             campaign_request="brief", glossary_request="define things")
        resolved = parse_resolved_request(
            "PLAYER ROLE: the inspector\n"
            "CHARACTER ROLE: the tester\n"
            "RELATIONSHIP: wary professionals\n"
            "CAMPAIGN REQUEST: resolved brief\n"
            "WORLD TERM: The Light\n"
            "DEFINITION: the lighthouse being tested\n"
            "WORLD TERM: The Log\n"
            "DEFINITION: the book of results\n",
            human)
        self.assertEqual(resolved.player_role, "the inspector")
        self.assertEqual([w.term for w in resolved.worldbuilding], ["The Light", "The Log"])
        self.assertEqual(resolved.worldbuilding[0].definition, "the lighthouse being tested")
        self.assertEqual(resolved.glossary_request, "define things")  # human fallback kept

    def test_event_list_parse_and_missing(self):
        events, missing = parse_event_list(
            "Turn 1 | Arrival | Dock | hopeful | She arrives by ferry.\n"
            "Turn 2 | The Regulars | Café | warm | She meets everyone.\n",
            expected_turns=[1, 2, 3], act=1, act_summary="She arrives somewhere new.")
        self.assertEqual(missing, [3])
        self.assertEqual([e.turn for e in events], [1, 2, 3])
        self.assertEqual(events[0].name, "Arrival")
        self.assertEqual(events[0].desc, "She arrives by ferry.")
        self.assertEqual(events[0].id, "event_01")
        self.assertEqual(events[0].act, 1)
        self.assertTrue(events[2].story)  # fallback filled from act summary


def make_fake_llm(record: list):
    def fake(prompt: str) -> str:
        record.append(prompt)
        if "Extract character facts" in prompt:
            return (
                "Name: Test Person\nAppearance: Tall, grey coat.\n"
                "Speech style: Flat, precise.\nTraits: stubborn, dry\n"
                "Goal: Finish the month.\nFlaw: Never asks for help.\n"
                "Base prompt: tall woman, grey coat\n"
                "Short desc: A test character who tests things.\n")
        if "Resolve the human story request" in prompt:
            return (
                "PLAYER ROLE: the inspector\nCHARACTER ROLE: the tester\n"
                "RELATIONSHIP: wary professionals\nCAMPAIGN REQUEST: test the lighthouse\n"
                "WORLD TERM: The Light\nDEFINITION: the lighthouse being tested\n")
        if "AI GENERATE STORY PREMISE" in prompt:
            return "TITLE: The Test Story\nPREMISE: SENTINEL_PREMISE one season spent testing a lighthouse.\n"
        if "AI GENERATE 3 ACT STORY BEAT" in prompt:
            return ("ACT 1:\nSENTINEL_ACT1 she arrives and learns the light.\n"
                    "ACT 2:\nSENTINEL_ACT2 the tests fail and her flaw bites.\n"
                    "ACT 3:\nSENTINEL_ACT3 she passes the final test her own way.\n")
        m = re.search(r"AI GENERATE EVENT LIST FOR ACT (\d+)", prompt)
        if m:
            act = int(m.group(1))
            turns = [int(n) for n in re.findall(r"Turn (\d+) \|", prompt)]
            # The event prompt lists the requested turns in a header line:
            hdr = re.search(r"TURNS (\d+)-(\d+)", prompt)
            wanted = list(range(int(hdr.group(1)), int(hdr.group(2)) + 1)) if hdr else turns
            return "\n".join(
                f"Turn {t} | Event {t} | Place {t} | mood{t} | What happens on turn {t}."
                for t in wanted)
        return ""
    return fake


FULL_REQUEST = StoryRequest(
    player_role="the inspector", character_role="the tester",
    relationship="wary professionals", campaign_request="test the lighthouse",
    glossary_request="define the lighthouse and its customs")


class GeneratorChainTests(unittest.TestCase):
    def test_cumulative_context_and_variable_length(self):
        prompts: list[str] = []
        story = generate_story("card text", make_fake_llm(prompts),
                               request=FULL_REQUEST, total_turns=12)
        self.assertEqual(story.name, "The Test Story")
        self.assertIn("SENTINEL_PREMISE", story.desc)
        self.assertEqual(story.total_turns, 12)
        self.assertEqual([e.turn for e in story.events], list(range(1, 13)))
        self.assertEqual([e.act for e in story.events], [1] * 4 + [2] * 4 + [3] * 4)
        self.assertEqual(len({e.id for e in story.events}), 12)
        self.assertTrue(all(e.story for e in story.events))
        # resolved worldbuilding made it into the story
        self.assertEqual(story.request.worldbuilding[0].term, "The Light")

        # Context accumulation is the whole point — verify it per act prompt:
        act_prompts = [p for p in prompts if "AI GENERATE EVENT LIST FOR ACT" in p]
        self.assertEqual(len(act_prompts), 3)
        self.assertIn("SENTINEL_ACT1", act_prompts[0])
        self.assertNotIn("SENTINEL_ACT2", act_prompts[0])   # Act 1 must NOT see future acts
        self.assertNotIn("SENTINEL_ACT3", act_prompts[0])
        self.assertIn("SENTINEL_ACT1", act_prompts[1])
        self.assertIn("SENTINEL_ACT2", act_prompts[1])
        self.assertNotIn("SENTINEL_ACT3", act_prompts[1])   # Act 2 must NOT see Act 3
        self.assertIn("SENTINEL_ACT3", act_prompts[2])      # Act 3 sees everything
        for p in act_prompts:                               # premise + base context always present
            self.assertIn("SENTINEL_PREMISE", p)
            self.assertIn("Test Person", p)

    def test_garbage_premise_raises_named_error(self):
        def bad(prompt):
            if "Extract character facts" in prompt:
                return "Name: X\nShort desc: Someone.\n"
            if "Resolve the human story request" in prompt:
                return "PLAYER ROLE: p\n"
            return "lol no"
        with self.assertRaises(GenerationError) as ctx:
            generate_story("card", bad, request=FULL_REQUEST, total_turns=6)
        self.assertIn("premise", str(ctx.exception))


class RoundTripTests(unittest.TestCase):
    def test_sample_story_schema(self):
        root = Path(__file__).resolve().parent.parent
        data = json.loads((root / "stories" / "sample_first_month.json").read_text(encoding="utf-8"))
        story = story_from_dict(data)
        self.assertEqual(story.total_turns, len(story.events))
        self.assertEqual([e.turn for e in story.events], list(range(1, len(story.events) + 1)))
        self.assertEqual(len({e.id for e in story.events}), len(story.events))
        self.assertTrue(all(e.story and e.fallback for e in story.events))
        self.assertTrue(story.request.worldbuilding)
        self.assertEqual(story.persona.name, "Mara Venn")
        self.assertNotIn("stats", data)
        again = story_from_dict(asdict(story))
        self.assertEqual(again.events[15].name, story.events[15].name)


class ServeTests(unittest.TestCase):
    def test_story_path_rejects_traversal(self):
        import serve
        for bad in ("../serve.py", "sub/dir.json", "nope.txt", "", "..json"):
            with self.assertRaises(ValueError, msg=bad):
                serve._safe_story_path(bad)

    def test_prepare_build_minimal_fields(self):
        import serve
        # Less to fiddle: character text is the only required input.
        # Roles/relationship/glossary/premise are all AI-generated downstream.
        text, req, title, turns, fname = serve._prepare_build(
            {"character_text": "card", "total_turns": 9})
        self.assertEqual(turns, 9)
        self.assertEqual(text, "card")
        with self.assertRaises(ValueError):  # no character text still rejected
            serve._prepare_build({"total_turns": 9})
        with self.assertRaises(ValueError):  # absurd length rejected
            serve._prepare_build({"character_text": "card", "total_turns": 9999})


if __name__ == "__main__":
    unittest.main()
