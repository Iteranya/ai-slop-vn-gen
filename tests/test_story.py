"""Tests for the fractal scene-tree engine (stages 1-2, no rendering)."""

import json
import re
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generator import BranchConfig, GenerationError, generate_scene_tree, generate_story, get_phase
from llm import OpenAICompatibleLLM, _message_text, _text_from_content, normalize_base_url
from models import story_from_dict
from parser import parse_cue_sheet


class PhaseTests(unittest.TestCase):
    def test_phase_rules(self):
        self.assertIn("SETUP & CATALYST", get_phase(1, 3))
        self.assertIn("ESCALATION", get_phase(2, 3))
        self.assertIn("CLIMAX", get_phase(3, 3, beat_idx=1, total_beats=2))
        self.assertIn("RESOLUTION", get_phase(3, 3, beat_idx=2, total_beats=2))
        self.assertIn("SETUP", get_phase(1, 1, beat_idx=0, total_beats=1) if False else get_phase(1, 2))


class CueParserTests(unittest.TestCase):
    def test_parse_cue_sheet(self):
        cue = parse_cue_sheet(
            "- OBJECTIVE: Reach the dock.\n- FRICTION: The fog closes in.\n- SHIFT: She turns back.",
            ["OBJECTIVE", "FRICTION", "SHIFT"])
        self.assertEqual(cue["OBJECTIVE"], "Reach the dock.")
        self.assertEqual(cue["FRICTION"], "The fog closes in.")
        self.assertEqual(cue["SHIFT"], "She turns back.")


def _count(prompt, default=1):
    m = re.search(r"exactly (\d+)", prompt)
    return int(m.group(1)) if m else default


def make_fake_llm(record: list):
    def fake(prompt: str) -> str:
        record.append(prompt)
        if "Define the world's core rules" in prompt:
            return ("WORLD DETAILS: SENTINEL_WORLD a ferry island world.\n"
                    "TONE COMPASS: Dry harbour drama with earned warmth.")
        if "Describe the important terms" in prompt:
            return "SENTINEL_GLOSSARY the night route."
        if "Describe this society's primary roles" in prompt:
            return "SENTINEL_ROLES clerks and captains."
        if "Create a cast of 4" in prompt:
            return ("CHAR_01\nName: Ilya\nDetails: ex-operator, guilt\n\n"
                    "CHAR_02\nName: Inspector\nDetails: auditor\n\n"
                    "CHAR_03\nName: Captain\nDetails: ferry master\n\n"
                    "CHAR_04\nName: Clerk\nDetails: booth hand")
        if "rich, detailed character profile for ONLY" in prompt:
            m = re.search(r"CHAR_\d+", prompt)
            cid = m.group(0) if m else "CHAR_01"
            return f"SENTINEL_CARD_{cid} detailed person."
        if "Partition the chronological timeline" in prompt:
            n = _count(prompt, 3)
            return "\n".join(f"{i+1}. SENTINEL_ACT{i+1} summary." for i in range(n))
        if "Divide this Act into exactly" in prompt:
            n = _count(prompt, 2)
            return "\n\n".join(
                f"- OBJECTIVE: b{i}.\n- FRICTION: f{i}.\n- SHIFT: s{i}." for i in range(n))
        if "Turn this Beat into exactly" in prompt:
            n = _count(prompt, 2)
            return "\n\n".join(
                f"- WHERE: place{i}.\n- ACTION: a{i}.\n- COUNTERPLAY: c{i}.\n- CONSEQUENCE: k{i}."
                for i in range(n))
        if "Break this Event into exactly" in prompt:
            n = _count(prompt, 1)
            return "\n\n".join(
                f"CHARACTERS: CHAR_01, CHAR_02\n- FOCUS: foc{i}.\n- DYNAMIC: dyn{i}.\n"
                f"- TURN: turn{i}.\n- END STATE: end{i}."
                for i in range(n))
        return ""
    return fake


SEED = "Ilya Sorin, former ferry signal operator. Goal: regain the night route. Flaw: hides mistakes."


class TreeGenerationTests(unittest.TestCase):
    def test_tree_shape_product_and_context(self):
        prompts: list[str] = []
        cfg = BranchConfig(acts=3, beats_per_act=2, events_per_beat=2, scenes_per_event=1)
        tree = generate_scene_tree(seed=SEED, llm=make_fake_llm(prompts), premise="A ferry season.",
                                   config=cfg)
        self.assertEqual(tree.world.tone_compass, "Dry harbour drama with earned warmth.")
        self.assertIn("SENTINEL_WORLD", tree.world.world_details)
        self.assertEqual(len(tree.cast), 4)
        self.assertEqual(tree.cast[0].char_id, "CHAR_01")
        self.assertIn("SENTINEL_CARD_CHAR_01", tree.cast[0].character_details)
        self.assertEqual(len(tree.acts), 3)
        leaves = [s for a in tree.acts for b in a.beats for e in b.events for s in e.scenes]
        self.assertEqual(len(leaves), 12)
        self.assertEqual(tree.acts[0].beats[0].cue["OBJECTIVE"], "b0.")
        self.assertEqual(leaves[0].cue["FOCUS"], "foc0.")
        self.assertEqual(leaves[0].present_characters, ["CHAR_01", "CHAR_02"])
        # phase instructions actually reach the prompts
        self.assertTrue(any("SETUP & CATALYST" in p for p in prompts))
        self.assertTrue(any("RESOLUTION & EARNED PAYOFF" in p for p in prompts))
        # previous beats accumulate into later beat prompts
        beat_prompts = [p for p in prompts if "Divide this Act into exactly" in p]
        self.assertEqual(len(beat_prompts), 3)
        self.assertIn("OBJECTIVE: b0.", beat_prompts[1])

    def test_flattened_story_adapter(self):
        cfg = BranchConfig(acts=2, beats_per_act=1, events_per_beat=2, scenes_per_event=1)
        story = generate_story(SEED, make_fake_llm([]), premise="A ferry season.", config=cfg)
        self.assertEqual(len(story.events), 4)
        self.assertEqual([e.turn for e in story.events], [1, 2, 3, 4])
        self.assertTrue(all(e.story for e in story.events))

    def test_garbage_world_raises_named_error(self):
        with self.assertRaises(GenerationError) as ctx:
            generate_scene_tree(seed=SEED, llm=lambda p: "nope", premise="x",
                                config=BranchConfig(acts=1, beats_per_act=1, events_per_beat=1, scenes_per_event=1))
        self.assertIn("01_world", str(ctx.exception))


class RoundTripTests(unittest.TestCase):
    def test_sample_story_still_loads(self):
        root = Path(__file__).resolve().parent.parent
        data = json.loads((root / "stories" / "sample_first_month.json").read_text(encoding="utf-8"))
        story = story_from_dict(data)
        self.assertEqual(len(story.events), story.total_turns)


class OpenRouterCompatTests(unittest.TestCase):
    def test_normalize_base_url(self):
        self.assertEqual(normalize_base_url("https://openrouter.ai"), "https://openrouter.ai/api/v1")
        self.assertEqual(normalize_base_url("https://openrouter.ai/api"), "https://openrouter.ai/api/v1")
        self.assertEqual(normalize_base_url("https://openrouter.ai/api/v1/"), "https://openrouter.ai/api/v1")
        self.assertEqual(normalize_base_url("https://openrouter.ai/api/v1/chat/completions"),
                         "https://openrouter.ai/api/v1")
        self.assertEqual(normalize_base_url("http://localhost:5001/v1/"), "http://localhost:5001/v1")

    def test_openrouter_headers_and_payload(self):
        llm = OpenAICompatibleLLM(base_url="https://openrouter.ai", api_key="sk-test", model="z-ai/glm-4.7")
        self.assertEqual(llm.base_url, "https://openrouter.ai/api/v1")
        h = llm._headers()
        self.assertEqual(h["Authorization"], "Bearer sk-test")
        self.assertIn("X-Title", h)
        self.assertIn("HTTP-Referer", h)
        self.assertIn("include_usage", llm._payload("hi", stream=True).get("stream_options", {}))
        self.assertEqual(llm._payload("hi")["max_completion_tokens"], 8192)
        self.assertEqual(llm._payload("hi")["reasoning"]["effort"], "minimal")  # sane default
        eff = OpenAICompatibleLLM(base_url="https://openrouter.ai/api/v1", model="m",
                                  reasoning_effort="low")
        self.assertEqual(eff._payload("hi")["reasoning"]["effort"], "low")
        self.assertFalse(eff._payload("hi")["reasoning"]["exclude"])
        local = OpenAICompatibleLLM(base_url="http://localhost:5001/v1", model="koboldcpp")
        self.assertNotIn("X-Title", local._headers())
        self.assertNotIn("stream_options", local._payload("hi", stream=True))

    def test_key_selection_prefers_provider_matching_env(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {"OPENAI_API_KEY": "arliai-key",
                                     "OPENROUTER_API_KEY": "sk-or-real"}, clear=False):
            or_llm = OpenAICompatibleLLM(base_url="https://openrouter.ai/api/v1", model="z-ai/glm-4.7")
            self.assertEqual(or_llm.api_key, "sk-or-real")
            local = OpenAICompatibleLLM(base_url="http://localhost:5001/v1", model="koboldcpp")
            self.assertEqual(local.api_key, "arliai-key")

    def test_no_default_max_tokens_cap(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {}, clear=True):
            llm = OpenAICompatibleLLM(base_url="http://localhost:5001/v1", model="x")
            self.assertNotIn("max_tokens", llm._payload("hi"))  # provider default governs
        capped = OpenAICompatibleLLM(base_url="http://localhost:5001/v1", model="x", max_tokens=4096)
        self.assertEqual(capped._payload("hi")["max_tokens"], 4096)

    def test_load_api_key_strict_provider_match(self):
        import os
        from pathlib import Path as _P
        from unittest.mock import patch
        from llm import load_api_key
        with patch.dict(os.environ, {"OPENAI_API_KEY": "arliai-key"}, clear=True):
            # prefer_openrouter must NOT fall back to the other provider's key
            self.assertEqual(load_api_key(_P("/nonexistent-root-xyz"), prefer_openrouter=True), "")
            self.assertEqual(load_api_key(_P("/nonexistent-root-xyz")), "arliai-key")

    def test_apply_config_full_ai_channel(self):
        import serve
        attrs = ("base_url", "model", "timeout", "temperature", "max_tokens",
                 "reasoning_effort", "reasoning_max_tokens", "api_key", "prose_json")
        old = {a: getattr(serve.LLM, a) for a in attrs}
        try:
            cfg = serve._apply_config({
                "base_url": "https://openrouter.ai/api/v1",
                "model": "liquid/lfm-3-1.7b:free", "api_key": None,
                "timeout": None, "temperature": 0.9, "max_tokens": 200000,
                "reasoning_effort": "minimal", "reasoning_max_tokens": 2048,
                "prose_json": True})
            self.assertEqual(cfg["max_tokens"], 200000)
            self.assertEqual(cfg["reasoning_effort"], "minimal")
            self.assertEqual(cfg["reasoning_max_tokens"], 2048)
            self.assertEqual(cfg["temperature"], 0.9)
            self.assertIsNone(cfg["timeout"])
            self.assertTrue(cfg["prose_json"])
            payload = serve.LLM._payload("hi")
            self.assertEqual(payload["max_completion_tokens"], 200000)
            self.assertEqual(payload["reasoning"]["max_tokens"], 2048)
        finally:
            for a, v in old.items():
                setattr(serve.LLM, a, v)

    def test_message_text_never_substitutes_reasoning(self):
        self.assertEqual(_message_text({"content": "real prose"}), "real prose")
        self.assertEqual(_message_text({"content": None, "reasoning": "just thinking"}), "")
        self.assertEqual(_message_text({"reasoning_content": "thinking only"}), "")

    def test_text_from_content_shapes(self):
        self.assertEqual(_text_from_content("abc"), "abc")
        self.assertEqual(_text_from_content([{"type": "text", "text": "a"},
                                              {"type": "text", "content": "b"}]), "ab")
        self.assertEqual(_text_from_content({"text": "x"}), "x")
        self.assertEqual(_text_from_content(None), "")


class ServeTests(unittest.TestCase):
    def test_prose_stream_prefix(self):
        import serve
        self.assertEqual(serve._prose_stream_prefix('{"prose": "hello'), "hello")
        self.assertEqual(serve._prose_stream_prefix('{"prose": "a\\n b'), "a\n b")
        self.assertEqual(serve._prose_stream_prefix('{"prose": "abc\\'), "abc")
        self.assertEqual(serve._prose_stream_prefix('{"prose": "x\\u00'), "x")
        self.assertEqual(serve._prose_stream_prefix('{"prose": "x\\u00e9y"}'), "xéy")
        self.assertEqual(serve._prose_stream_prefix('{"other": 1}'), "")

    def _load_tree(self):
        root = Path(__file__).resolve().parent.parent
        return json.loads((root / "stories" / "scene_tree_glm47.json").read_text(encoding="utf-8"))

    def test_render_all_succeeds_all_scenes(self):
        import serve
        tree = self._load_tree()
        prose = ("The fog sat low on the harbour while Ilya watched the signal light. " * 5)

        class FakeLLM:
            calls = 0
            prompts = []
            prose_json = True
            def stream_send(self, prompt, on_reasoning=None):
                FakeLLM.calls += 1
                FakeLLM.prompts.append(prompt)
                if on_reasoning:
                    on_reasoning("thinking…")
                yield json.dumps({"prose": prose})
        old = serve.LLM
        serve.LLM = FakeLLM()
        try:
            results, stopped, err = serve._render_all({"tree": tree, "direction": "keep it quiet"})
        finally:
            serve.LLM = old
        self.assertIsNone(stopped)
        self.assertEqual(len(results), 12)
        self.assertEqual(FakeLLM.calls, 12)
        self.assertTrue(all("Reader direction (honour it without breaking the cue sheet): keep it quiet" in p
                            for p in FakeLLM.prompts))
        self.assertTrue(all("ONLY a JSON object" in p for p in FakeLLM.prompts))
        self.assertTrue(all(r == prose.strip() for r in results))

    def test_render_all_stops_at_scene1_after_retries(self):
        import serve
        tree = self._load_tree()

        class FakeLLM:
            calls = 0
            def stream_send(self, prompt, on_reasoning=None):
                FakeLLM.calls += 1
                if on_reasoning:
                    on_reasoning("thinking for a long time…")
                return
                yield
        old = serve.LLM
        serve.LLM = FakeLLM()
        events = []
        try:
            results, stopped, err = serve._render_all({"tree": tree, "max_attempts": 3},
                                                      emit=events.append)
        finally:
            serve.LLM = old
        self.assertEqual(results, [])
        self.assertEqual(stopped, 0)
        self.assertEqual(FakeLLM.calls, 3)  # retried scene 1 only; never advanced
        self.assertTrue(any(e.get("attempt_failed") for e in events))

    def test_render_scene_json_mode_unwraps_prose(self):
        import serve
        tree = self._load_tree()

        class FakeLLM:
            prose_json = True
            prompt = ""
            def complete(self, prompt):
                FakeLLM.prompt = prompt
                return json.dumps({"prose": 'Rendered. "Fog," she said.'})
        old = serve.LLM
        serve.LLM = FakeLLM()
        try:
            out = serve._render_scene({"tree": tree, "leaf_index": 0, "recent_prose": []})
        finally:
            serve.LLM = old
        self.assertEqual(out, 'Rendered. "Fog," she said.')
        self.assertIn("ONLY a JSON object", FakeLLM.prompt)
        self.assertIn("at least one spoken line", FakeLLM.prompt)

    def test_render_scene_uses_prose_prompt(self):
        import serve
        root = Path(__file__).resolve().parent.parent
        tree = json.loads((root / "stories" / "scene_tree_glm47.json").read_text(encoding="utf-8"))

        class FakeLLM:
            prompt = ""
            def complete(self, prompt):
                # object attribute assignment on class attr via instance below
                FakeLLM.prompt = prompt
                return "Rendered prose with <channel> tags."
        old = serve.LLM
        fake = FakeLLM()
        serve.LLM = fake
        try:
            out = serve._render_scene({"tree": tree, "leaf_index": 0, "recent_prose": []})
        finally:
            serve.LLM = old
        self.assertEqual(out, "Rendered prose with <channel> tags.")
        self.assertIn("SETUP & CATALYST", FakeLLM.prompt)
        self.assertIn("at least one spoken line", FakeLLM.prompt)
        self.assertIn("double quotation marks", FakeLLM.prompt)
        self.assertIn("FOCUS:", FakeLLM.prompt)

    def test_prepare_build_branch_config(self):
        import serve
        _, _, _, cfg, _ = serve._prepare_build(
            {"character_text": "card", "acts": 2, "beats_per_act": 3,
             "events_per_beat": 2, "scenes_per_event": 1})
        self.assertEqual((cfg.acts, cfg.beats_per_act, cfg.events_per_beat, cfg.scenes_per_event), (2, 3, 2, 1))
        with self.assertRaises(ValueError):
            serve._prepare_build({"character_text": "x", "acts": 99})


if __name__ == "__main__":
    unittest.main()
