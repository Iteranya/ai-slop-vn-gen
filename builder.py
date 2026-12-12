"""Fractal scene-tree builder CLI — seed text in, scene tree JSON out.

    python builder.py character.txt
    python builder.py character.txt --acts 3 --beats-per-act 2 \
        --events-per-beat 2 --scenes-per-event 1 --premise "one-line premise"
    python builder.py --template template.json          (see template.example.json)

Stages 1-2 of the fractal engine only (prompts.py): world kernel +
tone compass, glossary/roles, sandboxed cast, then acts -> beats ->
events -> scenes as telegraphic cue sheets. NO prose rendering and NO
image generation. Leaf (scene) count = acts × beats × events × scenes.

The only required input is the seed/character text. Premise is optional
(the seed text itself is used as the premise input when omitted).
Output lands in stories/<slug>.json unless --output is given.
Provider: template "provider" > env > KoboldCpp default; key from
env/.env, never printed.
"""

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

from generator import GenerationError, generate_scene_tree
from llm import OpenAICompatibleLLM, load_api_key
from models import BranchConfig

ROOT = Path(__file__).resolve().parent


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_") or "scene_tree"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Build a fractal scene tree (world/cast sandboxing + acts/beats/events/scenes cue sheets)")
    ap.add_argument("seed_file", nargs="?", help="text file: character card / seed text")
    ap.add_argument("--template", default=None, help="JSON template (see template.example.json)")
    ap.add_argument("--title", default="")
    ap.add_argument("--premise", default="",
                    help="optional one-line premise (defaults to the seed text)")
    ap.add_argument("--tone-override", default="")
    ap.add_argument("--acts", type=int, default=None, help="branch factor: acts (default 3)")
    ap.add_argument("--beats-per-act", type=int, default=None, help="branch factor: beats per act (default 2)")
    ap.add_argument("--events-per-beat", type=int, default=None, help="branch factor: events per beat (default 2)")
    ap.add_argument("--scenes-per-event", type=int, default=None, help="branch factor: scenes per event (default 1)")
    ap.add_argument("--output", default=None, help="output file (bare filename -> stories/)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--quiet", action="store_true", help="don't echo streamed model text")
    args = ap.parse_args(argv)

    tpl = {}
    if args.template:
        tpl_path = Path(args.template)
        if not tpl_path.is_file():
            print(f"template not found: {tpl_path}", file=sys.stderr)
            return 2
        tpl = json.loads(tpl_path.read_text(encoding="utf-8"))

    if args.seed_file:
        seed_path = Path(args.seed_file)
        if not seed_path.is_file():
            print(f"seed file not found: {seed_path}", file=sys.stderr)
            return 2
        seed = seed_path.read_text(encoding="utf-8", errors="replace")
    else:
        seed = tpl.get("seed") or tpl.get("character_text") or ""

    if not seed.strip() or seed.strip().startswith("PASTE"):
        print("Nothing built — seed text is required: pass a character/seed file "
              "or fill template.seed", file=sys.stderr)
        return 2

    branch_tpl = tpl.get("branches") or {}
    def _bf(cli_val, key, default):
        return cli_val if cli_val is not None else int(tpl.get(key, branch_tpl.get(key, default)))
    cfg = BranchConfig(
        acts=_bf(args.acts, "acts", 3),
        beats_per_act=_bf(args.beats_per_act, "beats_per_act", 2),
        events_per_beat=_bf(args.events_per_beat, "events_per_beat", 2),
        scenes_per_event=_bf(args.scenes_per_event, "scenes_per_event", 1),
    )
    premise = args.premise or tpl.get("premise") or ""
    title = args.title or tpl.get("title") or ""
    tone_override = args.tone_override or tpl.get("tone_override") or ""

    provider = tpl.get("provider") or {}
    llm = OpenAICompatibleLLM(
        base_url=provider.get("base_url") or None,
        api_key=provider.get("api_key") or load_api_key(ROOT),
        model=args.model or provider.get("model") or None,
    )
    if not llm.base_url:
        llm.base_url = "http://localhost:5001/v1"
    if not llm.model:
        llm.model = "koboldcpp"

    def on_step(step):
        print(f"\n→ {step}", flush=True)

    def on_chunk(chunk):
        sys.stdout.write(chunk)
        sys.stdout.flush()

    print(f"Building scene tree with {llm.model} @ {llm.base_url} "
          f"({cfg.acts}×{cfg.beats_per_act}×{cfg.events_per_beat}×{cfg.scenes_per_event} = {cfg.total_scenes} scenes)…")
    try:
        tree = generate_scene_tree(
            seed=seed, llm=llm, premise=premise, title=title, config=cfg,
            tone_override=tone_override,
            on_step=on_step, on_chunk=None if args.quiet else on_chunk)
    except GenerationError as e:
        print(f"\nbuild failed — {e} | provider: {llm.model} @ {llm.base_url}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"\nbuild failed — {e}", file=sys.stderr)
        return 2

    out = args.output or tpl.get("output")
    if out:
        out_path = Path(out)
        if out_path.parent == Path("."):
            out_path = ROOT / "stories" / out_path
        elif not out_path.is_absolute():
            out_path = ROOT / out_path
    else:
        slug_src = tree.title or tree.premise or seed
        out_path = ROOT / "stories" / (_slug(slug_src[:60]) + "_scene_tree.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(tree), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    scenes = sum(len(e.scenes) for a in tree.acts for b in a.beats for e in b.events)
    print(f"\nSaved {out_path} — tone: {tree.world.tone_compass!r}; "
          f"{len(tree.acts)} acts, {len(tree.cast)} cast, {scenes} scenes "
          f"(no prose rendered)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
