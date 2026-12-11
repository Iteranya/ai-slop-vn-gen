"""Story builder CLI — character text + premise -> a 30-day story JSON.

    python builder.py character.txt --premise "She inherits a lighthouse café for one month"
    python builder.py --template template.json          (see template.example.json)
    python builder.py character.txt --premise "..." --title "One Month at Selkie Light"

Output lands in stories/<slug>.json unless --output is given (bare filename
goes to stories/). Provider defaults mirror serve.py: KoboldCpp at
http://localhost:5001/v1 — override with OPENAI_BASE_URL / OPENAI_MODEL /
OPENAI_TIMEOUT env vars, --model, or a template's "provider" block.
The API key comes from env/.env and is never printed.
"""

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

from generator import GenerationError, generate_story
from llm import OpenAICompatibleLLM, load_api_key
from models import StoryRequest

ROOT = Path(__file__).resolve().parent


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_") or "story"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build a 30-day linear story JSON")
    ap.add_argument("character_file", nargs="?", help="text file with the character card/text")
    ap.add_argument("--template", default=None, help="JSON template (see template.example.json)")
    ap.add_argument("--title", default="")
    ap.add_argument("--genre", default="")
    ap.add_argument("--tone", default="")
    ap.add_argument("--premise", default="")
    ap.add_argument("--ending-hint", default="")
    ap.add_argument("--notes", default="")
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

    if args.character_file:
        card_path = Path(args.character_file)
        if not card_path.is_file():
            print(f"character file not found: {card_path}", file=sys.stderr)
            return 2
        character_text = card_path.read_text(encoding="utf-8", errors="replace")
    else:
        character_text = tpl.get("character_text") or ""

    raw_req = tpl.get("request") or {}
    request = StoryRequest(
        genre=args.genre or raw_req.get("genre") or "",
        tone=args.tone or raw_req.get("tone") or "",
        premise=args.premise or raw_req.get("premise") or "",
        ending_hint=args.ending_hint or raw_req.get("ending_hint") or "",
        user_notes=args.notes or raw_req.get("user_notes") or "",
    )
    title = args.title or tpl.get("title") or ""

    missing = []
    if not character_text.strip() or character_text.strip().startswith("PASTE"):
        missing.append("character text — pass a character file or fill template.character_text")
    if not request.premise.strip():
        missing.append("premise — one line: what happens over the month? (--premise)")
    if missing:
        print("Nothing built — missing:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        return 2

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

    print(f"Building with {llm.model} @ {llm.base_url} …")
    try:
        story = generate_story(
            character_text, llm, request=request, title=title,
            on_step=on_step, on_chunk=None if args.quiet else on_chunk)
    except GenerationError as e:
        print(f"\nbuild failed — {e} | provider: {llm.model} @ {llm.base_url}", file=sys.stderr)
        return 1

    out = args.output or tpl.get("output")
    if out:
        out_path = Path(out)
        if out_path.parent == Path("."):
            out_path = ROOT / "stories" / out_path
        elif not out_path.is_absolute():
            out_path = ROOT / out_path
    else:
        out_path = ROOT / "stories" / (_slug(story.title) + ".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(story), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"\nSaved {out_path} — {story.title!r}: {len(story.days)} days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
