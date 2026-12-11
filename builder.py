"""Story builder CLI — character text + story request -> a story JSON
with one unique Event per turn, for however many turns you ask for.

    python builder.py character.txt --player-role "..." --character-role "..." \
        --relationship "..." --premise "..." --glossary-request "..." --turns 12
    python builder.py --template template.json          (see template.example.json)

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
from models import StoryRequest, WorldTerm
from schedule import DEFAULT_TOTAL_TURNS

ROOT = Path(__file__).resolve().parent


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_") or "story"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build a linear story JSON (one Event per turn)")
    ap.add_argument("character_file", nargs="?", help="text file with the character card/text")
    ap.add_argument("--template", default=None, help="JSON template (see template.example.json)")
    ap.add_argument("--title", default="")
    ap.add_argument("--player-role", default="")
    ap.add_argument("--character-role", default="")
    ap.add_argument("--relationship", default="")
    ap.add_argument("--premise", default="", help="story brief (folds into campaign_request)")
    ap.add_argument("--campaign-request", default="")
    ap.add_argument("--ending-hint", default="")
    ap.add_argument("--glossary-request", default="")
    ap.add_argument("--turns", type=int, default=None, help=f"story length in turns (default {DEFAULT_TOTAL_TURNS})")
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
        player_role=args.player_role or raw_req.get("player_role") or "",
        character_role=args.character_role or raw_req.get("character_role") or "",
        relationship=args.relationship or raw_req.get("relationship") or "",
        campaign_request=args.campaign_request or raw_req.get("campaign_request") or "",
        glossary_request=args.glossary_request or raw_req.get("glossary_request") or "",
        worldbuilding=[
            WorldTerm(term=w.get("term") or "", definition=w.get("definition") or w.get("desc") or "")
            for w in (raw_req.get("worldbuilding") or [])
            if isinstance(w, dict)
        ] or None,
        premise=args.premise or raw_req.get("premise") or "",
        ending_hint=args.ending_hint or raw_req.get("ending_hint") or "",
    )
    if request.premise and request.premise != request.campaign_request:
        request.campaign_request = (request.campaign_request + " " + request.premise).strip() \
            if request.campaign_request else request.premise
    if request.ending_hint and "Ending:" not in request.campaign_request:
        request.campaign_request = (request.campaign_request +
                                    f" Ending: {request.ending_hint}").strip()
    title = args.title or tpl.get("title") or ""
    total_turns = args.turns or tpl.get("total_turns") or DEFAULT_TOTAL_TURNS

    missing = []
    if not character_text.strip() or character_text.strip().startswith("PASTE"):
        missing.append("character text — pass a character file or fill template.character_text")
    if not request.player_role.strip():
        missing.append("request.player_role (--player-role)")
    if not request.character_role.strip():
        missing.append("request.character_role (--character-role)")
    if not request.relationship.strip():
        missing.append("request.relationship (--relationship)")
    if not request.campaign_request.strip():
        missing.append("request.campaign_request (--premise / --campaign-request)")
    terms = [w for w in (request.worldbuilding or []) if w.term.strip()]
    if not terms and not request.glossary_request.strip():
        missing.append("request.glossary_request — free text: what the builder should define (--glossary-request)")
    if missing:
        print("Nothing built — fill these in first:", file=sys.stderr)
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

    print(f"Building with {llm.model} @ {llm.base_url} ({total_turns} turns)…")
    try:
        story = generate_story(
            character_text, llm, request=request, title=title, total_turns=int(total_turns),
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
        out_path = ROOT / "stories" / (_slug(story.name) + ".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(story), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    glossary = len(story.request.worldbuilding or []) if story.request else 0
    print(f"\nSaved {out_path} — {story.name!r}: {len(story.events or [])} events, "
          f"{glossary} glossary terms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
