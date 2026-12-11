# AI Slop VN Gen

### *Linear visual novels, written upfront by AI and narrated live turn by turn*

A remake of [`ai-roguelite`](https://github.com/Iteranya/ai-roguelite) with
**only Stat removed**. The character-creation and worldbuilding prompt
engineering is the original's, ported faithfully:

1. **Character facts** — labeled-lines extraction from card text into a
   `Persona` (appearance, speech style, traits, goal, flaw, base prompt,
   short desc).
2. **Character arc** — a numbered list of what happens across the story's
   turns, shaped by your story request (player role, character role,
   relationship, campaign brief).
3. **Worldbuilding** — your free-text glossary request is background in
   steps 1–2, then becomes authoring instructions in the events step:
   the builder AI resolves your brief into final story data, including
   **authored `{term, definition}` glossary entries** that the runtime
   narrator then uses with their defined meanings.
4. **Events** — the deterministic schedule gives every turn exactly one
   slot, and the AI fills it with a **unique event** (own name, place,
   situation, outcome) — no random pool, no special/peculiar turns,
   no gates, no stats, nothing to fail.

**Length is a parameter.** Ask for 7 turns, 30 turns, or 60 — the act
shape (opening → settle → rise → midpoint turn → escalation → climax →
epilogue) scales with `total_turns`, which flows through the schedule,
prompts, generator, server, CLI (`--turns`), and the browser form.

Then you read it as a linear visual novel: each turn's prose is written
**live by the LLM** from that turn's pre-written beats (continuity from
earlier turns included). Narration off or broken? The stored beats show
instead and the story plays identically.

> Development disclosure: vibe-coded, same as the original. Human direction,
> machine typing, human judgment calls (particularly about the name).

## Quick start — no AI required

A complete sample story is tracked in git, so a fresh clone just works:

```
python serve.py            # browser VN: http://127.0.0.1:8000
python play_terminal.py    # same story, in your terminal (Enter = next turn)
```

## Generating your own story

Give it a character and a story request; it writes the whole story in
small model calls (facts → arc → events per act), sized for local models.

**Browser:** `python serve.py`, open the page, unfold *Build a new story*,
fill in the request (roles, relationship, brief, glossary request, length),
hit *Generate the story*.

**CLI:**

```
python builder.py character.txt \
  --player-role "a guest who has come to stay for the season" \
  --character-role "the disgraced heir running the family inn" \
  --relationship "strangers thrown together; the player only witnesses and nudges" \
  --premise "Slice-of-life drama, gentle and wry. One season. No romance subplot." \
  --ending-hint "She keeps the inn but changes what it is" \
  --glossary-request "the island, its ferry customs, the harbour company, local slang" \
  --turns 12
python builder.py --template template.example.json   # copy it to template.json first
```

Output is a plain JSON file in `stories/` — drop files in, the reader
picks them up with no registry edits. Copy `template.example.json` to
`template.json` (gitignored) for local provider overrides.

## Provider

Anything OpenAI-compatible. Defaults to local KoboldCpp
(`http://localhost:5001/v1`, model `koboldcpp`). Override via env
(`OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY`/`OPENROUTER_API_KEY`,
`OPENAI_TIMEOUT`, `OPENAI_MAX_TOKENS`), the `--model`/`--timeout` server
flags, or the in-page *AI provider* panel. Keys live in env/`.env`, stay
server-side, and are never returned by `/config`.

## Layout

```
serve.py           browser server: VN page, /narrate-stream (SSE), /build-story-stream, /config, story CRUD
index.html         the visual novel (single file, no build step)
builder.py         CLI story builder (--turns sets the length)
play_terminal.py   terminal reader (stored beats, or --llm for live narration)
generator.py       facts -> arc -> schedule -> events (+ resolved request); GenerationError with snippets
prompts.py         ported builder prompts (facts/arc/events) + live narration prompt, brief_block machinery
parser.py          persona/arc extraction, events-JSON enforcement, resolved-request merge
schedule.py        deterministic calendar: one Event slot per turn, any total_turns
models.py          Persona / Event / WorldTerm / StoryRequest / Story (ai-roguelite's, minus Stat)
llm.py             stdlib OpenAI-compatible client (streaming, reasoning deltas)
stories/           story JSON files (sample_first_month.json is tracked — it just runs)
tests/             stdlib unittest suite (fake-LLM end-to-end at variable lengths)
```

## Endpoints

| Route | What |
|---|---|
| `GET /` | the VN page |
| `GET /stories.json`, `GET /story?file=` | list/read story files |
| `POST /story-save`, `POST /story-delete` | CRUD (saves keep a `.bak`) |
| `POST /narrate-stream` | SSE live prose for one turn (payload: `story`, `turn`) |
| `POST /build-story-stream` | SSE story generation (payload: `character_text`, `request`, `total_turns`) — `/build-story` is one-shot |
| `POST /config` | set provider base/model/key in memory |

## Tests

```
python -m unittest discover -s tests -v
```

## Not built (on purpose, for now)

PNG character-card parsing/export, image generation, branching choices
(it's *linear*), save/resume mid-story, accounts/cloud. Zero dependencies —
Python ≥3.11 stdlib only.
