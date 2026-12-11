# AI Slop VN Gen

### *30-day linear visual novels, written live by AI*

A remake of [`ai-roguelite`](https://github.com/Iteranya/ai-roguelite) with the
RPG ripped out. No stats, no training, no gates, no random events, no fail
state. Instead:

1. **The AI writes the entire story upfront** — a premise, an ending, and one
   beat for every day of a 30-day month.
2. **You read it as a linear visual novel**, one day at a time.
3. **Each day's prose is written live, in realtime**, by the LLM — honouring
   that day's pre-written beat. Narration off or broken? You get the beat
   prose instead, and the story plays identically.

The one thing code owns outright (as in the original) is the calendar:
`schedule.py` fixes all 30 days' acts and narrative purposes before any prose
exists. The model fills titles, locations, moods, and beats into those slots;
it never invents the structure.

> Development disclosure: vibe-coded, same as the original. Human direction,
> machine typing, human judgment calls (particularly about the name).

## Quick start — no AI required

A complete sample story is tracked in git, so a fresh clone just works:

```
python serve.py            # browser VN: http://127.0.0.1:8000
python play_terminal.py    # same story, in your terminal (Enter = next day)
```

## Generating your own story

Give it a character and a premise; it writes the month in 5 small model calls
(facts → premise/ending → day beats per act), sized for small local models.

**Browser:** `python serve.py`, open the page, unfold *Build a new 30-day
story*, fill it in, hit *Generate the month*.

**CLI:**

```
python builder.py character.txt --premise "She inherits a lighthouse café for one month"
python builder.py --template template.example.json   # copy it to template.json first
```

Output is a plain JSON file in `stories/` — drop files in, the game and the
builder pick them up with no registry edits. Copy `template.example.json` to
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
builder.py         CLI story builder
play_terminal.py   terminal reader (fallback prose, or --llm for live narration)
generator.py       facts -> premise -> day beats; GenerationError with reply snippets
prompts.py         generation + per-day narration prompts
parser.py          enforces the 30-day slots on whatever the model returned
schedule.py        the fixed 30-day calendar (acts, purposes, mood hints)
models.py          Story / Character / DayScene dataclasses + dict builder
llm.py             stdlib OpenAI-compatible client (streaming, reasoning deltas)
stories/           story JSON files (sample_first_month.json is tracked — it just runs)
tests/             stdlib unittest suite (fake-LLM end-to-end included)
```

## Endpoints

| Route | What |
|---|---|
| `GET /` | the VN page |
| `GET /stories.json`, `GET /story?file=` | list/read story files |
| `POST /story-save`, `POST /story-delete` | studio-less CRUD (saves keep a `.bak`) |
| `POST /narrate-stream` | SSE live prose for one day |
| `POST /build-story-stream` | SSE story generation with step/chunk events (`/build-story` = one-shot) |
| `POST /config` | set provider base/model/key in memory |

## Tests

```
python -m unittest discover -s tests -v
```

## Not built (on purpose, for now)

PNG character-card parsing/export, image generation, branching choices
(it's *linear*), save/resume mid-month, accounts/cloud. Zero dependencies —
Python ≥3.11 stdlib only.
