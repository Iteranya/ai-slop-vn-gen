# AI Slop VN Gen

### *Fractal scene trees for tiny models — world → cast → acts → beats → events → scenes*

A narrative engine built for small/quantized LLMs (3B–8B class). Instead of asking a tiny model for a whole story, it expands **one node at a time**: each call turns one prompt-node into a few children, recursively, until the leaves are director's cue sheets. Prose rendering (stage 3) is deliberately not part of the tree builder.

> Development disclosure: vibe-coded. Human direction, machine typing, human judgment calls (particularly about the name).

## The fractal chain (prompts.py)

**Stage 1 — world, tone & sandboxed cast**
1. `01_world` — premise → `world_details` + one-sentence `tone_compass` (overridable)
2. `02_glossary`, `03_roles` — expand the world kernel into terms and professions
3. `04_cast_roster` — cast of 4; seed-named mandatory members pinned to CHAR_01/CHAR_02
4. `05_character_sandbox` — one isolated profile per cast member (no cross-mentions)

**Stage 2 — fractal decomposition (telegraphic cue sheets, no prose)**
5. `06_acts` — partition the seed into exactly N acts, strict non-overlapping slices
6. `07_beats` — each act → beats of OBJECTIVE / FRICTION / SHIFT
7. `08_events` — each beat → events of WHERE / ACTION / COUNTERPLAY / CONSEQUENCE
8. `09_scenes` — each event → scenes of FOCUS / DYNAMIC / TURN / END STATE (+ valid char IDs)

Pacing is computed in code (`get_phase`: setup → escalation → climax → resolution only on the final beat of the final act), never left to the model. Each level receives the previous siblings as DO-NOT-REPEAT context. Leaf count = `acts × beats_per_act × events_per_beat × scenes_per_event` — you set branching factors, not a turn total.

**Stage 3 — leaf render (not run by the tree builder)**
`10_image_prompt` and `11_prose` exist in `prompts.py` for when rendering is wired up.

## Build a scene tree

```
python builder.py character.txt
python builder.py character.txt --acts 3 --beats-per-act 2 --events-per-beat 2 --scenes-per-event 1
python builder.py --template template.example.json
```

Character/seed text is the only required input. Premise defaults to the seed text itself. Output: JSON tree in `stories/` (world spec, sandboxed cast, act→beat→event→scene cue sheets). No prose is rendered.

Provider: anything OpenAI-compatible (template `provider` > env > KoboldCpp `http://localhost:5001/v1` default). Keys stay server-side / in `.env`, never printed.

## Play the sample (flattened adapter)

`serve.py` still serves a playable VN: its builder runs the same fractal engine and flattens leaf scenes into playable events (stored cue beats as fallback prose).

```
python serve.py            # http://127.0.0.1:8000
python play_terminal.py    # sample story in the terminal
```

`stories/sample_first_month.json` and `stories/live_story_glm47.json` are tracked sample outputs.

## Layout

```
prompts.py       01-11 fractal prompt templates + fill() (+ narration compat)
generator.py     stage 1-2 orchestrator (JSON queries, phase code, retry), generate_story adapter
models.py        Persona/Event/Story (playback) + SceneTree/BranchConfig (fractal tree)
parser.py        cue-sheet parsing, tolerant JSON extraction, legacy list parsers
builder.py       CLI: seed text -> scene-tree JSON (branch-factor flags)
serve.py         web VN + builder endpoint (flattened adapter), provider config
llm.py           stdlib OpenAI-compatible client (streaming, reasoning deltas)
index.html       browser VN (single file)
play_terminal.py terminal reader for flattened stories
tests/           fake-LLM tests: phase rules, cue parsing, tree product, context accumulation
```

## Tests

```
python -m unittest discover -s tests -v
```

Fake-LLM tests prove plumbing and context routing. Live runs against real tiny models are the real proof — per-step parse success on the target model is what counts.
