# Design — ai-slop-vn-gen (fractal engine, DECIDED 2026-12-11)

Remake of `ai-roguelite` prompt engineering, reworked around a fractal
decomposition chain for tiny models. Supersedes the cumulative
premise→acts→events design and the earlier schedule/total-turns design.

## Settled decisions
- **Fractal expansion:** one node → a few children, recursively.
  premise/seed → acts → beats → events → scenes (cue sheets) → prose.
  Each call expands exactly one node; no call asks a tiny model to hold
  or count the whole story.
- **Stage 1:** world kernel + tone_compass (`01_world`, tone overridable
  in code), glossary + roles expansion, cast roster (seed-named members
  pinned first), then one isolated sandbox profile per character.
- **Stage 2:** acts strictly partition the seed; beats are telegraphic
  Objective/Friction/Shift cards; events are WHERE/ACTION/COUNTERPLAY/
  CONSEQUENCE; scenes are FOCUS/DYNAMIC/TURN/END STATE. No prose until
  leaves (stage 3 prompts 10/11 exist but are not run by the builder).
- **Pacing in code:** `get_phase(act, total_acts, beat, total_beats)` —
  setup/act1, escalation/middle, climax/final-act non-final beats,
  resolution only on the final beat. The model never decides pacing.
- **Branching factors, not totals:** leaf (scene) count =
  acts × beats_per_act × events_per_beat × scenes_per_event.
  `total_turns` survives only as the flattened playback adapter's
  event count (len of leaves).
- **Accumulating anti-repeat context:** each node prompt receives
  previous siblings' cue sheets with DO-NOT-REPEAT instructions.
  Downstream prompts drop the seed/global premise to stay lean.
- **Structured JSON per call** with tolerant extraction + one
  corrected retry, then a named GenerationError with a reply snippet.
- **Playback compat:** `generate_story()` flattens leaves into the
  older Story/Event shape so serve.py/terminal reader keep working
  with stored beats as fallback. The tree builder CLI outputs the raw
  SceneTree.
- Zero dependencies: Python ≥3.11 stdlib only. Sample outputs tracked
  in git so the repo runs with no model at all.

## Explicitly not built (yet)
Stage-3 rendering in the tree builder (prose/image prompts exist as
templates), PNG card ingestion/export, branching choices (linear),
save/resume, accounts/cloud.
