# Design — ai-slop-vn-gen (DECIDED 2026-12-11)

Remake of `ai-roguelite` with the RPG stripped out.

## Settled decisions
- A story is **30 days = one month**, told as a **linear visual novel**.
  No stats, no training loop, no gates, no random pool, no fail state.
- The AI generates the **entire story arc upfront**: premise, ending, and a
  beat for every one of the 30 days. Code (not the LLM) owns the calendar:
  act boundaries, day numbering, and each day's narrative purpose are fixed
  slots the LLM merely fills with titles/locations/mood/beats.
- Prose is written **live, per day**, at read time (`/narrate-stream`).
  The beat for that day is the contract; the narrator may not contradict it.
  Narration off/failed → the stored beat/fallback text is shown instead.
- The reader's only interaction is advancing the day, optionally typing a
  one-line "direction" nudging how today's scene is played. It cannot
  change the plot — linear means linear.
- Zero dependencies: Python ≥3.11 stdlib only (`urllib` LLM client,
  `http.server`). One HTML file, no build step.
- A playable sample story (`stories/sample_first_month.json`) is **tracked
  in git** so a fresh clone runs with no LLM and no setup.
- Repo: `Iteranya/ai-slop-vn-gen` (public, matching `ai-roguelite`).

## Explicitly not built
PNG card ingestion/export, image generation, branching choices,
save/resume of a half-read month, accounts/cloud.
