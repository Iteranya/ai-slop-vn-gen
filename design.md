# Design — ai-slop-vn-gen (DECIDED 2026-12-11, revised same day)

Remake of `ai-roguelite` with the RPG stripped out — but ONLY the RPG.

## Settled decisions
- **Stat is gone.** No stats, training, gates, checks, or random pool —
  nothing to fail at in a linear story.
- **Event stays**, redefined: exactly **one unique Event per turn**
  (no peculiar/special turns, no random-event pool). Every turn has its
  own event with its own name/place/situation/outcome.
- **Character creation + worldbuilding prompt engineering is kept**
  from ai-roguelite, ported faithfully:
  - Step 1 labeled-lines character-facts extraction → `Persona`
    (appearance, speech style, traits, goal, flaw, base prompt, short desc).
  - Step 2 numbered-list character arc over the story's turns.
  - The story request mechanism: human brief (player role, character
    role, relationship, campaign brief, glossary request) is
    *background* in early steps and *authoring instructions* in the
    events step, where the builder AI writes the RESOLVED request —
    including authored `worldbuilding` glossary definitions — into the
    output JSON. Parser merges resolved-wins / human-fallback.
    The runtime narrator reads the resolved glossary, never the ask.
- **Length is a parameter, not 30.** `total_turns` flows through
  prompts → generator → serve → builder CLI (`--turns`) →
  browser form. Default 30 (`DEFAULT_TOTAL_TURNS`), bounds 3..365.
  Act shape (opening/settle/rise/midpoint/climax/epilogue purposes)
  scales by relative position. The tracked sample happens to be a
  30-turn story; the code assumes no length anywhere (labels read
  `len(events)`/`total_turns`).
- The AI generates the **entire story upfront** (facts → resolved
  worldbuilding → premise → three act summaries → one unique event per
  turn, generated act-by-act with accumulating context). Prose is written **live per
  turn** at read time; the event's beats are the contract; narration
  off/failed → stored beats shown.
- Reader interaction: advance the turn, optional one-line direction
  nudge that cannot change the plot. Linear means linear.
- Zero dependencies: Python ≥3.11 stdlib only. One HTML file.
- A playable sample story is tracked in git (`stories/sample_first_month.json`,
  already in the new schema) so a fresh clone runs with no LLM.
- Repo: `Iteranya/ai-slop-vn-gen` (public, matching `ai-roguelite`).

## Explicitly not built
PNG card ingestion/export, image generation, branching choices,
save/resume mid-story, accounts/cloud.
