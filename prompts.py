"""Prompts: Genre-agnostic fractal engine optimized for tiny/quantized models (3B-8B).

Design Principles:
1. Phase 1 (01-05) establishes world, tone_compass, and isolated character cards.
2. Phase 2 (06-09) partitions the plot and builds telegraphic TACTICAL CUE SHEETS
   (no prose!) using neutral dramatic mechanics (Objective, Friction, Shift, Turn).
3. {tone} controls the emotional palette (cozy, rom-com, thriller, grimdark, etc.).
4. {narrative_phase} controls pacing (keeping tension taut early on, unlocking
   earned resolution/payoff in the final act/beat).
5. Downstream steps (07-11) drop the global {seed} to stay lean (~800-1,200 tokens).

Output formats are plain text by default — labeled lines, numbered lists,
blank-line-separated cue cards. JSON is used ONLY where structure is real
(the cast roster's ID/name list). Demanding JSON for a single prose field
just makes tiny models waste tokens on escaping and break on stray quotes.
"""

SYSTEM = (
    "You are an automated narrative engine micro-service. Reply ONLY in the "
    "exact plain-text format requested. No JSON, no markdown, no wrappers, "
    "no chatter or commentary."
)

PROMPTS = {

# ==============================================================================
# PHASE 1: WORLD, TONE & SANDBOXED CAST
# ==============================================================================

"01_world": """\
INPUT (premise):
{premise}

TASK:
1. Define the world's core rules, physical realities, central pressures or charms,
   and what is at stake for ordinary people living here. Match the atmosphere implied
   by the premise—do not force it to be darker or lighter than intended.
2. Write a concise 1-sentence "tone compass" summarizing the genre, emotional mood,
   and boundary of this story (e.g., "Warm, defiant political drama; sharp stakes
   with earned hope, never nihilistic" or "Cozy comedic slice-of-life; witty banter").

OUTPUT FORMAT — reply with exactly these two labeled blocks, nothing else:
WORLD DETAILS: <the full rich world description>
TONE COMPASS: <one concise sentence defining the exact tone and emotional mood>
""",

"02_glossary": """\
INPUT (seed — authoritative source text):
{seed}

INPUT (tone compass):
{tone}

INPUT (world kernel):
{world_kernel}

TASK:
Describe the important terms of this world in rich plain text — factions with
competing interests, notable flora/fauna, key resources, places, and technology.
Explain what each term is, why people care about it, and what tension or value it creates,
staying true to the tone compass.

OUTPUT FORMAT — reply with ONLY the plain-text description. No labels, no JSON.
""",

"03_roles": """\
INPUT (seed — authoritative source text):
{seed}

INPUT (tone compass):
{tone}

INPUT (world kernel):
{world_kernel}

TASK:
Describe this society's primary roles and professions in rich plain text.
Focus on daily pressures, social friction, pride, and misunderstandings between roles.
Why do these professions clash, depend on each other, or distrust each other?

OUTPUT FORMAT — reply with ONLY the plain-text description. No labels, no JSON.
""",

"04_cast_roster": """\
INPUT (seed — authoritative source text):
{seed}

INPUT (tone compass):
{tone}

INPUT (world kernel):
{world_kernel}

INPUT (roles):
{roles}

TASK:
Create a cast of 4 people for this story. Give each a clear motive, a personal
blind spot or secret, and a reason their dynamic with others creates compelling scenes.
IMPORTANT: If the seed names mandatory cast members, they MUST be CHAR_01 and CHAR_02
in the order named, described as the seed specifies.

OUTPUT FORMAT — one block per person, blocks separated by a blank line:
CHAR_01
Name: <name>
Details: <role, core desire, personal flaw or blind spot>
""",

"05_character_sandbox": """\
INPUT (seed — authoritative source text):
{seed}

INPUT (tone compass):
{tone}

INPUT (world kernel):
{world_kernel}

INPUT (this single character to develop):
{single_cast_entry}

TASK:
Write a rich, detailed character profile for ONLY the character above.
- State their exact gender/pronouns clearly.
- What line or principle do they refuse to compromise on?
- What blind spot or self-deception shapes their choices?
- Describe their distinct physical mannerisms, speech cadence, and how they react under pressure.
DO NOT mention or invent any other cast members.

OUTPUT FORMAT — reply with ONLY the plain-text profile. No labels, no JSON.
""",

# ==============================================================================
# PHASE 2: FRACTAL DECOMPOSITION (TONE-AGNOSTIC TACTICAL CUE SHEETS)
# ==============================================================================

"06_acts": """\
INPUT (seed — authoritative plot spine):
{seed}

INPUT (tone compass):
{tone}

INPUT (world kernel):
{world_kernel}

INPUT (protagonist):
{protagonist_card}

TASK:
Partition the chronological timeline of the seed into exactly {branch_acts} NON-OVERLAPPING, sequential Acts matching the tone compass:
- Act 1: Covers ONLY the opening fraction (establishing the world/characters and the catalyst that disrupts the status quo).
- Middle Act(s): Covers the escalating struggle (opposing goals clash, plans hit unexpected complications, stakes deepen).
- Final Act: Covers ONLY the decisive climax and the earned resolution/aftermath.

CRITICAL RULES:
1. STRICT PARTITIONING: Never summarize the whole story in a single Act. Each Act owns ONLY its slice of time.
2. PACING DISCIPLINE: Do not resolve the central conflict inside Act 1 or Middle Acts. Save the resolution for the Final Act.
3. Act N must pick up cleanly where Act N-1 ended.

OUTPUT FORMAT — a numbered list, exactly {branch_acts} items, each summary on ONE line:
1. <chronological summary of Act 1>
2. <chronological summary of Act 2>
""",

"07_beats": """\
INPUT (tone compass):
{tone}

INPUT (current story phase):
{narrative_phase}

INPUT (current act to divide):
{act_data}

INPUT (previous beats already completed — DO NOT REPEAT):
{previous_beats}

TASK:
Divide this Act into exactly {branch_beats} tactical story beats fitting the current story phase and tone.
DO NOT WRITE PROSE OR FLUFF.
Output each beat as a concise 3-line dramatic card:
- OBJECTIVE: What the characters or factions are trying to achieve, protect, or resolve.
- FRICTION: The obstacle, opposing goal, misunderstanding, or pressure creating tension.
- SHIFT: The new reality or change in momentum at the end of this beat (connect using THEREFORE or BUT).

OUTPUT FORMAT — the beat cards separated by a blank line. Nothing else.
""",

"08_events": """\
INPUT (tone compass):
{tone}

INPUT (current story phase):
{narrative_phase}

INPUT (current beat):
{beat_data}

INPUT (previous events already completed — DO NOT REPEAT):
{previous_events}

TASK:
Turn this Beat into exactly {branch_events} concrete, sequential events fitting the current story phase and tone.
DO NOT WRITE PROSE.
Output each event as a strict 4-line action card:
- WHERE: Specific physical location.
- ACTION: What tangible choice, move, or conversation takes place.
- COUNTERPLAY: How the environment or another person pushes back, complicates, or responds unexpectedly.
- CONSEQUENCE: How the situation, relationship, or leverage stands differently afterward.

RULE: Time strictly moves forward. Never restage an event that already happened.

OUTPUT FORMAT — the event cards separated by a blank line. Nothing else.
""",

"09_scenes": """\
INPUT (tone compass):
{tone}

INPUT (current story phase):
{narrative_phase}

INPUT (valid character IDs):
{all_char_ids}

INPUT (current event to break down):
{event_data}

INPUT (previous scene cue sheets — DO NOT REPEAT):
{previous_scenes}

TASK:
Break this Event into exactly {branch_scenes} micro-scenes.
DO NOT WRITE STORY PROSE. Write a telegraphic Director's Cue Sheet for each scene:
- FOCUS: The immediate setting and visual focus of this moment.
- DYNAMIC: What Character A wants/communicates vs how Character B reacts or counters.
- TURN: A subtle shift, reveal, sensory clue, emotional breakthrough, or unexpected snag.
- END STATE: The exact physical positioning and emotional state at the final second.

OUTPUT FORMAT — one block per scene, blocks separated by a blank line. Each block starts with the characters present, then the cue lines:
CHARACTERS: <comma-separated valid IDs present, chosen ONLY from: {all_char_ids}>
- FOCUS: ...
- DYNAMIC: ...
- TURN: ...
- END STATE: ...
""",

# ==============================================================================
# PHASE 3: THE LEAF RENDER (DRAMATIZATION & IMAGING)
# ==============================================================================

"10_image_prompt": """\
INPUT (tone compass):
{tone}

INPUT (present characters and visual descriptors):
{active_character_details}

INPUT (immediate scene cue sheet):
{scene_details}

TASK:
Write one rich, visually evocative image-generation prompt for ONLY the scene above.
Match the lighting, color palette, mood, and posture to the tone compass and scene's emotional turn
(whether tense, warm, awe-inspiring, chaotic, or peaceful). Weave character visual details naturally.

OUTPUT FORMAT — reply with ONLY the plain-text image prompt. No labels, no JSON.
""",

"11_prose": """\
[TONE COMPASS]
{tone}

[CURRENT STORY PHASE]
{narrative_phase}

[ACTIVE CHARACTERS - RESPECT GENDERS & VOICE CADENCE]
{active_character_cards}

[IMMEDIATE PRIOR SCENE CONTEXT - PICK UP SEAMLESSLY]
{previous_scenes}

[DIRECTOR'S CUE SHEET - YOUR BLUEPRINT FOR THIS SCENE]
{scene_details}

TASK:
Transform the Director's Cue Sheet into rich, evocative literature prose matching the Tone Compass and Story Phase.

MANDATORY RULES:
1. DRAMATIZE, DO NOT COPY: Never copy the bullet headers (- FOCUS, - DYNAMIC, - TURN). Translate them into sensory detail, kinetic action, and living dialogue.
2. SHOW, DON'T TELL: Ground the reader in textures, light, ambient sound, body language, and subtext.
3. EARNED INTERACTION: Follow the Cue Sheet's dynamic and Story Phase. Do not force fake instant peace during escalation scenes, and do not withhold genuine warmth, humor, or relief during resolution scenes.
4. STRICT CONTINUITY: Pick up smoothly from the end of the previous scene without repeating its lines.
5. STRICT BOUNDARY: Dramatize ONLY this cue sheet. Stop when END STATE is reached.
6. SPOKEN WORD: Include at least one spoken line — either a brief dialogue exchange or a short spoken monologue (a character speaking aloud, even alone or to themselves). One or two lines is enough; do not overload the scene with speech, and do not skip speech entirely. If nobody else is present, use a monologue.
7. QUOTATION MARKS: Write all spoken dialogue and spoken monologue inside standard double quotation marks like "this". Do not use single quotes, em-dash dialogue, or indirect speech instead of quoted speech. Do not wrap the whole reply in quotes.

OUTPUT FORMAT — reply with ONLY the plain prose text. No labels, no JSON, no markdown.
""",
}


def fill(prompt_name: str, **variables) -> str:
    """Render PROMPTS[prompt_name], replacing {name} tokens only."""
    text = PROMPTS[prompt_name]
    for key, value in variables.items():
        text = text.replace("{" + key + "}", str(value))
    return text


# ---------------------------------------------------------------------------
# Back-compat runtime narration (serve.py / play_terminal.py still render
# flattened Story events; the fractal tree itself renders via 11_prose).
# ---------------------------------------------------------------------------

def narration_prompt(story, event, previous_beats, recent_prose, direction=""):
    persona = getattr(story, "persona", None)
    who = getattr(persona, "name", "") or "the character"
    prev = "\n".join(f"- {b}" for b in previous_beats) or "(none — this is the first turn)"
    recent = "\n\n".join(recent_prose[-2:]) or "(no prose yet)"
    total = getattr(story, "total_turns", 0) or len(getattr(story, "events", []) or [])
    beats = "\n".join(f"- {b}" for b in (getattr(event, "story", None) or [])) \
        or (getattr(event, "desc", "") or "")
    direction_block = (
        f"\nREADER DIRECTION for today (play it this way, without breaking the beat): {direction}\n"
        if direction.strip() else "")
    return f"""Write today's scene in a visual novel: 250-400 words of prose.
Rules: stay in character; honour today's beats exactly (same events, same outcome);
do not mention turn numbers, beats, prompts, or that you are an AI;
end on a quiet beat that lets the reader continue. Write only the prose.

STORY: {getattr(story, 'name', '')}
Premise: {getattr(story, 'desc', '')}

CHARACTER: {who}
Appearance: {getattr(persona, 'appearance', '') or ''}
Speech: {getattr(persona, 'speech_style', '') or ''}
Goal: {getattr(persona, 'goal', '') or ''}
Flaw: {getattr(persona, 'flaw', '') or ''}

WHAT ALREADY HAPPENED:
{prev}

RECENT PROSE:
{recent}

TODAY — Turn {getattr(event, 'turn', '')} of {total}, Act {getattr(event, 'act', '')}
Title: {getattr(event, 'name', '')}
Location: {getattr(event, 'location', '')}
Beats (must happen, in order):
{beats}
{direction_block}"""
