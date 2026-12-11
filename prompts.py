"""Prompt templates — the tweak zone.

Generation is 3 small jobs (facts / premise / day beats per act) so small
local models can run it. Runtime narration is a 4th job: write today's
scene prose from that day's beat, live.
"""

from models import Character, DayScene, Story, StoryRequest
from schedule import DaySlot, slots_to_lines


def character_prompt(text: str) -> str:
    return f"""STEP 1 — CHARACTER FACTS
Read the character text below and extract clean facts about the main character.
Reply with exactly these labeled lines, one per line, nothing else:
NAME: <name>
DESCRIPTION: <2-3 sentences: who they are>
PERSONALITY: <how they act, 1-2 sentences>
SPEECH: <how they talk: tone, habits, catchphrases>
APPEARANCE: <visible description: hair, eyes, build, typical clothes>
TRAITS: <comma-separated traits>
GOAL: <what they want most>
FLAW: <the weakness that will cause trouble this month>

CHARACTER TEXT:
{text}"""


def _character_block(c: Character) -> str:
    traits = ", ".join(c.traits or [])
    return "\n".join([
        f"Name: {c.name}",
        f"Who: {c.description}",
        f"Personality: {c.personality}",
        f"Speech: {c.speech_style}",
        f"Appearance: {c.appearance}",
        f"Traits: {traits}",
        f"Goal: {c.goal}",
        f"Flaw: {c.flaw}",
    ]).strip()


def _request_block(r: StoryRequest | None) -> str:
    if r is None:
        return ""
    lines = []
    if r.genre:
        lines.append(f"Genre: {r.genre}")
    if r.tone:
        lines.append(f"Tone: {r.tone}")
    if r.premise:
        lines.append(f"Premise (human brief): {r.premise}")
    if r.ending_hint:
        lines.append(f"Ending hint: {r.ending_hint}")
    if r.user_notes:
        lines.append(f"Notes: {r.user_notes}")
    return "\n".join(lines)


def premise_prompt(c: Character, r: StoryRequest | None) -> str:
    return f"""STEP 2 — STORY PREMISE AND ENDING
Invent a one-month story (exactly 30 days) for this character, following the brief.
Reply with exactly these labeled lines, nothing else:
TITLE: <short evocative title>
PREMISE: <2-3 sentences: what happens over the month, what is at stake>
ENDING: <2-3 sentences: how day 30 resolves it — must honour the ending hint if given>
GENRE: <genre label>
TONE: <tone label>

CHARACTER:
{_character_block(c)}

BRIEF:
{_request_block(r)}"""


def days_prompt(c: Character, premise: str, ending: str,
                slots: list[DaySlot]) -> str:
    return f"""STEP 3 — DAY BEATS
Below is a fixed 30-day calendar (only your slice of it). For EACH day listed,
write one line in EXACTLY this format:
Day <n> | <short title> | <location> | <mood> | <one-sentence beat: what happens this day>
Rules: one line per day, in order, no extra text. Beats must form one continuous
story arc from the opening purpose to the ending. Do not renumber days.

STORY PREMISE: {premise}
ENDING (day 30 must land here): {ending}

CHARACTER:
{_character_block(c)}

YOUR DAYS:
{slots_to_lines(slots)}"""


def narration_prompt(story: Story, scene: DayScene,
                     previous_beats: list[str], recent_prose: list[str],
                     direction: str = "") -> str:
    c = story.character or Character()
    prev = "\n".join(f"- {b}" for b in previous_beats) or "(none — this is day 1)"
    recent = "\n\n".join(recent_prose[-2:]) or "(no prose yet)"
    direction_block = (
        f"\nREADER DIRECTION for today (play it this way, without breaking the beat): {direction}\n"
        if direction.strip() else ""
    )
    return f"""Write today's scene in a visual novel: 250-400 words of prose.
Rules: stay in character; honour today's beat exactly (same events, same outcome);
do not mention day numbers, stats, beats, prompts, or that you are an AI;
end on a quiet beat that lets the reader continue. Write only the prose.

STORY: {story.title}
Premise: {story.premise}
Ending we are heading for: {story.ending}

CHARACTER:
{_character_block(c)}

WHAT ALREADY HAPPENED:
{prev}

RECENT PROSE:
{recent}

TODAY — Day {scene.day} of {len(story.days)}, Act {scene.act}
Title: {scene.title}
Location: {scene.location}
Mood: {scene.mood or 'neutral'}
Beat (must happen): {scene.beat}
{direction_block}"""
