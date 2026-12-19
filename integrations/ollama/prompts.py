"""Prompts and structured-output schemas for the local LLM.

Design rules enforced here and re-checked in code (backend/app/services/language.py):
  * Confirmed sign glosses are the ground truth. The LLM may add only grammatical
    function words / inflection needed for fluency; it must not add facts, names,
    places, times, numbers or sentiments that the glosses do not express.
  * The LLM must account for every confirmed gloss, in order (gloss_alignment).
  * Output is JSON matching the schema below; anything else is rejected.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class GlossAlignment(BaseModel):
    gloss: str
    rendered_as: str = Field(description="the word(s) in the output sentence that express this gloss")


class GlossToTextLLM(BaseModel):
    sentence: str = Field(description="fluent sentence in the target language")
    gloss_alignment: list[GlossAlignment]
    added_words: list[str] = Field(default_factory=list,
                                   description="words added for grammar only (articles, auxiliaries, particles)")
    confidence: Literal["high", "medium", "low"]
    notes: Optional[str] = None


class TextToGlossItem(BaseModel):
    source_text: str
    gloss: Optional[str] = Field(description="a gloss from the allowed list, or null if no allowed gloss fits")


class TextToGlossLLM(BaseModel):
    items: list[TextToGlossItem]


LANG_NAMES = {"en": "English", "ta": "Tamil (தமிழ்)"}


def gloss_to_text_messages(glosses: list[str], meanings: dict[str, str], target_language: str) -> tuple[str, str]:
    lang = LANG_NAMES[target_language]
    system = (
        "You convert a sequence of Indian Sign Language (ISL) glosses, which a deaf user has explicitly "
        f"confirmed, into one natural {lang} sentence.\n"
        "Strict rules:\n"
        "1. Every gloss must be expressed, in the same order of meaning. Do not drop or replace any gloss.\n"
        "2. You may only add grammatical function words (articles, auxiliaries, pronouns implied by the "
        "glosses, particles, punctuation) and inflections. Do NOT add new facts, names, places, times, "
        "numbers, emotions, or intentions.\n"
        "3. ISL glosses often omit function words and may use topic-comment order; reorder only if needed "
        "for grammaticality, without changing meaning.\n"
        "4. If the meaning is ambiguous, choose the most literal reading and set confidence to 'low'.\n"
        "5. Respond only with JSON matching the given schema. gloss_alignment must contain exactly one entry "
        "per input gloss, in input order, using the gloss ids verbatim."
    )
    gloss_lines = "\n".join(f"- {g}: {meanings.get(g, g.lower().replace('_', ' '))}" for g in glosses)
    user = (
        f"Confirmed glosses in order:\n{' '.join(glosses)}\n\nGloss meanings:\n{gloss_lines}\n\n"
        f"Target language: {lang}."
    )
    return system, user


def text_to_gloss_messages(text: str, source_language: str, vocabulary: dict[str, str]) -> tuple[str, str]:
    lang = LANG_NAMES[source_language]
    allowed = "\n".join(f"- {g}: {meaning}" for g, meaning in sorted(vocabulary.items()))
    system = (
        f"You map a {lang} sentence onto a CLOSED vocabulary of Indian Sign Language glosses.\n"
        "Rules:\n"
        "1. Split the sentence into meaningful words/phrases (skip pure function words such as articles "
        "and auxiliaries).\n"
        "2. For each, output the gloss from the allowed list with the SAME meaning, or null if none matches. "
        "Never invent glosses, never pick a gloss with a merely related meaning.\n"
        "3. Keep the order of the source sentence.\n"
        "4. Respond only with JSON matching the schema."
    )
    user = f"Allowed glosses:\n{allowed}\n\nSentence ({lang}): {text}"
    return system, user
