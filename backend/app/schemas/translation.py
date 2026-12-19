from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field

from .common import APIModel, LanguageCode


class GlossToTextRequest(APIModel):
    glosses: list[str] = Field(min_length=1, max_length=64, description="user-confirmed gloss tokens, in order")
    target_language: LanguageCode = "en"
    use_llm: bool = True


class GlossToTextResponse(APIModel):
    confirmed_glosses: list[str] = Field(description="echo of the confirmed input; never modified")
    text: str
    target_language: LanguageCode
    method: Literal["llm", "rule_based"]
    is_inferred: bool = Field(description="true when wording beyond the literal glosses was inferred by the LLM")
    literal_text: str = Field(description="deterministic gloss-by-gloss rendering, always available")
    llm_model: Optional[str] = None
    confidence: Optional[Literal["high", "medium", "low"]] = None
    notes: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float


class PlaybackItem(APIModel):
    index: int
    kind: Literal["sign", "fingerspell_letter", "text_fallback"]
    gloss: Optional[str] = None
    label: str
    source_text: str
    asset_id: Optional[str] = None
    asset_url: Optional[str] = None
    asset_type: Optional[str] = None
    duration_ms: int
    attribution: Optional[str] = None
    license: Optional[str] = None
    notice: Optional[str] = Field(default=None, description="user-facing warning, e.g. text fallback is not a sign")


class PlaybackPlan(APIModel):
    items: list[PlaybackItem]
    total_duration_ms: int
    has_fallbacks: bool


class GlossToken(APIModel):
    source_text: str
    gloss: Optional[str] = None
    kind: Literal["sign", "fingerspell", "text_fallback"]
    matched_by: Optional[Literal["exact", "synonym", "lemma", "phrase", "llm"]] = None
    has_validated_asset: bool = False


class TextToGlossRequest(APIModel):
    text: str = Field(min_length=1, max_length=500)
    source_language: LanguageCode = "en"
    use_llm: bool = False


class TextToGlossResponse(APIModel):
    text: str
    source_language: LanguageCode
    method: Literal["rule_based", "llm"]
    gloss_sequence: list[str]
    tokens: list[GlossToken]
    unsupported_words: list[str]
    warnings: list[str] = Field(default_factory=list)
    playback: PlaybackPlan
    latency_ms: float
