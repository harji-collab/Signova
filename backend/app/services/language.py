"""Gloss <-> natural language conversion with an optional, strictly-validated local LLM.

Invariants:
  * Confirmed glosses are returned unchanged; the LLM can only *suggest* a sentence.
  * LLM output is rejected (deterministic fallback used) if it drops, reorders or
    substitutes a confirmed gloss, or (English) introduces undeclared content words.
  * Text -> gloss only ever yields glosses from the usable (validated) vocabulary.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from integrations.ollama.client import OllamaClient, OllamaError
from integrations.ollama.prompts import (
    GlossToTextLLM,
    TextToGlossLLM,
    gloss_to_text_messages,
    text_to_gloss_messages,
)
from ml.vocabulary import Vocabulary, compose

from .assets import AssetService

log = logging.getLogger("signova.language")

EN_STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being", "to", "of", "do", "does",
    "did", "will", "shall", "would", "should", "can", "could", "may", "might", "must", "and", "or", "but",
    "so", "it", "its", "this", "that", "these", "those", "there", "here", "very", "just", "really", "at",
    "in", "on", "for", "with", "from", "by", "as", "about", "into", "some", "any", "has", "have", "had",
}
# words an LLM may add for English grammar without changing meaning
EN_FUNCTION_WORDS = EN_STOPWORDS | {
    "i", "me", "my", "you", "your", "we", "us", "our", "he", "him", "his", "she", "her", "they", "them",
    "their", "it's", "i'm", "you're", "don't", "doesn't", "didn't", "not", "please", "if", "then", "than",
    "up", "out", "too", "also", "now", "what's", "where's", "who's", "let's", "need", "want", "is",
}
_WORD_RE = re.compile(r"[A-Za-z']+|[\u0B80-\u0BFF]+")
_TA_PLURAL = "கள்"


def _norm(s: str) -> str:
    return s.strip().lower()


class LanguageService:
    def __init__(self, vocabulary: Vocabulary, assets: AssetService, ollama: OllamaClient | None,
                 llm_enabled: bool = True):
        self.vocabulary = vocabulary
        self.assets = assets
        self.ollama = ollama
        self.llm_enabled = llm_enabled and ollama is not None

    # ---- indices ----------------------------------------------------------------------------
    def _index(self, language: str) -> dict[tuple[str, ...], str]:
        idx: dict[tuple[str, ...], str] = {}
        for e in self.vocabulary.usable_entries():
            if language == "en":
                phrases = [e.english, *e.english_synonyms, e.gloss.replace("_", " ")]
            else:
                phrases = [p for p in [e.tamil, *e.tamil_synonyms] if p]
            for p in phrases:
                key = tuple(_WORD_RE.findall(_norm(p)))
                if key and key not in idx:
                    idx[key] = e.gloss
        return idx

    @staticmethod
    def _en_lemmas(w: str) -> list[str]:
        out = []
        if w.endswith("ies") and len(w) > 4:
            out.append(w[:-3] + "y")
        if w.endswith("es") and len(w) > 3:
            out.append(w[:-2])
        if w.endswith("s") and len(w) > 3:
            out.append(w[:-1])
        if w.endswith("ing") and len(w) > 5:
            out.extend([w[:-3], w[:-3] + "e"])
        if w.endswith("ed") and len(w) > 4:
            out.extend([w[:-2], w[:-1]])
        return out

    # ---- text -> gloss -------------------------------------------------------------------------
    def _rule_text_to_gloss(self, text: str, language: str) -> list[dict]:
        words = _WORD_RE.findall(_norm(text))
        idx = self._index(language)
        max_n = max((len(k) for k in idx), default=1)
        tokens: list[dict] = []
        i = 0
        while i < len(words):
            matched = False
            for n in range(min(max_n, len(words) - i), 0, -1):
                key = tuple(words[i:i + n])
                if key in idx:
                    gl = idx[key]
                    entry = self.vocabulary.get(gl)
                    primary = entry and tuple(_WORD_RE.findall(_norm(entry.english if language == "en" else (entry.tamil or "")))) == key
                    how = "phrase" if n > 1 else ("exact" if primary else "synonym")
                    tokens.append({"source_text": " ".join(key), "gloss": gl, "kind": "sign", "matched_by": how})
                    i += n
                    matched = True
                    break
            if matched:
                continue
            w = words[i]
            lemma_gloss = None
            if language == "en":
                for lem in self._en_lemmas(w):
                    if (lem,) in idx:
                        lemma_gloss = idx[(lem,)]
                        break
            elif w.endswith(_TA_PLURAL) and (w[: -len(_TA_PLURAL)],) in idx:
                lemma_gloss = idx[(w[: -len(_TA_PLURAL)],)]
            if lemma_gloss:
                tokens.append({"source_text": w, "gloss": lemma_gloss, "kind": "sign", "matched_by": "lemma"})
            elif language == "en" and w in EN_STOPWORDS:
                pass  # grammatical word with no sign equivalent in this vocabulary
            else:
                tokens.append({"source_text": w, "gloss": None, "kind": "text_fallback", "matched_by": None})
            i += 1
        return tokens

    async def _llm_text_to_gloss(self, text: str, language: str) -> tuple[list[dict], list[str]]:
        usable = {e.gloss: e.english for e in self.vocabulary.usable_entries()}
        if not usable:
            raise OllamaError("no usable (validated) vocabulary to map onto")
        system, user = text_to_gloss_messages(text, language, usable)
        out = await self.ollama.chat_json(system, user, TextToGlossLLM)  # type: ignore[union-attr]
        tokens, warnings = [], []
        for item in out.items:
            g = item.gloss
            if g is not None and g not in usable:
                warnings.append(f"LLM proposed '{g}', which is not a usable vocabulary gloss; ignored")
                g = None
            if not item.source_text.strip():
                continue
            tokens.append({"source_text": item.source_text.strip(), "gloss": g,
                           "kind": "sign" if g else "text_fallback", "matched_by": "llm" if g else None})
        if not tokens:
            raise OllamaError("LLM returned no tokens")
        return tokens, warnings

    async def text_to_gloss(self, text: str, source_language: str, use_llm: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        warnings: list[str] = []
        method = "rule_based"
        tokens: list[dict] | None = None
        if use_llm:
            if not self.llm_enabled:
                warnings.append("LLM is disabled; used rule-based mapping")
            else:
                try:
                    tokens, w = await self._llm_text_to_gloss(text, source_language)
                    warnings.extend(w)
                    method = "llm"
                except OllamaError as exc:
                    warnings.append(f"LLM unavailable ({exc}); used rule-based mapping")
        if tokens is None:
            tokens = self._rule_text_to_gloss(text, source_language)
        if not self.vocabulary.usable_entries():
            warnings.append("No validated signs in the vocabulary yet; every word is shown as a text fallback.")
        fs_available = self.assets.fingerspelling_available()
        validated = self.assets.validated_map(t["gloss"] for t in tokens if t["gloss"])
        for t in tokens:
            if t["gloss"] is None and fs_available and source_language == "en":
                t["kind"] = "fingerspell"
            t["has_validated_asset"] = bool(t["gloss"] and t["gloss"] in validated)
        if source_language == "ta" and method == "rule_based":
            warnings.append("Tamil rule-based mapping only matches exact vocabulary words; enable the LLM for better coverage.")
        plan = self.assets.playback_plan(tokens, source_language)
        return {
            "text": text,
            "source_language": source_language,
            "method": method,
            "gloss_sequence": [t["gloss"] for t in tokens if t["gloss"]],
            "tokens": tokens,
            "unsupported_words": [t["source_text"] for t in tokens if not t["gloss"]],
            "warnings": warnings,
            "playback": plan,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    # ---- gloss -> text -------------------------------------------------------------------------
    def literal(self, glosses: list[str], language: str) -> tuple[str, list[str]]:
        words, warnings = [], []
        for g, spelled in compose(glosses):
            if spelled is not None:  # fingerspelled word / number: rendered exactly as spelled
                words.append(spelled)
                continue
            e = self.vocabulary.get(g)
            if e is None:
                words.append(g.lower().replace("_", " "))
                warnings.append(f"{g} is not in the vocabulary")
            elif language == "ta":
                if e.tamil:
                    words.append(e.tamil)
                else:
                    words.append(e.english)
                    warnings.append(f"No Tamil rendering for {g}; English used")
            else:
                words.append(e.english)
        text = " ".join(words)
        if language == "en" and text:
            text = text[0].upper() + text[1:]
        return (text + "." if text and not text.endswith((".", "?", "!")) else text), warnings

    def unexplained_words(self, out: GlossToTextLLM) -> tuple[int, int]:
        """(words not traceable to a gloss/function word, total words) for an English output."""
        explained: set[str] = set()
        for a in out.gloss_alignment:
            explained.update(_WORD_RE.findall(a.rendered_as.lower()))
            e = self.vocabulary.get(a.gloss)
            if e:
                explained.update(_WORD_RE.findall(e.english.lower()))
                for syn in e.english_synonyms:
                    explained.update(_WORD_RE.findall(syn.lower()))
        words = _WORD_RE.findall(out.sentence.lower())
        bad = [w for w in words if w not in explained and w not in EN_FUNCTION_WORDS
               and not any(w.startswith(x) and len(x) >= 3 for x in explained)]
        return len(bad), len(words)

    async def llm_render(self, glosses: list[str], target_language: str,
                         model: str | None = None) -> tuple[GlossToTextLLM, list[str]]:
        """Raw LLM rendering + list of verification problems. Raises OllamaError if unavailable."""
        if not self.llm_enabled:
            raise OllamaError("LLM is disabled")
        units = compose(glosses)  # fingerspelled runs become one unit, e.g. SPELLED_ANU
        meanings = {}
        for g, spelled in units:
            if spelled is not None:
                meanings[g] = f'the fingerspelled word or number "{spelled}" (keep it exactly as spelled)'
                continue
            e = self.vocabulary.get(g)
            meanings[g] = e.english if e else g.lower()
        unit_ids = [g for g, _ in units]
        if not unit_ids:
            raise OllamaError("nothing to render")
        system, user = gloss_to_text_messages(unit_ids, meanings, target_language)
        out = await self.ollama.chat_json(system, user, GlossToTextLLM, model=model)  # type: ignore[union-attr]
        problems = self._verify_llm(unit_ids, out, target_language)
        for g, spelled in units:
            if spelled is not None and spelled.lower() not in out.sentence.lower():
                problems.append(f"spelled word {spelled!r} was not kept exactly")
        return out, problems

    def _verify_llm(self, glosses: list[str], out: GlossToTextLLM, language: str) -> list[str]:
        """Return a list of violations; empty means the LLM output preserved the confirmed meaning."""
        problems = []
        if [a.gloss for a in out.gloss_alignment] != glosses:
            problems.append("alignment does not match the confirmed glosses one-to-one and in order")
        sentence_l = out.sentence.lower()
        for a in out.gloss_alignment:
            if not a.rendered_as.strip() or a.rendered_as.lower().strip() not in sentence_l:
                problems.append(f"gloss {a.gloss} is not visibly rendered in the sentence")
        if language == "en" and not problems:
            explained: set[str] = set()
            for a in out.gloss_alignment:
                explained.update(_WORD_RE.findall(a.rendered_as.lower()))
                e = self.vocabulary.get(a.gloss)
                if e:
                    explained.update(_WORD_RE.findall(e.english.lower()))
                    for syn in e.english_synonyms:
                        explained.update(_WORD_RE.findall(syn.lower()))
            added = set()
            for w in out.added_words:
                added.update(_WORD_RE.findall(w.lower()))
            content_added = {w for w in added if w not in EN_FUNCTION_WORDS}
            if content_added:
                problems.append(f"added content words not supported by signs: {sorted(content_added)}")
            unexplained = {
                w for w in _WORD_RE.findall(sentence_l)
                if w not in explained and w not in EN_FUNCTION_WORDS and w not in added
                and not any(w.startswith(x) and len(x) >= 3 for x in explained)
            }
            if unexplained:
                problems.append(f"sentence contains words not traceable to the signs: {sorted(unexplained)}")
        return problems

    async def gloss_to_text(self, glosses: list[str], target_language: str, use_llm: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        literal, warnings = self.literal(glosses, target_language)
        result: dict[str, Any] = {
            "confirmed_glosses": list(glosses),
            "text": literal,
            "literal_text": literal,
            "target_language": target_language,
            "method": "rule_based",
            "is_inferred": False,
            "llm_model": None,
            "confidence": None,
            "notes": None,
            "warnings": warnings,
        }
        if use_llm and not self.llm_enabled:
            warnings.append("LLM is disabled; showing literal gloss rendering")
        elif use_llm:
            try:
                out, problems = await self.llm_render(glosses, target_language)
                if problems:
                    warnings.append("LLM suggestion rejected (it did not preserve the confirmed signs): "
                                    + "; ".join(problems))
                else:
                    result.update(text=out.sentence.strip(), method="llm", is_inferred=True,
                                  llm_model=self.ollama.model, confidence=out.confidence, notes=out.notes)  # type: ignore[union-attr]
                    if target_language == "ta":
                        warnings.append("Tamil output is LLM-generated and not lexically verified; check before relying on it.")
            except OllamaError as exc:
                warnings.append(f"LLM unavailable ({exc}); showing literal gloss rendering")
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result
