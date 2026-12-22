"""Offline language guessing for English, Spanish, French, German and Hindi.

Latin-script text is scored by character trigram profiles. Each Latin-script
language (en, es, fr, de) has a profile built at first use from a short
built-in reference passage. A text is converted to its own trigram profile (letters only, words
padded with a space on each side) and compared with every language profile by
cosine similarity. The highest score wins.

Hindi is detected by script rather than by trigrams: when at least
``DEVANAGARI_SHARE`` of the letters in the text are Devanagari, the text is
Hindi. Text in other scripts, or with too few letters to profile, is reported
as ``und`` (undetermined) with confidence 0.0.

The confidence for Latin-script text is the relative margin between the best
and second-best language scores, ``(best - second) / best``. A value near 0
means the two best candidates were nearly tied, which is common for closely
related languages on short text.
"""
from __future__ import annotations

import functools
import logging
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "es", "fr", "de", "hi")
UNDETERMINED = "und"
DEVANAGARI_RANGE = (0x0900, 0x097F)
DEVANAGARI_SHARE = 0.5
MIN_LETTERS = 8

_LATIN_SAMPLES: Mapping[str, str] = {
    "en": (
        "The committee met on Tuesday to review the annual budget. Members discussed "
        "the cost of repairs to the old bridge and agreed that the work should begin "
        "before the winter. Several residents asked whether the new library would stay "
        "open on weekends, and the director said the hours would be decided next month. "
        "The report also describes how the town plans to reduce waste and improve public "
        "transport over the coming years, with a focus on schools and local jobs. "
        "Everyone who attended thought the discussion was useful, although some people "
        "wanted more time to read the detailed figures before voting on anything."
    ),
    "es": (
        "El comité se reunió el martes para revisar el presupuesto anual. Los miembros "
        "discutieron el costo de las reparaciones del puente antiguo y acordaron que el "
        "trabajo debería comenzar antes del invierno. Varios vecinos preguntaron si la "
        "nueva biblioteca seguiría abierta los fines de semana, y la directora dijo que "
        "los horarios se decidirían el próximo mes. El informe también describe cómo la "
        "ciudad planea reducir los residuos y mejorar el transporte público en los años "
        "siguientes, con especial atención a las escuelas y al empleo local. Quienes "
        "asistieron creyeron que la conversación fue útil, aunque algunos querían más "
        "tiempo para leer las cifras antes de votar."
    ),
    "fr": (
        "Le comité s'est réuni mardi pour examiner le budget annuel. Les membres ont "
        "discuté du coût des réparations du vieux pont et ont convenu que les travaux "
        "devraient commencer avant l'hiver. Plusieurs habitants ont demandé si la "
        "nouvelle bibliothèque resterait ouverte le week-end, et la directrice a répondu "
        "que les horaires seraient fixés le mois prochain. Le rapport décrit aussi "
        "comment la ville prévoit de réduire les déchets et d'améliorer les transports "
        "publics, en particulier pour les écoles et l'emploi local. Ceux qui ont assisté "
        "à la réunion ont jugé la discussion utile, même si certains voulaient davantage "
        "de temps pour étudier les chiffres avant de voter."
    ),
    "de": (
        "Der Ausschuss traf sich am Dienstag, um den Jahreshaushalt zu prüfen. Die "
        "Mitglieder besprachen die Kosten für die Reparaturen der alten Brücke und "
        "einigten sich darauf, dass die Arbeiten vor dem Winter beginnen sollten. "
        "Mehrere Anwohner fragten, ob die neue Bibliothek am Wochenende geöffnet bleibt, "
        "und die Leiterin sagte, dass die Öffnungszeiten im nächsten Monat festgelegt "
        "werden. Der Bericht beschreibt außerdem, wie die Stadt den Müll verringern und "
        "den öffentlichen Nahverkehr verbessern will, vor allem für Schulen und Arbeit "
        "in der Region. Alle Teilnehmer fanden die Diskussion nützlich, obwohl manche "
        "mehr Zeit wollten, um die Zahlen vor der Abstimmung genauer zu lesen."
    ),
}

_WORD_RE = re.compile(r"[^\W\d_]+")


@dataclass(frozen=True)
class LanguageGuess:
    """Result of ``detect_language``.

    ``scores`` holds the similarity of each candidate language. For Hindi, the
    score is the Devanagari share of the letters; for undetermined text it is empty.
    """

    language: str
    confidence: float
    scores: Mapping[str, float] = field(default_factory=dict)

    @property
    def is_supported(self) -> bool:
        """True when the language is one of ``SUPPORTED_LANGUAGES``."""
        return self.language in SUPPORTED_LANGUAGES


def trigram_profile(text: str) -> Counter[str]:
    """Count letter trigrams of ``text``, padding each word with a space on both sides.

    Digits, punctuation and symbols are ignored. Case is folded.
    """
    profile: Counter[str] = Counter()
    for word in _WORD_RE.findall(text.lower()):
        padded = f" {word} "
        for index in range(len(padded) - 2):
            profile[padded[index:index + 3]] += 1
    return profile


def _unit_vector(counts: Mapping[str, int]) -> dict[str, float]:
    norm = math.sqrt(sum(c * c for c in counts.values()))
    if norm == 0.0:
        return {}
    return {gram: c / norm for gram, c in counts.items()}


@functools.lru_cache(maxsize=1)
def _language_profiles() -> Mapping[str, dict[str, float]]:
    """Unit-length trigram vectors for every Latin-script language. Built once."""
    return {lang: _unit_vector(trigram_profile(sample)) for lang, sample in _LATIN_SAMPLES.items()}


def _cosine(text_vector: Mapping[str, float], profile: Mapping[str, float]) -> float:
    if len(text_vector) > len(profile):
        text_vector, profile = profile, text_vector
    return sum(weight * profile.get(gram, 0.0) for gram, weight in text_vector.items())


def _is_devanagari(char: str) -> bool:
    return DEVANAGARI_RANGE[0] <= ord(char) <= DEVANAGARI_RANGE[1]


def _is_latin(char: str) -> bool:
    if ord(char) < 0x250:  # ASCII, Latin-1 and Latin Extended-A/B cover every supported language
        return char.isalpha()
    return "LATIN" in unicodedata.name(char, "")


def script_shares(text: str) -> dict[str, float]:
    """Share of letters that are Devanagari or Latin. Other letters count as ``other``."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return {"devanagari": 0.0, "latin": 0.0, "other": 0.0}
    total = len(letters)
    devanagari = sum(1 for c in letters if _is_devanagari(c))
    latin = sum(1 for c in letters if _is_latin(c))
    return {
        "devanagari": devanagari / total,
        "latin": latin / total,
        "other": (total - devanagari - latin) / total,
    }


def detect_language(text: str, min_letters: int = MIN_LETTERS) -> LanguageGuess:
    """Guess the language of ``text`` among the supported set.

    Returns ``LanguageGuess("und", 0.0)`` when the text has fewer than
    ``min_letters`` letters that belong to a supported script.
    """
    if min_letters < 1:
        raise ValueError(f"min_letters must be at least 1, got {min_letters}")
    shares = script_shares(text)
    letter_count = sum(1 for c in text if c.isalpha())
    if letter_count < min_letters:
        return LanguageGuess(UNDETERMINED, 0.0)
    if shares["devanagari"] >= DEVANAGARI_SHARE:
        return LanguageGuess("hi", round(shares["devanagari"], 6), {"hi": round(shares["devanagari"], 6)})
    # Keep Latin letters and turn everything else into word breaks, so words stay separated.
    latin_text = "".join(c if (c.isalpha() and _is_latin(c)) else " " for c in text)
    if sum(1 for c in latin_text if c.isalpha()) < min_letters:
        return LanguageGuess(UNDETERMINED, 0.0)
    profiles = _language_profiles()
    text_vector = _unit_vector(trigram_profile(latin_text))
    if not text_vector:
        return LanguageGuess(UNDETERMINED, 0.0)
    scores = {lang: round(_cosine(text_vector, profile), 6) for lang, profile in profiles.items()}
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_lang, best = ranked[0]
    second = ranked[1][1]
    if best <= 0.0:
        return LanguageGuess(UNDETERMINED, 0.0, scores)
    confidence = max(0.0, min(1.0, (best - second) / best))
    logger.debug("language guess %s confidence %.3f scores %s", best_lang, confidence, scores)
    return LanguageGuess(best_lang, round(confidence, 6), scores)

