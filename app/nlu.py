"""
Understanding the question.

The language model's only job is to read a sentence and return which of five
supported intents it is, which item it mentions, and over what period. It
never writes a query. Whatever it returns is validated against the allowed
intents and the items the system has actually observed, and anything that
fails validation is declined rather than guessed at.

Two layers, in order:

  1. A keyword matcher. Deterministic, instant, and handles the phrasings
     people actually use. It runs first, and when it is confident the model
     is never called at all, which keeps the common case fast on a device
     that is also running object detection.

  2. Ollama, for anything the matcher is unsure about.

If Ollama is unreachable, out of memory, slow, or returns nonsense, the
matcher's best guess stands and the feature degrades instead of failing. That
fallback is deliberate: a demo where the language model will not load should
still answer "when did I last have my keys".
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .queries import INTENT_EXAMPLES, NEEDS_ITEM, Intent

logger = logging.getLogger(__name__)


@dataclass
class Understanding:
    intent: Optional[Intent]
    item: Optional[str]
    period_days: Optional[int]
    confidence: float
    source: str                  # "keywords", "llm", or "none"
    raw: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent.value if self.intent else None,
            "item": self.item,
            "period_days": self.period_days,
            "confidence": round(self.confidence, 3),
            "source": self.source,
        }


# ---- keyword layer ---------------------------------------------------

# Order matters. The more specific intents are tested first, because the
# phrasings overlap: "how long ago did I have my keys" asks when they were
# last here, while "how long did I have my keys out" asks about a duration,
# and a looser presence pattern tested first would swallow both.
_PATTERNS = [
    (Intent.LAST_SEEN, 0.92, re.compile(
        r"\b(?:"
        r"when did i (?:last )?(?:see|have|use|leave)"
        r"|when (?:was|were)\b[^?]*\blast"
        r"|last (?:saw|seen|time)"
        r"|how long ago"
        r"|where(?:'s| is| are| did i (?:leave|put))"
        r"|whereabouts"
        r"|(?:has|have) (?:anyone|you) seen"
        r"|(?:can'?t|cannot|can not) find"
        r"|still (?:there|here|on the desk)"
        r"|(?:is|are) (?:my|the) [\w -]{2,30}?(?:on the desk|here|there)"
        r"|did i leave [\w -]{2,30}? out"
        r")\b")),

    # Before presence, because "how many times" and "how often" would
    # otherwise read as questions about duration.
    (Intent.MISSING_FREQUENCY, 0.9, re.compile(
        r"\b(?:"
        r"how (?:often|many times|frequently)"
        r"|(?:number|count) of times"
        r"|(?:usually|always|often) (?:forget|forgetting|leave|leaving)"
        r"|(?:forget|forgetting|leave|leaving|walk(?:ed|ing)? off|left)\b[^?]*\bbehind"
        r"|walk(?:ed|ing)? off without"
        r"|went missing|go missing|goes missing"
        r"|(?:do|does|did|am|is) i?\b[^?]*\bforget"
        r"|forget[\w -]* a lot"
        r")\b")),

    # clutter\w* so "cluttered" matches, which \bclutter\b would not.
    (Intent.CLUTTER_SUMMARY, 0.9, re.compile(
        r"\b(?:"
        r"clutter\w*"
        r"|messy|a mess|been a mess|tidy|untidy"
        r"|how (?:messy|busy|full|tidy)"
        r"|how many (?:things|objects|items)"
        r"|average number of (?:objects|things|items)"
        r"|(?:number|amount) of (?:objects|things|stuff)"
        r")\b")),

    (Intent.UNUSUAL_TODAY, 0.9, re.compile(
        r"\b(?:"
        r"unusual|anomal\w*"
        r"|anything (?:odd|strange|different|wrong|unusual|out)"
        r"|out of the ordinary"
        r"|(?:look|looks|looking|seem|seems) (?:normal|strange|odd|different|off)"
        r"|what(?:'s| is) different"
        r"|is everything (?:ok|okay|normal|fine|where)"
        r"|everything where it should be"
        r"|spot anything"
        r")\b")),

    # Last, as the broadest of the five.
    (Intent.PRESENCE_OVER_PERIOD, 0.85, re.compile(
        r"\b(?:"
        r"how (?:long|much time|many hours)"
        r"|(?:was|were|has|have)\b[^?]*\b(?:on (?:the|my) desk|around|here|out|present)"
        r"|time [\w -]{2,30}? spent"
        r"|did i have\b[^?]*\b(?:out|up|here)"
        r"|at all (?:today|yesterday|this week|last week)"
        r")\b")),
]

_PERIODS = [
    (re.compile(r"\b(today|so far today|this morning)\b"), 1),
    (re.compile(r"\byesterday\b"), 2),
    (re.compile(r"\b(this|past|last) week\b"), 7),
    (re.compile(r"\b(this|past|last) (month|4 weeks)\b"), 30),
    (re.compile(r"\blast (\d+) days?\b"), None),   # captured below
]


def _extract_period(text: str) -> Optional[int]:
    for pattern, days in _PERIODS:
        match = pattern.search(text)
        if not match:
            continue
        if days is not None:
            return days
        try:
            return max(1, min(365, int(match.group(1))))
        except (IndexError, ValueError):
            continue
    return None


def _words(item: str) -> List[str]:
    """Split a class name into usable words: 'Lecture-notes' -> ['lecture', 'notes']."""
    return [w for w in re.split(r"[\s_-]+", item.lower()) if w]


def _extract_item(text: str, known_items: Sequence[str]) -> Optional[str]:
    """
    Match against the items the system has actually observed.

    Three passes, most specific first, so "Mobile phone" beats "phone" when
    both could match and a user who types "notes" still reaches
    "Lecture-notes".
    """
    lowered = text.lower()
    ordered = sorted(known_items, key=len, reverse=True)

    # 1. The whole class name, as written.
    for item in ordered:
        if item.lower() in lowered:
            return item

    # 2. The class name with its separators relaxed: "lecture notes".
    for item in ordered:
        words = _words(item)
        if len(words) > 1 and re.search(
            r"\b" + r"[\s_-]+".join(re.escape(w) for w in words) + r"s?\b", lowered
        ):
            return item

    # 3. Any distinctive single word from it, plural tolerated.
    #    Short words are skipped: "pen" inside "open" would be a false match,
    #    which the word boundary handles, but "bag" inside "bags" is wanted.
    for item in ordered:
        for word in _words(item):
            if len(word) < 4:
                continue
            if re.search(rf"\b{re.escape(word)}e?s?\b", lowered):
                return item

    # 4. Short names last, so they cannot pre-empt a longer match above.
    for item in ordered:
        for word in _words(item):
            if len(word) >= 3 and re.search(rf"\b{re.escape(word)}s?\b", lowered):
                return item

    return None


def classify_by_keywords(text: str, known_items: Sequence[str]) -> Understanding:
    lowered = text.lower().strip()
    item = _extract_item(lowered, known_items)
    period = _extract_period(lowered)

    for intent, confidence, pattern in _PATTERNS:
        if not pattern.search(lowered):
            continue
        # An intent that needs an item but has none is a weak match at best.
        if intent in NEEDS_ITEM and item is None:
            confidence *= 0.5
        return Understanding(
            intent=intent, item=item, period_days=period,
            confidence=confidence, source="keywords",
        )

    return Understanding(
        intent=None, item=item, period_days=period,
        confidence=0.0, source="keywords",
    )


# ---- language model layer -------------------------------------------

_SYSTEM_PROMPT = """You classify questions about a desk-monitoring system into exactly one intent.

Intents:
- last_seen: when an item was last on the desk
- presence_over_period: whether/how long an item was present over some period
- missing_frequency: how often an item has gone missing
- clutter_summary: how cluttered the desk has been
- unusual_today: whether anything is abnormal today

Reply with JSON only, no prose:
{"intent": "<one of the five, or null if none fit>",
 "item": "<item name exactly as listed, or null>",
 "period_days": <integer or null>,
 "confidence": <0.0 to 1.0>}

Known items: %s

If the question is not about any of those intents, set intent to null."""


class OllamaClient:
    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "llama3.2:3b",
        timeout: float = 20.0,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.last_error: Optional[str] = None

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=3) as response:
                return response.status == 200
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            return False

    def chat_json(self, system: str, user: str) -> Optional[Dict[str, Any]]:
        payload = json.dumps({
            "model": self.model,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode()

        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read())
            content = body.get("message", {}).get("content", "")
            self.last_error = None
            return json.loads(content)
        except Exception as exc:  # noqa: BLE001 - never let the model break the request
            self.last_error = str(exc)
            logger.warning("Ollama call failed: %s", exc)
            return None

    def generate_text(self, system: str, user: str) -> Optional[str]:
        payload = json.dumps({
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.3},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode()
        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read())
            self.last_error = None
            return (body.get("message", {}).get("content") or "").strip() or None
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            logger.warning("Ollama phrasing call failed: %s", exc)
            return None


def validate_llm_output(
    raw: Any, known_items: Sequence[str]
) -> Optional[Understanding]:
    """
    Turn whatever the model returned into an Understanding, or None.

    This is the trust boundary. A model that invents an intent, names an item
    the system has never seen, or returns a string where a number belongs is
    rejected outright rather than partially believed.
    """
    if not isinstance(raw, dict):
        return None

    intent_raw = raw.get("intent")
    if intent_raw in (None, "", "null"):
        return Understanding(None, None, None, 0.0, "llm", json.dumps(raw)[:400])

    try:
        intent = Intent(str(intent_raw).strip().lower())
    except ValueError:
        logger.info("Model returned unknown intent %r", intent_raw)
        return None

    item_raw = raw.get("item")
    item: Optional[str] = None
    if item_raw not in (None, "", "null"):
        wanted = str(item_raw).strip().lower()
        for candidate in known_items:
            if candidate.lower() == wanted:
                item = candidate
                break
        if item is None:
            # Named something we have never observed. Keep the intent, drop the
            # item, and let the caller decide whether that is answerable.
            logger.info("Model named unknown item %r", item_raw)

    period: Optional[int] = None
    period_raw = raw.get("period_days")
    if isinstance(period_raw, (int, float)) and not isinstance(period_raw, bool):
        period = max(1, min(365, int(period_raw)))

    try:
        confidence = float(raw.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    if intent in NEEDS_ITEM and item is None:
        confidence = min(confidence, 0.4)

    return Understanding(
        intent=intent, item=item, period_days=period,
        confidence=confidence, source="llm", raw=json.dumps(raw)[:400],
    )


# ---- the thing the API calls ----------------------------------------

class QuestionUnderstander:
    """
    Three layers, cheapest first, each falling through to the next:

      1. Keywords. Deterministic and instant. A confident match ends it, so
         the common questions never touch a model at all.
      2. Embeddings (Hugging Face). Classifies against a fixed set of example
         phrasings, so it cannot invent an intent. About 90 MB.
      3. Ollama. A generative model asked for JSON, validated on the way back.

    Layers 2 and 3 are both optional and either can be absent. Whatever is
    available is used, and if none of them are, the keyword layer still
    answers the questions it recognises. Nothing in the chain is load-bearing.
    """

    def __init__(
        self,
        client: Optional[OllamaClient] = None,
        keyword_shortcut: float = 0.85,
        use_llm: bool = True,
        embedder=None,
        use_embeddings: bool = True,
    ) -> None:
        self.client = client
        self.keyword_shortcut = keyword_shortcut
        self.use_llm = use_llm
        self.embedder = embedder
        self.use_embeddings = use_embeddings

    def understand(self, text: str, known_items: Sequence[str]) -> Understanding:
        keywords = classify_by_keywords(text, known_items)

        # Confident keyword match: skip every model entirely.
        if keywords.intent is not None and keywords.confidence >= self.keyword_shortcut:
            return keywords

        # Embeddings next: cheaper than the generative model, and it picks
        # from a fixed list rather than producing a string to validate.
        if self.use_embeddings and self.embedder is not None:
            intent, score = self.embedder.classify(text)
            if intent is not None:
                understood = Understanding(
                    intent=intent,
                    item=keywords.item,
                    period_days=keywords.period_days,
                    confidence=float(score),
                    source="embeddings",
                )
                if intent in NEEDS_ITEM and understood.item is None:
                    understood.confidence = min(understood.confidence, 0.4)
                # Only accept it if it beats what keywords managed.
                if understood.confidence > keywords.confidence:
                    return understood

        if not self.use_llm or self.client is None:
            return keywords

        raw = self.client.chat_json(
            _SYSTEM_PROMPT % ", ".join(known_items) if known_items else _SYSTEM_PROMPT % "(none yet)",
            text,
        )
        if raw is None:
            # Ollama unreachable or erroring: the keyword guess stands.
            return keywords

        understood = validate_llm_output(raw, known_items)
        if understood is None or understood.intent is None:
            return keywords if keywords.intent else (understood or keywords)

        # Carry over anything the keyword layer found that the model missed.
        if understood.item is None and keywords.item is not None:
            understood.item = keywords.item
        if understood.period_days is None and keywords.period_days is not None:
            understood.period_days = keywords.period_days

        return understood


def clarification(known_items: Sequence[str]) -> Dict[str, Any]:
    """What to say when the question was not understood well enough."""
    return {
        "message": "I'm not sure what you're asking. Here are questions I can answer:",
        "examples": list(INTENT_EXAMPLES.values()),
        "known_items": list(known_items),
    }
