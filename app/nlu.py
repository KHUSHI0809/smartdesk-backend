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

_PATTERNS = [
    (Intent.LAST_SEEN, 0.92, re.compile(
        r"\b(last (saw|seen|have|had)|when did i (last )?(see|have|leave)|"
        r"where (is|are|did i leave)|still (there|on the desk))\b")),
    (Intent.MISSING_FREQUENCY, 0.9, re.compile(
        r"\b(how (often|many times)|how frequently|do i (often|usually) (forget|leave)|"
        r"forget.*(often|usually)|times.*forg)\b")),
    # clutter\w* so "cluttered" matches, which \bclutter\b would not.
    (Intent.CLUTTER_SUMMARY, 0.9, re.compile(
        r"\b(clutter\w*|messy|tidy|how (messy|busy|full)|"
        r"how many (things|objects|items))\b")),
    (Intent.UNUSUAL_TODAY, 0.9, re.compile(
        r"\b(unusual|anything (odd|strange|different|wrong)|out of the ordinary|"
        r"normal today|anomal)\b")),
    (Intent.PRESENCE_OVER_PERIOD, 0.85, re.compile(
        r"\b(was|were|has|have).*(on (the|my) desk|there|present)\b|"
        r"\b(how long|how much time)\b")),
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


def _extract_item(text: str, known_items: Sequence[str]) -> Optional[str]:
    """
    Match against the items the system has actually observed, longest first so
    "Mobile phone" wins over "phone" when both are known.
    """
    lowered = text.lower()
    for item in sorted(known_items, key=len, reverse=True):
        if item.lower() in lowered:
            return item
    # Try the last word of multi-word class names: "phone" -> "Mobile phone".
    for item in sorted(known_items, key=len, reverse=True):
        tail = item.lower().split()[-1]
        if len(tail) > 3 and re.search(rf"\b{re.escape(tail)}s?\b", lowered):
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
    def __init__(
        self,
        client: Optional[OllamaClient] = None,
        keyword_shortcut: float = 0.85,
        use_llm: bool = True,
    ) -> None:
        self.client = client
        self.keyword_shortcut = keyword_shortcut
        self.use_llm = use_llm

    def understand(self, text: str, known_items: Sequence[str]) -> Understanding:
        keywords = classify_by_keywords(text, known_items)

        # Confident keyword match: skip the model entirely.
        if keywords.intent is not None and keywords.confidence >= self.keyword_shortcut:
            return keywords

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
