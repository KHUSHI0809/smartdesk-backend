"""
Turning a query result into a sentence.

Every intent has a template that produces a correct, readable answer from the
numbers alone. The language model is then offered the chance to rephrase it
more naturally, and its output is used only if it comes back in time and
looks sane.

The ordering matters. Templates first means the answer is always grounded in
the actual query result: the model is rewording a true sentence, not deciding
what is true. If it is unavailable the user sees the template and never knows
the difference.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

from .queries import Intent, QueryResult

logger = logging.getLogger(__name__)

_PHRASING_SYSTEM = """You rewrite a factual sentence about a desk-monitoring
system to sound natural and conversational. Keep every number, name and time
exactly as given. Do not add facts. Do not speculate. One or two sentences.
Reply with the rewritten sentence only."""


def _plural(item: str) -> bool:
    """
    Rough but reliable enough for the 22 class names in play: Keys, Glasses
    and Earphones take "were", Wallet and Laptop take "was". Without this the
    answers read like a search engine ("Keys was last on the desk").
    """
    lowered = item.lower()
    return lowered.endswith("s") and not lowered.endswith("ss")


def _subject(item: str) -> str:
    """'your keys' reads better than 'Keys' in the middle of a sentence."""
    return f"your {item.lower()}"


def template(result: QueryResult) -> str:
    """A correct answer from the data alone, no model involved."""
    if not result.found and result.note:
        return result.note

    data = result.data
    item = result.item or ""
    subject = _subject(item)
    were = "were" if _plural(item) else "was"
    are = "are" if _plural(item) else "is"
    they = "they" if _plural(item) else "it"

    if result.intent is Intent.LAST_SEEN:
        if data.get("still_present"):
            return (f"{subject.capitalize()} {are} on the desk right now, and "
                    f"{they} have been for {data['duration_text']}.")
        return (f"{subject.capitalize()} {were} last on the desk "
                f"{data['ago_text']} ago, after sitting there for "
                f"{data['duration_text']}.")

    if result.intent is Intent.PRESENCE_OVER_PERIOD:
        days = result.period_days or 1
        window = "today" if days == 1 else f"the last {days} days"
        share = data.get("share_of_observed")
        if not data.get("appearances"):
            return f"{subject.capitalize()} {were} not on the desk at all in {window}."
        stretches = data["appearances"]
        across = ("in one stretch" if stretches == 1
                  else f"across {stretches} separate stretches")
        share_text = (f", which is {round(share * 100)}% of the time I was watching"
                      if share else "")
        return (f"{subject.capitalize()} {were} on the desk for "
                f"{data['present_text']} {across} in {window}{share_text}.")

    if result.intent is Intent.MISSING_FREQUENCY:
        days = result.period_days or 7
        count = data.get("alert_count", 0)
        if count == 0:
            return f"You haven't left {subject} behind once in the last {days} days."
        times = "once" if count == 1 else f"{count} times"
        rate = data.get("per_week")
        rate_text = f", about {rate} times a week" if rate and count > 1 else ""
        return f"You've left {subject} behind {times} in the last {days} days{rate_text}."

    if result.intent is Intent.CLUTTER_SUMMARY:
        days = result.period_days or 7
        window = "today" if days == 1 else f"the last {days} days"
        if not data.get("frames"):
            return f"I have no observations from {window}."
        alerts = data.get("clutter_alerts", 0)
        alert_text = (", and it never crossed the clutter threshold" if alerts == 0
                      else f", and it was flagged as cluttered {alerts} times")
        return (f"Over {window} your desk averaged {data['avg_objects']} objects "
                f"and peaked at {data['max_objects']}{alert_text}.")

    if result.intent is Intent.UNUSUAL_TODAY:
        below = data.get("below_normal") or []
        anomalies = data.get("anomaly_count", 0)
        if not below and not anomalies:
            return "Nothing out of the ordinary so far today."
        parts = []
        if anomalies:
            parts.append(f"{anomalies} routine alert{'s' if anomalies != 1 else ''} today")
        for entry in below[:3]:
            parts.append(
                f"{entry['item']} is usually here around now "
                f"({round(entry['expected'] * 100)}% of days) but hasn't been"
            )
        return "Worth noting: " + "; ".join(parts) + "."

    return result.note or "I don't have an answer for that."


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _plausible(text: str, fallback: str, item: Optional[str] = None) -> bool:
    """
    Decide whether a rephrasing can be shown instead of the template.

    The model is only ever asked to reword a sentence that is already true,
    but a small quantized model under memory pressure will sometimes return
    something unrelated, or quietly change a number. Either would turn a
    correct answer into a confident wrong one, which is worse than sounding
    stiff. So the rewrite has to carry the same facts across:

      * every number in the template still appears
      * the item named in the template still appears

    Anything that fails drops back to the template, and the response says
    which path was used so the dashboard is not pretending.
    """
    if not text:
        return False
    if len(text) > max(400, len(fallback) * 3):
        return False

    lowered = text.lower()
    # Models sometimes echo the instruction back, or refuse outright.
    for tell in ("as an ai", "i cannot", "rewrite", "sentence only", "{"):
        if tell in lowered:
            return False

    # Facts must survive the rewording.
    for number in _NUMBER.findall(fallback):
        if number not in text:
            return False
    if item and item.lower() not in lowered:
        return False

    return True


def phrase(
    result: QueryResult,
    client=None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """
    Produce the answer shown to the user, plus how it was produced, so the
    dashboard can be honest about whether the model was involved.
    """
    base = template(result)

    if not use_llm or client is None:
        return {"answer": base, "phrasing": "template", "template": base}

    rewritten = client.generate_text(_PHRASING_SYSTEM, base)
    if rewritten and _plausible(rewritten, base, result.item):
        return {"answer": rewritten, "phrasing": "model", "template": base}

    return {"answer": base, "phrasing": "template", "template": base}
