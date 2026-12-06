"""
Question understanding.

The point of these tests is the trust boundary. The language model is an
untrusted source: it can return an intent that does not exist, an item that
has never been seen, a string where a number belongs, or no JSON at all.
None of that may reach the database or the user as a confident answer.

No model is called here. Its outputs are supplied directly, including the
malformed ones a real model produces under load.
"""

from __future__ import annotations

import pytest

from app.nlu import (
    OllamaClient,
    QuestionUnderstander,
    classify_by_keywords,
    validate_llm_output,
)
from app.queries import Intent

ITEMS = ["Keys", "Mobile phone", "Wallet", "Laptop", "Water bottle"]


# ---- keyword layer ---------------------------------------------------


@pytest.mark.parametrize("question,expected", [
    ("When did I last have my keys?", Intent.LAST_SEEN),
    ("where is my wallet", Intent.LAST_SEEN),
    ("how often do I forget my phone", Intent.MISSING_FREQUENCY),
    ("how many times have I left my keys behind", Intent.MISSING_FREQUENCY),
    ("how cluttered was my desk this week", Intent.CLUTTER_SUMMARY),
    ("is my desk messy", Intent.CLUTTER_SUMMARY),
    ("is anything unusual today", Intent.UNUSUAL_TODAY),
    ("anything odd about my desk", Intent.UNUSUAL_TODAY),
])
def test_keyword_matcher_recognises_common_phrasings(question, expected):
    assert classify_by_keywords(question, ITEMS).intent is expected


def test_keyword_matcher_extracts_the_item():
    assert classify_by_keywords("when did I last see my wallet", ITEMS).item == "Wallet"


def test_longer_item_name_wins():
    """'Mobile phone' should beat a bare 'phone' when both could match."""
    assert classify_by_keywords(
        "where is my mobile phone", ITEMS
    ).item == "Mobile phone"


def test_partial_word_matches_multiword_item():
    assert classify_by_keywords("when did I last have my phone", ITEMS).item == "Mobile phone"


@pytest.mark.parametrize("question,days", [
    ("how cluttered was my desk today", 1),
    ("how cluttered was my desk this week", 7),
    ("how cluttered was my desk last month", 30),
    ("how cluttered was my desk last 3 days", 3),
])
def test_period_extraction(question, days):
    assert classify_by_keywords(question, ITEMS).period_days == days


def test_unrecognised_question_has_no_intent():
    result = classify_by_keywords("what is the capital of France", ITEMS)
    assert result.intent is None
    assert result.confidence == 0.0


def test_intent_needing_an_item_is_downgraded_without_one():
    with_item = classify_by_keywords("when did I last have my keys", ITEMS)
    without = classify_by_keywords("when did I last have it", ITEMS)
    assert without.confidence < with_item.confidence


# ---- validating what the model returns -------------------------------


def test_valid_model_output_is_accepted():
    result = validate_llm_output(
        {"intent": "last_seen", "item": "Keys", "period_days": None, "confidence": 0.9},
        ITEMS,
    )
    assert result.intent is Intent.LAST_SEEN
    assert result.item == "Keys"
    assert result.confidence == 0.9


def test_invented_intent_is_rejected():
    assert validate_llm_output(
        {"intent": "delete_everything", "item": "Keys", "confidence": 0.99}, ITEMS
    ) is None


def test_sql_in_the_intent_field_is_rejected():
    assert validate_llm_output(
        {"intent": "DROP TABLE frames", "confidence": 1.0}, ITEMS
    ) is None


def test_unknown_item_is_dropped_but_intent_kept():
    """
    Naming something never observed is not grounds to throw the question
    away, but the item must not be passed through as if it were real.
    """
    result = validate_llm_output(
        {"intent": "last_seen", "item": "Unicorn", "confidence": 0.9}, ITEMS
    )
    assert result.intent is Intent.LAST_SEEN
    assert result.item is None
    assert result.confidence <= 0.4, "an item-less last_seen cannot be confident"


def test_item_match_is_case_insensitive():
    result = validate_llm_output(
        {"intent": "last_seen", "item": "mobile PHONE", "confidence": 0.8}, ITEMS
    )
    assert result.item == "Mobile phone"


def test_null_intent_means_not_understood():
    result = validate_llm_output({"intent": None, "confidence": 0.1}, ITEMS)
    assert result is not None
    assert result.intent is None


@pytest.mark.parametrize("junk", [
    None, "not a dict", 42, [], {"nothing": "useful"},
])
def test_malformed_output_does_not_crash(junk):
    result = validate_llm_output(junk, ITEMS)
    assert result is None or result.intent is None


def test_string_where_a_number_belongs_is_ignored():
    result = validate_llm_output(
        {"intent": "clutter_summary", "period_days": "seven", "confidence": 0.8}, ITEMS
    )
    assert result.intent is Intent.CLUTTER_SUMMARY
    assert result.period_days is None


def test_absurd_period_is_clamped():
    result = validate_llm_output(
        {"intent": "clutter_summary", "period_days": 99999, "confidence": 0.8}, ITEMS
    )
    assert result.period_days == 365


def test_confidence_out_of_range_is_clamped():
    assert validate_llm_output(
        {"intent": "unusual_today", "confidence": 7.5}, ITEMS
    ).confidence == 1.0
    assert validate_llm_output(
        {"intent": "unusual_today", "confidence": -3}, ITEMS
    ).confidence == 0.0


def test_non_numeric_confidence_defaults_rather_than_crashing():
    result = validate_llm_output(
        {"intent": "unusual_today", "confidence": "very sure"}, ITEMS
    )
    assert 0.0 <= result.confidence <= 1.0


# ---- the fallback path -----------------------------------------------


class DeadClient(OllamaClient):
    """Stands in for Ollama being unreachable or out of memory."""

    def __init__(self):
        super().__init__(host="http://127.0.0.1:1", model="none", timeout=0.1)
        self.calls = 0

    def chat_json(self, system, user):
        self.calls += 1
        return None


def test_confident_keyword_match_never_calls_the_model():
    client = DeadClient()
    understander = QuestionUnderstander(client=client, keyword_shortcut=0.85)
    result = understander.understand("when did I last have my keys", ITEMS)
    assert result.intent is Intent.LAST_SEEN
    assert result.source == "keywords"
    assert client.calls == 0, "a clear question should not wake the model"


def test_dead_model_falls_back_to_keywords():
    client = DeadClient()
    understander = QuestionUnderstander(client=client, keyword_shortcut=0.99)
    result = understander.understand("when did I last have my keys", ITEMS)
    assert client.calls == 1
    assert result.intent is Intent.LAST_SEEN, "recall must survive Ollama being down"


def test_llm_disabled_still_answers_clear_questions():
    understander = QuestionUnderstander(client=None, use_llm=False)
    result = understander.understand("where is my wallet", ITEMS)
    assert result.intent is Intent.LAST_SEEN
    assert result.item == "Wallet"


class ScriptedClient(OllamaClient):
    def __init__(self, payload):
        super().__init__(host="http://127.0.0.1:1", model="scripted")
        self.payload = payload

    def chat_json(self, system, user):
        return self.payload


def test_model_rescues_a_question_keywords_missed():
    client = ScriptedClient(
        {"intent": "presence_over_period", "item": "Wallet",
         "period_days": 3, "confidence": 0.88}
    )
    understander = QuestionUnderstander(client=client, keyword_shortcut=0.99)
    result = understander.understand("gimme the wallet situation lately", ITEMS)
    assert result.intent is Intent.PRESENCE_OVER_PERIOD
    assert result.item == "Wallet"
    assert result.source == "llm"


def test_keyword_item_survives_when_the_model_omits_it():
    client = ScriptedClient(
        {"intent": "presence_over_period", "item": None, "confidence": 0.9}
    )
    understander = QuestionUnderstander(client=client, keyword_shortcut=0.99)
    result = understander.understand("was my wallet around", ITEMS)
    assert result.item == "Wallet"


def test_garbage_from_the_model_does_not_beat_a_keyword_match():
    client = ScriptedClient({"intent": "nonsense", "confidence": 1.0})
    understander = QuestionUnderstander(client=client, keyword_shortcut=0.99)
    result = understander.understand("how cluttered is my desk", ITEMS)
    assert result.intent is Intent.CLUTTER_SUMMARY
    assert result.source == "keywords"


# ---- the rephrasing guard -------------------------------------------
#
# The model is only asked to reword a sentence that is already true, but a
# small quantized model under memory pressure will sometimes return
# something unrelated or quietly change a number. Either turns a correct
# answer into a confident wrong one, so the rewrite has to carry the facts.

from app.answers import _plausible  # noqa: E402


def test_faithful_rewording_is_accepted():
    base = "Your keys were last on the desk 3h 00m ago."
    assert _plausible("I last saw your keys 3h 00m ago.", base, "Keys")


def test_unrelated_answer_is_rejected():
    base = "Your keys were last on the desk 3h 00m ago."
    assert not _plausible(
        "Looks like your wallet spent most of the week on the desk.", base, "Keys"
    )


def test_changed_number_is_rejected():
    base = "Your keys were last on the desk 3h 00m ago."
    assert not _plausible("Your keys were last seen 5h 00m ago.", base, "Keys")


def test_dropped_item_name_is_rejected():
    base = "Your keys were last on the desk 3h 00m ago."
    assert not _plausible("It was last there 3h 00m ago.", base, "Keys")


def test_model_refusal_is_rejected():
    base = "Your keys were last on the desk 3h 00m ago."
    assert not _plausible("As an AI, I cannot determine that.", base, "Keys")
