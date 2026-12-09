"""
Intent classification by sentence embedding.

A Hugging Face alternative to asking a generative model to emit JSON.

The job here is to put a question into one of five buckets. That is a
classification problem, and a 3B generative model is a strange tool for it:
it has to be told the output format, it can ignore that format, it needs
several gigabytes of memory on a device already running object detection,
and it can hallucinate an intent that does not exist.

An embedding model does the same job differently. Each intent carries a
handful of example phrasings; those are embedded once at startup. A question
is embedded and compared to all of them by cosine similarity, and the best
match wins with the similarity as the confidence. There is no output format
to get wrong and no intent to invent, because the only possible answers are
the five already in the index.

    sentence-transformers/all-MiniLM-L6-v2 — about 90 MB, 384 dimensions,
    runs on CPU in a few milliseconds.

Against roughly 6 GB and a couple of seconds for a quantized 3B model. On a
Jetson that is already running YOLOv8, that difference decides whether both
fit at once.

The generative model is still worth having for rephrasing answers, where
there is no fixed set to choose from. Classification and phrasing are
different problems and this system uses a different tool for each.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

from .queries import NEEDS_ITEM, Intent

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

#: Example phrasings per intent. These are the whole training signal, so they
#: are deliberately varied: formal and casual, with and without the item, and
#: in the shapes people actually type.
EXAMPLES: Dict[Intent, List[str]] = {
    Intent.LAST_SEEN: [
        "when did I last have my keys",
        "where is my wallet",
        "when did I last see my phone",
        "is my laptop still on the desk",
        "how long since I had my glasses",
        "when was the last time my bag was here",
        "did I leave my watch on the desk",
    ],
    Intent.PRESENCE_OVER_PERIOD: [
        "was my wallet on the desk yesterday",
        "how long was my laptop out today",
        "how much time did my phone spend on the desk this week",
        "was my notebook around on Monday",
        "how long has my bottle been here",
        "did I have my keys out much last week",
    ],
    Intent.MISSING_FREQUENCY: [
        "how often do I forget my phone",
        "how many times have I left my keys behind",
        "do I usually forget my wallet",
        "how frequently does my bag go missing",
        "how many times did I walk off without my glasses",
    ],
    Intent.CLUTTER_SUMMARY: [
        "how cluttered was my desk this week",
        "is my desk messy",
        "how many things are usually on my desk",
        "how tidy have I been",
        "what has my clutter been like",
        "how busy did the desk get today",
    ],
    Intent.UNUSUAL_TODAY: [
        "is anything unusual today",
        "anything odd about my desk",
        "is everything normal",
        "what is different today",
        "anything out of the ordinary",
        "does today look strange",
    ],
}


class EmbeddingClassifier:
    """
    Loads lazily. The model is only pulled into memory the first time a
    question needs it, so a service that is never asked anything never pays
    for it, which matters on a device sharing memory with the detector.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, threshold: float = 0.45) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self._model = None
        self._index: List[Tuple[Intent, str]] = []
        self._matrix = None
        self.load_error: Optional[str] = None
        self.ready = False

    # ---- lifecycle ---------------------------------------------------

    def load(self) -> bool:
        if self.ready:
            return True
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            self.load_error = (
                f"sentence-transformers is not installed ({exc}). "
                f"pip install sentence-transformers"
            )
            logger.warning(self.load_error)
            return False

        try:
            self._model = SentenceTransformer(self.model_name)
            phrases: List[str] = []
            self._index = []
            for intent, examples in EXAMPLES.items():
                for phrase in examples:
                    self._index.append((intent, phrase))
                    phrases.append(phrase)
            self._matrix = self._model.encode(
                phrases, normalize_embeddings=True, convert_to_numpy=True
            )
            self.ready = True
            self.load_error = None
            logger.info(
                "Embedding classifier ready: %s, %d examples across %d intents",
                self.model_name, len(phrases), len(EXAMPLES),
            )
            return True
        except Exception as exc:  # noqa: BLE001 - never take the service down
            self.load_error = f"Could not load {self.model_name}: {exc}"
            logger.warning(self.load_error)
            return False

    def available(self) -> bool:
        return self.ready or self.load()

    # ---- classification ----------------------------------------------

    def classify(self, text: str) -> Tuple[Optional[Intent], float]:
        """
        Returns the best intent and its cosine similarity, or (None, score)
        when nothing clears the threshold.

        Because the candidates are a fixed list, there is no such thing as an
        invented intent here. The only failure mode is picking the wrong one
        of five, which the threshold and the caller's confidence check catch.
        """
        if not self.available():
            return None, 0.0

        try:
            import numpy as np
            query = self._model.encode(
                [text], normalize_embeddings=True, convert_to_numpy=True
            )[0]
            scores = self._matrix @ query          # cosine, both normalised
            best = int(np.argmax(scores))
            score = float(scores[best])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Embedding classification failed: %s", exc)
            return None, 0.0

        if score < self.threshold:
            return None, score
        return self._index[best][0], score

    def explain(self, text: str, top: int = 3) -> List[Dict[str, object]]:
        """
        The nearest example phrasings and their scores.

        Useful in evaluation and when a classification looks wrong: it shows
        what the question was actually matched against, which a generative
        classifier cannot tell you.
        """
        if not self.available():
            return []
        try:
            import numpy as np
            query = self._model.encode(
                [text], normalize_embeddings=True, convert_to_numpy=True
            )[0]
            scores = self._matrix @ query
            order = np.argsort(scores)[::-1][:top]
            return [
                {
                    "intent": self._index[i][0].value,
                    "example": self._index[i][1],
                    "score": round(float(scores[i]), 4),
                }
                for i in order
            ]
        except Exception:  # noqa: BLE001
            return []

    def status(self) -> Dict[str, object]:
        return {
            "backend": "sentence-transformers",
            "model": self.model_name,
            "ready": self.ready,
            "threshold": self.threshold,
            "error": self.load_error,
            "intents": len(EXAMPLES),
            "examples": sum(len(v) for v in EXAMPLES.values()),
        }
