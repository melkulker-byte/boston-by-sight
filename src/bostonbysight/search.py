"""Finds the photos that best match some words.

This is the simplest thing that works: compare the words with every photo and take the closest. It is the baseline
that anything cleverer has to beat. See docs/design.md for its known weaknesses.
"""

import numpy as np

from .model import Model
from .store import Store


class Search:
    def __init__(self, store: Store, model: Model, loaded: tuple[list[dict], np.ndarray] | None = None):
        """Searches the whole store, or only the photos and vectors in `loaded`."""
        if loaded is None:
            store.use_model(model.name)
            loaded = store.load()
        self._model = model
        self.photos, self._vectors = loaded

    def find(self, query: str, count: int = 30) -> list[dict]:
        """The best matches first, each with a score. Scores only make sense compared within one search."""
        if not self.photos:
            return []
        scores = self._vectors @ self._model.words(query)
        best = np.argsort(-scores, kind="stable")[:count]
        return [{**self.photos[i], "score": round(float(scores[i]), 4)} for i in best]
