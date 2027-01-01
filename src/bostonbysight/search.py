"""Finds the photos that best match some words, or that look most like another photo.

This is the simplest thing that works: compare the words, or the photo, with every photo and take the closest. It is
the baseline that anything cleverer has to beat. See docs/design.md for its known weaknesses.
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
        self._rows = {photo["id"]: i for i, photo in enumerate(self.photos)}

    def find(self, query: str, count: int = 30) -> list[dict]:
        """The best matches first, each with a score. Scores only make sense compared within one search."""
        if not self.photos:
            return []
        return self._closest(self._model.words(query), count)

    def like(self, photo_id: str, count: int = 30) -> list[dict]:
        """The photos that look most like one that is already here, without that photo itself."""
        # Asking for one more leaves enough once the photo itself is taken out.
        found = self._closest(self._vectors[self._rows[photo_id]], count + 1)
        return [photo for photo in found if photo["id"] != photo_id][:count]

    def _closest(self, vector: np.ndarray, count: int) -> list[dict]:
        scores = self._vectors @ vector
        best = np.argsort(-scores, kind="stable")[:count]
        return [{**self.photos[i], "score": round(float(scores[i]), 4)} for i in best]
