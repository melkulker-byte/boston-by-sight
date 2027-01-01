"""The blind test: two models answer the same search over the same photos, and nobody is told which found what."""

from hashlib import sha256

import numpy as np

from .model import Model
from .search import Search
from .store import Store


class Comparison:
    def __init__(self, store: Store, first: Model, second: Model):
        store.use_model(first.name)
        photos, vectors = store.load()
        others = store.other_vectors(second.name)
        # A model can't find a photo it never saw, so only the photos both models have are compared.
        both = [i for i, photo in enumerate(photos) if photo["id"] in others]
        shared = [photos[i] for i in both]
        self.total, self.left_out = len(shared), len(photos) - len(shared)
        self.names = (first.name, second.name)
        self.sides = (
            Search(store, first, (shared, vectors[both])),
            Search(store, second, (shared, np.array([others[photo["id"]] for photo in shared]))),
        )

    def ask(self, query: str, marks: dict[str, bool], top: int = 10) -> dict:
        """Both top 10s mixed, each photo once. The scores stay empty until every photo is marked."""
        tops = [side.find(query, top) for side in self.sides]
        photos = {photo["id"]: photo for found in tops for photo in found}
        # An order that looks random, has nothing to do with the models, and is the same after a reload.
        order = sorted(photos, key=lambda id: sha256(f"{query}\n{id}".encode()).digest())
        # The match score is left out: each model has its own scale, so it would give the model away.
        results = [{**{k: v for k, v in photos[id].items() if k != "score"}, "correct": marks.get(id)} for id in order]
        scores = None
        if photos and all(id in marks for id in photos):
            scores = [
                {"model": name, "right": sum(marks[photo["id"]] for photo in found), "shown": len(found)}
                for name, found in zip(self.names, tops, strict=True)
            ]
        return {"results": results, "scores": scores}
