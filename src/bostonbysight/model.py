"""Turns photos and words into vectors that can be compared with each other.

The model is CLIP. It learned from pictures and their captions, so a photo of a mural and the word "mural" get
similar vectors. Every vector has length 1, so multiplying two of them gives their similarity, from -1 to 1.
"""

import io
from collections.abc import Sequence
from typing import Protocol

import numpy as np

DEFAULT = "PE-Core-bigG-14-448/meta"
AT_ONCE = 8  # photos in the model at one time. More would use a lot of memory with a big model


class Model(Protocol):
    name: str

    def photos(self, files: Sequence[bytes]) -> np.ndarray: ...

    def words(self, text: str) -> np.ndarray: ...


class Clip:
    def __init__(self, name: str = DEFAULT):
        import open_clip  # slow to import, so only when needed
        import torch

        self.name = name
        kind, _, weights = name.partition("/")
        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self._model, _, self._prepare = open_clip.create_model_and_transforms(kind, pretrained=weights)
        self._model.eval().to(self._device)  # not half precision: on a Mac it gave broken vectors
        self._tokens = open_clip.get_tokenizer(kind)

    def photos(self, files: Sequence[bytes]) -> np.ndarray:
        from PIL import Image

        batch = self._torch.stack([self._prepare(Image.open(io.BytesIO(file)).convert("RGB")) for file in files])
        with self._torch.inference_mode():
            parts = [
                self._model.encode_image(part.to(self._device)).float().cpu().numpy()
                for part in batch.split(AT_ONCE)
            ]
        return _unit(np.concatenate(parts))

    def words(self, text: str) -> np.ndarray:
        # CLIP learned from captions, so a sentence that sounds like one works better than a bare word.
        tokens = self._tokens([f"a photo of {text}"]).to(self._device)
        with self._torch.inference_mode():
            return _unit(self._model.encode_text(tokens).float().cpu().numpy())[0]


def _unit(vectors: np.ndarray) -> np.ndarray:
    if not np.isfinite(vectors).all():
        raise ValueError("The model gave broken numbers, so nothing from this batch was saved.")
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
