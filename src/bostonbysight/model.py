"""Turns photos and words into vectors that can be compared with each other.

The main model is CLIP, and the blind test compares it with the newer SigLIP 2. Both learned from pictures and their
captions, so a photo of a mural and the word "mural" get similar vectors. Every vector has length 1, so multiplying
two of them gives their similarity, from -1 to 1.
"""

import io
from collections.abc import Sequence
from typing import Protocol

import numpy as np

DEFAULT = "ViT-B-32/laion2b_s34b_b79k"
SECOND = "ViT-B-16-SigLIP2/webli"


class Unreadable(Exception):
    """A file that should be a photo, but isn't one or is damaged."""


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
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model, _, self._prepare = open_clip.create_model_and_transforms(kind, pretrained=weights)
        self._model.eval().to(self._device)
        self._tokens = open_clip.get_tokenizer(kind)

    def photos(self, files: Sequence[bytes]) -> np.ndarray:
        batch = self._torch.stack([self._prepare(picture(file)) for file in files])
        with self._torch.inference_mode():
            return _unit(self._model.encode_image(batch.to(self._device)).float().cpu().numpy())

    def words(self, text: str) -> np.ndarray:
        # Both models learned from captions, so a sentence that sounds like one works better than a bare word.
        tokens = self._tokens([f"a photo of {text}"]).to(self._device)
        with self._torch.inference_mode():
            return _unit(self._model.encode_text(tokens).float().cpu().numpy())[0]


def picture(file: bytes):
    from PIL import Image

    try:
        return Image.open(io.BytesIO(file)).convert("RGB")
    except Exception as error:  # Pillow has a different one for each way a file can be broken
        raise Unreadable from error


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
