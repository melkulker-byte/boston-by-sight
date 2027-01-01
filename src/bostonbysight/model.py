"""Turns photos and words into vectors that can be compared with each other.

The main model is CLIP, and the blind test compares it with the newer SigLIP 2. Both learned from pictures and their
captions, so a photo of a mural and the word "mural" get similar vectors. Every vector has length 1, so multiplying
two of them gives their similarity, from -1 to 1.
"""

import io
import logging
import os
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
    """Loads, and the first time also downloads, the model only when something needs it."""

    def __init__(self, name: str = DEFAULT):
        self.name = name
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        hide_harmless_warnings()
        import open_clip  # slow to import, so only when needed
        import torch

        kind, _, weights = self.name.partition("/")
        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, self._prepare = open_clip.create_model_and_transforms(kind, pretrained=weights)
        self._tokens = open_clip.get_tokenizer(kind)
        self._model = model.eval().to(self._device)

    def photos(self, files: Sequence[bytes]) -> np.ndarray:
        self.load()
        batch = self._torch.stack([self._prepare(picture(file)) for file in files])
        with self._torch.inference_mode():
            return _unit(self._model.encode_image(batch.to(self._device)).float().cpu().numpy())

    def words(self, text: str) -> np.ndarray:
        self.load()
        # Both models learned from captions, so a sentence that sounds like one works better than a bare word.
        tokens = self._tokens([f"a photo of {text}"]).to(self._device)
        with self._torch.inference_mode():
            return _unit(self._model.encode_text(tokens).float().cpu().numpy())[0]


def hide_harmless_warnings() -> None:
    """Hides two notes from Hugging Face, where the models come from. Any other warning or error still shows."""
    # Without this, Windows gets a long note that the download may take more disk space. It's read during the import.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    # The other one asks for an account, which these public models don't need. It comes from their server as a log line.
    logging.getLogger("huggingface_hub.utils._http").addFilter(_not_about_an_account)


def _not_about_an_account(record: logging.LogRecord) -> bool:
    return "sending unauthenticated requests" not in record.getMessage()


def picture(file: bytes):
    from PIL import Image

    try:
        return Image.open(io.BytesIO(file)).convert("RGB")
    except Exception as error:  # Pillow has a different one for each way a file can be broken
        raise Unreadable from error


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
