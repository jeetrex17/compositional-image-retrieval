"""Pretrained image and text models used by the retrieval experiments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL.Image import Image

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_BLIP_MODEL = "Salesforce/blip-itm-base-flickr"


def _inference_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class CLIPEncoder:
    """Encode images and text into CLIP's shared embedding space."""

    def __init__(self, model_id: str = DEFAULT_CLIP_MODEL, device: str = "auto"):
        from transformers import (
            CLIPImageProcessor,
            CLIPModel,
            CLIPProcessor,
            CLIPTokenizerFast,
        )

        self.model_id = model_id
        self.device = _inference_device(device)
        revision = (
            "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
            if model_id == DEFAULT_CLIP_MODEL
            else None
        )
        self._processor = CLIPProcessor(
            image_processor=CLIPImageProcessor.from_pretrained(
                model_id, revision=revision
            ),
            tokenizer=CLIPTokenizerFast.from_pretrained(model_id, revision=revision),
        )
        self._model = (
            CLIPModel.from_pretrained(model_id, revision=revision)
            .to(self.device)
            .eval()
        )
        self.dimension = self._model.config.projection_dim

    def encode_images(self, images: Sequence[Image]) -> np.ndarray:
        import torch

        if not images:
            return np.empty((0, self.dimension), dtype=np.float32)
        inputs = self._processor(images=list(images), return_tensors="pt").to(
            self.device
        )
        with torch.inference_mode():
            features = self._model.get_image_features(**inputs)
        return features.float().cpu().numpy()

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        inputs = self._processor(
            text=list(texts),
            padding=True,
            truncation=True,
            max_length=self._model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            features = self._model.get_text_features(**inputs)
        return features.float().cpu().numpy()


class BLIPReranker:
    """Score each image and query together with BLIP's matching head."""

    def __init__(self, model_id: str = DEFAULT_BLIP_MODEL, device: str = "auto"):
        from transformers import BlipForImageTextRetrieval, BlipProcessor

        self.model_id = model_id
        self.device = _inference_device(device)
        revision = (
            "a492fd8ed0b301706ddd08a251a5574f959416ca"
            if model_id == DEFAULT_BLIP_MODEL
            else None
        )
        self._processor = BlipProcessor.from_pretrained(
            model_id, revision=revision, use_fast=False
        )
        self._model = (
            BlipForImageTextRetrieval.from_pretrained(model_id, revision=revision)
            .to(self.device)
            .eval()
        )

    def score_pairs(self, images: Sequence[Image], texts: Sequence[str]) -> np.ndarray:
        import torch

        if len(images) != len(texts):
            raise ValueError("Supply the same number of images and texts.")
        if not images:
            return np.empty(0, dtype=np.float32)
        inputs = self._processor(
            images=[image.convert("RGB") for image in images],
            text=list(texts),
            padding=True,
            truncation=True,
            max_length=self._model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        ).to(self.device)
        # BLIP creates its cross-attention mask without an explicit device.
        with torch.inference_mode(), torch.device(self.device):
            logits = self._model(**inputs, use_itm_head=True).itm_score
            scores = logits.float().softmax(dim=-1)[:, 1]
        return scores.cpu().numpy()
