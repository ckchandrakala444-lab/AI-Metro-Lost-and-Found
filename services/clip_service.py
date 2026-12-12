"""
CLIP Multimodal Embedding Engine (`openai/clip-vit-base-patch32`).

Generates L2-normalized 512-dimensional embeddings in a shared vision-language
space for both Image-to-Image and Text-to-Image similarity search.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Iterable, Union

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor

logger = logging.getLogger(__name__)

ImageInput = Union[str, Path, Image.Image]


class ClipService:
    """Singleton-friendly wrapper around Hugging Face CLIPModel and CLIPProcessor."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device_preference: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.device_preference = (device_preference or "auto").lower()
        self._lock = threading.Lock()
        self._model: CLIPModel | None = None
        self._processor: CLIPProcessor | None = None
        self._device: str = self._select_device(self.device_preference)

    @staticmethod
    def _select_device(preference: str) -> str:
        if preference == "cpu":
            return "cpu"
        if preference == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        # 'auto': use CUDA only if available and has >= 2GB total VRAM (suitable for RTX 3050 4GB)
        if torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(0)
                if getattr(props, "total_memory", 0) >= 2 * 1024**3:
                    return "cuda"
            except Exception:
                return "cpu"
        return "cpu"

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        with self._lock:
            if self._model is not None and self._processor is not None:
                return
            logger.info("Loading CLIP model '%s' on device '%s'...", self.model_name, self._device)
            try:
                self._processor = CLIPProcessor.from_pretrained(self.model_name, local_files_only=True)
                self._model = CLIPModel.from_pretrained(self.model_name, local_files_only=True)
            except OSError:
                self._processor = CLIPProcessor.from_pretrained(self.model_name)
                self._model = CLIPModel.from_pretrained(self.model_name)
            self._model.eval()
            try:
                self._model.to(self._device)
            except RuntimeError as exc:
                logger.warning("Failed to move CLIP to %s (%s); falling back to CPU.", self._device, exc)
                self._device = "cpu"
                self._model.to("cpu")
            logger.info("CLIP model ready on %s.", self._device)

    @staticmethod
    def _extract_tensor(output) -> torch.Tensor:
        """Handle both raw Tensor returns and BaseModelOutputWithPooling across transformers versions."""
        if isinstance(output, torch.Tensor):
            return output
        if hasattr(output, "image_embeds") and output.image_embeds is not None:
            return output.image_embeds
        if hasattr(output, "text_embeds") and output.text_embeds is not None:
            return output.text_embeds
        if hasattr(output, "pooler_output") and output.pooler_output is not None:
            return output.pooler_output
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state[:, 0, :]
        raise TypeError(f"Unexpected CLIP feature output type: {type(output)}")

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            norm = float(np.linalg.norm(arr))
            return arr / max(norm, 1e-12)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return arr / norms

    @staticmethod
    def _open_rgb_image(source: ImageInput) -> Image.Image:
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        try:
            with Image.open(path) as img:
                return img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Invalid or unreadable image file: {path}") from exc

    def _fallback_to_cpu(self) -> None:
        if self._device == "cuda":
            logger.warning("CUDA out of memory during CLIP inference; switching permanently to CPU.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._device = "cpu"
            if self._model is not None:
                self._model.to("cpu")

    def encode_image(self, image_source: ImageInput) -> np.ndarray:
        """Generate a single L2-normalized 512-dim CLIP image embedding."""
        vecs = self.encode_images_batch([image_source], batch_size=1)
        return vecs[0]

    def encode_images_batch(
        self,
        image_sources: Iterable[ImageInput],
        batch_size: int = 8,
    ) -> np.ndarray:
        """Generate L2-normalized CLIP image embeddings in memory-safe batches."""
        sources = list(image_sources)
        if not sources:
            return np.empty((0, 512), dtype=np.float32)

        pil_images = [self._open_rgb_image(src) for src in sources]
        self._ensure_loaded()

        all_embeddings: list[np.ndarray] = []
        for start in range(0, len(pil_images), max(1, batch_size)):
            chunk = pil_images[start : start + batch_size]
            inputs = self._processor(images=chunk, return_tensors="pt")
            try:
                moved = {k: v.to(self._device) for k, v in inputs.items()}
                with torch.inference_mode():
                    raw_features = self._model.get_image_features(**moved)
                    tensor = self._extract_tensor(raw_features)
                    tensor = torch.nn.functional.normalize(tensor, p=2, dim=-1)
                all_embeddings.append(tensor.detach().cpu().numpy().astype(np.float32))
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self._device == "cuda":
                    self._fallback_to_cpu()
                    moved = {k: v.to("cpu") for k, v in inputs.items()}
                    with torch.inference_mode():
                        raw_features = self._model.get_image_features(**moved)
                        tensor = self._extract_tensor(raw_features)
                        tensor = torch.nn.functional.normalize(tensor, p=2, dim=-1)
                    all_embeddings.append(tensor.detach().cpu().numpy().astype(np.float32))
                else:
                    raise

        stacked = np.vstack(all_embeddings)
        return self._l2_normalize(stacked)

    def encode_text(self, query_text: str) -> np.ndarray:
        """Generate an L2-normalized 512-dim CLIP text embedding."""
        cleaned = (query_text or "").strip()
        if not cleaned:
            raise ValueError("Search text query cannot be empty.")

        self._ensure_loaded()
        inputs = self._processor(
            text=[cleaned],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        try:
            moved = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.inference_mode():
                raw_features = self._model.get_text_features(**moved)
                tensor = self._extract_tensor(raw_features)
                tensor = torch.nn.functional.normalize(tensor, p=2, dim=-1)
            vec = tensor.detach().cpu().numpy().astype(np.float32)[0]
            return self._l2_normalize(vec)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self._device == "cuda":
                self._fallback_to_cpu()
                moved = {k: v.to("cpu") for k, v in inputs.items()}
                with torch.inference_mode():
                    raw_features = self._model.get_text_features(**moved)
                    tensor = self._extract_tensor(raw_features)
                    tensor = torch.nn.functional.normalize(tensor, p=2, dim=-1)
                vec = tensor.detach().cpu().numpy().astype(np.float32)[0]
                return self._l2_normalize(vec)
            raise
