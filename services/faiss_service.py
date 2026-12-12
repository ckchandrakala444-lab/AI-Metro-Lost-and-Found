"""
Official Meta FAISS Vector Similarity Search Service.

Integrates the official `faiss-cpu` Python bindings from:
https://github.com/facebookresearch/faiss

Uses `faiss.IndexFlatIP` with L2-normalized CLIP embeddings so inner product
equals exact cosine similarity. Designed with an index factory so `IndexIVFFlat`
and `IndexIVFPQ` can be enabled seamlessly as the dataset scales.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Callable, Iterable, Sequence

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class FaissService:
    """Manages FAISS vector indexing, cosine similarity search, disk persistence, and DB sync."""

    SUPPORTED_INDEX_TYPES = ("flat", "ivfflat", "ivfpq")

    def __init__(
        self,
        dimension: int = 512,
        index_path: str | Path = "data/metro_lost_found.index",
        meta_path: str | Path = "data/faiss_meta.json",
        index_type: str = "flat",
    ) -> None:
        self.dimension = int(dimension)
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        self.index_type = (index_type or "flat").lower()
        if self.index_type not in self.SUPPORTED_INDEX_TYPES:
            raise ValueError(
                f"Unsupported FAISS index_type '{self.index_type}'. "
                f"Choose from {self.SUPPORTED_INDEX_TYPES}."
            )

        self._lock = threading.RLock()
        # Maps faiss_vector_id (0..ntotal-1) -> {"item_id": int, "image_path": str}
        self._id_map: dict[int, dict] = {}
        self.index: faiss.Index = self._create_index(self.dimension, self.index_type)

    @staticmethod
    def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
        """Convert vectors to contiguous float32 and apply L2 normalization for cosine similarity."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.size == 0:
            return arr
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        faiss.normalize_L2(arr)
        return arr

    @classmethod
    def _create_index(
        cls,
        dimension: int,
        index_type: str = "flat",
        vector_count: int = 0,
    ) -> faiss.Index:
        """
        Factory creating the configured FAISS index.

        - 'flat': Exact cosine similarity via IndexFlatIP (default, ideal up to ~100k vectors).
        - 'ivfflat': Inverted file index with inner product metric for larger datasets.
        - 'ivfpq': Inverted file + Product Quantization for memory-efficient large-scale search.
        """
        if index_type == "ivfflat" and vector_count >= 64:
            nlist = max(8, min(256, int(np.sqrt(vector_count))))
            quantizer = faiss.IndexFlatIP(dimension)
            return faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)

        if index_type == "ivfpq" and vector_count >= 256:
            nlist = max(16, min(256, int(np.sqrt(vector_count))))
            m = 16 if dimension % 16 == 0 else 8
            quantizer = faiss.IndexFlatIP(dimension)
            return faiss.IndexIVFPQ(quantizer, dimension, nlist, m, 8, faiss.METRIC_INNER_PRODUCT)

        # Default and small-dataset fallback: exact search with IndexFlatIP
        return faiss.IndexFlatIP(dimension)

    @property
    def total_vectors(self) -> int:
        with self._lock:
            return int(self.index.ntotal)

    def initialize_or_load(self, rebuild_callback: Callable[[], int] | None = None) -> None:
        """
        Load persisted FAISS index and metadata from disk if present and valid;
        otherwise initialize a fresh index and invoke rebuild_callback if provided.
        """
        with self._lock:
            if self.index_path.exists() and self.meta_path.exists():
                try:
                    loaded_index = faiss.read_index(str(self.index_path))
                    with self.meta_path.open("r", encoding="utf-8") as f:
                        raw_meta = json.load(f)

                    if loaded_index.d != self.dimension:
                        raise ValueError(
                            f"FAISS index dimension mismatch: expected {self.dimension}, got {loaded_index.d}"
                        )

                    parsed_map = {int(k): v for k, v in raw_meta.get("id_map", {}).items()}
                    if loaded_index.ntotal != len(parsed_map):
                        raise ValueError(
                            f"FAISS ntotal ({loaded_index.ntotal}) != metadata count ({len(parsed_map)})"
                        )

                    self.index = loaded_index
                    self._id_map = parsed_map
                    logger.info("Loaded FAISS index from %s (%d vectors).", self.index_path, self.index.ntotal)
                    return
                except Exception as exc:
                    logger.warning("Failed to load FAISS index (%s). Rebuilding from database.", exc)

            self.reset()
            if rebuild_callback is not None:
                rebuilt = rebuild_callback()
                logger.info("Rebuilt FAISS index from database records (%d vectors).", rebuilt)

    def reset(self) -> None:
        """Reset in-memory FAISS index and mapping."""
        with self._lock:
            self.index = self._create_index(self.dimension, "flat")
            self._id_map = {}

    def save(self) -> None:
        """Persist FAISS index binary and vector-ID mapping JSON atomically to disk."""
        with self._lock:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            self.meta_path.parent.mkdir(parents=True, exist_ok=True)

            tmp_index = self.index_path.with_suffix(".index.tmp")
            tmp_meta = self.meta_path.with_suffix(".json.tmp")

            faiss.write_index(self.index, str(tmp_index))
            payload = {
                "dimension": self.dimension,
                "index_type": self.index_type,
                "ntotal": int(self.index.ntotal),
                "id_map": {str(k): v for k, v in self._id_map.items()},
            }
            with tmp_meta.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            tmp_index.replace(self.index_path)
            tmp_meta.replace(self.meta_path)

    def add_item_vectors(
        self,
        item_id: int,
        embeddings: np.ndarray,
        image_paths: Sequence[str],
        persist: bool = True,
    ) -> list[int]:
        """
        Normalize and add one or more image embeddings for an item into FAISS.
        Returns the assigned sequential FAISS vector IDs.
        """
        norm_vecs = self.normalize_vectors(embeddings)
        if norm_vecs.shape[0] != len(image_paths):
            raise ValueError("Number of embeddings must match number of image paths.")
        if norm_vecs.shape[1] != self.dimension:
            raise ValueError(f"Expected embedding dim {self.dimension}, got {norm_vecs.shape[1]}.")

        with self._lock:
            # Ensure index is trained if IVF was used
            if not self.index.is_trained:
                if norm_vecs.shape[0] >= getattr(self.index, "nlist", 1):
                    self.index.train(norm_vecs)
                else:
                    # Fallback to exact IndexFlatIP when dataset is still small
                    self.index = self._create_index(self.dimension, "flat")

            start_id = int(self.index.ntotal)
            self.index.add(norm_vecs)

            assigned_ids: list[int] = []
            for offset, img_path in enumerate(image_paths):
                vid = start_id + offset
                self._id_map[vid] = {"item_id": int(item_id), "image_path": str(img_path)}
                assigned_ids.append(vid)

            if persist:
                self.save()

            return assigned_ids

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        candidate_multiplier: int = 4,
    ) -> list[dict]:
        """
        Search the FAISS index for the closest vectors using cosine similarity (normalized IP).

        Returns a deduplicated list of top_k item matches sorted by highest similarity:
        [{"item_id": int, "score": float, "matched_image": str, "faiss_vector_id": int}, ...]
        """
        with self._lock:
            total = int(self.index.ntotal)
            if total == 0:
                return []

            query_vec = self.normalize_vectors(query_embedding)
            if query_vec.shape[1] != self.dimension:
                raise ValueError(f"Expected query dim {self.dimension}, got {query_vec.shape[1]}.")

            # Fetch extra candidates so multi-photo items or later filters still yield top_k distinct items
            fetch_k = min(total, max(top_k * candidate_multiplier, 20))
            if hasattr(self.index, "nprobe"):
                self.index.nprobe = min(16, getattr(self.index, "nlist", 16))

            scores, indices = self.index.search(query_vec, fetch_k)

            best_by_item: dict[int, dict] = {}
            for score, vid in zip(scores[0], indices[0]):
                vid_int = int(vid)
                if vid_int < 0:
                    continue
                meta = self._id_map.get(vid_int)
                if not meta:
                    continue
                item_id = int(meta["item_id"])
                score_val = float(score)
                if item_id not in best_by_item or score_val > best_by_item[item_id]["score"]:
                    best_by_item[item_id] = {
                        "item_id": item_id,
                        "score": score_val,
                        "matched_image": meta["image_path"],
                        "faiss_vector_id": vid_int,
                    }

            ranked = sorted(best_by_item.values(), key=lambda x: x["score"], reverse=True)
            return ranked[:top_k]

    def rebuild_from_records(
        self,
        records: Iterable[tuple[int, str, np.ndarray]],
        persist: bool = True,
    ) -> list[tuple[int, int, str]]:
        """
        Rebuild the FAISS index cleanly from an iterable of (item_id, image_path, embedding).
        Returns the synchronized list of (faiss_vector_id, item_id, image_path) mappings.
        """
        record_list = list(records)
        with self._lock:
            if not record_list:
                self.reset()
                if persist:
                    self.save()
                return []

            vectors = np.vstack([self.normalize_vectors(rec[2]) for rec in record_list])
            new_index = self._create_index(self.dimension, self.index_type, vector_count=len(record_list))
            if not new_index.is_trained:
                new_index.train(vectors)
            new_index.add(vectors)

            new_map: dict[int, dict] = {}
            mappings: list[tuple[int, int, str]] = []
            for vid, (item_id, image_path, _) in enumerate(record_list):
                new_map[vid] = {"item_id": int(item_id), "image_path": str(image_path)}
                mappings.append((vid, int(item_id), str(image_path)))

            self.index = new_index
            self._id_map = new_map

            if persist:
                self.save()

            return mappings

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "total_vectors": int(self.index.ntotal),
                "dimension": self.dimension,
                "index_class": type(self.index).__name__,
                "configured_type": self.index_type,
                "index_exists_on_disk": self.index_path.exists(),
                "unique_items_indexed": len({v["item_id"] for v in self._id_map.values()}),
            }
