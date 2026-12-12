"""
Unified Search & Indexing Orchestration Service.

Coordinates CLIP embedding generation, FAISS vector similarity search,
SQLAlchemy metadata filtering, and FAISS<->DB synchronization.
"""

from __future__ import annotations

from datetime import date
import logging
from pathlib import Path
from typing import Any

import numpy as np

from extensions import db
from models import FaissMapping, FoundItem
from services.clip_service import ClipService, ImageInput
from services.faiss_service import FaissService
from utils.image_utils import resolve_static_image_path

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(
        self,
        clip_service: ClipService,
        faiss_service: FaissService,
        static_dir: str | Path,
        upload_dir: str | Path | None = None,
        default_top_k: int = 5,
    ) -> None:
        self.clip_service = clip_service
        self.faiss_service = faiss_service
        self.static_dir = Path(static_dir)
        self.upload_dir = Path(upload_dir) if upload_dir else None
        self.default_top_k = default_top_k

    def initialize_index(self) -> None:
        """Load persisted FAISS index or rebuild from SQLAlchemy records if missing/out-of-sync."""
        def _rebuild() -> int:
            return self.rebuild_index_from_db()

        self.faiss_service.initialize_or_load(rebuild_callback=_rebuild)

        # Verify DB mapping count matches FAISS ntotal; rebuild if drifted
        db_mapping_count = FaissMapping.query.count()
        if db_mapping_count != self.faiss_service.total_vectors:
            logger.info(
                "FAISS vector count (%d) differs from DB FaissMapping count (%d); synchronizing.",
                self.faiss_service.total_vectors,
                db_mapping_count,
            )
            self.rebuild_index_from_db()

    def index_found_item(self, item: FoundItem, persist: bool = True) -> np.ndarray:
        """
        Compute CLIP image embeddings for all photos of a newly registered item,
        add them to FAISS, and record synchronized FaissMapping rows.
        Returns the L2-normalized embedding matrix (N x 512).
        """
        rel_paths = item.get_image_list()
        if not rel_paths:
            return np.empty((0, self.faiss_service.dimension), dtype=np.float32)

        abs_paths = [
            resolve_static_image_path(self.static_dir, p, upload_root=self.upload_dir)
            for p in rel_paths
        ]
        embeddings = self.clip_service.encode_images_batch(abs_paths)

        if item.status == "waiting":
            assigned_ids = self.faiss_service.add_item_vectors(
                item_id=item.id,
                embeddings=embeddings,
                image_paths=rel_paths,
                persist=persist,
            )
            for vid, rel_path in zip(assigned_ids, rel_paths):
                db.session.add(
                    FaissMapping(
                        faiss_vector_id=vid,
                        item_id=item.id,
                        image_path=rel_path,
                    )
                )
            db.session.commit()

        return embeddings

    def rebuild_index_from_db(self) -> int:
        """
        Rebuild the FAISS index cleanly from all active ('waiting') FoundItem rows
        and rewrite FaissMapping rows so DB IDs and FAISS IDs remain synchronized.
        """
        active_items = (
            FoundItem.query.filter_by(status="waiting")
            .order_by(FoundItem.id.asc())
            .all()
        )

        record_items: list[tuple[int, str, Path]] = []
        for item in active_items:
            for rel_path in item.get_image_list():
                abs_path = resolve_static_image_path(self.static_dir, rel_path, upload_root=self.upload_dir)
                if abs_path.exists():
                    record_items.append((item.id, rel_path, abs_path))
                else:
                    logger.warning("Missing image file during FAISS rebuild: %s", abs_path)

        if not record_items:
            self.faiss_service.rebuild_from_records([], persist=True)
            FaissMapping.query.delete()
            db.session.commit()
            return 0

        embeddings = self.clip_service.encode_images_batch([rec[2] for rec in record_items])
        triples = [
            (item_id, rel_path, embeddings[idx])
            for idx, (item_id, rel_path, _) in enumerate(record_items)
        ]

        mappings = self.faiss_service.rebuild_from_records(triples, persist=True)

        FaissMapping.query.delete()
        for vid, item_id, rel_path in mappings:
            db.session.add(
                FaissMapping(
                    faiss_vector_id=vid,
                    item_id=item_id,
                    image_path=rel_path,
                )
            )
        db.session.commit()
        return len(mappings)

    def _apply_filters_and_rank(
        self,
        faiss_candidates: list[dict],
        filters: dict[str, Any] | None,
        top_k: int,
    ) -> list[dict]:
        if not faiss_candidates:
            return []

        candidate_ids = [c["item_id"] for c in faiss_candidates]
        query = FoundItem.query.filter(
            FoundItem.id.in_(candidate_ids),
            FoundItem.status == "waiting",
        )

        filters = filters or {}
        if filters.get("station"):
            query = query.filter(FoundItem.station == filters["station"])
        if filters.get("metro_line"):
            query = query.filter(FoundItem.metro_line == filters["metro_line"])
        if filters.get("category"):
            query = query.filter(FoundItem.category == filters["category"])
        if filters.get("date_from"):
            try:
                query = query.filter(FoundItem.date_found >= date.fromisoformat(str(filters["date_from"])))
            except ValueError:
                pass
        if filters.get("date_to"):
            try:
                query = query.filter(FoundItem.date_found <= date.fromisoformat(str(filters["date_to"])))
            except ValueError:
                pass

        matched_items = {item.id: item for item in query.all()}
        results: list[dict] = []
        for cand in faiss_candidates:
            item = matched_items.get(cand["item_id"])
            if not item:
                continue
            item_dict = item.to_dict(score=cand["score"])
            item_dict["matched_image"] = cand["matched_image"]
            item_dict["faiss_vector_id"] = cand["faiss_vector_id"]
            results.append(item_dict)
            if len(results) >= top_k:
                break

        return results

    def _search_vector(
        self,
        query_vec: np.ndarray,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        k = top_k or self.default_top_k
        total = self.faiss_service.total_vectors
        if total == 0:
            return []

        has_filters = any(bool(v) for v in (filters or {}).values())
        # When metadata filters are active, inspect more FAISS candidates so filtered Top-K is accurate
        fetch_k = total if has_filters else min(total, max(k * 4, 20))
        candidates = self.faiss_service.search(query_vec, top_k=fetch_k, candidate_multiplier=1)
        return self._apply_filters_and_rank(candidates, filters=filters, top_k=k)

    def search_by_text(
        self,
        query_text: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        """Mode B: Text-to-Image AI search using CLIP text encoder + FAISS IndexFlatIP."""
        query_vec = self.clip_service.encode_text(query_text)
        return self._search_vector(query_vec, filters=filters, top_k=top_k)

    def search_by_image(
        self,
        image_source: ImageInput,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        """Mode A: Image-to-Image AI search using CLIP vision encoder + FAISS IndexFlatIP."""
        query_vec = self.clip_service.encode_image(image_source)
        return self._search_vector(query_vec, filters=filters, top_k=top_k)
