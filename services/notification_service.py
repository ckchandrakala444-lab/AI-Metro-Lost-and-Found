"""
Notification service for matching newly registered found items against passengers' saved searches.
"""

from __future__ import annotations

from datetime import date
import logging
from pathlib import Path
import numpy as np

from extensions import db
from models import FoundItem, Notification, SavedSearch
from utils.image_utils import resolve_static_image_path

logger = logging.getLogger(__name__)


class NotificationService:
    # CLIP cosine similarity thresholds (ViT-B/32 embedding geometry)
    TEXT_IMAGE_MATCH_THRESHOLD = 0.23
    IMAGE_IMAGE_MATCH_THRESHOLD = 0.72

    @staticmethod
    def _matches_filters(item: FoundItem, filters: dict) -> bool:
        if not filters:
            return True
        if filters.get("station") and item.station != filters["station"]:
            return False
        if filters.get("metro_line") and item.metro_line != filters["metro_line"]:
            return False
        if filters.get("category") and item.category != filters["category"]:
            return False
        date_from = filters.get("date_from")
        if date_from:
            try:
                if item.date_found < date.fromisoformat(str(date_from)):
                    return False
            except ValueError:
                pass
        date_to = filters.get("date_to")
        if date_to:
            try:
                if item.date_found > date.fromisoformat(str(date_to)):
                    return False
            except ValueError:
                pass
        return True

    @classmethod
    def notify_matching_saved_searches(
        cls,
        item: FoundItem,
        item_embeddings: np.ndarray,
        clip_service,
        static_dir: str | Path,
        upload_dir: str | Path | None = None,
    ) -> int:
        """
        Evaluate all saved searches against a newly registered waiting item using CLIP similarity
        plus saved filter criteria. Returns count of notifications created.
        """
        if item.status != "waiting" or item_embeddings is None or len(item_embeddings) == 0:
            return 0

        saved_searches = SavedSearch.query.all()
        if not saved_searches:
            return 0

        created_count = 0
        notified_users: set[int] = set()

        for saved in saved_searches:
            if saved.user_id in notified_users:
                continue
            if not cls._matches_filters(item, saved.get_filters()):
                continue

            existing = Notification.query.filter_by(user_id=saved.user_id, item_id=item.id).first()
            if existing:
                continue

            try:
                if saved.search_type == "image":
                    ref_path = resolve_static_image_path(static_dir, saved.search_query, upload_root=upload_dir)
                    if not ref_path.exists():
                        continue
                    query_vec = clip_service.encode_image(ref_path)
                    threshold = cls.IMAGE_IMAGE_MATCH_THRESHOLD
                    label = "uploaded photo search"
                else:
                    query_vec = clip_service.encode_text(saved.search_query)
                    threshold = cls.TEXT_IMAGE_MATCH_THRESHOLD
                    label = f'"{saved.search_query}"'

                scores = np.dot(item_embeddings, query_vec)
                best_score = float(np.max(scores))

                if best_score >= threshold:
                    pct = round(max(0.0, min(1.0, best_score)) * 100, 1)
                    msg = (
                        f"Potential match ({pct}% AI similarity) for your saved search ({label}): "
                        f"{item.item_name} found at {item.station} ({item.metro_line}) on {item.date_found.isoformat()}."
                    )
                    db.session.add(
                        Notification(
                            user_id=saved.user_id,
                            item_id=item.id,
                            message=msg,
                            is_read=False,
                        )
                    )
                    notified_users.add(saved.user_id)
                    created_count += 1
            except Exception as exc:
                logger.warning("Failed evaluating saved search %s: %s", saved.id, exc)

        if created_count:
            db.session.commit()
        return created_count
