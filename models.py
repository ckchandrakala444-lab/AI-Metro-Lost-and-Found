from datetime import datetime, timezone
import json
from werkzeug.security import check_password_hash, generate_password_hash

from extensions import db


def utcnow():
    return datetime.now(timezone.utc)


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(180), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="passenger", index=True)  # 'admin' or 'passenger'
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    claims = db.relationship("Claim", back_populates="user", cascade="all, delete-orphan", lazy="dynamic")
    saved_searches = db.relationship("SavedSearch", back_populates="user", cascade="all, delete-orphan", lazy="dynamic")
    notifications = db.relationship("Notification", back_populates="user", cascade="all, delete-orphan", lazy="dynamic")

    def set_password(self, raw_password: str) -> None:
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "role": self.role,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class FoundItem(db.Model):
    __tablename__ = "found_items"

    id = db.Column(db.Integer, primary_key=True)
    item_name = db.Column(db.String(160), nullable=False, index=True)
    category = db.Column(db.String(80), nullable=False, index=True)
    description = db.Column(db.Text, nullable=False)
    image_paths = db.Column(db.Text, nullable=False, default="[]")  # JSON list of relative static paths
    station = db.Column(db.String(120), nullable=False, index=True)
    metro_line = db.Column(db.String(80), nullable=False, index=True)
    date_found = db.Column(db.Date, nullable=False, index=True)
    status = db.Column(db.String(20), nullable=False, default="waiting", index=True)  # 'waiting' or 'claimed'
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    claims = db.relationship("Claim", back_populates="item", cascade="all, delete-orphan", lazy="dynamic")
    notifications = db.relationship("Notification", back_populates="item", cascade="all, delete-orphan", lazy="dynamic")
    faiss_mappings = db.relationship("FaissMapping", back_populates="item", cascade="all, delete-orphan", lazy="select")

    def get_image_list(self) -> list[str]:
        if not self.image_paths:
            return []
        try:
            parsed = json.loads(self.image_paths)
            return parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, TypeError):
            return []

    def set_image_list(self, paths: list[str]) -> None:
        self.image_paths = json.dumps(paths)

    @property
    def primary_image(self) -> str | None:
        images = self.get_image_list()
        return images[0] if images else None

    def to_dict(self, score: float | None = None) -> dict:
        data = {
            "id": self.id,
            "item_name": self.item_name,
            "category": self.category,
            "description": self.description,
            "image_paths": self.get_image_list(),
            "primary_image": self.primary_image,
            "station": self.station,
            "metro_line": self.metro_line,
            "date_found": self.date_found.isoformat() if self.date_found else None,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if score is not None:
            data["similarity_score"] = round(float(score), 4)
            data["similarity_percent"] = round(max(0.0, min(1.0, float(score))) * 100, 1)
        return data


class Claim(db.Model):
    __tablename__ = "claims"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    item_id = db.Column(db.Integer, db.ForeignKey("found_items.id", ondelete="CASCADE"), nullable=False, index=True)
    ownership_description = db.Column(db.Text, nullable=False)
    status = db.Column(db.String(20), nullable=False, default="pending", index=True)  # 'pending' / 'approved' / 'rejected'
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    user = db.relationship("User", back_populates="claims")
    item = db.relationship("FoundItem", back_populates="claims")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "user_name": self.user.name if self.user else None,
            "user_email": self.user.email if self.user else None,
            "item_id": self.item_id,
            "item_name": self.item.item_name if self.item else None,
            "ownership_description": self.ownership_description,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class SavedSearch(db.Model):
    __tablename__ = "saved_searches"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    search_query = db.Column(db.Text, nullable=False)  # Text query or reference image path for image searches
    search_type = db.Column(db.String(20), nullable=False, default="text")  # 'text' or 'image'
    filters = db.Column(db.Text, nullable=False, default="{}")  # JSON dict of station, metro_line, category, date_from, date_to
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    user = db.relationship("User", back_populates="saved_searches")

    def get_filters(self) -> dict:
        if not self.filters:
            return {}
        try:
            parsed = json.loads(self.filters)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}

    def set_filters(self, filters_dict: dict) -> None:
        cleaned = {k: v for k, v in (filters_dict or {}).items() if v}
        self.filters = json.dumps(cleaned)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "search_query": self.search_query,
            "search_type": self.search_type,
            "filters": self.get_filters(),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Notification(db.Model):
    __tablename__ = "notifications"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    item_id = db.Column(db.Integer, db.ForeignKey("found_items.id", ondelete="CASCADE"), nullable=False, index=True)
    message = db.Column(db.Text, nullable=False)
    is_read = db.Column(db.Boolean, nullable=False, default=False, index=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    user = db.relationship("User", back_populates="notifications")
    item = db.relationship("FoundItem", back_populates="notifications")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "item_id": self.item_id,
            "item_name": self.item.item_name if self.item else None,
            "message": self.message,
            "is_read": self.is_read,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class FaissMapping(db.Model):
    __tablename__ = "faiss_mapping"

    id = db.Column(db.Integer, primary_key=True)
    faiss_vector_id = db.Column(db.Integer, unique=True, nullable=False, index=True)
    item_id = db.Column(db.Integer, db.ForeignKey("found_items.id", ondelete="CASCADE"), nullable=False, index=True)
    image_path = db.Column(db.String(300), nullable=False)

    item = db.relationship("FoundItem", back_populates="faiss_mappings")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "faiss_vector_id": self.faiss_vector_id,
            "item_id": self.item_id,
            "image_path": self.image_path,
        }
