import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Base configuration compatible with SQLite and PostgreSQL."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-metro-lost-and-found-secret-key")

    # Database configuration
    DATABASE_URL = os.environ.get("DATABASE_URL")
    if DATABASE_URL:
        SQLALCHEMY_DATABASE_URI = DATABASE_URL
    else:
        INSTANCE_DIR = BASE_DIR / "instance"
        INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{(INSTANCE_DIR / 'lost_and_found.db').as_posix()}"

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Upload configuration
    UPLOAD_FOLDER = str(BASE_DIR / os.environ.get("UPLOAD_FOLDER", "static/uploads"))
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH_MB", "16")) * 1024 * 1024
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

    # CLIP AI Embedding configuration
    CLIP_MODEL_NAME = os.environ.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    CLIP_DEVICE = os.environ.get("CLIP_DEVICE", "auto")
    CLIP_EMBEDDING_DIM = int(os.environ.get("CLIP_EMBEDDING_DIM", "512"))

    # FAISS Vector Index configuration
    DATA_DIR = BASE_DIR / "data"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FAISS_INDEX_TYPE = os.environ.get("FAISS_INDEX_TYPE", "flat")
    FAISS_INDEX_PATH = str(BASE_DIR / os.environ.get("FAISS_INDEX_PATH", "data/metro_lost_found.index"))
    FAISS_META_PATH = str(BASE_DIR / os.environ.get("FAISS_META_PATH", "data/faiss_meta.json"))
    TOP_K_RESULTS = int(os.environ.get("TOP_K_RESULTS", "5"))

    # Default initial admin credentials for seeding
    DEFAULT_ADMIN_EMAIL = os.environ.get("DEFAULT_ADMIN_EMAIL", "admin@metrolostfound.local")
    DEFAULT_ADMIN_PASSWORD = os.environ.get("DEFAULT_ADMIN_PASSWORD", "Admin@123")


class TestConfig(Config):
    """Isolated configuration for automated unit and integration tests."""

    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
