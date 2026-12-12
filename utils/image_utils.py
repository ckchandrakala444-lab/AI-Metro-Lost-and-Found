from pathlib import Path
import uuid
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def is_allowed_filename(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image_file(file_storage) -> tuple[bool, str | None]:
    """Validate uploaded Werkzeug FileStorage as a genuine readable image."""
    if not file_storage or not file_storage.filename:
        return False, "No image file provided."

    if not is_allowed_filename(file_storage.filename):
        return False, "Unsupported image format. Please upload PNG, JPG, JPEG, or WEBP."

    try:
        stream = file_storage.stream
        pos = stream.tell()
        with Image.open(stream) as img:
            img.verify()
        stream.seek(pos)
        with Image.open(stream) as img:
            img.load()
        stream.seek(pos)
        return True, None
    except (UnidentifiedImageError, OSError, ValueError):
        return False, "Uploaded file is corrupted or not a valid image."


def save_uploaded_image(file_storage, upload_root: str | Path, subdir: str = "items") -> str:
    """Save an uploaded image safely and return its static-relative POSIX path (e.g. uploads/items/abc.jpg)."""
    root = Path(upload_root)
    target_dir = root / subdir
    target_dir.mkdir(parents=True, exist_ok=True)

    original = secure_filename(file_storage.filename or "image.jpg")
    ext = original.rsplit(".", 1)[1].lower() if "." in original else "jpg"
    unique_name = f"{uuid.uuid4().hex[:12]}.{ext}"
    dest = target_dir / unique_name

    file_storage.stream.seek(0)
    with Image.open(file_storage.stream) as img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        # Resize oversized images moderately while preserving aspect ratio for fast storage/serving
        img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        if ext in ("jpg", "jpeg") and img.mode == "RGBA":
            img = img.convert("RGB")
        img.save(dest, quality=90)

    return f"uploads/{subdir}/{unique_name}"


def resolve_static_image_path(
    static_dir: str | Path,
    relative_path: str,
    upload_root: str | Path | None = None,
) -> Path:
    """Resolve a stored relative path like 'uploads/items/x.jpg' to an absolute filesystem path."""
    rel = relative_path.lstrip("/").replace("\\", "/")
    if rel.startswith("static/"):
        rel = rel[len("static/") :]
    if upload_root is not None and rel.startswith("uploads/"):
        candidate = Path(upload_root) / rel[len("uploads/") :]
        if candidate.exists():
            return candidate
    return Path(static_dir) / rel
