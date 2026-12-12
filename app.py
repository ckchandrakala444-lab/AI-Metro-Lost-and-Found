from pathlib import Path
from flask import Flask, jsonify, render_template, request, session

from config import Config
from extensions import db
from models import Notification, User
from routes.admin import admin_bp
from routes.auth import auth_bp
from routes.passenger import passenger_bp
from routes.public import public_bp
from services.clip_service import ClipService
from services.faiss_service import FaissService
from services.search_service import SearchService

# Process-wide CLIP cache so the model is never loaded multiple times across app/test instances
_CLIP_INSTANCES: dict[tuple[str, str], ClipService] = {}


def get_shared_clip_service(model_name: str, device_preference: str) -> ClipService:
    key = (model_name, device_preference)
    if key not in _CLIP_INSTANCES:
        _CLIP_INSTANCES[key] = ClipService(model_name=model_name, device_preference=device_preference)
    return _CLIP_INSTANCES[key]


def ensure_default_admin(app: Flask) -> None:
    admin_email = app.config.get("DEFAULT_ADMIN_EMAIL")
    admin_password = app.config.get("DEFAULT_ADMIN_PASSWORD")
    if not admin_email or not admin_password:
        return
    existing = User.query.filter_by(email=admin_email.lower()).first()
    if not existing:
        admin = User(name="Metro Desk Officer", email=admin_email.lower(), role="admin")
        admin.set_password(admin_password)
        db.session.add(admin)
        db.session.commit()


def create_app(
    config_class=Config,
    clip_service: ClipService | None = None,
    init_index: bool = True,
) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["FAISS_INDEX_PATH"]).parent.mkdir(parents=True, exist_ok=True)

    db.init_app(app)

    resolved_clip = clip_service or get_shared_clip_service(
        model_name=app.config["CLIP_MODEL_NAME"],
        device_preference=app.config["CLIP_DEVICE"],
    )
    faiss_service = FaissService(
        dimension=app.config["CLIP_EMBEDDING_DIM"],
        index_path=app.config["FAISS_INDEX_PATH"],
        meta_path=app.config["FAISS_META_PATH"],
        index_type=app.config["FAISS_INDEX_TYPE"],
    )
    search_service = SearchService(
        clip_service=resolved_clip,
        faiss_service=faiss_service,
        static_dir=app.static_folder,
        upload_dir=app.config["UPLOAD_FOLDER"],
        default_top_k=app.config["TOP_K_RESULTS"],
    )

    app.extensions["clip_service"] = resolved_clip
    app.extensions["faiss_service"] = faiss_service
    app.extensions["search_service"] = search_service

    app.register_blueprint(public_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(passenger_bp)
    app.register_blueprint(admin_bp)

    @app.context_processor
    def inject_nav_context():
        uid = session.get("user_id")
        unread_notifications = 0
        if uid:
            unread_notifications = Notification.query.filter_by(user_id=uid, is_read=False).count()
        return {
            "current_user_id": uid,
            "current_user_name": session.get("user_name"),
            "current_user_role": session.get("user_role"),
            "unread_notifications": unread_notifications,
        }

    @app.errorhandler(403)
    def forbidden(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Forbidden"}), 403
        return render_template("errors/error.html", code=403, title="Access Denied", message="Metro staff permissions are required for this page."), 403

    @app.errorhandler(404)
    def not_found(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Not found"}), 404
        return render_template("errors/error.html", code=404, title="Page Not Found", message="The requested item or page could not be found."), 404

    with app.app_context():
        db.create_all()
        ensure_default_admin(app)
        if init_index:
            search_service.initialize_index()

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
