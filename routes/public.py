from datetime import date
from flask import Blueprint, abort, current_app, jsonify, render_template, request, session

from extensions import db
from models import Claim, FoundItem, SavedSearch
from utils.constants import ALL_STATIONS, CATEGORIES, METRO_LINES, STATIONS_BY_LINE
from utils.image_utils import resolve_static_image_path, save_uploaded_image, validate_image_file

public_bp = Blueprint("public", __name__)


def _extract_filters(payload: dict) -> dict:
    return {
        "station": (payload.get("station") or "").strip(),
        "metro_line": (payload.get("metro_line") or "").strip(),
        "category": (payload.get("category") or "").strip(),
        "date_from": (payload.get("date_from") or "").strip(),
        "date_to": (payload.get("date_to") or "").strip(),
    }


@public_bp.route("/", methods=["GET"])
def index():
    recent_items = (
        FoundItem.query.filter_by(status="waiting")
        .order_by(FoundItem.created_at.desc())
        .limit(6)
        .all()
    )
    total_waiting = FoundItem.query.filter_by(status="waiting").count()
    total_claimed = FoundItem.query.filter_by(status="claimed").count()

    # Optional pre-populated saved search execution
    saved_search_data = None
    saved_id = request.args.get("saved_id", type=int)
    if saved_id and session.get("user_id"):
        saved = db.session.get(SavedSearch, saved_id)
        if saved and saved.user_id == session["user_id"]:
            saved_search_data = saved.to_dict()

    return render_template(
        "index.html",
        categories=CATEGORIES,
        metro_lines=METRO_LINES,
        stations=ALL_STATIONS,
        stations_by_line=STATIONS_BY_LINE,
        recent_items=recent_items,
        total_waiting=total_waiting,
        total_claimed=total_claimed,
        saved_search_data=saved_search_data,
    )


@public_bp.route("/items/<int:item_id>", methods=["GET"])
def item_detail(item_id: int):
    item = db.session.get(FoundItem, item_id)
    if not item:
        abort(404)

    similarity = request.args.get("similarity", type=float)
    user_claim = None
    if session.get("user_id"):
        user_claim = (
            Claim.query.filter_by(user_id=session["user_id"], item_id=item.id)
            .order_by(Claim.created_at.desc())
            .first()
        )

    return render_template(
        "item_detail.html",
        item=item,
        similarity=similarity,
        user_claim=user_claim,
    )


@public_bp.route("/api/metadata", methods=["GET"])
def api_metadata():
    return jsonify(
        {
            "categories": CATEGORIES,
            "metro_lines": METRO_LINES,
            "stations": ALL_STATIONS,
            "stations_by_line": STATIONS_BY_LINE,
        }
    )


@public_bp.route("/api/items", methods=["GET"])
def api_list_items():
    """Browse/filter waiting found items without AI scoring."""
    query = FoundItem.query.filter_by(status="waiting")
    station = (request.args.get("station") or "").strip()
    metro_line = (request.args.get("metro_line") or "").strip()
    category = (request.args.get("category") or "").strip()
    date_from = (request.args.get("date_from") or "").strip()
    date_to = (request.args.get("date_to") or "").strip()

    if station:
        query = query.filter(FoundItem.station == station)
    if metro_line:
        query = query.filter(FoundItem.metro_line == metro_line)
    if category:
        query = query.filter(FoundItem.category == category)
    if date_from:
        try:
            query = query.filter(FoundItem.date_found >= date.fromisoformat(date_from))
        except ValueError:
            pass
    if date_to:
        try:
            query = query.filter(FoundItem.date_found <= date.fromisoformat(date_to))
        except ValueError:
            pass

    items = query.order_by(FoundItem.date_found.desc(), FoundItem.id.desc()).limit(50).all()
    return jsonify({"items": [item.to_dict() for item in items], "count": len(items)})


@public_bp.route("/api/search/text", methods=["POST"])
def api_search_text():
    """Mode B: Natural-language Text-to-Image AI search using CLIP + FAISS."""
    payload = request.get_json(silent=True) or request.form.to_dict()
    query_text = (payload.get("query") or "").strip()
    if not query_text:
        return jsonify({"error": "Please enter a natural-language description to search."}), 400

    filters = _extract_filters(payload)
    search_service = current_app.extensions["search_service"]

    try:
        matches = search_service.search_by_text(
            query_text=query_text,
            filters=filters,
            top_k=current_app.config["TOP_K_RESULTS"],
        )
    except Exception as exc:
        current_app.logger.exception("Text-to-image search failed: %s", exc)
        return jsonify({"error": "AI search failed while processing text query."}), 500

    return jsonify(
        {
            "mode": "text",
            "query": query_text,
            "filters": filters,
            "matches": matches,
            "disclaimer": "Similarity scores indicate visual/semantic similarity, not proof of ownership.",
        }
    )


@public_bp.route("/api/search/image", methods=["POST"])
def api_search_image():
    """Mode A: Image-to-Image AI search using CLIP + FAISS."""
    file_storage = request.files.get("image")
    filters = _extract_filters(request.form.to_dict())
    search_service = current_app.extensions["search_service"]

    # Allow re-running a saved image search using its stored relative path
    saved_image_path = (request.form.get("saved_image_path") or "").strip()
    if not file_storage and saved_image_path:
        abs_path = resolve_static_image_path(
            current_app.static_folder,
            saved_image_path,
            upload_root=current_app.config["UPLOAD_FOLDER"],
        )
        if not abs_path.exists():
            return jsonify({"error": "Saved reference image is no longer available."}), 404
        matches = search_service.search_by_image(
            image_source=abs_path,
            filters=filters,
            top_k=current_app.config["TOP_K_RESULTS"],
        )
        return jsonify(
            {
                "mode": "image",
                "query_image": saved_image_path,
                "filters": filters,
                "matches": matches,
                "disclaimer": "Similarity scores indicate visual/semantic similarity, not proof of ownership.",
            }
        )

    valid, err = validate_image_file(file_storage)
    if not valid:
        return jsonify({"error": err}), 400

    saved_rel = save_uploaded_image(
        file_storage,
        upload_root=current_app.config["UPLOAD_FOLDER"],
        subdir="queries",
    )
    abs_query_path = resolve_static_image_path(
        current_app.static_folder,
        saved_rel,
        upload_root=current_app.config["UPLOAD_FOLDER"],
    )

    try:
        matches = search_service.search_by_image(
            image_source=abs_query_path,
            filters=filters,
            top_k=current_app.config["TOP_K_RESULTS"],
        )
    except Exception as exc:
        current_app.logger.exception("Image-to-image search failed: %s", exc)
        return jsonify({"error": "AI search failed while processing the uploaded photograph."}), 500

    return jsonify(
        {
            "mode": "image",
            "query_image": saved_rel,
            "filters": filters,
            "matches": matches,
            "disclaimer": "Similarity scores indicate visual/semantic similarity, not proof of ownership.",
        }
    )
