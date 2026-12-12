from flask import Blueprint, abort, flash, jsonify, redirect, render_template, request, session, url_for

from extensions import db
from models import Claim, FoundItem, Notification, SavedSearch
from utils.decorators import login_required

passenger_bp = Blueprint("passenger", __name__)


@passenger_bp.route("/passenger/dashboard", methods=["GET"])
@login_required
def dashboard():
    uid = session["user_id"]
    claims = (
        Claim.query.filter_by(user_id=uid)
        .order_by(Claim.created_at.desc())
        .all()
    )
    saved_searches = (
        SavedSearch.query.filter_by(user_id=uid)
        .order_by(SavedSearch.created_at.desc())
        .all()
    )
    notifications = (
        Notification.query.filter_by(user_id=uid)
        .order_by(Notification.created_at.desc())
        .all()
    )
    unread_count = Notification.query.filter_by(user_id=uid, is_read=False).count()

    return render_template(
        "passenger/dashboard.html",
        claims=claims,
        saved_searches=saved_searches,
        notifications=notifications,
        unread_count=unread_count,
    )


@passenger_bp.route("/items/<int:item_id>/claim", methods=["POST"])
@login_required
def submit_claim(item_id: int):
    item = db.session.get(FoundItem, item_id)
    if not item:
        abort(404)

    if item.status != "waiting":
        flash("This item has already been claimed.", "warning")
        return redirect(url_for("public.item_detail", item_id=item.id))

    ownership_description = (request.form.get("ownership_description") or "").strip()
    if len(ownership_description) < 15:
        flash(
            "Please provide specific identifying details (at least 15 characters) to prove ownership.",
            "danger",
        )
        return redirect(url_for("public.item_detail", item_id=item.id))

    existing_pending = Claim.query.filter_by(
        user_id=session["user_id"],
        item_id=item.id,
        status="pending",
    ).first()
    if existing_pending:
        flash("You already have a pending claim under review for this item.", "info")
        return redirect(url_for("public.item_detail", item_id=item.id))

    claim = Claim(
        user_id=session["user_id"],
        item_id=item.id,
        ownership_description=ownership_description,
        status="pending",
    )
    db.session.add(claim)
    db.session.commit()

    flash("Ownership claim submitted! Metro staff will review your verification details.", "success")
    return redirect(url_for("passenger.dashboard"))


@passenger_bp.route("/api/claims", methods=["POST"])
@login_required
def api_submit_claim():
    payload = request.get_json(silent=True) or {}
    item_id = payload.get("item_id")
    ownership_description = (payload.get("ownership_description") or "").strip()

    item = db.session.get(FoundItem, item_id) if item_id else None
    if not item:
        return jsonify({"error": "Found item not found."}), 404
    if item.status != "waiting":
        return jsonify({"error": "Item has already been claimed."}), 400
    if len(ownership_description) < 15:
        return jsonify({"error": "Please provide at least 15 characters of ownership proof."}), 400

    existing_pending = Claim.query.filter_by(
        user_id=session["user_id"], item_id=item.id, status="pending"
    ).first()
    if existing_pending:
        return jsonify({"error": "You already have a pending claim for this item."}), 409

    claim = Claim(
        user_id=session["user_id"],
        item_id=item.id,
        ownership_description=ownership_description,
        status="pending",
    )
    db.session.add(claim)
    db.session.commit()
    return jsonify({"claim": claim.to_dict()}), 201


@passenger_bp.route("/api/saved-searches", methods=["POST"])
@login_required
def api_save_search():
    payload = request.get_json(silent=True) or {}
    search_type = (payload.get("search_type") or "text").strip().lower()
    search_query = (payload.get("search_query") or "").strip()
    filters = payload.get("filters") or {}

    if search_type not in ("text", "image"):
        return jsonify({"error": "Invalid search_type. Must be 'text' or 'image'."}), 400
    if not search_query:
        return jsonify({"error": "Cannot save an empty search query."}), 400

    saved = SavedSearch(
        user_id=session["user_id"],
        search_query=search_query,
        search_type=search_type,
    )
    saved.set_filters(filters)
    db.session.add(saved)
    db.session.commit()

    return jsonify({"saved_search": saved.to_dict(), "message": "Search saved for future alerts."}), 201


@passenger_bp.route("/passenger/saved-searches/<int:search_id>/delete", methods=["POST"])
@login_required
def delete_saved_search(search_id: int):
    saved = db.session.get(SavedSearch, search_id)
    if not saved or saved.user_id != session["user_id"]:
        abort(404)
    db.session.delete(saved)
    db.session.commit()
    flash("Saved search removed.", "info")
    return redirect(url_for("passenger.dashboard"))


@passenger_bp.route("/api/notifications/<int:notif_id>/read", methods=["POST"])
@login_required
def api_mark_notification_read(notif_id: int):
    notif = db.session.get(Notification, notif_id)
    if not notif or notif.user_id != session["user_id"]:
        return jsonify({"error": "Notification not found."}), 404
    notif.is_read = True
    db.session.commit()
    return jsonify({"status": "ok", "notification": notif.to_dict()})


@passenger_bp.route("/passenger/notifications/read-all", methods=["POST"])
@login_required
def mark_all_notifications_read():
    Notification.query.filter_by(user_id=session["user_id"], is_read=False).update({"is_read": True})
    db.session.commit()
    flash("All notifications marked as read.", "success")
    return redirect(url_for("passenger.dashboard"))
