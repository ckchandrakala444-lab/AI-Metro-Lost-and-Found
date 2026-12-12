from datetime import date
from flask import Blueprint, abort, current_app, flash, jsonify, redirect, render_template, request, url_for

from extensions import db
from models import Claim, FoundItem, Notification
from services.notification_service import NotificationService
from utils.constants import ALL_STATIONS, CATEGORIES, ITEM_STATUSES, METRO_LINES, STATIONS_BY_LINE
from utils.decorators import admin_required
from utils.image_utils import save_uploaded_image, validate_image_file

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("/dashboard", methods=["GET"])
@admin_required
def dashboard():
    total_items = FoundItem.query.count()
    waiting_items = FoundItem.query.filter_by(status="waiting").count()
    claimed_items = FoundItem.query.filter_by(status="claimed").count()
    pending_claims = Claim.query.filter_by(status="pending").count()
    recent_items = FoundItem.query.order_by(FoundItem.created_at.desc()).limit(6).all()
    recent_claims = Claim.query.order_by(Claim.created_at.desc()).limit(5).all()

    faiss_stats = current_app.extensions["faiss_service"].get_stats()
    clip_device = current_app.extensions["clip_service"].device

    return render_template(
        "admin/dashboard.html",
        stats={
            "total_items": total_items,
            "waiting_items": waiting_items,
            "claimed_items": claimed_items,
            "pending_claims": pending_claims,
        },
        recent_items=recent_items,
        recent_claims=recent_claims,
        faiss_stats=faiss_stats,
        clip_device=clip_device,
    )


@admin_bp.route("/items", methods=["GET"])
@admin_required
def list_items():
    status_filter = (request.args.get("status") or "").strip()
    category_filter = (request.args.get("category") or "").strip()
    line_filter = (request.args.get("metro_line") or "").strip()

    query = FoundItem.query
    if status_filter in ITEM_STATUSES:
        query = query.filter_by(status=status_filter)
    if category_filter:
        query = query.filter_by(category=category_filter)
    if line_filter:
        query = query.filter_by(metro_line=line_filter)

    items = query.order_by(FoundItem.created_at.desc()).all()
    return render_template(
        "admin/items.html",
        items=items,
        categories=CATEGORIES,
        metro_lines=METRO_LINES,
        statuses=ITEM_STATUSES,
        selected_status=status_filter,
        selected_category=category_filter,
        selected_line=line_filter,
    )


@admin_bp.route("/items/register", methods=["GET", "POST"])
@admin_required
def register_item():
    if request.method == "POST":
        item_name = (request.form.get("item_name") or "").strip()
        category = (request.form.get("category") or "").strip()
        description = (request.form.get("description") or "").strip()
        station = (request.form.get("station") or "").strip()
        metro_line = (request.form.get("metro_line") or "").strip()
        date_found_raw = (request.form.get("date_found") or "").strip()
        allow_duplicate = request.form.get("allow_duplicate") == "on"
        files = [f for f in request.files.getlist("images") if f and f.filename]

        if not all([item_name, category, description, station, metro_line, date_found_raw]):
            flash("Please complete all item metadata fields.", "danger")
            return (
                render_template(
                    "admin/register_item.html",
                    categories=CATEGORIES,
                    metro_lines=METRO_LINES,
                    stations=ALL_STATIONS,
                    stations_by_line=STATIONS_BY_LINE,
                    today=date.today().isoformat(),
                ),
                400,
            )

        try:
            parsed_date = date.fromisoformat(date_found_raw)
        except ValueError:
            flash("Invalid date format.", "danger")
            return redirect(url_for("admin.register_item"))

        if not files:
            flash("Please upload at least one photograph of the found item.", "danger")
            return redirect(url_for("admin.register_item"))

        for f in files:
            valid, err = validate_image_file(f)
            if not valid:
                flash(f"Invalid image '{f.filename}': {err}", "danger")
                return redirect(url_for("admin.register_item"))

        # Duplicate item handling
        if not allow_duplicate:
            duplicate = FoundItem.query.filter_by(
                item_name=item_name,
                category=category,
                station=station,
                date_found=parsed_date,
                status="waiting",
            ).first()
            if duplicate:
                flash(
                    f"Potential duplicate detected (Item #{duplicate.id} at {station} on {parsed_date}). "
                    "Check 'Confirm not duplicate' if registering another identical item.",
                    "warning",
                )
                return redirect(url_for("admin.register_item"))

        saved_paths = [
            save_uploaded_image(f, upload_root=current_app.config["UPLOAD_FOLDER"], subdir="items")
            for f in files
        ]

        item = FoundItem(
            item_name=item_name,
            category=category,
            description=description,
            station=station,
            metro_line=metro_line,
            date_found=parsed_date,
            status="waiting",
        )
        item.set_image_list(saved_paths)
        db.session.add(item)
        db.session.commit()

        search_service = current_app.extensions["search_service"]
        clip_service = current_app.extensions["clip_service"]
        embeddings = search_service.index_found_item(item, persist=True)

        notified = NotificationService.notify_matching_saved_searches(
            item=item,
            item_embeddings=embeddings,
            clip_service=clip_service,
            static_dir=current_app.static_folder,
            upload_dir=current_app.config["UPLOAD_FOLDER"],
        )

        flash(
            f"Registered '{item.item_name}' (#{item.id}), indexed {len(saved_paths)} CLIP embedding(s) in FAISS"
            + (f", and notified {notified} passenger(s) with matching saved searches." if notified else "."),
            "success",
        )
        return redirect(url_for("admin.list_items"))

    return render_template(
        "admin/register_item.html",
        categories=CATEGORIES,
        metro_lines=METRO_LINES,
        stations=ALL_STATIONS,
        stations_by_line=STATIONS_BY_LINE,
        today=date.today().isoformat(),
    )


@admin_bp.route("/items/<int:item_id>/edit", methods=["GET", "POST"])
@admin_required
def edit_item(item_id: int):
    item = db.session.get(FoundItem, item_id)
    if not item:
        abort(404)

    if request.method == "POST":
        previous_status = item.status
        item.item_name = (request.form.get("item_name") or item.item_name).strip()
        item.category = (request.form.get("category") or item.category).strip()
        item.description = (request.form.get("description") or item.description).strip()
        item.station = (request.form.get("station") or item.station).strip()
        item.metro_line = (request.form.get("metro_line") or item.metro_line).strip()
        new_status = (request.form.get("status") or item.status).strip()
        if new_status in ITEM_STATUSES:
            item.status = new_status

        date_raw = (request.form.get("date_found") or "").strip()
        if date_raw:
            try:
                item.date_found = date.fromisoformat(date_raw)
            except ValueError:
                flash("Invalid date format.", "danger")
                return redirect(url_for("admin.edit_item", item_id=item.id))

        new_files = [f for f in request.files.getlist("images") if f and f.filename]
        for f in new_files:
            valid, err = validate_image_file(f)
            if not valid:
                flash(f"Invalid image '{f.filename}': {err}", "danger")
                return redirect(url_for("admin.edit_item", item_id=item.id))

        if new_files:
            existing = item.get_image_list()
            added = [
                save_uploaded_image(f, upload_root=current_app.config["UPLOAD_FOLDER"], subdir="items")
                for f in new_files
            ]
            item.set_image_list(existing + added)

        db.session.commit()

        # Re-sync FAISS whenever status changed or new images were added
        if new_files or previous_status != item.status:
            current_app.extensions["search_service"].rebuild_index_from_db()

        flash(f"Updated item #{item.id} ('{item.item_name}').", "success")
        return redirect(url_for("admin.list_items"))

    return render_template(
        "admin/edit_item.html",
        item=item,
        categories=CATEGORIES,
        metro_lines=METRO_LINES,
        stations=ALL_STATIONS,
        stations_by_line=STATIONS_BY_LINE,
        statuses=ITEM_STATUSES,
    )


@admin_bp.route("/items/<int:item_id>/status", methods=["POST"])
@admin_required
def update_item_status(item_id: int):
    item = db.session.get(FoundItem, item_id)
    if not item:
        abort(404)

    new_status = (request.form.get("status") or "").strip()
    if new_status not in ITEM_STATUSES:
        flash("Invalid status value.", "danger")
        return redirect(url_for("admin.list_items"))

    if item.status != new_status:
        item.status = new_status
        db.session.commit()
        current_app.extensions["search_service"].rebuild_index_from_db()
        flash(f"Item #{item.id} status updated to '{new_status}' and FAISS index synchronized.", "success")

    return redirect(url_for("admin.list_items"))


@admin_bp.route("/items/<int:item_id>/delete", methods=["POST"])
@admin_required
def delete_item(item_id: int):
    item = db.session.get(FoundItem, item_id)
    if not item:
        abort(404)

    name = item.item_name
    db.session.delete(item)
    db.session.commit()
    current_app.extensions["search_service"].rebuild_index_from_db()
    flash(f"Deleted item #{item_id} ('{name}') and synchronized FAISS index.", "info")
    return redirect(url_for("admin.list_items"))


@admin_bp.route("/claims", methods=["GET"])
@admin_required
def manage_claims():
    status_filter = (request.args.get("status") or "").strip()
    query = Claim.query
    if status_filter in ("pending", "approved", "rejected"):
        query = query.filter_by(status=status_filter)
    claims = query.order_by(Claim.created_at.desc()).all()
    return render_template("admin/claims.html", claims=claims, selected_status=status_filter)


@admin_bp.route("/claims/<int:claim_id>/decision", methods=["POST"])
@admin_required
def decide_claim(claim_id: int):
    claim = db.session.get(Claim, claim_id)
    if not claim:
        abort(404)

    decision = (request.form.get("decision") or "").strip().lower()
    if decision not in ("approved", "rejected"):
        flash("Invalid claim decision.", "danger")
        return redirect(url_for("admin.manage_claims"))

    item = claim.item
    claim.status = decision

    if decision == "approved":
        item.status = "claimed"
        db.session.add(
            Notification(
                user_id=claim.user_id,
                item_id=item.id,
                message=(
                    f"Good news! Your ownership claim for '{item.item_name}' (found at {item.station}) "
                    "was APPROVED. Please visit the station desk with a valid photo ID."
                ),
                is_read=False,
            )
        )
        # Reject other competing pending claims for the same item
        competing = Claim.query.filter(
            Claim.item_id == item.id,
            Claim.id != claim.id,
            Claim.status == "pending",
        ).all()
        for other in competing:
            other.status = "rejected"
            db.session.add(
                Notification(
                    user_id=other.user_id,
                    item_id=item.id,
                    message=f"Update: Item '{item.item_name}' was claimed and verified by another passenger.",
                    is_read=False,
                )
            )
        db.session.commit()
        current_app.extensions["search_service"].rebuild_index_from_db()
        flash(f"Claim #{claim.id} approved. Item marked as claimed and removed from active FAISS search.", "success")
    else:
        db.session.add(
            Notification(
                user_id=claim.user_id,
                item_id=item.id,
                message=(
                    f"Your ownership claim for '{item.item_name}' was not approved due to insufficient matching details."
                ),
                is_read=False,
            )
        )
        db.session.commit()
        flash(f"Claim #{claim.id} rejected and passenger notified.", "info")

    return redirect(url_for("admin.manage_claims"))


@admin_bp.route("/faiss/rebuild", methods=["POST"])
@admin_required
def rebuild_faiss():
    count = current_app.extensions["search_service"].rebuild_index_from_db()
    if request.accept_mimetypes.best == "application/json":
        return jsonify({"rebuilt_vectors": count})
    flash(f"FAISS index rebuilt successfully from database ({count} active image vectors).", "success")
    return redirect(url_for("admin.dashboard"))
