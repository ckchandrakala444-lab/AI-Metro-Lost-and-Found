from functools import wraps
from flask import abort, flash, jsonify, redirect, request, session, url_for


def _wants_json() -> bool:
    return request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json"


def login_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            if _wants_json():
                return jsonify({"error": "Authentication required."}), 401
            flash("Please log in to continue.", "warning")
            return redirect(url_for("auth.login", next=request.full_path))
        return view_func(*args, **kwargs)

    return wrapped


def admin_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            if _wants_json():
                return jsonify({"error": "Authentication required."}), 401
            flash("Please log in with a metro staff account.", "warning")
            return redirect(url_for("auth.login", next=request.full_path))
        if session.get("user_role") != "admin":
            if _wants_json():
                return jsonify({"error": "Metro staff (admin) access required."}), 403
            abort(403)
        return view_func(*args, **kwargs)

    return wrapped
