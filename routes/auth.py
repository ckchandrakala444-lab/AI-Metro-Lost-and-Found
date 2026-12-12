from flask import Blueprint, flash, jsonify, redirect, render_template, request, session, url_for

from extensions import db
from models import User

auth_bp = Blueprint("auth", __name__)


def _login_user(user: User) -> None:
    session.clear()
    session["user_id"] = user.id
    session["user_name"] = user.name
    session["user_email"] = user.email
    session["user_role"] = user.role


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id"):
        return redirect(url_for("public.index"))

    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""

        if not name or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("auth/register.html"), 400
        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("auth/register.html"), 400
        if password != confirm:
            flash("Passwords do not match.", "danger")
            return render_template("auth/register.html"), 400
        if User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "warning")
            return render_template("auth/register.html"), 409

        user = User(name=name, email=email, role="passenger")
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        _login_user(user)
        flash("Account created successfully. Welcome to Metro AI Lost & Found!", "success")
        return redirect(url_for("passenger.dashboard"))

    return render_template("auth/register.html")


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        if session.get("user_role") == "admin":
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("passenger.dashboard"))

    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        user = User.query.filter_by(email=email).first()
        if not user or not user.check_password(password):
            flash("Invalid email or password.", "danger")
            return render_template("auth/login.html"), 401

        _login_user(user)
        flash(f"Welcome back, {user.name}!", "success")

        next_url = request.args.get("next") or request.form.get("next")
        if next_url and next_url.startswith("/"):
            return redirect(next_url)

        if user.is_admin:
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("passenger.dashboard"))

    return render_template("auth/login.html")


@auth_bp.route("/logout", methods=["POST", "GET"])
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("public.index"))


@auth_bp.route("/api/auth/me", methods=["GET"])
def api_me():
    uid = session.get("user_id")
    if not uid:
        return jsonify({"authenticated": False, "user": None})
    user = db.session.get(User, uid)
    if not user:
        session.clear()
        return jsonify({"authenticated": False, "user": None})
    return jsonify({"authenticated": True, "user": user.to_dict()})
