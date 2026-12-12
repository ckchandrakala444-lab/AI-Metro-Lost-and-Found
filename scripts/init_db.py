"""Initialize database tables and default admin user without seeding sample items."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app, ensure_default_admin
from extensions import db


def main():
    app = create_app(init_index=False)
    with app.app_context():
        db.create_all()
        ensure_default_admin(app)
        print("Database tables initialized and default admin verified.")


if __name__ == "__main__":
    main()
