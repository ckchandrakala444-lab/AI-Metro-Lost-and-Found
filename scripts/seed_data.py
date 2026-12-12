"""
Seed realistic metro lost-and-found items with Pillow-rendered visual samples,
compute genuine CLIP ViT-B/32 embeddings, and persist the FAISS IndexFlatIP index.
"""

from datetime import date, timedelta
from pathlib import Path
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app
from extensions import db
from models import Claim, FoundItem, Notification, SavedSearch, User


def _draw_backpack(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (240, 244, 248))
    d = ImageDraw.Draw(img)
    # Backpack body
    d.rounded_rectangle([136, 110, 376, 410], radius=45, fill=(28, 30, 34), outline=(15, 15, 18), width=4)
    # Top handle
    d.arc([210, 66, 302, 130], start=180, end=360, fill=(28, 30, 34), width=12)
    # Front pocket
    d.rounded_rectangle([162, 235, 350, 375], radius=24, fill=(42, 46, 54), outline=(70, 75, 85), width=3)
    # Zipper line
    d.line([172, 260, 340, 260], fill=(185, 195, 205), width=4)
    # Red keychain hanging from zip
    d.ellipse([322, 262, 342, 282], outline=(200, 200, 210), width=4)
    d.rounded_rectangle([320, 282, 354, 344], radius=12, fill=(220, 38, 38), outline=(153, 27, 27), width=3)
    img.save(path, quality=92)


def _draw_water_bottle(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (242, 246, 250))
    d = ImageDraw.Draw(img)
    # Cap
    d.rounded_rectangle([216, 74, 296, 124], radius=10, fill=(30, 41, 59))
    d.rectangle([226, 124, 286, 145], fill=(203, 213, 225))
    # Bottle body (vivid royal/cyan blue)
    d.rounded_rectangle([188, 145, 324, 430], radius=34, fill=(29, 120, 216), outline=(15, 82, 160), width=4)
    # Highlight stripe
    d.rounded_rectangle([206, 175, 224, 400], radius=8, fill=(96, 165, 250))
    img.save(path, quality=92)


def _draw_wallet(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (245, 242, 238))
    d = ImageDraw.Draw(img)
    # Brown leather bifold wallet
    d.rounded_rectangle([105, 165, 407, 355], radius=22, fill=(120, 72, 38), outline=(82, 46, 20), width=5)
    # Stitching accent
    d.rounded_rectangle([120, 180, 392, 340], radius=16, outline=(194, 142, 94), width=2)
    # Fold crease
    d.line([256, 170, 256, 350], fill=(78, 44, 20), width=4)
    img.save(path, quality=92)


def _draw_umbrella(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (235, 240, 246))
    d = ImageDraw.Draw(img)
    # Canopy (white/off-white dome)
    d.pieslice([96, 90, 416, 310], start=180, end=360, fill=(252, 252, 255), outline=(180, 190, 200), width=4)
    d.line([256, 90, 200, 200], fill=(203, 213, 225), width=2)
    d.line([256, 90, 312, 200], fill=(203, 213, 225), width=2)
    # Shaft
    d.line([256, 200, 256, 390], fill=(71, 85, 105), width=8)
    # Wooden J-handle
    d.arc([256, 360, 318, 430], start=0, end=180, fill=(146, 84, 38), width=16)
    img.save(path, quality=92)


def _draw_laptop_bag(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (241, 245, 249))
    d = ImageDraw.Draw(img)
    # Black laptop sleeve/briefcase
    d.rounded_rectangle([84, 155, 428, 375], radius=22, fill=(24, 26, 30), outline=(10, 12, 16), width=4)
    # Handles
    d.arc([206, 105, 306, 175], start=180, end=360, fill=(38, 40, 46), width=12)
    # Silver zip across middle-top
    d.line([96, 210, 416, 210], fill=(210, 216, 224), width=6)
    d.rectangle([244, 202, 268, 226], fill=(226, 232, 240))
    img.save(path, quality=92)


def _draw_earphones(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (236, 242, 248))
    d = ImageDraw.Draw(img)
    # White wireless earbuds charging case
    d.rounded_rectangle([168, 156, 344, 346], radius=48, fill=(250, 251, 253), outline=(185, 194, 206), width=4)
    d.line([172, 226, 340, 226], fill=(160, 170, 184), width=3)
    d.ellipse([248, 248, 264, 264], fill=(34, 197, 94))
    img.save(path, quality=92)


def _draw_smartphone(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (240, 244, 248))
    d = ImageDraw.Draw(img)
    # Dark phone body
    d.rounded_rectangle([176, 86, 336, 426], radius=26, fill=(22, 28, 40), outline=(51, 65, 85), width=5)
    # Screen
    d.rounded_rectangle([188, 106, 324, 404], radius=16, fill=(30, 64, 124))
    # Camera module accent
    d.rounded_rectangle([196, 114, 238, 156], radius=10, fill=(15, 23, 42))
    img.save(path, quality=92)


def _draw_laptop(path: Path) -> None:
    img = Image.new("RGB", (512, 512), (240, 244, 248))
    d = ImageDraw.Draw(img)
    # Open silver laptop screen
    d.rounded_rectangle([116, 110, 396, 300], radius=12, fill=(180, 188, 198), outline=(100, 116, 139), width=4)
    d.rectangle([130, 124, 382, 286], fill=(30, 41, 59))
    # Keyboard base
    d.polygon([(116, 300), (396, 300), (434, 382), (78, 382)], fill=(203, 213, 225), outline=(100, 116, 139))
    d.rectangle([206, 342, 306, 372], fill=(148, 163, 184))
    img.save(path, quality=92)


SEED_ITEMS = [
    {
        "filename": "seed_backpack.jpg",
        "drawer": _draw_backpack,
        "item_name": "Black Backpack with Red Keychain",
        "category": "Bags",
        "description": "Black nylon commuter backpack found near Platform 2 escalators. Has a bright red tag/keychain clipped to the front zipper.",
        "station": "Majestic Interchange",
        "metro_line": "Purple Line",
        "days_ago": 1,
    },
    {
        "filename": "seed_bottle.jpg",
        "drawer": _draw_water_bottle,
        "item_name": "Blue Insulated Water Bottle",
        "category": "Water Bottles",
        "description": "Royal blue stainless steel insulated water bottle with a dark screw cap left on a coach seat.",
        "station": "Indiranagar",
        "metro_line": "Purple Line",
        "days_ago": 2,
    },
    {
        "filename": "seed_wallet.jpg",
        "drawer": _draw_wallet,
        "item_name": "Brown Leather Bifold Wallet",
        "category": "Wallets",
        "description": "Classic brown stitched leather bifold wallet turned in at the concourse ticket counter.",
        "station": "MG Road",
        "metro_line": "Purple Line",
        "days_ago": 1,
    },
    {
        "filename": "seed_umbrella.jpg",
        "drawer": _draw_umbrella,
        "item_name": "White Umbrella with Wooden Handle",
        "category": "Umbrellas",
        "description": "Off-white canopy umbrella with a curved natural wooden handle left near the AFC fare gates.",
        "station": "Jayanagar",
        "metro_line": "Green Line",
        "days_ago": 3,
    },
    {
        "filename": "seed_laptop_bag.jpg",
        "drawer": _draw_laptop_bag,
        "item_name": "Black Laptop Bag with Silver Zip",
        "category": "Bags",
        "description": "Padded black laptop briefcase featuring a prominent silver front zipper and twin top handles.",
        "station": "Electronic City",
        "metro_line": "Yellow Line",
        "days_ago": 2,
    },
    {
        "filename": "seed_earphones.jpg",
        "drawer": _draw_earphones,
        "item_name": "White Wireless Earphones Case",
        "category": "Earphones",
        "description": "Compact white wireless earbuds charging case with green LED indicator found under a bench.",
        "station": "Yeshwanthpur",
        "metro_line": "Green Line",
        "days_ago": 4,
    },
    {
        "filename": "seed_phone.jpg",
        "drawer": _draw_smartphone,
        "item_name": "Midnight Blue Smartphone",
        "category": "Mobile Phones",
        "description": "Dark navy smartphone found on the security screening tray; locked screen.",
        "station": "Hebbal",
        "metro_line": "Blue Line",
        "days_ago": 1,
    },
    {
        "filename": "seed_laptop.jpg",
        "drawer": _draw_laptop,
        "item_name": "Silver Ultrabook Laptop",
        "category": "Laptops",
        "description": "14-inch silver aluminum laptop recovered from luggage rack inside coach 3.",
        "station": "Whitefield",
        "metro_line": "Purple Line",
        "days_ago": 5,
    },
]


def main():
    app = create_app(init_index=False)
    with app.app_context():
        db.create_all()

        # Create default admin & demo passenger
        admin_email = app.config["DEFAULT_ADMIN_EMAIL"].lower()
        if not User.query.filter_by(email=admin_email).first():
            admin = User(name="Metro Desk Officer", email=admin_email, role="admin")
            admin.set_password(app.config["DEFAULT_ADMIN_PASSWORD"])
            db.session.add(admin)

        passenger_email = "passenger@metrolostfound.local"
        passenger = User.query.filter_by(email=passenger_email).first()
        if not passenger:
            passenger = User(name="Aarav Sharma", email=passenger_email, role="passenger")
            passenger.set_password("Passenger@123")
            db.session.add(passenger)
        db.session.commit()

        items_dir = Path(app.config["UPLOAD_FOLDER"]) / "items"
        items_dir.mkdir(parents=True, exist_ok=True)

        search_service = app.extensions["search_service"]

        if FoundItem.query.count() == 0:
            created_items = []
            for entry in SEED_ITEMS:
                img_path = items_dir / entry["filename"]
                entry["drawer"](img_path)
                rel_path = f"uploads/items/{entry['filename']}"

                item = FoundItem(
                    item_name=entry["item_name"],
                    category=entry["category"],
                    description=entry["description"],
                    station=entry["station"],
                    metro_line=entry["metro_line"],
                    date_found=date.today() - timedelta(days=entry["days_ago"]),
                    status="waiting",
                )
                item.set_image_list([rel_path])
                db.session.add(item)
                created_items.append(item)

            db.session.commit()

            # Rebuild FAISS index cleanly with real CLIP embeddings for all seeded items
            count = search_service.rebuild_index_from_db()
            print(f"Seeded {len(created_items)} items and indexed {count} CLIP vectors into FAISS.")

            # Add sample saved search & notification for demo passenger
            if SavedSearch.query.filter_by(user_id=passenger.id).count() == 0:
                saved = SavedSearch(
                    user_id=passenger.id,
                    search_query="Black backpack with a red keychain",
                    search_type="text",
                )
                saved.set_filters({"metro_line": "Purple Line"})
                db.session.add(saved)
                db.session.flush()

                first_item = created_items[0]
                db.session.add(
                    Notification(
                        user_id=passenger.id,
                        item_id=first_item.id,
                        message=(
                            f"Potential match for your saved search \"Black backpack with a red keychain\": "
                            f"{first_item.item_name} found at {first_item.station}."
                        ),
                        is_read=False,
                    )
                )
                db.session.add(
                    Claim(
                        user_id=passenger.id,
                        item_id=created_items[2].id,
                        ownership_description="Contains a faded college library card and two metro smart cards inside the left slot.",
                        status="pending",
                    )
                )
                db.session.commit()
        else:
            count = search_service.rebuild_index_from_db()
            print(f"Database already populated. Synchronized FAISS index ({count} vectors).")


if __name__ == "__main__":
    main()
