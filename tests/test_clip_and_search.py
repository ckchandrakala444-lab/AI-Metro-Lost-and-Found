from datetime import date
from pathlib import Path
import numpy as np
import pytest

from config import TestConfig
from app import create_app
from extensions import db
from models import FoundItem
from scripts.seed_data import _draw_backpack, _draw_wallet, _draw_water_bottle


def test_real_clip_text_and_image_search(tmp_path):
    """Verify genuine CLIP ViT-B/32 embeddings + FAISS IndexFlatIP + metadata filtering."""

    class LocalTestConfig(TestConfig):
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        FAISS_INDEX_PATH = str(tmp_path / "test.index")
        FAISS_META_PATH = str(tmp_path / "test_meta.json")
        CLIP_DEVICE = "cpu"

    app = create_app(config_class=LocalTestConfig, init_index=False)

    with app.app_context():
        static_items_dir = Path(app.static_folder) / "uploads" / "test_clip_items"
        static_items_dir.mkdir(parents=True, exist_ok=True)

        p_bag = static_items_dir / "bag.jpg"
        p_bottle = static_items_dir / "bottle.jpg"
        p_wallet = static_items_dir / "wallet.jpg"
        _draw_backpack(p_bag)
        _draw_water_bottle(p_bottle)
        _draw_wallet(p_wallet)

        # Point app static_folder paths appropriately
        rel_bag = "uploads/test_clip_items/bag.jpg"
        rel_bottle = "uploads/test_clip_items/bottle.jpg"
        rel_wallet = "uploads/test_clip_items/wallet.jpg"

        item_bag = FoundItem(
            item_name="Black Backpack",
            category="Bags",
            description="Black backpack with red keychain",
            station="Majestic Interchange",
            metro_line="Purple Line",
            date_found=date(2026, 12, 10),
            status="waiting",
        )
        item_bag.set_image_list([rel_bag])

        item_bottle = FoundItem(
            item_name="Blue Water Bottle",
            category="Water Bottles",
            description="Blue insulated bottle",
            station="Indiranagar",
            metro_line="Purple Line",
            date_found=date(2026, 12, 11),
            status="waiting",
        )
        item_bottle.set_image_list([rel_bottle])

        item_wallet = FoundItem(
            item_name="Brown Leather Wallet",
            category="Wallets",
            description="Brown leather wallet",
            station="Jayanagar",
            metro_line="Green Line",
            date_found=date(2026, 12, 12),
            status="waiting",
        )
        item_wallet.set_image_list([rel_wallet])

        db.session.add_all([item_bag, item_bottle, item_wallet])
        db.session.commit()

        search_service = app.extensions["search_service"]
        indexed = search_service.rebuild_index_from_db()
        assert indexed == 3

        # Mode B: Text-to-Image search
        bottle_results = search_service.search_by_text("Blue water bottle", top_k=5)
        assert len(bottle_results) == 3
        assert bottle_results[0]["item_name"] == "Blue Water Bottle"

        wallet_results = search_service.search_by_text("Brown leather wallet", top_k=5)
        assert wallet_results[0]["item_name"] == "Brown Leather Wallet"

        # Mode A: Image-to-Image search
        img_results = search_service.search_by_image(p_bag, top_k=5)
        assert img_results[0]["item_name"] == "Black Backpack"
        assert img_results[0]["similarity_score"] > 0.95

        # Metadata filter check
        filtered = search_service.search_by_text(
            "water bottle",
            filters={"metro_line": "Green Line"},
            top_k=5,
        )
        assert all(r["metro_line"] == "Green Line" for r in filtered)

        # Clean up test images inside static/uploads
        for f in (p_bag, p_bottle, p_wallet):
            if f.exists():
                f.unlink()
        try:
            static_items_dir.rmdir()
        except OSError:
            pass
