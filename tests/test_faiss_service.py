import numpy as np
import pytest

from services.faiss_service import FaissService


def test_faiss_index_flat_ip_cosine_similarity(tmp_path):
    index_path = tmp_path / "test.index"
    meta_path = tmp_path / "test_meta.json"
    svc = FaissService(dimension=4, index_path=index_path, meta_path=meta_path, index_type="flat")

    # Non-unit vectors to verify L2 normalization happens inside FaissService
    v1 = np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    v2 = np.array([[0.0, 5.0, 0.0, 0.0]], dtype=np.float32)
    v3 = np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32)

    ids1 = svc.add_item_vectors(item_id=101, embeddings=v1, image_paths=["a.jpg"], persist=False)
    ids2 = svc.add_item_vectors(item_id=102, embeddings=v2, image_paths=["b.jpg"], persist=False)
    ids3 = svc.add_item_vectors(item_id=103, embeddings=v3, image_paths=["c.jpg"], persist=True)

    assert ids1 == [0]
    assert ids2 == [1]
    assert ids3 == [2]
    assert svc.total_vectors == 3
    assert index_path.exists()
    assert meta_path.exists()

    # Query aligned with item 101
    results = svc.search(np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=5)
    assert [r["item_id"] for r in results] == [101, 103, 102]
    assert pytest.approx(results[0]["score"], abs=1e-5) == 1.0
    assert pytest.approx(results[1]["score"], abs=1e-5) == 0.6
    assert pytest.approx(results[2]["score"], abs=1e-5) == 0.0


def test_faiss_persistence_and_missing_rebuild(tmp_path):
    index_path = tmp_path / "persist.index"
    meta_path = tmp_path / "persist_meta.json"

    svc = FaissService(dimension=4, index_path=index_path, meta_path=meta_path)
    svc.add_item_vectors(
        item_id=55,
        embeddings=np.array([[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]], dtype=np.float32),
        image_paths=["img1.jpg", "img2.jpg"],
        persist=True,
    )

    # Reload into fresh instance
    reloaded = FaissService(dimension=4, index_path=index_path, meta_path=meta_path)
    reloaded.initialize_or_load()
    assert reloaded.total_vectors == 2

    # Multi-image item should deduplicate to 1 item with highest score
    res = reloaded.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=5)
    assert len(res) == 1
    assert res[0]["item_id"] == 55
    assert res[0]["matched_image"] == "img1.jpg"

    # Delete index file and verify rebuild_callback triggers
    index_path.unlink()
    rebuilt_flag = {"called": False}

    def _rebuild():
        rebuilt_flag["called"] = True
        reloaded.rebuild_from_records([(77, "rebuilt.jpg", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))])
        return 1

    reloaded.initialize_or_load(rebuild_callback=_rebuild)
    assert rebuilt_flag["called"] is True
    assert reloaded.total_vectors == 1
    assert reloaded.search(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))[0]["item_id"] == 77


def test_faiss_future_index_factory():
    ivf_flat = FaissService._create_index(dimension=512, index_type="ivfflat", vector_count=500)
    ivf_pq = FaissService._create_index(dimension=512, index_type="ivfpq", vector_count=1000)
    assert "IVFFlat" in type(ivf_flat).__name__
    assert "IVFPQ" in type(ivf_pq).__name__
