# AI-Powered Metro Lost and Found Search System

> **Academic Disclaimer:** This is an independent academic project built for educational demonstration and placement portfolios. It is **not** an official BMRCL, BMTC, or government metro application.

A full-stack multimodal Lost-and-Found platform for metro networks powered by **OpenAI CLIP (`openai/clip-vit-base-patch32`)**, **Meta FAISS (`faiss-cpu`)**, **Flask**, and **SQLAlchemy**.

---

## Core Capabilities

### 1. Multimodal AI Search (Shared CLIP Embedding Space)
- **Mode A — Image-to-Image Search:** Passengers upload a photograph of their lost item. CLIP ViT-B/32 encodes the image into a 512-dimensional L2-normalized vector and queries FAISS `IndexFlatIP` to return the Top 5 visually similar waiting items.
- **Mode B — Text-to-Image Search:** Passengers describe their item in natural language (e.g., *"Black backpack with a red keychain"*, *"White umbrella with a wooden handle"*). CLIP encodes the text into the exact same 512-D space and matches it against registered station photographs via cosine similarity.
- **Metadata Filtering:** Filter matches by **Metro Line**, **Station**, **Item Category**, and **Date Found** range.
- **Similarity Disclaimer:** AI similarity percentages indicate visual/semantic resemblance, not proof of ownership. Station staff verify hidden identifying details before releasing property.

### 2. Official Meta FAISS Integration (`services/faiss_service.py`)
Integrates the official [`facebookresearch/faiss`](https://github.com/facebookresearch/faiss) Python bindings (`faiss-cpu`):
- **`IndexFlatIP`** exact cosine similarity search via L2-normalized inner products.
- **Disk Persistence & Auto-Recovery:** Persists `data/metro_lost_found.index` and `data/faiss_meta.json`, reloads on startup, and automatically rebuilds from SQLAlchemy records if missing or out of sync.
- **DB Synchronization:** `FaissMapping` table keeps `faiss_vector_id` synchronized with `FoundItem.id` whenever items are registered, edited, claimed, or deleted.
- **Scale-Ready Architecture:** Built with an index factory supporting `IndexIVFFlat` and `IndexIVFPQ` via `FAISS_INDEX_TYPE` for large datasets.

### 3. User Roles & Workflows
- **Metro Staff (Admin):** Secure login, analytics dashboard (total, waiting, claimed, pending claims, FAISS diagnostics), multi-photo item registration with automatic CLIP embedding + FAISS indexing, duplicate prevention, item editing/status updates, claim approval/rejection, and manual FAISS rebuild.
- **Passengers:** Registration/login, Photo & Text AI search, item detail gallery, ownership claim submission, Saved Searches, and automatic Match & Claim Notifications.

---

## Architecture & Directory Layout

```text
Lost_and_found/
├── app.py                      # Flask application factory & singleton service wiring
├── config.py                   # SQLite / PostgreSQL, CLIP, FAISS, and upload config
├── extensions.py               # SQLAlchemy instance
├── models.py                   # User, FoundItem, Claim, SavedSearch, Notification, FaissMapping
├── services/
│   ├── clip_service.py         # Singleton CLIP ViT-B/32 encoder (CPU/CUDA auto-managed)
│   ├── faiss_service.py        # Official faiss-cpu IndexFlatIP + IVFFlat/IVFPQ factory
│   ├── search_service.py       # Hybrid CLIP + FAISS + SQLAlchemy filter orchestration
│   └── notification_service.py # Matches newly registered items against SavedSearch alerts
├── routes/
│   ├── auth.py                 # Login, register, logout
│   ├── public.py               # Home AI search, item details, /api/search/text & /api/search/image
│   ├── passenger.py            # Passenger Hub, claims, saved searches, notifications
│   └── admin.py                # Staff dashboard, item CRUD, claims review, FAISS rebuild
├── utils/
│   ├── constants.py            # Categories, Metro Lines, Stations
│   ├── image_utils.py          # Pillow image validation & safe resizing
│   └── decorators.py           # login_required, admin_required
├── scripts/
│   ├── init_db.py              # Initialize schema + default admin
│   └── seed_data.py            # Seed sample items + real CLIP embeddings + FAISS index
├── templates/                  # Deep-navy & cyan responsive SaaS templates
├── static/                     # CSS, JS, and uploaded item photographs
└── tests/                      # Unit, CLIP+FAISS integration, and E2E workflow tests
```

---

## Windows Installation & Setup Guide

Designed and optimized for **Windows 10/11** (tested for **NVIDIA RTX 3050 4GB VRAM** and **16GB RAM** using `faiss-cpu`).

### 1. Create & Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure Environment Variables (Optional)
Copy `.env.example` to `.env` and adjust settings if needed:
```powershell
Copy-Item .env.example .env
```
- **CPU vs GPU Inference (`CLIP_DEVICE`):**
  - `auto` (default): Uses CUDA automatically if available with sufficient VRAM, and falls back gracefully to CPU on out-of-memory errors.
  - `cpu`: Recommended if you want zero VRAM usage on 4GB laptops.
- **PostgreSQL Migration:** Change `DATABASE_URL` in `.env` from SQLite to `postgresql+psycopg2://user:password@localhost:5432/metro_lost_found`.

### 4. Seed Sample Data & Build FAISS Index
```powershell
python scripts/seed_data.py
```
*(First run downloads `openai/clip-vit-base-patch32` from Hugging Face and caches it locally.)*

### 5. Run the Application
```powershell
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

### Demo Credentials
- **Metro Staff (Admin):** `admin@metrolostfound.local` / `Admin@123`
- **Passenger:** `passenger@metrolostfound.local` / `Passenger@123`

---

## Running Tests
```powershell
pytest -v
```
