# Find 2 Gether — AI-Powered Missing Persons Finder Backend

Python / FastAPI backend powered by **InsightFace ONNX (`buffalo_l`: SCRFD-10G + ArcFace ResNet50)**, **FAISS**, **SQLAlchemy 2.0**, and **JWT Auth**.

---

## Quick Start for Frontend Developers (Docker)

The easiest, zero-setup way to run the backend on any laptop (Windows, macOS, or Linux):

1. Install **Docker Desktop** and make sure it is running.
2. Open a terminal in this folder and run:
   ```bash
   docker compose up --build
   ```
   *(First startup downloads the ~280 MB `buffalo_l` ONNX models into `./models` once; subsequent restarts take ~2 seconds.)*
3. Verify the API is live:
   - **Health Check:** http://localhost:5000/api/health
   - **Interactive Swagger Docs:** http://localhost:5000/docs
4. Configure your frontend `.env`:
   ```env
   # Vite
   VITE_API_BASE_URL=http://localhost:5000/api
   VITE_USE_MOCK_DATA=false

   # Next.js
   NEXT_PUBLIC_API_BASE_URL=http://localhost:5000/api
   ```
5. Stop the server anytime with `Ctrl+C` or `docker compose down`. Your database (`./data/find2gether.db`), uploaded images (`./data/uploads/`), and ONNX models (`./models/`) are preserved automatically.

---

## Local Development (Without Docker)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$env:PYTHONPATH="src"
python main.py serve --port 5000
```

---

## API Overview

All JSON responses and requests use `camelCase` to match the frontend TypeScript models, and all errors follow `{ error, code, details }`:

- **Auth:** `POST /api/auth/signup`, `login`, `verify-email`, `forgot-password`, `reset-password`; `GET /api/auth/me`; `PATCH /api/auth/profile`
- **Cases:** `GET /api/cases` (`type`, `query`, `city`, `status`, `ageRange`, `sortBy`), `GET /api/cases/my`, `GET /api/cases/{id}`, `POST /api/cases`, `PATCH /api/cases/{id}`, `POST /api/cases/{id}/tips`
- **Dashboard:** `GET /api/dashboard/stats`
- **Uploads:** `POST /api/uploads/image` (JPEG/PNG/WebP, max 5 MB, EXIF stripped, SCRFD face validation)
- **AI Matching:** `POST /api/ai/match` (`multipart/form-data` `file` or JSON `{ imageUrl }`)

---

## Running Tests

```powershell
$env:PYTHONPATH="src"
pytest -v
```
