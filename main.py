import base64
import io
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from ultralytics import YOLO

from quality_gate import periksa_kualitas

# ---------- Konfigurasi ----------
MODEL_PATH = Path(__file__).parent / "models" / "best.pt"
CONF_THRESHOLD = 0.25             # ambang keyakinan minimum deteksi
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB per gambar
FRONTEND_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://deteksi-karies-gigi.vercel.app",  # tanpa slash di akhir
]

# Sisi yang dikenai quality gate (view oklusal).
# Sisi lain tetap diproses model, tanpa gate.
OKLUSAL_FIELDS = {"atas", "bawah"}

# ---------- Muat model sekali saat server start ----------
model = YOLO(str(MODEL_PATH))

# ---------- App ----------
app = FastAPI(title="API Deteksi Karies")

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_methods=["POST"],
    allow_headers=["*"],
)


def cek_kualitas(data: bytes, field: str) -> dict:
    """Quality gate. Raise ValueError kalau gambar tidak terbaca / terlalu kecil."""
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gambar tidak dapat dibaca")

    q = periksa_kualitas(img, oklusal=field in OKLUSAL_FIELDS)

    # Log metrik untuk memantau seberapa sering foto ditolak
    m = q["metrik"]
    print(
        f"[quality {q['versi']}] {field}: {q['status']} "
        f"tn={m['tn']:.5f} kecerahan={m['kecerahan']:.1f} alasan={q['alasan']}"
    )

    return {"status": q["status"], "alasan": q["alasan"], "pesan": q["pesan"]}


def run_model(data: bytes) -> dict:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    result = model.predict(img, conf=CONF_THRESHOLD, verbose=False)[0]

    # Kosongkan nama kelas supaya label hanya menampilkan angka confidence
    result.names = {k: "" for k in result.names}

    ok, buffer = cv2.imencode(".png", result.plot())
    if not ok:
        raise RuntimeError("Gagal meng-encode gambar hasil")

    encoded = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return {"image": f"data:image/png;base64,{encoded}"}

@app.get("/health")
def health():
    return {"status": "ok"}


# `def` biasa (bukan async) karena inferensi bersifat blocking;
# FastAPI akan menjalankannya di threadpool
@app.post("/analyze")
def analyze(
    kanan: UploadFile | None = File(None),
    kiri: UploadFile | None = File(None),
    atas: UploadFile | None = File(None),
    bawah: UploadFile | None = File(None),
    depan: UploadFile | None = File(None),
):
    uploads = {
        "kanan": kanan,
        "kiri": kiri,
        "atas": atas,
        "bawah": bawah,
        "depan": depan,
    }

    results = {}
    for field, upload in uploads.items():
        if upload is None:
            continue

        if not (upload.content_type or "").startswith("image/"):
            results[field] = {"error": "Hanya file gambar yang diperbolehkan"}
            continue

        data = upload.file.read()
        if len(data) > MAX_FILE_SIZE:
            results[field] = {"error": "Ukuran gambar maksimal 10 MB"}
            continue

        # ---- Quality gate (sebelum model) ----
        try:
            quality = cek_kualitas(data, field)
        except ValueError as err:
            print(f"Gambar '{field}' tidak lolos pembacaan: {err}")
            results[field] = {"error": "Gambar tidak dapat dibaca atau terlalu kecil"}
            continue

        if quality["status"] == "ditolak":
            # Model tidak dijalankan; kembalikan alasan penolakan saja
            results[field] = {"quality": quality}
            continue

        # ---- Model ----
        try:
            results[field] = {**run_model(data), "quality": quality}
        except Exception as err:
            print(f"Gagal memproses '{field}': {err}")
            results[field] = {"error": "Gagal memproses gambar ini"}

    if not results:
        # key "message" supaya terbaca FE (err.response.data.message)
        return JSONResponse(
            status_code=400,
            content={"message": "Minimal 1 gambar harus dikirim"},
        )

    return {"message": "Analisis selesai", "results": results}