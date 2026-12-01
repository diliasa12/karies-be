"""quality_gate.py - gate kualitas foto tapi cuma di view oklusal

Aturan: tolak bila  Tn < T_TN  ATAU  kecerahan < T_BRI,  dengan (pada citra abu-abu lebar 640, INTER_AREA):
  Tenengrad = rata-rata (Gx^2 + Gy^2), Sobel ksize=3 pada float32 0-255;  Tn = Tenengrad / kecerahan^2;  kecerahan = rata-rata abu-abu.

  T_TN  = 0.05646 : dipilih dengan J = TPR - FPR terbesar pada blur/gerak, lalu diuji pada citra gelap.
  T_BRI = 49      : kalibrasi gate kecerahan (batas bahaya: mAP50 turun > 0,02 pada gelap linear).
Keterbatasan: divalidasi cuma di foto oklusal dataset Ahmed dkk., threshold bergantung ke resolusi asli dan skala foto
(640); noise berat dan resolusi kamera lain belum diuji. View lain: TIDAK digate
"""
import cv2
import numpy as np

GATE_VERSION = "F3-v1"
T_TN = 0.05646
T_BRI = 49.0
LEBAR = 640
PESAN = {
    "terlalu_gelap": "Foto terlalu gelap. Coba pindah ke tempat yang lebih terang atau nyalakan lampu, lalu foto ulang.",
    "kurang_tajam": "Foto terlihat buram atau bergerak. Tahan ponsel dengan stabil, tunggu fokus, lalu foto ulang.",
}


def hitung_metrik(img_bgr):
    """return (tenengrad, kecerahan, tn) buat citra BGR uint8 (atau abu-abu 2D)."""
    if not isinstance(img_bgr, np.ndarray) or img_bgr.dtype != np.uint8 or img_bgr.ndim not in (2, 3):
        raise ValueError("img harus np.ndarray uint8 (H,W) atau (H,W,3/4).")
    if img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
    h, w = img_bgr.shape[:2]
    if h < 8 or w < 8:
        raise ValueError("citra terlalu kecil.")
    im = cv2.resize(img_bgr, (LEBAR, max(1, round(h * LEBAR / w))), interpolation=cv2.INTER_AREA)
    g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ten = float((gx * gx + gy * gy).mean())
    bri = float(g.mean())
    tn = ten / (bri * bri) if bri > 0 else 0.0
    return ten, bri, tn


def periksa_kualitas(img_bgr, oklusal=True):
    """Keluaran: dict(status, alasan, pesan, metrik, versi).
    status: "diterima" | "ditolak" | "belum_divalidasi" (bila oklusal=False; foto tetap boleh diproses, tanpa gate).
    alasan: daftar kode ("terlalu_gelap", "kurang_tajam"); pesan: teks untuk user."""
    ten, bri, tn = hitung_metrik(img_bgr)
    metrik = dict(tenengrad=ten, kecerahan=bri, tn=tn, ambang_tn=T_TN, ambang_kecerahan=T_BRI)
    if not oklusal:
        return dict(status="belum_divalidasi", alasan=[], pesan="Sudut foto ini belum divalidasi; hasil bersifat indikatif.",
                    metrik=metrik, versi=GATE_VERSION)
    alasan = []
    if bri < T_BRI: alasan.append("terlalu_gelap")
    if tn < T_TN: alasan.append("kurang_tajam")
    return dict(status="ditolak" if alasan else "diterima", alasan=alasan,
                pesan=" ".join(PESAN[a] for a in alasan) if alasan else "Kualitas foto memadai.",
                metrik=metrik, versi=GATE_VERSION)


def periksa_berkas(path, oklusal=True):
    im = cv2.imread(path)
    if im is None:
        raise ValueError(f"gambar tidak terbaca: {path}")
    return periksa_kualitas(im, oklusal)


def verifikasi_val(root="/content/v2_raw", harapan_ditolak=10, toleransi=1):
    """Uji kesesuaian: foto bersih oklusal val (330) yang ditolak harus 10 (hasil F3 di val, +-1 akibat pembulatan T_TN)."""
    import glob, os, re
    vre = re.compile(r"([A-Za-z]+(?:_[A-Za-z]+)*_View)")
    d = f"{root}/images/val" if os.path.isdir(f"{root}/images/val") else f"{root}/val/images"
    paths = sorted(p for e in ("jpg", "jpeg", "png") for p in glob.glob(f"{d}/*.{e}"))
    occ = [p for p in paths if (vre.search(os.path.basename(p)) or [None, ""])[1] in ("Mandibular_View", "Maxillary_Occlusal_View")]
    assert len(occ) == 330, f"jumlah oklusal {len(occ)} != 330"
    ditolak = sum(periksa_berkas(p)["status"] == "ditolak" for p in occ)
    ok = abs(ditolak - harapan_ditolak) <= toleransi
    print(f"Foto bersih oklusal val ditolak: {ditolak} dari 330 (harapan {harapan_ditolak} +-{toleransi}) -> {'OK' if ok else 'TIDAK COCOK'}")
    return ok
