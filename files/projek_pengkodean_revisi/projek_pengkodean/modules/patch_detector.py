"""Deteksi jejak tempelan / tumpukan (overlay) pada resi.

Pada resi asli, latar belakang hanya terdiri dari dua tingkat abu yang rata:
latar halaman (di luar kartu) dan putih kartu. Saat nominal, nama, atau waktu
ditimpa dengan editor, hampir selalu tertinggal jejak yang tidak tampak mata:

- kotak tempelan dengan tone latar sedikit berbeda (mis. 247 vs 248),
- halo tipis di sekeliling teks baru yang ditempel.

Detektor ini mencari piksel latar (jauh dari teks) yang menyimpang dari tingkat
latar yang seharusnya, mengelompokkannya menjadi gumpalan, lalu melaporkan
gumpalan yang cukup luas beserta kolom yang tertimpa.
"""
import numpy as np
from PIL import Image

from .field_forensics import detect_card, _map_box, _components

DEVIATION_LEVEL = 0.9     # selisih abu minimum (>= 1 tingkat) dari tingkat latar yang seharusnya
INK_LEVEL_DELTA = 6       # selisih abu minimum agar piksel dianggap teks/garis
INK_MARGIN_REF = 5        # jarak aman dari teks (px pada resi 722 px lebar kartu)
BLOCK = 4                 # ukuran blok pengelompokan (px)
MIN_AREA_REF = 900        # luas gumpalan minimum (px^2 pada resi 722 px lebar kartu)
MIN_SIDE_REF = 14         # sisi terpendek gumpalan minimum (garis pemisah tipis diabaikan)
MIN_FILL = 0.35           # kepadatan gumpalan terhadap kotak pembatasnya
EDGE_BAND_REF = 12        # pita di sekitar tepi kartu yang diabaikan


def _mode_level(values: np.ndarray) -> float:
    return float(np.bincount(np.clip(values, 0, 255).astype(int).ravel(), minlength=256).argmax())


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Pelebaran persegi (2r+1) x (2r+1) tanpa pustaka tambahan."""
    out = mask.copy()
    acc = out.copy()
    for s in range(1, r + 1):          # sumbu vertikal
        acc[s:] |= out[:-s]
        acc[:-s] |= out[s:]
    out = acc
    acc = out.copy()
    for s in range(1, r + 1):          # sumbu horizontal
        acc[:, s:] |= out[:, :-s]
        acc[:, :-s] |= out[:, s:]
    return acc


def analyze_patches(img: Image.Image, cfg: dict):
    gray = np.array(img.convert("L"), dtype=np.float32)
    H, W = gray.shape
    tc = detect_card(gray)
    if tc is None:
        return {"available": False,
                "reason": "Kartu putih resi tidak terdeteksi, pemeriksaan jejak tempelan dilewati."}
    cx0, cy0, cx1, cy1 = tc
    scale = (cx1 - cx0) / (cfg["ref_card"][2] - cfg["ref_card"][0])
    band = max(4, int(round(EDGE_BAND_REF * scale)))
    margin = max(3, int(round(INK_MARGIN_REF * scale)))

    # Zona pemeriksaan: bagian dalam kartu + area header (nominal besar) di atas kartu
    hx0, hy0, hx1, hy1 = _map_box(cfg["header_zone"], cfg["ref_card"], tc)
    hx0, hy0, hx1, hy1 = max(hx0, 0), max(hy0, 0), min(hx1, W), min(hy1, H)
    card_zone = np.zeros((H, W), bool)
    card_zone[cy0 + band:cy1 - band, cx0 + band:cx1 - band] = True
    header_zone = np.zeros((H, W), bool)
    header_zone[hy0:hy1, hx0:hx1] = True
    header_zone[cy0 - band:, :] = False          # jangan menyentuh tepi kartu

    # Tingkat latar yang seharusnya, diambil sebagai modus (tahan terhadap tempelan)
    page_vals = gray[max(int(0.03 * H), 0):cy0 - band, :][~card_zone[max(int(0.03 * H), 0):cy0 - band, :]]
    page_level = _mode_level(page_vals) if page_vals.size else 248.0
    card_level = _mode_level(gray[cy0 + band:cy1 - band, cx0 + band:cx1 - band])
    expected = np.where(card_zone, card_level, page_level)

    ink = np.abs(gray - expected) > INK_LEVEL_DELTA
    ink = _dilate(ink, margin)
    zone = card_zone | header_zone
    deviant = zone & ~ink & (np.abs(gray - expected) >= DEVIATION_LEVEL)

    # Kelompokkan per blok BLOCK x BLOCK, lalu cari gumpalan terhubung
    bh, bw = H // BLOCK, W // BLOCK
    blocks = deviant[:bh * BLOCK, :bw * BLOCK].reshape(bh, BLOCK, bw, BLOCK).mean(axis=(1, 3)) >= 0.5
    min_area = MIN_AREA_REF * scale * scale
    comps = []
    for pts in _components(blocks):
        area = len(pts) * BLOCK * BLOCK
        if area < min_area:
            continue
        ya, yb = pts[:, 0].min() * BLOCK, (pts[:, 0].max() + 1) * BLOCK
        xa, xb = pts[:, 1].min() * BLOCK, (pts[:, 1].max() + 1) * BLOCK
        if min(xb - xa, yb - ya) < MIN_SIDE_REF * scale or area / ((xb - xa) * (yb - ya)) < MIN_FILL:
            continue
        hit = []
        for key, f in cfg["fields"].items():
            fx0, fy0, fx1, fy1 = _map_box(f["box"], cfg["ref_card"], tc)
            if min(xb, fx1) > max(xa, fx0) and min(yb, fy1) > max(ya, fy0):
                hit.append(f["label"])
        comps.append({"bbox": (int(xa), int(ya), int(xb), int(yb)), "area": int(area),
                      "fields": hit, "ref_area": float(area / (scale * scale))})
    comps.sort(key=lambda c: -c["area"])

    verdict = "OK"
    if any(c["fields"] for c in comps):
        verdict = "ANOMALI"
    elif comps:
        verdict = "CURIGA"
    return {"available": True, "verdict": verdict, "components": comps, "deviant": deviant,
            "levels": (page_level, card_level), "card": tc}


def patch_map(img: Image.Image, res: dict, width: int = 480) -> Image.Image:
    """Gambar asli dengan area jejak tempelan diberi warna merah dan bingkai."""
    base = np.array(img.convert("RGB"), dtype=np.float32)
    dev = res["deviant"]
    H, W = dev.shape
    keep = np.zeros_like(dev)
    for c in res["components"]:
        x0, y0, x1, y1 = c["bbox"]
        keep[y0:y1, x0:x1] = True
        base[y0:y0 + 3, x0:x1] = [255, 0, 0]
        base[max(y1 - 3, 0):y1, x0:x1] = [255, 0, 0]
        base[y0:y1, x0:x0 + 3] = [255, 0, 0]
        base[y0:y1, max(x1 - 3, 0):x1] = [255, 0, 0]
    show = dev & keep
    base[show] = base[show] * 0.3 + np.array([255, 0, 0]) * 0.7
    out = Image.fromarray(base.astype(np.uint8))
    out.thumbnail((width, int(width * H / W)))
    return out
