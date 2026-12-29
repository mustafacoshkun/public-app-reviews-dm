"""RQ2: ekran görüntülerinden kodla ölçülen nesnel arayüz özellikleri.

Girdi : data/raw/wayback/images/*.img  (rq2_images tablosundaki durum 200 olanlar)
Çıktı : data/processed/rq2_image_features.csv  (görsel başına; git dışı)
Özellikler (genişliği 360 px'e indirilmiş görüntüde):
  whitespace_ratio : en sık (arka plan) rengin piksel payı (kanal başına 16 düzeye indirgenmiş)
  color_entropy    : indirgenmiş renk histogramının Shannon entropisi (bit)
  n_colors_1pct    : piksellerin en az %1'ini kaplayan renk sayısı
  edge_density     : luminans gradyanı eşiği aşan piksel payı (görsel karmaşıklık yaklaşığı)
  edge_contrast_med: kenar piksellerinin iki yanındaki WCAG kontrast oranının medyanı
  share_edges_aa   : kenar yanlarında kontrast oranı >= 4.5 olanların payı
Kontrast ölçümleri metin için doğrudan ölçüm DEĞİL, kenar bölgelerine dayalı yaklaşıktır (makalede belirtilecek).
Kullanım: .venv/bin/python src/vision_features.py
"""
import csv
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from wayback_pilot import RAW, ROOT


def lin(c):
    c = c / 255.0
    return np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def features(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    im = im.resize((360, max(1, int(h * 360 / w))))
    a = np.asarray(im).astype(np.float64)
    q = (a // 16).astype(np.int64)
    code = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    cnt = np.bincount(code.ravel(), minlength=4096).astype(np.float64)
    p = cnt / cnt.sum()
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    L = 0.2126 * lin(a[..., 0]) + 0.7152 * lin(a[..., 1]) + 0.0722 * lin(a[..., 2])
    gray = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    gx = np.abs(gray[:, 2:] - gray[:, :-2])[1:-1, :]
    gy = np.abs(gray[2:, :] - gray[:-2, :])[:, 1:-1]
    g = np.maximum(gx[:, :gy.shape[1]], gy[:gx.shape[0], :gx.shape[1]][:, :gx.shape[1]]) if gx.shape == gy.shape else None
    if g is None:
        hh, ww = min(gx.shape[0], gy.shape[0]), min(gx.shape[1], gy.shape[1])
        g = np.maximum(gx[:hh, :ww], gy[:hh, :ww])
    edge = g > 40
    La, Lb = L[1:-1, :-2][:g.shape[0], :g.shape[1]], L[1:-1, 2:][:g.shape[0], :g.shape[1]]
    hi, lo = np.maximum(La, Lb), np.minimum(La, Lb)
    cr = (hi + 0.05) / (lo + 0.05)
    crm = cr[edge]
    return {"whitespace_ratio": float(p.max()), "color_entropy": ent, "n_colors_1pct": int((p >= 0.01).sum()),
            "edge_density": float(edge.mean()),
            "edge_contrast_med": float(np.median(crm)) if crm.size else float("nan"),
            "share_edges_aa": float((crm >= 4.5).mean()) if crm.size else float("nan"),
            "width": w, "height": h}


def main():
    db = sqlite3.connect(RAW / "wayback.sqlite")
    rows = db.execute("select app_id,timestamp,idx,file from rq2_images where status=200 and bytes>0 "
                      "union select app_id,timestamp,0,dl_file from screens where dl_status=200 and dl_bytes>0 "
                      "and not exists (select 1 from rq2_images r where r.app_id=screens.app_id and r.timestamp=screens.timestamp)"
                      ).fetchall()
    code = {r[1]: r[0] for r in csv.reader(open(RAW / "app_index.csv")) if r[0] != "code"}
    out, bad = [], 0
    for a, ts, idx, fn in rows:
        try:
            f = features(RAW / "images" / fn)
        except Exception:
            bad += 1
            continue
        out.append({"app": code[a], "timestamp": ts, "idx": idx, "file": fn, **f})
    p = ROOT / "data/processed/rq2_image_features.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(len(out), "görsel işlendi,", bad, "okunamadı ->", p)


if __name__ == "__main__":
    main()
