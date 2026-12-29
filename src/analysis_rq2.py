"""RQ2: ekran görüntülerinden ölçülen arayüz özellikleri ile yorumlardaki algılanan sistem kalitesi.

Birim: uygulama x arşiv yakalaması. Sonuç değişkeni: yakalama tarihinin +-W günü içindeki yorumlarda sistem kalitesine değinenlerin
OLUMSUZ payı (ve ikincil olarak ortalama yıldız puanı). Özellikler yakalamadaki indirilen görsellerin ortalaması.
İlişki: Spearman (birleşik ve uygulama-içi), uygulamalara göre kümelenmiş bootstrap ile %95 GA.
Çıktı: results/rq2/capture_table.csv, correlations.csv (ana: nesnel + OCR + EVREN gemma-4-31b VLM),
       correlations_vlm_robustness.csv (Mac gemma-12B ve Ubuntu Qwen-4B VLM özellikleri). Uygulamalar kodla anılır.
Kullanım: .venv/bin/python src/analysis_rq2.py [--window-days 180] [--min-mentions 30]
"""
import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from wayback_pilot import RAW, ROOT

VLM = ["vlm_complexity", "vlm_text_amount", "vlm_dated"]
FEATS = ["whitespace_ratio", "color_entropy", "n_colors_1pct", "edge_density", "edge_contrast_med",
         "share_edges_aa", "ocr_chars_per_mpx"] + VLM
VLM_SOURCES = {"": "rq2_vlm_evren.jsonl", "__mac_gemma12b": "rq2_vlm_mlx.jsonl", "__ubuntu_qwen4b": "rq2_vlm.jsonl"}
ROBUST = [v + suf for suf in VLM_SOURCES if suf for v in VLM]


def load_sq_by_review():
    labels = {}
    for line in (ROOT / "data/processed/annotations/full_gemma31b_detailed.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "result" in r:
            sq = [x["sentiment"] for x in r["result"].get("labels", []) if x["category"] == "system_quality"]
            labels[r["review_id"]] = sq[0] if sq else None
    uid = {}
    for line in (ROOT / "data/processed/full/unique_map.jsonl").read_text().splitlines():
        r = json.loads(line)
        for rid in r["review_ids"]:
            uid[rid] = r["uid"]
    c = sqlite3.connect(ROOT / "data/raw/reviews.sqlite")
    df = pd.read_sql("select review_id, app_id, score, substr(review_at,1,10) as d from reviews", c)
    df["d"] = pd.to_datetime(df.d)
    df["labelled"] = df.review_id.map(lambda r: uid.get(r) in labels)
    df["sq"] = df.review_id.map(lambda r: labels.get(uid.get(r)))
    return df


def capture_features():
    f = pd.read_csv(ROOT / "data/processed/rq2_image_features.csv", dtype={"timestamp": str})
    for suf, fn in VLM_SOURCES.items():
        v = {}
        for line in (ROOT / "data/processed" / fn).read_text().splitlines():
            r = json.loads(line) if line else {}
            res = r.get("result")
            if res is None:
                continue
            try:
                comp = float(res.get("perceived_complexity"))
            except (TypeError, ValueError):
                comp = np.nan
            v[r["file"]] = (comp, {"low": 1, "medium": 2, "high": 3}.get(str(res.get("text_amount")), np.nan),
                            {"modern": 0, "mixed": 1, "dated": 2}.get(str(res.get("design_style")), np.nan))
        for i, name in enumerate(VLM):
            f[name + suf] = f.file.map(lambda x: v.get(x, (np.nan,) * 3)[i])
    ocr = {}
    for line in (ROOT / "data/processed/rq2_ocr.jsonl").read_text().splitlines():
        r = json.loads(line) if line else {}
        if "text" in r:
            ocr[r["file"]] = r["chars_per_mpx"]
    f["ocr_chars_per_mpx"] = f.file.map(ocr)
    g = f.groupby(["app", "timestamp"])[FEATS + ROBUST].mean().reset_index()
    g["n_images"] = f.groupby(["app", "timestamp"]).size().values
    return g


def boot_ci(tab, x, y, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    apps = tab.app.unique()
    groups = {a: tab[tab.app == a] for a in apps}
    out = []
    for _ in range(n):
        s = pd.concat([groups[a] for a in rng.choice(apps, len(apps))])
        if s[x].nunique() > 1 and s[y].nunique() > 1:
            out.append(spearmanr(s[x], s[y], nan_policy="omit")[0])
    return (float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))) if out else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-days", type=int, default=180)
    ap.add_argument("--min-mentions", type=int, default=30)
    args = ap.parse_args()
    out = ROOT / "results/rq2"
    out.mkdir(parents=True, exist_ok=True)

    rv = load_sq_by_review()
    code2app = {r[0]: r[1] for r in csv.reader(open(RAW / "app_index.csv")) if r[0] != "code"}
    meta = {r[0]: (r[2], r[3]) for r in csv.reader(open(RAW / "app_index.csv")) if r[0] != "code"}
    cap = capture_features()
    W = pd.Timedelta(days=args.window_days)
    rows = []
    for _, c in cap.iterrows():
        d0 = pd.to_datetime(c.timestamp[:8])
        s = rv[(rv.app_id == code2app[c.app]) & (rv.d >= d0 - W) & (rv.d <= d0 + W)]
        m = s[s.sq.notna()]
        if len(m) < args.min_mentions:
            continue
        rows.append({"app": c.app, "level": meta[c.app][0], "sector": meta[c.app][1], "capture": c.timestamp[:8],
                     "n_images": int(c.n_images), "n_reviews": len(s), "n_sq_mentions": len(m),
                     "sq_negative_share": float((m.sq == "negative").mean()), "mean_rating": float(s.score.mean()),
                     **{k: c[k] for k in FEATS + ROBUST}})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "capture_table.csv", index=False)

    def correlate(feats):
        res = []
        for outcome in ("sq_negative_share", "mean_rating"):
            for x in feats:
                d = tab[["app", x, outcome]].dropna()
                if len(d) < 10 or d[x].nunique() < 3:
                    continue
                rho, p = spearmanr(d[x], d[outcome])
                lo, hi = boot_ci(d, x, outcome)
                dm = d.copy()
                dm[x] = dm[x] - dm.groupby("app")[x].transform("mean")
                dm[outcome] = dm[outcome] - dm.groupby("app")[outcome].transform("mean")
                multi = dm.groupby("app")[x].transform("size") > 1
                dm = dm[multi]
                rho_w = spearmanr(dm[x], dm[outcome])[0] if len(dm) >= 10 and dm[x].nunique() > 2 else np.nan
                res.append({"outcome": outcome, "feature": x, "n_captures": len(d), "n_apps": d.app.nunique(),
                            "rho_pooled": rho, "p_pooled": p, "ci_low_cluster_boot": lo, "ci_high_cluster_boot": hi,
                            "rho_within_app": rho_w, "n_within": len(dm)})
        return pd.DataFrame(res)

    r = correlate(FEATS)
    r.to_csv(out / "correlations.csv", index=False)
    correlate(ROBUST).to_csv(out / "correlations_vlm_robustness.csv", index=False)
    print(len(tab), "yakalama,", tab.app.nunique(), "uygulama (>= ", args.min_mentions, "sistem kalitesi bahsi)")
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
