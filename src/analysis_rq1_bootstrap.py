"""RQ1: genel sektörde merkezi-yerel karşılaştırması için uygulama düzeyinde (küme) bootstrap güven aralıkları.

Aynı uygulamanın yorumları bağımsız değildir; yorum düzeyindeki aralıklar bu yüzden fazla dardır.
Bootstrap her düzeyin uygulamalarını kendi içinde iadeli yeniden örnekler (merkezi 3, yerel 6 uygulama),
birleştirilmiş sayımlardan olumsuz pay farkını ve olasılık oranını hesaplar; yüzdelik aralık verir.
Az küme (3) nedeniyle aralıklar kaba ve muhtemelen fazla dardır; makalede bu belirtilir.
Ayrıca her düzeyde uygulama bazlı olumsuz payın en küçük-en büyük değeri (uygulama adı yok).

Girdi : analysis_rq1.py ile aynı (etiketler, unique_map, reviews.sqlite)
Çıktı : results/rq1/central_local_general_bootstrap.csv
Kullanım: .venv/bin/python src/analysis_rq1_bootstrap.py
"""
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analysis_rq1 import ROOT, load_labels
from build_prompt import CATEGORIES

RUN = "full_gemma31b_detailed"
SECTOR = "general"
B = 5000
SEED = 42


def main():
    labels = load_labels(RUN)
    uid_of = {}
    for line in (ROOT / "data/processed/full/unique_map.jsonl").read_text().splitlines():
        r = json.loads(line)
        for rid in r["review_ids"]:
            uid_of[rid] = r["uid"]
    c = sqlite3.connect(ROOT / "data/raw/reviews.sqlite")
    q = "select r.review_id, r.app_id, a.level from reviews r join apps a using(app_id) where a.sector = ?"
    cnt = defaultdict(lambda: np.zeros(2))
    apps = defaultdict(set)
    for rid, app, lvl in c.execute(q, (SECTOR,)):
        apps[lvl].add(app)
        res = labels.get(uid_of.get(rid))
        if res is None:
            continue
        for x in res.get("labels", []):
            cnt[(lvl, app, x["category"])][0 if x["sentiment"] == "negative" else 1] += 1
    apps = {k: sorted(v) for k, v in apps.items()}
    rng = np.random.default_rng(SEED)
    draws = {lvl: rng.integers(0, len(a), size=(B, len(a))) for lvl, a in apps.items()}

    rows = []
    for cat in CATEGORIES:
        m = {lvl: np.array([cnt[(lvl, a, cat)] for a in apps[lvl]]) for lvl in apps}

        def stats(cen, loc):
            pc, pl = cen[..., 0] / cen.sum(-1), loc[..., 0] / loc.sum(-1)
            orr = (cen[..., 0] * loc[..., 1]) / (cen[..., 1] * loc[..., 0])
            return pc, pl, pc - pl, orr

        pc, pl, diff, orr = stats(m["central"].sum(0), m["local"].sum(0))
        bc = m["central"][draws["central"]].sum(1)
        bl = m["local"][draws["local"]].sum(1)
        _, _, bdiff, bor = stats(bc, bl)
        ok = np.isfinite(bor) & (bor > 0)
        share = {lvl: m[lvl][:, 0] / m[lvl].sum(1) for lvl in m}
        n_apps = {lvl: int((m[lvl].sum(1) >= 30).sum()) for lvl in m}
        rows.append({"category": cat, "central_neg_share": pc, "local_neg_share": pl,
                     "diff": diff, "diff_ci_low": np.nanpercentile(bdiff, 2.5), "diff_ci_high": np.nanpercentile(bdiff, 97.5),
                     "odds_ratio": orr, "or_ci_low": np.percentile(bor[ok], 2.5), "or_ci_high": np.percentile(bor[ok], 97.5),
                     "central_apps": len(apps["central"]), "local_apps": len(apps["local"]),
                     "central_apps_n30": n_apps["central"], "local_apps_n30": n_apps["local"],
                     "central_app_share_min": np.nanmin(share["central"]), "central_app_share_max": np.nanmax(share["central"]),
                     "local_app_share_min": np.nanmin(share["local"]), "local_app_share_max": np.nanmax(share["local"]),
                     "boot_reps_valid": int(ok.sum())})
    out = ROOT / "results/rq1"
    pd.DataFrame(rows).to_csv(out / "central_local_general_bootstrap.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
