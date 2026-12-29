"""RQ1: DeLone-McLean boyutlari ve duygu -- dagilimlar, zaman serisi, merkezi/yerel karsilastirma.

Girdi : data/processed/annotations/<run>.jsonl  (tekil metin basina etiket)
        data/processed/full/unique_map.jsonl     (tekil metin -> orijinal review_id'ler)
        data/raw/reviews.sqlite                  (review_at, app_id; apps: level, sector)
Cikti : results/<out>/*.csv  -- yalnizca toplu sayilar. Uygulama/belediye adi YOK; analiz merkezi/yerel ve sektor duzeyinde.

Birim: orijinal yorum (tekil metin etiketi, ayni metni yazan tum yorumlara geri dagitilir).
Bir yorum bir boyuta degindiyse "bahsetme" sayilir; irrelevant yorumlar boyut sayimina girmez.
Etiketi gecersiz/eksik tekil metinler dahil edilmez; kapsam raporlanir (coverage.csv).

Kullanim:
  .venv/bin/python src/analysis_rq1.py --run full_gemma31b_detailed --out rq1_preliminary
"""
import argparse
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_prompt import CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
SENTS = ["positive", "negative", "neutral", "mixed"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_labels(run):
    out = {}
    for line in (ROOT / f"data/processed/annotations/{run}.jsonl").read_text().splitlines():
        if line:
            r = json.loads(line)
            if "result" in r:
                out[r["review_id"]] = r["result"]
    return out


def load_reviews():
    c = sqlite3.connect(ROOT / "data/raw/reviews.sqlite")
    q = ("select r.review_id, a.level, a.sector, substr(r.review_at,1,7) as ym "
         "from reviews r join apps a using(app_id)")
    return {rid: (lvl, sec, ym) for rid, lvl, sec, ym in c.execute(q)}


def quarter(ym):
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{y}Q{(m - 1) // 3 + 1}"


def mh_odds_ratio(strata):
    """strata: [(a, b, c, d)] a=grup1 olay, b=grup1 olay degil, c=grup2 olay, d=grup2 olay degil."""
    num = den = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n:
            num += a * d / n
            den += b * c / n
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = ROOT / "results" / args.out
    out.mkdir(parents=True, exist_ok=True)

    labels = load_labels(args.run)
    revs = load_reviews()
    uid_of = {}
    for line in (ROOT / "data/processed/full/unique_map.jsonl").read_text().splitlines():
        r = json.loads(line)
        for rid in r["review_ids"]:
            uid_of[rid] = r["uid"]

    rows = []
    cover = Counter()
    total = Counter()
    for rid, (lvl, sec, ym) in revs.items():
        total[(lvl, sec)] += 1
        res = labels.get(uid_of.get(rid))
        if res is None:
            continue
        cover[(lvl, sec)] += 1
        cats = {x["category"]: x["sentiment"] for x in res.get("labels", [])}
        rows.append((lvl, sec, quarter(ym), cats, bool(res.get("irrelevant"))))

    pd.DataFrame([{"level": k[0], "sector": k[1], "reviews_total": total[k], "reviews_labelled": cover[k],
                   "coverage": cover[k] / total[k]} for k in sorted(total)]).to_csv(out / "coverage.csv", index=False)

    def summarize(key_fn, name):
        agg = defaultdict(lambda: Counter())
        n_rev = Counter()
        for lvl, sec, q, cats, irr in rows:
            k = key_fn(lvl, sec, q)
            n_rev[k] += 1
            for c, s in cats.items():
                agg[(k, c)][s] += 1
        recs = []
        for (k, c), cnt in agg.items():
            m = sum(cnt.values())
            neg = cnt["negative"]
            lo, hi = wilson(neg, m)
            recs.append({"group": k if isinstance(k, str) else "|".join(k), "category": c,
                         "n_reviews_group": n_rev[k], "n_mentions": m,
                         "mention_rate": m / n_rev[k],
                         **{f"share_{s}": cnt[s] / m for s in SENTS},
                         "neg_ci_low": lo, "neg_ci_high": hi})
        pd.DataFrame(recs).sort_values(["group", "category"]).to_csv(out / f"{name}.csv", index=False)

    summarize(lambda l, s, q: "ALL", "dimension_overall")
    summarize(lambda l, s, q: l, "dimension_by_level")
    summarize(lambda l, s, q: (l, s), "dimension_by_level_sector")

    ts = defaultdict(Counter)
    nq = Counter()
    for lvl, sec, q, cats, irr in rows:
        for g in ("ALL", lvl):
            nq[(g, q)] += 1
            for c, s in cats.items():
                ts[(g, q, c)][s] += 1
    recs = []
    for (g, q, c), cnt in ts.items():
        m = sum(cnt.values())
        recs.append({"group": g, "quarter": q, "category": c, "n_reviews_group": nq[(g, q)], "n_mentions": m,
                     "share_negative": cnt["negative"] / m, "share_positive": cnt["positive"] / m})
    pd.DataFrame(recs).sort_values(["group", "category", "quarter"]).to_csv(out / "timeseries_quarterly.csv", index=False)

    cnt = defaultdict(Counter)
    for lvl, sec, q, cats, irr in rows:
        for c, s in cats.items():
            cnt[(sec, lvl, c)]["neg" if s == "negative" else "other"] += 1
    sectors = sorted({k[0] for k in cnt})
    shared = [s for s in sectors if any(k[0] == s and k[1] == "central" for k in cnt)
              and any(k[0] == s and k[1] == "local" for k in cnt)]
    recs = []
    for c in CATEGORIES:
        strata = []
        for s in shared:
            a, b = cnt[(s, "central", c)]["neg"], cnt[(s, "central", c)]["other"]
            cc, d = cnt[(s, "local", c)]["neg"], cnt[(s, "local", c)]["other"]
            strata.append((a, b, cc, d))
            if a + b and cc + d:
                recs.append({"category": c, "sector": s, "central_n": a + b, "local_n": cc + d,
                             "central_neg_share": a / (a + b), "local_neg_share": cc / (cc + d),
                             "odds_ratio_central_vs_local": (a * d) / (b * cc) if b * cc else float("nan")})
        recs.append({"category": c, "sector": "MH_pooled(" + "+".join(shared) + ")",
                     "odds_ratio_central_vs_local": mh_odds_ratio(strata)})
    pd.DataFrame(recs).to_csv(out / "central_vs_local_sector_stratified.csv", index=False)

    print("kapsam:\n", pd.read_csv(out / "coverage.csv").round(3).to_string(index=False))
    print("\ntoplu:\n", pd.read_csv(out / "dimension_overall.csv")
          [["category", "n_mentions", "mention_rate", "share_positive", "share_negative", "share_neutral", "share_mixed"]]
          .round(3).to_string(index=False))
    print("\nkatmanli karsilastirma (ortak sektorler:", shared, ")")
    print(pd.read_csv(out / "central_vs_local_sector_stratified.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
