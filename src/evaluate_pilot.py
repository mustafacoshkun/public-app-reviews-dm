"""Pilot değerlendirmesi: model etiketleri ile altın standart karşılaştırması.

Girdi : gold/labels/<batch>.jsonl, data/processed/annotations/<run>.jsonl, data/raw/llm_calls.sqlite
Çıktı : results/<batch>/summary.csv, per_category.csv, agreement.csv (yalnızca toplu sayılar; metin yok)

Birim: yorum × kategori hücresi. Hücre değeri: none / positive / negative / neutral / mixed.
Kullanım:
  .venv/bin/python src/evaluate_pilot.py --batch pilot --runs pilot_qwen38_simple pilot_qwen38_detailed \\
      pilot_gemma31b_simple pilot_gemma31b_detailed
"""
import argparse
import json
import random
import sqlite3
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_prompt import CATEGORIES, FLAGS

ROOT = Path(__file__).resolve().parents[1]
VALUES = ["none", "positive", "negative", "neutral", "mixed"]


def load_gold(batch):
    recs = [json.loads(l) for l in (ROOT / f"gold/labels/{batch}.jsonl").read_text().splitlines() if l]
    return {r["review_id"]: r for r in recs}


def load_run(run):
    out = {}
    for l in (ROOT / f"data/processed/annotations/{run}.jsonl").read_text().splitlines():
        if l:
            r = json.loads(l)
            if "result" in r:
                out[r["review_id"]] = r["result"]
    return out


def cells(lab):
    """Etiket kaydı → {kategori: değer} (7 kategori) + irrelevant."""
    d = {c: "none" for c in CATEGORIES}
    for x in lab.get("labels", []):
        d[x["category"]] = x["sentiment"]
    d["irrelevant"] = "yes" if lab.get("irrelevant") else "no"
    return d


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fleiss_kappa(ratings):
    """ratings: her öğe için değerler listesi (aynı sayıda değerlendirici)."""
    cats = sorted({v for r in ratings for v in r})
    n = len(ratings[0])
    N = len(ratings)
    if N == 0 or n < 2:
        return float("nan")
    counts = [Counter(r) for r in ratings]
    P_i = [(sum(c[k] ** 2 for k in cats) - n) / (n * (n - 1)) for c in counts]
    p_j = [sum(c[k] for c in counts) / (N * n) for k in cats]
    P_bar, P_e = sum(P_i) / N, sum(p ** 2 for p in p_j)
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else 1.0


def flat_cells(ids, labs):
    """Kappa için düz hücre listesi: her yorumun 7 kategori değeri."""
    return [cells(labs[i])[c] for i in ids for c in CATEGORIES]


def bootstrap_kappa(ids, gold, pred, n=1000, seed=42):
    rng = random.Random(seed)
    ks = []
    for _ in range(n):
        s = [rng.choice(ids) for _ in ids]
        ks.append(cohen_kappa(flat_cells(s, gold), flat_cells(s, pred)))
    ks.sort()
    return ks[int(0.025 * n)], ks[int(0.975 * n)]


def evaluate(ids, gold, pred):
    rows, tot = [], Counter()
    for c in CATEGORIES + ["irrelevant"]:
        tp = fp = fn = 0
        s_ok = s_n = 0
        for i in ids:
            g, p = cells(gold[i])[c], cells(pred[i])[c]
            gpos, ppos = g not in ("none", "no"), p not in ("none", "no")
            tp += gpos and ppos
            fp += ppos and not gpos
            fn += gpos and not ppos
            if c != "irrelevant" and gpos and ppos:
                s_n += 1
                s_ok += g == p
        P, R, F = prf(tp, fp, fn)
        rows.append({"category": c, "gold_n": tp + fn, "pred_n": tp + fp, "precision": P,
                     "recall": R, "f1": F,
                     "sentiment_acc": s_ok / s_n if s_n else None, "sentiment_n": s_n})
        if c != "irrelevant":
            tot.update(tp=tp, fp=fp, fn=fn, s_ok=s_ok, s_n=s_n)

    stp = sfp = sfn = 0
    for i in ids:
        g = {(x["category"], x["sentiment"]) for x in gold[i]["labels"]}
        p = {(x["category"], x["sentiment"]) for x in pred[i]["labels"]}
        stp, sfp, sfn = stp + len(g & p), sfp + len(p - g), sfn + len(g - p)
    cat_rows = [r for r in rows if r["category"] != "irrelevant" and r["gold_n"] > 0]
    kappa = cohen_kappa(flat_cells(ids, gold), flat_cells(ids, pred))
    lo, hi = bootstrap_kappa(ids, gold, pred)
    summary = {
        "n_reviews": len(ids),
        "detect_micro_f1": prf(tot["tp"], tot["fp"], tot["fn"])[2],
        "detect_macro_f1": sum(r["f1"] for r in cat_rows) / len(cat_rows),
        "sentiment_acc_on_matched": tot["s_ok"] / tot["s_n"] if tot["s_n"] else None,
        "strict_pair_micro_f1": prf(stp, sfp, sfn)[2],
        "irrelevant_f1": rows[-1]["f1"],
        "exact_match": sum(cells(gold[i]) == cells(pred[i]) for i in ids) / len(ids),
        "kappa_cells": kappa, "kappa_ci_low": lo, "kappa_ci_high": hi,
        **{f"pred_{f}": sum(bool(pred[i].get(f)) for i in ids) for f in FLAGS},
        "pred_government_attitude": sum(pred[i].get("government_attitude") is not None for i in ids),
        "pred_uninstall_type": sum(pred[i].get("uninstall_type") is not None for i in ids),
    }
    return summary, rows


def cost(run):
    db = sqlite3.connect(f"file:{ROOT / 'data/raw/llm_calls.sqlite'}?mode=ro", uri=True)
    q = """SELECT COUNT(*), SUM(status=200), SUM(prompt_tokens), SUM(completion_tokens),
                  SUM(latency_s), MAX(model_routed), SUM(tag LIKE '%retry%')
           FROM llm_calls WHERE tag LIKE ?"""
    n, ok, pt, ct, lat, routed, retries = db.execute(q, (f"{run}/%",)).fetchone()
    main = db.execute("SELECT AVG(latency_s) FROM llm_calls WHERE tag LIKE ? AND tag NOT LIKE '%retry%' "
                      "AND status=200", (f"{run}/b%",)).fetchone()[0]
    return {"calls": n, "calls_ok": ok, "retry_calls": retries, "prompt_tokens": pt,
            "completion_tokens": ct, "total_latency_s": lat, "mean_batch_latency_s": main,
            "model_routed": routed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="pilot")
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()

    gold = load_gold(args.batch)
    preds = {r: load_run(r) for r in args.runs}
    ids = sorted(set(gold).intersection(*[set(p) for p in preds.values()]))
    missing = {r: len(gold) - len(set(gold) & set(p)) for r, p in preds.items()}
    print(f"Altın standart {len(gold)} yorum; ortak değerlendirilen {len(ids)}; eksik: {missing}\n")

    out = ROOT / "results" / args.batch
    out.mkdir(parents=True, exist_ok=True)
    summ, percat = [], []
    for r in args.runs:
        s, rows = evaluate(ids, gold, preds[r])
        c = cost(r)
        n_items = len(preds[r]) or 1
        s.update(run=r, **c, tokens_per_review=((c["prompt_tokens"] or 0) + (c["completion_tokens"] or 0)) / n_items)
        summ.append(s)
        percat += [{"run": r, **x} for x in rows]
    S = pd.DataFrame(summ).set_index("run")
    S.to_csv(out / "summary.csv")
    pd.DataFrame(percat).to_csv(out / "per_category.csv", index=False)

    ag = []
    for a, b in combinations(args.runs, 2):
        ag.append({"run_a": a, "run_b": b,
                   "kappa_cells": cohen_kappa(flat_cells(ids, preds[a]), flat_cells(ids, preds[b]))})
    raters = [preds[r] for r in args.runs]
    fk = fleiss_kappa([[cells(p[i])[c] for p in raters] for i in ids for c in CATEGORIES])
    ag.append({"run_a": "ALL_MODELS", "run_b": "fleiss", "kappa_cells": fk})
    A = pd.DataFrame(ag)
    A.to_csv(out / "agreement.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    cols = ["detect_micro_f1", "detect_macro_f1", "sentiment_acc_on_matched", "strict_pair_micro_f1",
            "irrelevant_f1", "exact_match", "kappa_cells", "kappa_ci_low", "kappa_ci_high"]
    print("== Altın standarda göre\n", S[cols].T, "\n")
    print("== Maliyet\n", S[["model_routed", "calls", "retry_calls", "mean_batch_latency_s",
                             "total_latency_s", "tokens_per_review"]], "\n")
    flags = [c for c in S.columns if c.startswith("pred_")]
    print("== Tahmin edilen işaret sayıları (altın standartta hepsi 0)\n", S[flags], "\n")
    P = pd.DataFrame(percat).pivot(index="category", columns="run", values="f1")
    print("== Kategori bazında F1\n", P, "\n")
    G = pd.DataFrame(percat).drop_duplicates("category").set_index("category")["gold_n"]
    print("== Altın standartta kategori sıklığı\n", G.to_dict(), "\n")
    print("== Modeller arası uyum (hücre düzeyi kappa)\n", A)
    print(f"\nSonuçlar: {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
