"""Yanıt türü etiketlemesini gold'a göre değerlendirir: doğruluk, Cohen's kappa, sınıf bazlı P/R/F1, karışıklık matrisi.
Çıktı: results/rq3_reply_gold/ (toplu sayılar). Kullanım: .venv/bin/python src/evaluate_replies.py --run reply_gold01_gemma31b"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLS = ["redirect", "resolve", "template", "other"]


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return (po - pe) / (1 - pe)


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
a = ap.parse_args()
gold = {}
for l in (ROOT / "gold/labels/reply_gold01.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip():
        r = json.loads(l)
        gold[r["id"]] = r["label"]
pred = {}
for l in (ROOT / f"data/processed/annotations/{a.run}.jsonl").read_text().splitlines():
    if l.strip():
        r = json.loads(l)
        pred[r["id"]] = r["type"]
ids = sorted(set(gold) & set(pred))
g, p = [gold[i] for i in ids], [pred[i] for i in ids]
out = ROOT / "results/rq3_reply_gold"
out.mkdir(parents=True, exist_ok=True)
rows = []
for c in CLS:
    tp = sum(x == c and y == c for x, y in zip(g, p)); fp = sum(x != c and y == c for x, y in zip(g, p)); fn = sum(x == c and y != c for x, y in zip(g, p))
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    rows.append({"class": c, "gold_n": tp + fn, "pred_n": tp + fp, "precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0})
pd.DataFrame(rows).to_csv(out / "per_class.csv", index=False)
cm = pd.crosstab(pd.Series(g, name="gold"), pd.Series(p, name="model")).reindex(index=CLS, columns=CLS, fill_value=0)
cm.to_csv(out / "confusion.csv")
acc = sum(x == y for x, y in zip(g, p)) / len(ids)
pd.DataFrame([{"run": a.run, "n": len(ids), "accuracy": acc, "kappa": kappa(g, p)}]).to_csv(out / "summary.csv", index=False)
print(f"n={len(ids)} doğruluk={acc:.3f} kappa={kappa(g, p):.3f}")
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(cm.to_string())
