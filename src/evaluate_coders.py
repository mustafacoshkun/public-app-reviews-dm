"""İki insan kodlayıcı ve model arasındaki uyum (aynı yorum kümesi üzerinde).

Girdi : gold/labels/<a>.jsonl, gold/labels/<b>.jsonl (insanlar), data/processed/annotations/<run>.jsonl (model)
Çıktı : results/<out>/pairs.csv        — her çift için genel ölçütler (kappa + bootstrap GA, F1, tam eşleşme)
        results/<out>/per_category.csv — her çift × kategori: varlık kappası, hücre kappası, F1, n
        results/<out>/flags.csv        — her çift × işaret: kappa, F1, n
        results/<out>/fleiss.csv       — üç değerlendirici arası Fleiss kappa (hücre ve kategori bazında)
Yalnızca toplu sayılar yazılır; metin yok. Çiftlerde ilk öğe başvuru (F1'de "gold") kabul edilir.

Kullanım:
  .venv/bin/python src/evaluate_coders.py --a gold02 --b gold02_c2 --run gold02_gemma31b_detailed --out gold02_coders
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_prompt import CATEGORIES, FLAGS
from evaluate_pilot import (ROOT, bootstrap_kappa, cells, cohen_kappa, evaluate,
                            fleiss_kappa, flat_cells, load_gold, load_run, prf)

MULTI_FLAGS = ["government_attitude", "uninstall_type"]


def flag_value(lab, f):
    v = lab.get(f)
    return (v if v is not None else "null") if f in MULTI_FLAGS else bool(v)


def pair_rows(name_a, A, name_b, B, ids):
    s, cat_rows = evaluate(ids, A, B)
    lo, hi = s["kappa_ci_low"], s["kappa_ci_high"]
    summary = {"pair": f"{name_a} vs {name_b}", "n": len(ids), "kappa_cells": s["kappa_cells"],
               "kappa_ci_low": lo, "kappa_ci_high": hi, "micro_f1": s["detect_micro_f1"],
               "macro_f1": s["detect_macro_f1"], "sentiment_acc": s["sentiment_acc_on_matched"],
               "strict_pair_f1": s["strict_pair_micro_f1"], "exact_match": s["exact_match"]}
    per_cat = []
    for r in cat_rows:
        c = r["category"]
        if c == "irrelevant":
            pa = [cells(A[i])[c] for i in ids]
            pb = [cells(B[i])[c] for i in ids]
            kv = kp = cohen_kappa(pa, pb)
        else:
            va = [cells(A[i])[c] for i in ids]
            vb = [cells(B[i])[c] for i in ids]
            kv = cohen_kappa(va, vb)
            kp = cohen_kappa([v != "none" for v in va], [v != "none" for v in vb])
        per_cat.append({"pair": summary["pair"], "category": c, "n_a": r["gold_n"], "n_b": r["pred_n"],
                        "kappa_presence": kp, "kappa_cell": kv, "f1": r["f1"],
                        "sentiment_acc": r["sentiment_acc"]})
    flags = []
    for f in FLAGS + MULTI_FLAGS:
        va = [flag_value(A[i], f) for i in ids]
        vb = [flag_value(B[i], f) for i in ids]
        pa = [v not in (False, "null") for v in va]
        pb = [v not in (False, "null") for v in vb]
        tp = sum(x and y for x, y in zip(pa, pb))
        flags.append({"pair": summary["pair"], "flag": f, "n_a": sum(pa), "n_b": sum(pb),
                      "kappa": cohen_kappa(va, vb), "f1": prf(tp, sum(pb) - tp, sum(pa) - tp)[2]})
    return summary, per_cat, flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="birinci insan kodlayıcı (gold/labels/<a>.jsonl)")
    ap.add_argument("--b", required=True, help="ikinci insan kodlayıcı")
    ap.add_argument("--run", required=True, help="model çalıştırması")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raters = {"author": load_gold(args.a), "coder2": load_gold(args.b), "model": load_run(args.run)}
    ids = sorted(set.intersection(*[set(v) for v in raters.values()]))
    print(f"ortak yorum: {len(ids)} | " + ", ".join(f"{k} {len(v)}" for k, v in raters.items()))

    summ, cats, flags = [], [], []
    for a, b in [("author", "coder2"), ("author", "model"), ("coder2", "model")]:
        s, c, f = pair_rows(a, raters[a], b, raters[b], ids)
        summ.append(s)
        cats += c
        flags += f

    R = list(raters.values())
    fl = [{"scope": "all_cells",
           "fleiss": fleiss_kappa([[cells(r[i])[c] for r in R] for i in ids for c in CATEGORIES])}]
    for c in CATEGORIES:
        fl.append({"scope": c, "fleiss": fleiss_kappa([[cells(r[i])[c] != "none" for r in R] for i in ids])})

    out = ROOT / "results" / args.out
    out.mkdir(parents=True, exist_ok=True)
    S, C, F, L = map(pd.DataFrame, (summ, cats, flags, fl))
    S.to_csv(out / "pairs.csv", index=False)
    C.to_csv(out / "per_category.csv", index=False)
    F.to_csv(out / "flags.csv", index=False)
    L.to_csv(out / "fleiss.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print("\n== Genel ==\n", S.to_string(index=False))
    print("\n== Kategori: varlık kappası (n_a/n_b) ==")
    print(C.pivot(index="category", columns="pair", values="kappa_presence").to_string())
    print(C.pivot(index="category", columns="pair", values="n_b").to_string())
    print("\n== İşaretler: kappa ==")
    print(F.pivot(index="flag", columns="pair", values="kappa").to_string())
    print(F.pivot(index="flag", columns="pair", values="n_b").to_string())
    print("\n== Fleiss (3 değerlendirici) ==\n", L.to_string(index=False))


if __name__ == "__main__":
    main()
