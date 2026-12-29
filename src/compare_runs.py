"""Etiketleme calismalarini (run) ortak yorumlar uzerinde karsilastirir.

Girdi : data/processed/annotations/<run>.jsonl (review_id = tekil metin kimligi)
Cikti : results/<out>/validity.csv   (her run icin denenen / gecerli / gecersiz sayisi)
        results/<out>/agreement.csv  (run ciftleri icin ortak yorum sayisi, hucre duzeyi Cohen kappa + bootstrap GA)
        results/<out>/fleiss.csv     (tum run'larin ortak yorumlari icin Fleiss kappa)
Yalnizca toplu sayilar yazilir; yorum metni yok.

Gecersiz cikti (sema ihlali) olan yorumlar karsilastirmadan cikarilir; gecerli cikti orani ayri raporlanir.

Kullanim:
  .venv/bin/python src/compare_runs.py --out local20k_agreement --attempted 20000 \
      --runs full_gemma31b_detailed local20k_qwen35_4b_gptq local20k_gemma12b_mlx8
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_pilot import (CATEGORIES, bootstrap_kappa, cells, cohen_kappa,
                            fleiss_kappa, flat_cells, load_run)

ROOT = Path(__file__).resolve().parents[1]


def count_records(run):
    n = ok = 0
    for line in (ROOT / f"data/processed/annotations/{run}.jsonl").read_text().splitlines():
        if line:
            n += 1
            ok += "result" in json.loads(line)
    return n, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--attempted", type=int, default=None,
                    help="denenen yorum sayisi (gecerlilik orani paydasi); verilmezse kayit sayisi")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    out = ROOT / "results" / args.out
    out.mkdir(parents=True, exist_ok=True)
    labs = {r: load_run(r) for r in args.runs}

    rows = []
    for r in args.runs:
        n, ok = count_records(r)
        rows.append({"run": r, "records": n, "valid": len(labs[r]), "invalid": n - len(labs[r]),
                     "valid_rate_of_records": len(labs[r]) / n if n else None})
    pd.DataFrame(rows).to_csv(out / "validity.csv", index=False)

    agr = []
    for a, b in combinations(args.runs, 2):
        ids = sorted(set(labs[a]) & set(labs[b]))
        if not ids:
            continue
        k = cohen_kappa(flat_cells(ids, labs[a]), flat_cells(ids, labs[b]))
        lo, hi = bootstrap_kappa(ids, labs[a], labs[b], n=args.boot)
        same = sum(cells(labs[a][i])[c] == cells(labs[b][i])[c] for i in ids for c in CATEGORIES)
        agr.append({"run_a": a, "run_b": b, "n_common": len(ids), "kappa_cells": k,
                    "ci_low": lo, "ci_high": hi, "raw_agreement": same / (len(ids) * len(CATEGORIES))})
    pd.DataFrame(agr).to_csv(out / "agreement.csv", index=False)

    common = sorted(set.intersection(*[set(v) for v in labs.values()]))
    fl = [{"runs": "+".join(args.runs), "n_common": len(common),
           "fleiss_kappa": fleiss_kappa([[cells(labs[r][i])[c] for r in args.runs]
                                         for i in common for c in CATEGORIES]) if common else None}]
    pd.DataFrame(fl).to_csv(out / "fleiss.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(agr).round(3).to_string(index=False))
    print(pd.DataFrame(fl).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
