"""RQ2: üç kurulumun (EVREN gemma-4-31b, Mac gemma-4-12B, Ubuntu Qwen3.5-4B GPTQ) VLM özelliklerinde uyum
ve VLM metin miktarı tahmininin OCR (EVREN dots-ocr) ile geçerliliği.

Girdi : data/processed/rq2_vlm.jsonl (vllm), rq2_vlm_mlx.jsonl, rq2_vlm_evren.jsonl, rq2_ocr.jsonl
Çıktı : results/rq2/vlm_agreement.csv (özellik x model çifti: Cohen κ / ağırlıklı κ, yüzde uyum; üçlü Fleiss κ)
        results/rq2/vlm_vs_ocr.csv (her modelin text_amount'u ile OCR megapiksel başına karakter: Spearman)
        results/rq2/vlm_distributions.csv (model x özellik x değer sayıları)
Kullanım: .venv/bin/python src/analysis_rq2_agreement.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

sys.path.insert(0, str(Path(__file__).parent))
from wayback_pilot import ROOT

P = ROOT / "data/processed"
MODELS = {"evren_gemma31b": P / "rq2_vlm_evren.jsonl", "mac_gemma12b": P / "rq2_vlm_mlx.jsonl",
          "ubuntu_qwen4b": P / "rq2_vlm.jsonl"}
ORDINAL = {"design_style": ["modern", "mixed", "dated"], "perceived_complexity": [1, 2, 3, 4, 5],
           "text_amount": ["low", "medium", "high"]}
NOMINAL = {"screen_type": ["login", "home", "list", "form", "detail", "payment", "settings", "other"]}


def cohen_kappa_score(a, b, weights=None, labels=None):
    """Cohen κ; weights='quadratic' ile ağırlıklı (sıralı özellikler)."""
    k = len(labels)
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    i, j = np.indices((k, k))
    w = ((i - j) / (k - 1)) ** 2 if weights == "quadratic" else (i != j).astype(float)
    return 1 - (w * o).sum() / (w * e).sum()


def load(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line:
            r = json.loads(line)
            if "result" in r:
                rows[r["file"]] = r["result"]
    out = {}
    for f, res in rows.items():
        rec = {}
        for k, cats in {**ORDINAL, **NOMINAL}.items():
            v = res.get(k)
            if k == "perceived_complexity":
                try:
                    v = int(v)
                except (TypeError, ValueError):
                    v = None
            rec[k] = v if v in cats else None
        out[f] = rec
    return pd.DataFrame.from_dict(out, orient="index")


def main():
    out = ROOT / "results/rq2"
    d = {m: load(p) for m, p in MODELS.items()}
    files = sorted(set.intersection(*[set(x.index) for x in d.values()]))
    print({m: len(x) for m, x in d.items()}, "ortak", len(files))

    dist = []
    for m, x in d.items():
        for k in {**ORDINAL, **NOMINAL}:
            vc = x.loc[files, k].value_counts(dropna=False)
            for v, n in vc.items():
                dist.append({"model": m, "feature": k, "value": v, "n": int(n)})
    pd.DataFrame(dist).to_csv(out / "vlm_distributions.csv", index=False)

    rows = []
    for k, cats in {**ORDINAL, **NOMINAL}.items():
        weights = "quadratic" if k in ORDINAL else None
        code = {c: i for i, c in enumerate(cats)}
        for a, b in itertools.combinations(MODELS, 2):
            s = pd.DataFrame({"a": d[a].loc[files, k], "b": d[b].loc[files, k]}).dropna()
            ya, yb = s.a.map(code), s.b.map(code)
            rows.append({"feature": k, "pair": f"{a} vs {b}", "n": len(s), "pct_agree": float((ya == yb).mean()),
                         "kappa": float(cohen_kappa_score(ya, yb, weights=weights, labels=list(range(len(cats))))),
                         "kappa_type": "weighted_quadratic" if weights else "cohen"})
        s = pd.DataFrame({m: d[m].loc[files, k] for m in MODELS}).dropna()
        tab, _ = aggregate_raters(s.apply(lambda c: c.map(code)).values)
        rows.append({"feature": k, "pair": "all three (Fleiss)", "n": len(s),
                     "pct_agree": float((s.nunique(axis=1) == 1).mean()), "kappa": float(fleiss_kappa(tab)),
                     "kappa_type": "fleiss_unweighted"})
    ag = pd.DataFrame(rows)
    ag.to_csv(out / "vlm_agreement.csv", index=False)
    print(ag.round(3).to_string(index=False))

    ocr = {}
    for line in (P / "rq2_ocr.jsonl").read_text().splitlines():
        if line:
            r = json.loads(line)
            if "text" in r:
                ocr[r["file"]] = r["chars_per_mpx"]
    val = []
    ta = {c: i for i, c in enumerate(ORDINAL["text_amount"])}
    for m, x in d.items():
        s = pd.DataFrame({"ta": x.text_amount.map(ta), "ocr": pd.Series(ocr)}).dropna()
        rho, p = spearmanr(s.ta, s.ocr)
        val.append({"model": m, "n": len(s), "spearman_text_amount_vs_ocr_chars_per_mpx": rho, "p": p,
                    **{f"median_ocr_{c}": s.ocr[s.ta == i].median() for c, i in ta.items()}})
    val = pd.DataFrame(val)
    val.to_csv(out / "vlm_vs_ocr.csv", index=False)
    print(val.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
