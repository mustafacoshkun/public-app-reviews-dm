"""Üç kurulumun hız ve token karşılaştırması (yöntemsel katkı). Girdi: data/raw/llm_calls.sqlite, annotations/*.jsonl.

Etkin süre: ardışık çağrılar arasındaki 10 dakikadan uzun boşluklar (kota beklemesi, kesinti, yeniden başlatma) çıkarılır.
Çıktı: results/cost/setup_speed.csv
Kullanım: .venv/bin/python src/analysis_cost.py
"""
import json
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"cloud_api": "full_gemma31b_detailed", "on_premise_gpu": "local20k_qwen35_4b_gptq",
        "edge_device": "local20k_gemma12b_mlx8"}
GAP = pd.Timedelta(minutes=10)


def main():
    out = ROOT / "results/cost"
    out.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(ROOT / "data/raw/llm_calls.sqlite")
    rows = []
    for setting, run in RUNS.items():
        q = pd.read_sql("select ts_utc, endpoint, model_requested, status, latency_s, prompt_tokens, completion_tokens "
                        "from llm_calls where tag like ?", c, params=(run + "/%",))
        if q.empty:
            q = pd.read_sql("select ts_utc, endpoint, model_requested, status, latency_s, prompt_tokens, completion_tokens "
                            "from llm_calls where tag = ?", c, params=(run,))
        ts = pd.to_datetime(q.ts_utc).sort_values()
        d = ts.diff().fillna(pd.Timedelta(0))
        active_h = d[d <= GAP].sum().total_seconds() / 3600
        ann = [json.loads(x) for x in (ROOT / f"data/processed/annotations/{run}.jsonl").read_text().splitlines() if x]
        n_texts = len({a["review_id"] for a in ann})
        n_valid = len({a["review_id"] for a in ann if "result" in a})
        rows.append({"setting": setting, "endpoint": q.endpoint.iloc[0], "model": q.model_requested.iloc[0],
                     "n_texts": n_texts, "n_valid": n_valid, "valid_share": n_valid / n_texts,
                     "n_requests": len(q), "texts_per_request": n_texts / (q.status == 200).sum(),
                     "mean_latency_s_per_request": q.latency_s.mean(),
                     "prompt_tokens_per_text": q.prompt_tokens.sum() / n_texts,
                     "completion_tokens_per_text": q.completion_tokens.sum() / n_texts,
                     "active_hours": active_h, "texts_per_active_hour": n_texts / active_h if active_h else None,
                     "wall_days_total": (ts.max() - ts.min()).total_seconds() / 86400})
    r = pd.DataFrame(rows)
    r.to_csv(out / "setup_speed.csv", index=False)
    print(r.round(3).T.to_string())


if __name__ == "__main__":
    main()
