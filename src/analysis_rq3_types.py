"""RQ3 (LLM'li kısım): yanıt türü dağılımı; düzey, puan ve uygulama bazında. Girdi: replies_full_gemma31b etiketleri + reviews.sqlite.
Çıktı: results/rq3/types_*.csv (toplu sayılar; uygulamalar kodla). Kesitsel; nedensel iddia yok.
Kullanım: .venv/bin/python src/analysis_rq3_types.py"""
import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from annotate_replies import load_items
from wayback_pilot import RAW, ROOT

out = ROOT / "results/rq3"
items = load_items("full")
txt2id = {x["text"]: x["id"] for x in items}
cnt = {x["text"]: x["n"] for x in items}
typ = {}
for l in (ROOT / "data/processed/annotations/replies_full_gemma31b.jsonl").read_text().splitlines():
    if l.strip():
        r = json.loads(l)
        typ[r["id"]] = r["type"]
c = sqlite3.connect(ROOT / "data/raw/reviews.sqlite")
df = pd.read_sql("select a.level, a.sector, r.app_id, r.score, trim(r.reply_content) t, r.review_at, r.replied_at from reviews r "
                 "join apps a using(app_id) where r.reply_content is not null and trim(r.reply_content) != ''", c)
code = {r[1]: r[0] for r in csv.reader(open(RAW / "app_index.csv")) if r[0] != "code"}
df["app"] = df.app_id.map(code)
df["type"] = df.t.map(lambda t: typ.get(txt2id.get(t)))
df["standard_text"] = df.t.map(lambda t: cnt.get(t, 0) >= 50)
df = df.dropna(subset=["type"])
print("etiketli yanıt:", len(df), "/", len(txt2id), "tekil metin etiketli:", len(typ))

def share(by):
    g = df.groupby(by + ["type"], observed=True).size().unstack(fill_value=0)
    return g.div(g.sum(axis=1), axis=0).assign(n=g.sum(axis=1))
share(["level"]).to_csv(out / "types_by_level.csv")
share(["level", "sector"]).to_csv(out / "types_by_level_sector.csv")
df["score_band"] = pd.cut(df.score, [0, 2, 3, 5], labels=["1-2", "3", "4-5"])
share(["score_band"]).to_csv(out / "types_by_score.csv")
share(["level", "score_band"]).to_csv(out / "types_by_level_score.csv")
df["delay_days"] = (pd.to_datetime(df.replied_at, utc=True) - pd.to_datetime(df.review_at, utc=True)).dt.total_seconds() / 86400
df.groupby("type").delay_days.agg(["size", "median"]).to_csv(out / "types_delay.csv")
chk = pd.crosstab(df.standard_text, df.type, normalize="index")
chk.to_csv(out / "types_vs_standard_text.csv")
a = df.groupby("app").agg(n_replies=("type", "size"), resolve_share=("type", lambda s: (s == "resolve").mean()),
                          template_share=("type", lambda s: (s == "template").mean())).reset_index()
rt = pd.read_csv(out / "app_level.csv")[["app", "level", "mean_rating", "low_share"]]
a = a.merge(rt, on="app")
a.to_csv(out / "types_app_level.csv", index=False)
cor = [{"x": x, "y": y, "n_apps": len(a), "spearman": spearmanr(a[x], a[y])[0], "p": spearmanr(a[x], a[y])[1]}
       for x in ("resolve_share", "template_share") for y in ("mean_rating", "low_share")]
pd.DataFrame(cor).to_csv(out / "types_app_correlations.csv", index=False)
pd.set_option("display.width", 150)
print("\nDÜZEYE GÖRE:\n", pd.read_csv(out / "types_by_level.csv").round(3).to_string(index=False))
print("\nPUANA GÖRE:\n", pd.read_csv(out / "types_by_score.csv").round(3).to_string(index=False))
print("\nSTANDART METİN x TÜR:\n", chk.round(3).to_string())
print("\nUYGULAMA DÜZEYİ:\n", pd.DataFrame(cor).round(3).to_string(index=False))
