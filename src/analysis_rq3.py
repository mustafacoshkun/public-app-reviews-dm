"""RQ3: kamu kurumlarının yorumlara yanıt davranışı (oran, süre) ve olumsuz/uzun yorumlara yanıt olasılığı. LLM gerektirmeyen kısım.

Girdi : data/raw/reviews.sqlite (puan, yorum uzunluğu, tarihler, yanıt metni/tarihi), apps (düzey, sektör)
Çıktı : results/rq3/*.csv (yalnızca toplu sayılar; uygulamalar kodla: A01...)
Kesitsel veri: yanıtın puan/memnuniyet üzerindeki NEDENSEL etkisi iddia edilmez (Hassan vd. 2018 uyarısı).
Kullanım: .venv/bin/python src/analysis_rq3.py
"""
import csv
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import warnings

import statsmodels.formula.api as smf
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from wayback_pilot import RAW, ROOT

out = ROOT / "results/rq3"
out.mkdir(parents=True, exist_ok=True)
c = sqlite3.connect(ROOT / "data/raw/reviews.sqlite")
df = pd.read_sql("select r.review_id, r.app_id, a.level, a.sector, r.score, length(r.content) as n_chars, "
                 "r.review_at, r.replied_at, (r.reply_content is not null and r.reply_content != '') as replied "
                 "from reviews r join apps a using(app_id)", c)
code = {r[1]: r[0] for r in csv.reader(open(RAW / "app_index.csv")) if r[0] != "code"}
df["app"] = df.app_id.map(code)
df["review_at"] = pd.to_datetime(df.review_at, utc=True)
df["replied_at"] = pd.to_datetime(df.replied_at, utc=True)
df["year"] = df.review_at.dt.year
df["replied"] = df.replied.astype(int)
df["low"] = (df.score <= 2).astype(int)
df["loglen"] = np.log1p(df.n_chars.fillna(0))
df["len_q"] = pd.qcut(df.n_chars.fillna(0), 4, labels=["Q1_short", "Q2", "Q3", "Q4_long"], duplicates="drop")

rows = []
for name, key in (("level", "level"), ("level_sector", ["level", "sector"]), ("score", "score"), ("length_quartile", "len_q"),
                  ("year", "year"), ("level_score", ["level", "score"])):
    g = df.groupby(key, observed=True).agg(n=("replied", "size"), replied=("replied", "sum")).reset_index()
    g["reply_rate"] = g.replied / g.n
    g.insert(0, "by", name)
    rows.append(g.astype(str).assign(**{}) if False else g)
pd.concat(rows, ignore_index=True).to_csv(out / "reply_rates.csv", index=False)

m = df[df.replied == 1].copy()
m["delay_days"] = (m.replied_at - m.review_at).dt.total_seconds() / 86400
m["updated_after_reply"] = (m.review_at > m.replied_at)
d = m.groupby("level").agg(n_replies=("replied", "size"), median_days=("delay_days", "median"),
                           p25=("delay_days", lambda s: s.quantile(.25)), p75=("delay_days", lambda s: s.quantile(.75)),
                           p90=("delay_days", lambda s: s.quantile(.90)),
                           share_review_dated_after_reply=("updated_after_reply", "mean"),
                           share_same_day=("delay_days", lambda s: (s < 1).mean())).reset_index()
d.to_csv(out / "reply_delay.csv", index=False)

df["period"] = pd.cut(df.year, [0, 2019, 2021, 2023, 9999], labels=["le2019", "2020_21", "2022_23", "ge2024"])
SPECS = {"year_fe": "replied ~ low + loglen + C(sector) + C(year)",
         "period": "replied ~ low + loglen + C(sector) + C(period)",
         "app_fe": "replied ~ low + loglen + C(app) + C(period)"}
app_rate = df.groupby("app").replied.mean()
var_apps = set(app_rate[(app_rate > 0) & (app_rate < 1)].index)
excluded = sorted(set(app_rate.index) - var_apps)
print("lojistik dışı (yanıt değişkenliği yok):", excluded, flush=True)
dfl = df[df.app.isin(var_apps)]
res = []
for spec, f in SPECS.items():
    for name, sub in (("all", dfl), ("central", dfl[dfl.level == "central"]), ("local", dfl[dfl.level == "local"])):
        sub = sub.dropna(subset=["n_chars"])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fit = smf.logit(f, sub).fit(disp=0, maxiter=200, cov_type="cluster",
                                        cov_kwds={"groups": pd.factorize(sub.app)[0]})
        warn = "; ".join(sorted({type(x.message).__name__ for x in w if "onvergence" in str(x.message)
                                 or "Convergence" in type(x.message).__name__}))
        for k in ("low", "loglen"):
            ci = fit.conf_int().loc[k]
            res.append({"spec": spec, "sample": name, "term": k, "odds_ratio": float(np.exp(fit.params[k])),
                        "ci_low": float(np.exp(ci[0])), "ci_high": float(np.exp(ci[1])), "p": float(fit.pvalues[k]),
                        "n": int(fit.nobs), "n_apps": sub.app.nunique(),
                        "converged": bool(fit.mle_retvals.get("converged")), "convergence_warning": warn})
pd.DataFrame(res).to_csv(out / "reply_logit.csv", index=False)

# Yıl sabit etkili modelde tam ayrışma denetimi. Bir örneklemde hiçbir yorumu yanıt almamış (ya da bütün yorumları
# yanıt almış) bir yıl varsa o yılın katsayısı sonsuza gider ve model yakınsamaz (Albert ve Anderson 1984).
# Böyle yıllar listelenir ve model onlar çıkarılarak yeniden kurulur. Çıktı: results/rq3/reply_logit_year_separation.csv
sep = []
for name, sub in (("all", dfl), ("central", dfl[dfl.level == "central"]), ("local", dfl[dfl.level == "local"])):
    sub = sub.dropna(subset=["n_chars"])
    yr = sub.groupby("year").replied.agg(n="size", replied="sum")
    bad = yr[(yr.replied == 0) | (yr.replied == yr.n)]
    rec = {"sample": name, "years_without_variation": ";".join(str(int(v)) for v in bad.index),
           "n_reviews_in_those_years": int(bad.n.sum())}
    if len(bad):
        kept = sub[~sub.year.isin(set(bad.index))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.logit(SPECS["year_fe"], kept).fit(disp=0, maxiter=200, cov_type="cluster",
                                                        cov_kwds={"groups": pd.factorize(kept.app)[0]})
        ci = fit.conf_int().loc["low"]
        rec.update({"odds_ratio_low_without_those_years": float(np.exp(fit.params["low"])),
                    "ci_low": float(np.exp(ci[0])), "ci_high": float(np.exp(ci[1])), "n": int(fit.nobs),
                    "converged": bool(fit.mle_retvals.get("converged"))})
    sep.append(rec)
sep = pd.DataFrame(sep)
sep.to_csv(out / "reply_logit_year_separation.csv", index=False)

a = df.groupby(["app", "level", "sector"]).agg(n=("replied", "size"), reply_rate=("replied", "mean"),
                                                mean_rating=("score", "mean"), low_share=("low", "mean")).reset_index()
dl = m.groupby("app").delay_days.median().rename("median_delay_days")
a = a.merge(dl, on="app", how="left")
a.to_csv(out / "app_level.csv", index=False)
cor = []
for x, y in (("reply_rate", "mean_rating"), ("reply_rate", "low_share"), ("median_delay_days", "mean_rating")):
    t = a.dropna(subset=[x, y])
    r, p = spearmanr(t[x], t[y])
    cor.append({"x": x, "y": y, "n_apps": len(t), "spearman": r, "p": p})
pd.DataFrame(cor).to_csv(out / "app_level_correlations.csv", index=False)

pd.set_option("display.width", 160)
print("YANIT ORANI (düzey):\n", pd.read_csv(out / "reply_rates.csv").query("by=='level'").round(3).to_string(index=False))
print("\nPuana göre:\n", pd.read_csv(out / "reply_rates.csv").query("by=='score'")[["score", "n", "reply_rate"]].round(3).to_string(index=False))
print("\nSÜRE:\n", d.round(2).to_string(index=False))
print("\nLOJİSTİK:\n", pd.DataFrame(res).round(3).to_string(index=False))
print("\nYIL AYRIŞMASI:\n", sep.round(3).to_string(index=False))
print("\nUYGULAMA DÜZEYİ:\n", pd.DataFrame(cor).round(3).to_string(index=False))
