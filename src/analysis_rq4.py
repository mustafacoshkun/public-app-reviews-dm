"""RQ4: sürüm güncellemeleri etrafında olay çalışması ve günlük olumsuz yorum patlamaları.

Girdi : data/raw/reviews.sqlite (score, app_version, review_at; apps: level, sector)
        data/processed/annotations/full_gemma31b_detailed.jsonl + data/processed/full/unique_map.jsonl (RQ1 etiketleri)
Çıktı : results/rq4/ (yalnız toplu sonuçlar); gold/samples/rq4_burst_check.csv (elle doğrulama örneklemi, git dışı)

Kararlar (literatür: literature/index.csv, RQ4 satırları):
- Sürüm tarihi = o sürümle yazılmış ilk yorumun tarihi; yorumlar sürüm alanından sürüme ayrılır (Gao vd. 2018).
  Gürültüyü azaltmak için en az MIN_VERSION_REVIEWS yorum almış sürümler olay sayılır.
- Pencere: sürümden önce ve sonra 21 gün; hedef sürüm önceki ve sonraki sürümden en az 21 gün uzak (Martin vd. 2016,
  "at least 3 weeks"). Her pencerede en az MIN_WINDOW_REVIEWS yorum.
- Ana/alt sürüm: sürüm dizgesinin ilk sayısal bileşeni önceki sürüme göre değiştiyse ana sürüm.
- Plasebo (ortalamaya dönüş kontrolü): sürüm tarihlerinden >=21 gün uzak rastgele sahte tarihlerle aynı olay çalışması;
  gerçek - plasebo farkı uygulama kümeli bootstrap ile.
- Sürüm öncesi düşüş denetimi (dip_check): rastgele plasebo tarihleri genel eğilimi dışlar, kötü bir dönemin ardından
  gelen düzelmeyi (ortalamaya dönüş) dışlamaz. Bu yüzden her olay için bir önceki pencere (42-22 gün önce) eklenir;
  (1) sürümden önceki 21 günün ondan önceki 21 güne göre değişimi (düşüş) gerçek ve plasebo tarihlerinde karşılaştırılır,
  (2) plasebo tarihlerinde değişimin düşüşe doğrusal regresyonu kurulur ve gerçek sürümlerdeki değişimin bu beklentiyi
  ne kadar aştığı hesaplanır, (3) sonraki 21 gün doğrudan önceki pencereyle karşılaştırılır. Güven aralıkları uygulama
  kümeli bootstrap ile. Çıktı: results/rq4/event_dip_check.csv
- Patlama: uygulamanın günlük olumsuz (1-2 yıldız) yorum sayısında merkezli kayan Hampel belirleyicisi (Hampel 1974;
  Pearson vd. 2016), yarım pencere K=14 gün, sağlam z = 0.6745 (x - medyan) / MAD; eşik 3 (Leys vd. 2013: "çok tutucu");
  duyarlılık 2,5 ve 3,5. Tanım A yalnız sayı; tanım B ayrıca o günün olumsuz payı kayan medyanın üstünde. MAD=0 olan seyrek serilerde MAD alt sınırı 1; patlama günü en az MIN_BURST_COUNT olumsuz yorum.
- Geriye bakan pencere denetimi (trailing_check): merkezli pencere günün sonrasındaki K günü de kullanır; kurum o gün
  bu bilgiye sahip olmaz. Aynı kural yalnızca önceki 2K güne bakacak biçimde yeniden kurulur ve merkezli kuralın
  bulduğu patlama günlerinin ne kadarını bulduğu sayılır. Çıktı: results/rq4/burst_trailing_check.csv
Kullanım: .venv/bin/python src/analysis_rq4.py
"""
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from build_prompt import CATEGORIES
from wayback_pilot import RAW as WB

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
RUN = "full_gemma31b_detailed"
WINDOW = 21
MIN_VERSION_REVIEWS = 30
MIN_WINDOW_REVIEWS = 30
HAMPEL_K = 14
Z_MAIN, Z_SENS = 3.0, (2.5, 3.5)
MIN_BURST_COUNT = 5
NEAR_RELEASE_DAYS = 3
SEED = 42


def load():
    c = sqlite3.connect(RAW / "reviews.sqlite")
    df = pd.read_sql("select r.review_id, r.app_id, a.level, a.sector, r.score, r.app_version, r.review_at, r.content "
                     "from reviews r join apps a using(app_id)", c)
    code = {r[1]: r[0] for r in csv.reader(open(WB / "app_index.csv")) if r[0] != "code"}
    df["app"] = df.app_id.map(code)
    df["date"] = pd.to_datetime(df.review_at, utc=True).dt.tz_convert("Europe/Istanbul").dt.normalize().dt.tz_localize(None)
    df["neg"] = (df.score <= 2).astype(int)

    uid_of = {}
    for line in (ROOT / "data/processed/full/unique_map.jsonl").read_text().splitlines():
        r = json.loads(line)
        for rid in r["review_ids"]:
            uid_of[rid] = r["uid"]
    labels = {}
    for line in (ROOT / f"data/processed/annotations/{RUN}.jsonl").read_text().splitlines():
        if line:
            r = json.loads(line)
            if "result" in r:
                labels[r["review_id"]] = {x["category"]: x["sentiment"] for x in r["result"].get("labels", [])}
    cats = df.review_id.map(lambda rid: labels.get(uid_of.get(rid)))
    df["labelled"] = cats.notna()
    for k in CATEGORIES:
        s = cats.map(lambda d: d.get(k) if isinstance(d, dict) else None)
        df[f"m_{k}"] = s.notna().astype(int)
        df[f"n_{k}"] = (s == "negative").astype(int)
    return df


def major_of(v):
    m = re.match(r"\s*v?(\d+)", str(v))
    return int(m.group(1)) if m else None


def releases(df):
    v = df[df.app_version.notna() & (df.app_version != "")]
    g = v.groupby(["app", "app_version"]).agg(first=("date", "min"), n=("review_id", "size")).reset_index()
    g = g[g.n >= MIN_VERSION_REVIEWS].sort_values(["app", "first"])
    g["major"] = g.app_version.map(major_of)
    g["prev_major"] = g.groupby("app").major.shift()
    g["kind"] = np.where(g.prev_major.isna(), "first", np.where(g.major != g.prev_major, "major", "minor"))
    g["gap_prev"] = (g["first"] - g.groupby("app")["first"].shift()).dt.days
    g["gap_next"] = (g.groupby("app")["first"].shift(-1) - g["first"]).dt.days
    g["isolated"] = (g.gap_prev >= WINDOW) & (g.gap_next.isna() | (g.gap_next >= WINDOW))
    return g


def placebo_dates(df, rel, per_release=5):
    """Ortalamaya dönüş kontrolü: her uygulamada gerçek sürüm sayısının per_release katı kadar rastgele sahte tarih;
    tüm sürüm tarihlerinden (>= MIN_VERSION_REVIEWS) en az WINDOW gün uzak, veri aralığının içinde."""
    rng = np.random.default_rng(SEED)
    real = rel[rel.isolated & (rel.kind != "first")].groupby("app").size()
    rows = []
    for a, n in real.items():
        d = df[df.app == a].date
        lo, hi = d.min() + pd.Timedelta(days=WINDOW), d.max() - pd.Timedelta(days=WINDOW)
        cand = pd.date_range(lo, hi, freq="D")
        rd = rel[rel.app == a]["first"].values.astype("datetime64[D]")
        far = np.array([np.abs((rd - np.datetime64(c, "D")).astype(int)).min() >= WINDOW for c in cand])
        cand = cand[far]
        if len(cand):
            for c in rng.choice(cand, min(len(cand), n * per_release), replace=False):
                rows.append({"app": a, "app_version": "placebo", "first": pd.Timestamp(c), "kind": "placebo",
                             "isolated": True})
    return pd.DataFrame(rows)


def event_study(df, rel):
    rows = []
    by_app = {a: d.set_index("date").sort_index() for a, d in df.groupby("app")}
    meta = df.groupby("app")[["level", "sector"]].first()
    for r in rel[rel.isolated & (rel.kind != "first")].itertuples():
        d = by_app[r.app]
        pre = d.loc[r.first - pd.Timedelta(days=WINDOW): r.first - pd.Timedelta(days=1)]
        post = d.loc[r.first: r.first + pd.Timedelta(days=WINDOW - 1)]
        if len(pre) < MIN_WINDOW_REVIEWS or len(post) < MIN_WINDOW_REVIEWS:
            continue
        rec = {"app": r.app, "level": meta["level"][r.app], "sector": meta["sector"][r.app], "version": r.app_version,
               "kind": r.kind, "release_date": r.first.date(), "n_pre": len(pre), "n_post": len(post),
               "d_mean_rating": post.score.mean() - pre.score.mean(), "d_neg_share": post.neg.mean() - pre.neg.mean()}
        for k in CATEGORIES:
            mp, mq = pre[f"m_{k}"].sum(), post[f"m_{k}"].sum()
            rec[f"d_neg_{k}"] = (post[f"n_{k}"].sum() / mq - pre[f"n_{k}"].sum() / mp) if mp >= 10 and mq >= 10 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def add_earlier_window(df, ev):
    """Her olaya bir önceki pencereyi (olaydan 2*WINDOW ile WINDOW+1 gün önce) ekler: düşüş = önceki 21 gün eksi ondan
    önceki 21 gün; uzun fark = sonraki 21 gün eksi o önceki pencere. Önceki pencerede en az MIN_WINDOW_REVIEWS yorum."""
    by_app = {a: d.set_index("date").sort_index() for a, d in df.groupby("app")}
    w, day = pd.Timedelta(days=WINDOW), pd.Timedelta(days=1)
    rows = []
    for r in ev.itertuples():
        d, t = by_app[r.app], pd.Timestamp(r.release_date)
        early = d.loc[t - 2 * w: t - w - day]
        if len(early) < MIN_WINDOW_REVIEWS:
            rows.append((np.nan,) * 4)
            continue
        pre, post = d.loc[t - w: t - day], d.loc[t: t + w - day]
        rows.append((pre.score.mean() - early.score.mean(), pre.neg.mean() - early.neg.mean(),
                     post.score.mean() - early.score.mean(), post.neg.mean() - early.neg.mean()))
    out = ev.copy()
    out[["dip_mean_rating", "dip_neg_share", "long_mean_rating", "long_neg_share"]] = rows
    return out.dropna(subset=["dip_mean_rating"])


def dip_check(df, ev, pl, B=2000):
    """Sürüm öncesi düşüş ve ortalamaya dönüş denetimi (bkz. dosya başındaki kararlar)."""
    e, q = add_earlier_window(df, ev), add_earlier_window(df, pl)
    ge, gq = dict(tuple(e.groupby("app"))), dict(tuple(q.groupby("app")))
    apps = e.app.unique()

    def boot(f):
        rng = np.random.default_rng(SEED)
        bs = []
        for _ in range(B):
            smp = rng.choice(apps, len(apps))
            bs.append(f(pd.concat([ge[a] for a in smp]), pd.concat([gq[a] for a in smp if a in gq])))
        return f(e, q), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    recs = []
    for o in ("mean_rating", "neg_share"):
        dip, chg, lng = f"dip_{o}", f"d_{o}", f"long_{o}"
        slope = np.polyfit(q[dip], q[chg], 1)[0]
        measures = [
            ("pre_release_dip", lambda x, y: x[dip].mean() - y[dip].mean(), e[dip].mean(), q[dip].mean()),
            ("excess_dip_adjusted", lambda x, y: (x[chg] - np.polyval(np.polyfit(y[dip], y[chg], 1), x[dip])).mean(),
             e[chg].mean(), q[chg].mean()),
            ("excess_vs_earlier_window", lambda x, y: x[lng].mean() - y[lng].mean(), e[lng].mean(), q[lng].mean()),
        ]
        for name, f, real, plac in measures:
            est, lo, hi = boot(f)
            recs.append({"outcome": o, "measure": name, "estimate": est, "ci_low": lo, "ci_high": hi,
                         "real_mean": real, "placebo_mean": plac, "placebo_slope": slope, "n_real": len(e),
                         "n_apps": e.app.nunique(), "n_placebo": len(q)})
    return pd.DataFrame(recs)


def cluster_boot_mean(x, groups, B=2000):
    rng = np.random.default_rng(SEED)
    d = pd.DataFrame({"x": x, "g": groups}).dropna()
    if d.empty:
        return np.nan, np.nan
    gs = d.g.unique()
    parts = {g: d.x[d.g == g].values for g in gs}
    est = [np.concatenate([parts[g] for g in rng.choice(gs, len(gs))]).mean() for _ in range(B)]
    return np.percentile(est, 2.5), np.percentile(est, 97.5)


def summarize_events(ev):
    outs = ["d_mean_rating", "d_neg_share"] + [f"d_neg_{k}" for k in CATEGORIES]
    recs = []
    for (lv, kd), sub in [(("all", "all"), ev)] + list(ev.groupby(["level", "kind"])) + \
            [((lv, "all"), s) for lv, s in ev.groupby("level")] + [(("all", kd), s) for kd, s in ev.groupby("kind")]:
        for o in outs:
            x = sub[o].dropna()
            if len(x) < 5:
                continue
            lo, hi = cluster_boot_mean(sub[o], sub.app)
            p = wilcoxon(x).pvalue if (x != 0).any() else np.nan
            recs.append({"level": lv, "kind": kd, "outcome": o, "n_releases": len(x), "n_apps": sub.app[x.index].nunique(),
                         "mean_change": x.mean(), "median_change": x.median(), "ci_low_cluster_boot": lo,
                         "ci_high_cluster_boot": hi, "wilcoxon_p": p, "share_worse": (x > 0).mean() if o != "d_mean_rating"
                         else (x < 0).mean()})
    return pd.DataFrame(recs)


def bursts(df, rel):
    daily = df.groupby(["app", "date"]).agg(n=("review_id", "size"), neg=("neg", "sum")).reset_index()
    out = []
    for a, d in daily.groupby("app"):
        s = d.set_index("date").neg.asfreq("D", fill_value=0)
        w = 2 * HAMPEL_K + 1
        med = s.rolling(w, center=True, min_periods=HAMPEL_K + 1).median()
        mad = (s - med).abs().rolling(w, center=True, min_periods=HAMPEL_K + 1).median().clip(lower=1)
        z = 0.6745 * (s - med) / mad
        tot = d.set_index("date").n.asfreq("D", fill_value=0)
        share = (s / tot.replace(0, np.nan))
        share_med = share.rolling(w, center=True, min_periods=HAMPEL_K + 1).median()
        out.append(pd.DataFrame({"app": a, "date": s.index, "neg": s.values, "n": tot.values, "median": med.values,
                                 "z": z.values, "share_above": (share > share_med).values}))
    b = pd.concat(out, ignore_index=True)
    rd = rel.groupby("app")["first"].apply(lambda x: np.array(x.values, dtype="datetime64[D]")).to_dict()
    b["near_release"] = [bool(len(rd.get(a, [])) and (np.abs((rd[a] - np.datetime64(dt, "D")).astype(int))
                                                        <= NEAR_RELEASE_DAYS).any()) for a, dt in zip(b.app, b.date)]
    return b


def trailing_check(df, rel):
    """Merkezli kuralın bulduğu patlama günleri, yalnızca önceki 2K güne bakan kuralla da bulunuyor mu (bkz. kararlar)."""
    b = bursts(df, rel)
    daily = df.groupby(["app", "date"]).agg(n=("review_id", "size"), neg=("neg", "sum")).reset_index()
    w, out = 2 * HAMPEL_K, []
    for a, d in daily.groupby("app"):
        s = d.set_index("date").neg.asfreq("D", fill_value=0)
        g = s.shift(1)                                   # o gün ve sonrası pencereye girmez
        med = g.rolling(w, min_periods=HAMPEL_K + 1).median()
        mad = (g - med).abs().rolling(w, min_periods=HAMPEL_K + 1).median().clip(lower=1)
        tot = d.set_index("date").n.asfreq("D", fill_value=0)
        share = s / tot.replace(0, np.nan)
        share_med = share.shift(1).rolling(w, min_periods=HAMPEL_K + 1).median()
        out.append(pd.DataFrame({"app": a, "date": s.index, "z_t": (0.6745 * (s - med) / mad).values,
                                 "share_above_t": (share > share_med).values}))
    m = b.merge(pd.concat(out, ignore_index=True), on=["app", "date"])
    recs = []
    for defn, zt in [(dn, z) for dn in ("A_count", "B_count_share") for z in (Z_MAIN,) + Z_SENS]:
        c = (m.z > zt) & (m.neg >= MIN_BURST_COUNT) & (m.share_above if defn == "B_count_share" else True)
        t = (m.z_t > zt) & (m.neg >= MIN_BURST_COUNT) & (m.share_above_t if defn == "B_count_share" else True)
        recs.append({"definition": defn, "z_threshold": zt, "n_centered": int(c.sum()), "n_trailing": int(t.sum()),
                     "n_both": int((c & t).sum()), "share_centered_found": (c & t).sum() / c.sum(),
                     "share_near_release_trailing": m.near_release[t].mean(),
                     "share_near_release_centered": m.near_release[c].mean()})
    return pd.DataFrame(recs)


def main():
    out = ROOT / "results/rq4"
    out.mkdir(parents=True, exist_ok=True)
    df = load()
    print(len(df), "yorum; etiketli", df.labelled.mean().round(4), flush=True)

    rel = releases(df)
    rel_s = rel.assign(level=rel.app.map(df.groupby("app")["level"].first())).groupby(["level", "kind"]).agg(
        n_versions=("app_version", "size"), n_isolated=("isolated", "sum")).reset_index()
    rel_s.to_csv(out / "release_counts.csv", index=False)
    ev = event_study(df, rel)
    ev.drop(columns=["version"]).to_csv(out / "event_release_level.csv", index=False)
    es = summarize_events(ev)
    es.to_csv(out / "event_summary.csv", index=False)
    pl = event_study(df, placebo_dates(df, rel))
    ps = summarize_events(pl)
    ps.to_csv(out / "event_summary_placebo.csv", index=False)
    rng = np.random.default_rng(SEED)
    exc = []
    for lv in ("all", "central", "local"):
        e = ev if lv == "all" else ev[ev.level == lv]
        q = pl if lv == "all" else pl[pl.level == lv]
        apps = e.app.unique()
        for o in ["d_mean_rating", "d_neg_share"] + [f"d_neg_{k}" for k in CATEGORIES]:
            diff = e[o].mean() - q[o].mean()
            ge, gq = dict(tuple(e.groupby("app")[o])), dict(tuple(q.groupby("app")[o]))
            bs = []
            for _ in range(2000):
                smp = rng.choice(apps, len(apps))
                xe = pd.concat([ge[a] for a in smp]).mean()
                xq = pd.concat([gq[a] for a in smp if a in gq]).mean()
                bs.append(xe - xq)
            exc.append({"level": lv, "outcome": o, "real_mean": e[o].mean(), "placebo_mean": q[o].mean(),
                        "excess": diff, "ci_low": np.nanpercentile(bs, 2.5), "ci_high": np.nanpercentile(bs, 97.5),
                        "n_real": int(e[o].notna().sum()), "n_placebo": int(q[o].notna().sum())})
    exc = pd.DataFrame(exc)
    exc.to_csv(out / "event_excess_over_placebo.csv", index=False)
    dip = dip_check(df, ev, pl)
    dip.to_csv(out / "event_dip_check.csv", index=False)
    print(dip.round(3).to_string(index=False))
    print(exc[exc.outcome.isin(["d_mean_rating", "d_neg_share", "d_neg_system_quality"])].round(3).to_string(index=False))
    print(rel_s.to_string(index=False))
    print(es[es.outcome.isin(["d_mean_rating", "d_neg_share", "d_neg_system_quality"])].round(3).to_string(index=False))

    b = bursts(df, rel)
    meta = df.groupby("app")[["level", "sector"]].first()
    sens = []
    for defn, zt in [(dn, z) for dn in ("A_count", "B_count_share") for z in (Z_MAIN,) + Z_SENS]:
        f = b[(b.z > zt) & (b.neg >= MIN_BURST_COUNT) & (b.share_above if defn == "B_count_share" else True)]
        sens.append({"definition": defn, "z_threshold": zt, "n_burst_days": len(f), "n_apps": f.app.nunique(),
                     "share_near_release": f.near_release.mean() if len(f) else np.nan,
                     "baseline_share_near_release": b[b.neg > 0].near_release.mean()})
    pd.DataFrame(sens).to_csv(out / "burst_sensitivity.csv", index=False)
    print(pd.DataFrame(sens).round(3).to_string(index=False))
    tr = trailing_check(df, rel)
    tr.to_csv(out / "burst_trailing_check.csv", index=False)
    print(tr.round(3).to_string(index=False))

    comp, bls = [], []
    for defn in ("A_count", "B_count_share"):
        sel = (b.z > Z_MAIN) & (b.neg >= MIN_BURST_COUNT) & (b.share_above if defn == "B_count_share" else True)
        bd = b[sel][["app", "date"]].assign(burst=1)
        x = df[(df.neg == 1) & df.labelled].merge(bd, on=["app", "date"], how="left").fillna({"burst": 0})
        x["level"] = x.app.map(meta["level"])
        for lv, sub in [("all", x)] + list(x.groupby("level")):
            for k in CATEGORIES:
                r = sub.groupby("burst")[f"n_{k}"].mean()
                comp.append({"definition": defn, "level": lv, "category": k, "neg_mention_share_burst": r.get(1, np.nan),
                             "neg_mention_share_other": r.get(0, np.nan), "n_neg_reviews_burst": int((sub.burst == 1).sum()),
                             "n_neg_reviews_other": int((sub.burst == 0).sum())})
        bl = bd.merge(b, on=["app", "date"]).assign(level=lambda d: d.app.map(meta["level"]))
        bls.append(bl.groupby("level").agg(n_burst_days=("date", "size"), n_apps=("app", "nunique"),
                                           near_release=("near_release", "mean")).reset_index().assign(definition=defn))
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "burst_dimension_composition.csv", index=False)
    pd.concat(bls).to_csv(out / "burst_by_level.csv", index=False)
    print(comp[comp.level == "all"].round(3).to_string(index=False))

    top = b[(b.z > Z_MAIN) & (b.neg >= MIN_BURST_COUNT) & b.share_above].nlargest(10, "z")
    rows = []
    for i, t in enumerate(top.itertuples(), 1):
        pool = df[(df.app == t.app) & (df.date == t.date) & (df.neg == 1)]
        for r in pool.sample(min(5, len(pool)), random_state=SEED).itertuples():
            rows.append({"burst_id": i, "app": t.app, "date": t.date.date(), "z": round(t.z, 1), "neg_that_day": t.neg,
                         "near_release": t.near_release, "review_id": r.review_id, "score": r.score,
                         "content": r.content, "outage_or_malfunction": ""})
    (ROOT / "gold/samples").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "gold/samples/rq4_burst_check.csv", index=False)
    print(len(rows), "yorum elle doğrulama için: gold/samples/rq4_burst_check.csv")


if __name__ == "__main__":
    main()
