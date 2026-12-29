"""Wayback Machine kapsam pilotu (RQ2): her uygulamanin Play Store sayfasi icin arsiv kapsami.

Her uygulama icin:
  1) CDX API ile sayfanin yakalama (capture) sayisi, farkli icerik (digest) sayisi, ilk/son tarih, yil dagilimi
  2) Her uygulamadan en fazla N yakalama (zamana yayilmis) cekilip sayfadaki ekran goruntusu URL'leri sayilir
Ham yanitlar data/raw/wayback/wayback.sqlite icinde (git disi). Ciktilar:
  results/wayback_pilot/coverage.csv   -- uygulama numarasiyla (A01..), paket adi YOK
  data/raw/wayback/app_index.csv       -- numara <-> paket eslemesi (git disi)
Kibar toplama: istekler arasinda bekleme, 429/5xx'te ussel geri cekilme, is kesilirse kaldigi yerden devam.

Kullanim:
  .venv/bin/python src/wayback_pilot.py [--delay 3.0] [--captures-per-app 3]
"""
import argparse
import csv
import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/wayback"
UA = {"User-Agent": "academic-research-pilot (public app store pages; low rate)"}
CDX = "https://web.archive.org/cdx/search/cdx"
SHOT_RE = re.compile(r"https://play-lh\.googleusercontent\.com/[A-Za-z0-9_\-]+")


def get(url, params=None, delay=3.0, tries=6):
    wait = 5.0
    for _ in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=60)
            if r.status_code == 200:
                time.sleep(delay)
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(wait)
                wait = min(wait * 2, 120)
                continue
            time.sleep(delay)
            return r
        except requests.RequestException:
            time.sleep(wait)
            wait = min(wait * 2, 120)
    return None


def init_db():
    RAW.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(RAW / "wayback.sqlite")
    db.execute("create table if not exists cdx (app_id text primary key, rows_json text, fetched_at text)")
    db.execute("create table if not exists pages (app_id text, timestamp text, n_shots integer, shots_json text, "
               "status integer, primary key (app_id, timestamp))")
    db.commit()
    return db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=3.0)
    ap.add_argument("--captures-per-app", type=int, default=3)
    args = ap.parse_args()

    db = init_db()
    apps = [r[0] for r in sqlite3.connect(ROOT / "data/raw/reviews.sqlite").execute(
        "select app_id from apps order by level, sector, app_id")]
    levels = dict(sqlite3.connect(ROOT / "data/raw/reviews.sqlite").execute("select app_id, level from apps"))
    sectors = dict(sqlite3.connect(ROOT / "data/raw/reviews.sqlite").execute("select app_id, sector from apps"))
    index = {a: f"A{i + 1:02d}" for i, a in enumerate(apps)}
    with open(RAW / "app_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["code", "app_id", "level", "sector"])
        for a in apps:
            w.writerow([index[a], a, levels[a], sectors[a]])

    for a in apps:
        if db.execute("select 1 from cdx where app_id=?", (a,)).fetchone():
            continue
        r = get(CDX, {"url": f"play.google.com/store/apps/details?id={a}", "matchType": "prefix",
                      "output": "json", "fl": "timestamp,statuscode,digest,original", "filter": "statuscode:200",
                      "limit": "5000"}, args.delay)
        rows = []
        if r is not None and r.status_code == 200 and r.text.strip():
            try:
                rows = r.json()[1:]
            except ValueError:
                rows = []
        db.execute("insert or replace into cdx values (?,?,datetime('now'))", (a, json.dumps(rows)))
        db.commit()
        print(index[a], "CDX yakalama:", len(rows), flush=True)

    for a in apps:
        rows = json.loads(db.execute("select rows_json from cdx where app_id=?", (a,)).fetchone()[0])
        if not rows:
            continue
        first_by_digest = {}
        for ts, st, dg, orig in sorted(rows):
            first_by_digest.setdefault(dg, (ts, orig))
        caps = sorted(first_by_digest.values())
        n = args.captures_per_app
        picks = [caps[int(i * (len(caps) - 1) / max(n - 1, 1))] for i in range(min(n, len(caps)))] if caps else []
        for ts, orig in dict.fromkeys(picks):
            if db.execute("select 1 from pages where app_id=? and timestamp=?", (a, ts)).fetchone():
                continue
            r = get(f"https://web.archive.org/web/{ts}id_/{orig}", None, args.delay)
            shots, status = [], (r.status_code if r is not None else -1)
            if r is not None and r.status_code == 200:
                shots = sorted(set(SHOT_RE.findall(r.text)))
            db.execute("insert or replace into pages values (?,?,?,?,?)",
                       (a, ts, len(shots), json.dumps(shots), status))
            db.commit()
            print(index[a], ts, "ekran goruntusu URL:", len(shots), "durum", status, flush=True)

    out = ROOT / "results/wayback_pilot"
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for a in apps:
        rows = json.loads(db.execute("select rows_json from cdx where app_id=?", (a,)).fetchone()[0])
        ts = sorted(r[0] for r in rows)
        years = Counter(t[:4] for t in ts)
        pg = db.execute("select n_shots from pages where app_id=? and status=200", (a,)).fetchall()
        recs.append({"app": index[a], "level": levels[a], "sector": sectors[a], "captures": len(rows),
                     "distinct_contents": len({r[2] for r in rows}), "distinct_days": len({t[:8] for t in ts}),
                     "years_covered": len(years), "first": ts[0][:8] if ts else "", "last": ts[-1][:8] if ts else "",
                     "pages_sampled": len(pg), "mean_shot_urls_in_sampled": (sum(x[0] for x in pg) / len(pg)) if pg else ""})
    with open(out / "coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    print("bitti:", out / "coverage.csv", flush=True)


if __name__ == "__main__":
    main()
