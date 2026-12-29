"""Aday kamu uygulamalarını Google Play'de arar (salt okunur, yorum çekmez).

Çıktı: data/processed/app_candidates.csv
Kullanım: .venv/bin/python src/find_apps.py
"""
import time
from pathlib import Path

import pandas as pd
import yaml
from google_play_scraper import app as gp_app, search as gp_search

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
LANG = CFG["collection"]["lang"]
COUNTRY = CFG["collection"]["country"]
SLEEP = CFG["collection"]["sleep_seconds"]

CENTRAL_QUERIES = [
    "e-Devlet Kapısı", "e-Nabız", "MHRS", "Gelir İdaresi GİB", "Hazır Beyan",
    "EBA", "e-Okul VBS", "MEB E-Okul", "MEBİ", "ÖBA öğretmen", "MEB Ajanda",
    "SGK", "ÖSYM", "PTT", "Hayat Eve Sığar",
]
CITIES = ["Mersin", "Adana", "Ankara", "Eskişehir", "Bursa", "İstanbul", "İzmir"]
LOCAL_TEMPLATES = ["{c} Büyükşehir Belediyesi", "{c} kart ulaşım", "{c} su"]


def search(query, group, city=None, n_hits=8):
    rows = []
    for attempt in range(4):
        try:
            hits = gp_search(query, lang=LANG, country=COUNTRY, n_hits=n_hits)
            break
        except Exception as e:
            time.sleep(SLEEP * 2 ** (attempt + 1))
    else:
        print(f"[hata] {query}")
        return rows
    for h in hits:
        if not h.get("appId"):
            continue
        rows.append({"group": group, "city": city, "query": query,
                     "appId": h["appId"], "title": h.get("title"),
                     "developer": h.get("developer")})
    time.sleep(SLEEP)
    return rows


def details(app_id):
    try:
        d = gp_app(app_id, lang=LANG, country=COUNTRY)
    except Exception:
        return {}
    time.sleep(SLEEP)
    return {"installs": d.get("installs"), "realInstalls": d.get("realInstalls"),
            "score": d.get("score"), "ratings": d.get("ratings"),
            "reviews": d.get("reviews"), "version": d.get("version"),
            "updated": d.get("lastUpdatedOn"), "developerEmail_domain":
            (d.get("developerEmail") or "").split("@")[-1]}


def main():
    rows = []
    for q in CENTRAL_QUERIES:
        rows += search(q, "central")
    for c in CITIES:
        for t in LOCAL_TEMPLATES:
            rows += search(t.format(c=c), "local", city=c)
    df = pd.DataFrame(rows).drop_duplicates("appId")
    print(f"{len(df)} benzersiz aday; ayrıntılar çekiliyor...")
    det = pd.DataFrame([{"appId": a, **details(a)} for a in df["appId"]])
    df = df.merge(det, on="appId", how="left").sort_values(
        ["group", "city", "ratings"], ascending=[True, True, False])
    out = ROOT / "data/processed/app_candidates.csv"
    df.to_csv(out, index=False)
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
