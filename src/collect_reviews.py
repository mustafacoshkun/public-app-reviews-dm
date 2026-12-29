"""Google Play yorumlarını ve uygulama meta verisini SQLite'a toplar.

- Kaldığı yerden devam eder (sayfalama token'ı veritabanında saklanır).
- Ağ hatasında üstel geri çekilme; hata "veri bitti" ile karıştırılmaz.
- Kullanıcı adı yalnızca tuzlu SHA-256 hash olarak saklanır; profil fotoğrafı saklanmaz.
- Zamanlar UTC (ISO 8601).

Kullanım:
  .venv/bin/python src/collect_reviews.py --app gov.gib.GibTvdMobil.temassizmobil
  .venv/bin/python src/collect_reviews.py --all
Gerekli ortam değişkeni: REVIEWER_HASH_SALT
"""
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google_play_scraper import Sort, app as gp_app
from google_play_scraper.constants.element import ElementSpecs
from google_play_scraper.constants.request import Formats
from google_play_scraper.features.reviews import _fetch_review_items

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
COL = CFG["collection"]
LANG, COUNTRY = COL["lang"], COL["country"]
PAGE_SIZE = 200

SCHEMA = """
CREATE TABLE IF NOT EXISTS apps (
    app_id TEXT PRIMARY KEY, level TEXT, sector TEXT, city TEXT,
    fetched_at TEXT, meta_json TEXT
);
CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY, app_id TEXT NOT NULL, user_hash TEXT,
    content TEXT, score INTEGER, thumbs_up INTEGER, app_version TEXT,
    review_at TEXT, reply_content TEXT, replied_at TEXT, fetched_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_reviews_app ON reviews(app_id);
CREATE TABLE IF NOT EXISTS crawl_state (
    app_id TEXT PRIMARY KEY, token TEXT, done INTEGER DEFAULT 0,
    pages INTEGER DEFAULT 0, n_seen INTEGER DEFAULT 0,
    started_at TEXT, updated_at TEXT
);
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def epoch_to_iso(v):
    return datetime.fromtimestamp(v, timezone.utc).isoformat() if v else None


def dig(obj, path):
    try:
        for p in path:
            obj = obj[p]
        return obj
    except (IndexError, KeyError, TypeError):
        return None


def get_salt():
    salt = os.environ.get(CFG["privacy"]["hash_salt_env"])
    if not salt:
        sys.exit(f"Ortam değişkeni eksik: {CFG['privacy']['hash_salt_env']}")
    return salt


def user_hash(name, salt):
    if not name:
        return None
    return hashlib.sha256((salt + name).encode("utf-8")).hexdigest()


def with_backoff(fn, *args, **kwargs):
    for attempt in range(COL["max_retries"]):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            wait = COL["backoff_base_seconds"] * 2 ** attempt
            print(f"  [hata] {type(e).__name__}: {e} — {wait}s bekleniyor", flush=True)
            time.sleep(wait)
    raise RuntimeError("Yeniden deneme sınırı aşıldı")


def parse_review(raw, app_id, salt, now):
    spec = ElementSpecs.Review
    return (
        spec["reviewId"].extract_content(raw), app_id,
        user_hash(spec["userName"].extract_content(raw), salt),
        spec["content"].extract_content(raw), spec["score"].extract_content(raw),
        spec["thumbsUpCount"].extract_content(raw),
        spec["appVersion"].extract_content(raw),
        epoch_to_iso(dig(raw, [5, 0])),
        spec["replyContent"].extract_content(raw),
        epoch_to_iso(dig(raw, [7, 2, 0])), now,
    )


def save_app_meta(con, entry):
    meta = with_backoff(gp_app, entry["app_id"], lang=LANG, country=COUNTRY)
    keep = ["title", "developer", "genre", "installs", "realInstalls", "score",
            "ratings", "reviews", "histogram", "version", "updated", "released",
            "lastUpdatedOn", "recentChanges", "screenshots", "icon", "description"]
    con.execute(
        "INSERT OR REPLACE INTO apps VALUES (?,?,?,?,?,?)",
        (entry["app_id"], entry["level"], entry["sector"], entry.get("city"),
         utc_now(), json.dumps({k: meta.get(k) for k in keep}, ensure_ascii=False,
                               default=str)))
    con.commit()
    return meta


def crawl(con, entry, salt):
    app_id = entry["app_id"]
    row = con.execute("SELECT token, done, pages FROM crawl_state WHERE app_id=?",
                      (app_id,)).fetchone()
    if row and row[1]:
        print(f"{app_id}: zaten tamamlanmış, atlanıyor")
        return
    meta = save_app_meta(con, entry)
    print(f"{app_id}: Play'deki yazılı yorum sayısı ≈ {meta.get('reviews')}", flush=True)
    token, pages = (row[0], row[2]) if row else (None, 0)
    if not row:
        con.execute("INSERT INTO crawl_state(app_id, started_at, updated_at) VALUES (?,?,?)",
                    (app_id, utc_now(), utc_now()))
        con.commit()
    url = Formats.Reviews.build(lang=LANG, country=COUNTRY)
    while True:
        items, next_token = with_backoff(
            _fetch_review_items, url, app_id, Sort.NEWEST.value, PAGE_SIZE,
            None, None, token)
        now = utc_now()
        con.executemany("INSERT OR IGNORE INTO reviews VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        [parse_review(r, app_id, salt, now) for r in items])
        pages += 1
        done = int(not items or next_token is None or isinstance(next_token, list))
        con.execute("UPDATE crawl_state SET token=?, done=?, pages=?, n_seen=n_seen+?, "
                    "updated_at=? WHERE app_id=?",
                    (None if done else next_token, done, pages, len(items), now, app_id))
        con.commit()
        n = con.execute("SELECT COUNT(*) FROM reviews WHERE app_id=?", (app_id,)).fetchone()[0]
        if pages % 10 == 0 or done:
            print(f"  sayfa {pages}, kayıtlı yorum {n}", flush=True)
        if done:
            break
        token = next_token
        time.sleep(COL["sleep_seconds"])


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--app", help="tek paket adı (apps.yaml'da olmalı)")
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()

    salt = get_salt()
    apps = yaml.safe_load((ROOT / "apps.yaml").read_text())["apps"]
    if args.app:
        apps = [a for a in apps if a["app_id"] == args.app]
        if not apps:
            sys.exit("Paket apps.yaml'da yok")

    db = ROOT / CFG["paths"]["raw_db"]
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    for entry in apps:
        crawl(con, entry, salt)
    con.close()


if __name__ == "__main__":
    main()
