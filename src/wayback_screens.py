"""Wayback pilotu, 2. adim: gercek ekran goruntulerini ayristir ve arsivden indirmeyi dene.

wayback_pilot.py'nin sectigi yakalamalar icin (her uygulamadan en fazla 3):
  - sayfa HTML'ini yeniden ceker, yalniz alt="Screenshot image" etiketli <img>'leri sayar (ikon/oneri gorselleri haric)
  - her yakalamada ilk ekran goruntusunu arsivden (CDX ile bulunan varyant, im_ modu) indirmeyi dener; basariyi ve boyutu kaydeder
Ciktilar: data/raw/wayback/images/<kod>_<zaman>_<n>.png (git disi), data/raw/wayback/wayback.sqlite (tablo screens),
          results/wayback_pilot/screenshots.csv (uygulama kodu, yakalama tarihi, ekran goruntusu sayisi, indirme durumu)
Kibar toplama: istekler arasi bekleme, geri cekilme, devam edebilir.

Kullanim: .venv/bin/python src/wayback_screens.py [--delay 3.0]
"""
import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wayback_pilot import RAW, ROOT, get

IMG_RE = re.compile(r"<img\b[^>]*>", re.I)


def parse_screens(html):
    """alt='Screenshot image' (buyuk/kucuk harf) etiketli <img>'lerden temel URL'ler; sira korunur, ayni URL bir kez.
    Yeni sayfa bicimi play-lh.googleusercontent.com, 2021 oncesi lh3.googleusercontent.com kullanir."""
    out = []
    for tag in IMG_RE.findall(html):
        if not re.search(r'alt="Screenshot image"', tag, re.I):
            continue
        m_src = re.search(r'src="(https://(?:play-lh|lh3)\.googleusercontent\.com/[A-Za-z0-9_\-]+)', tag)
        if m_src and m_src.group(1) not in out:
            out.append(m_src.group(1))
    return out


def find_archived_image(base, delay):
    """Temel URL icin arsivde kayitli (200, image/*) bir varyant: (zaman, orijinal URL) ya da None."""
    r = get("https://web.archive.org/cdx/search/cdx",
            {"url": base, "matchType": "prefix", "output": "json", "fl": "timestamp,original,statuscode,mimetype",
             "filter": "statuscode:200", "limit": "20"}, delay)
    if r is None or r.status_code != 200 or not r.text.strip():
        return None
    try:
        rows = [x for x in r.json()[1:] if x[3].startswith("image")]
    except ValueError:
        return None
    return (rows[0][0], rows[0][1]) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=3.0)
    args = ap.parse_args()

    db = sqlite3.connect(RAW / "wayback.sqlite")
    db.execute("create table if not exists screens (app_id text, timestamp text, n_screens integer, "
               "urls_json text, dl_status integer, dl_bytes integer, dl_file text, primary key (app_id, timestamp))")
    db.commit()
    index = {r[1]: r[0] for r in csv.reader(open(RAW / "app_index.csv")) if r[0] != "code"}
    (RAW / "images").mkdir(exist_ok=True)

    pages = db.execute("select app_id, timestamp from pages where status=200 order by app_id, timestamp").fetchall()
    for a, ts in pages:
        if db.execute("select 1 from screens where app_id=? and timestamp=?", (a, ts)).fetchone():
            continue
        rows = json.loads(db.execute("select rows_json from cdx where app_id=?", (a,)).fetchone()[0])
        orig = next((r[3] for r in rows if r[0] == ts), None)
        if not orig:
            continue
        r = get(f"https://web.archive.org/web/{ts}id_/{orig}", None, args.delay)
        urls = parse_screens(r.text) if r is not None and r.status_code == 200 else []
        st = nb = 0
        fn = ""
        if urls:
            found = find_archived_image(urls[0], args.delay)
            if found is None:
                st = -404
            else:
                ir = get(f"https://web.archive.org/web/{found[0]}im_/{found[1]}", None, args.delay)
                if ir is not None:
                    st = ir.status_code
                    ok = st == 200 and ir.headers.get("content-type", "").startswith("image")
                    nb = len(ir.content) if ok else 0
                    if ok:
                        fn = f"{index[a]}_{ts}_0.img"
                        (RAW / "images" / fn).write_bytes(ir.content)
        db.execute("insert or replace into screens values (?,?,?,?,?,?,?)",
                   (a, ts, len(urls), json.dumps(urls), st, nb, fn))
        db.commit()
        print(index[a], ts, "ekran goruntusu:", len(urls), "| indirme:", st, nb, flush=True)

    out = ROOT / "results/wayback_pilot"
    with open(out / "screenshots.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["app", "capture_date", "n_screenshots", "first_image_download_status", "first_image_bytes"])
        for a, ts, n, st, nb in db.execute("select app_id,timestamp,n_screens,dl_status,dl_bytes from screens "
                                           "order by app_id, timestamp"):
            w.writerow([index[a], ts[:8], n, st, nb])
    print("bitti", flush=True)


if __name__ == "__main__":
    main()
