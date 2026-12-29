"""RQ2 için arşivden ekran görüntüsü toplama (pilotun genişletilmiş hali).

Her uygulama için 2019 ve sonrası yakalamalardan zamana yayılmış en fazla N gün seçer; her yakalamada sayfadaki ilk K ekran
görüntüsünü arşivden indirir (CDX ile bulunan varyant). Ham veri git dışı: data/raw/wayback/ (wayback.sqlite, images/).
Kibar toplama: istekler arası bekleme, geri çekilme, devam edebilir.
Kullanım: .venv/bin/python src/wayback_images.py [--captures 6] [--shots 4] [--delay 2.5]
"""
import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wayback_pilot import RAW, get
from wayback_screens import find_archived_image, parse_screens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", type=int, default=6)
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--delay", type=float, default=2.5)
    ap.add_argument("--from-year", default="2019")
    ap.add_argument("--part", default="0/1", help="k/n: uygulamaları n parçaya böl, k. parçayı işle")
    args = ap.parse_args()

    db = sqlite3.connect(RAW / "wayback.sqlite", timeout=120)
    k, n_parts = (int(x) for x in args.part.split("/"))
    db.execute("create table if not exists rq2_captures (app_id text, timestamp text, n_screens integer, "
               "primary key (app_id, timestamp))")
    db.execute("create table if not exists rq2_images (app_id text, timestamp text, idx integer, base_url text, "
               "status integer, bytes integer, file text, primary key (app_id, timestamp, idx))")
    index = {r[1]: r[0] for r in csv.reader(open(RAW / "app_index.csv")) if r[0] != "code"}
    (RAW / "images").mkdir(exist_ok=True)

    for i_app, (a,) in enumerate(db.execute("select app_id from cdx order by app_id").fetchall()):
        if i_app % n_parts != k:
            continue
        rows = json.loads(db.execute("select rows_json from cdx where app_id=?", (a,)).fetchone()[0])
        by_day = {}
        for ts, st, dg, orig in sorted(rows):
            if ts >= args.from_year:
                by_day.setdefault(ts[:8], (ts, orig))
        days = sorted(by_day.values())
        if not days:
            continue
        n = min(args.captures, len(days))
        picks = list(dict.fromkeys(days[int(i * (len(days) - 1) / max(n - 1, 1))] for i in range(n)))
        for ts, orig in picks:
            if db.execute("select 1 from rq2_captures where app_id=? and timestamp=?", (a, ts)).fetchone():
                continue
            r = get(f"https://web.archive.org/web/{ts}id_/{orig}", None, args.delay)
            urls = parse_screens(r.text) if r is not None and r.status_code == 200 else []
            for i, base in enumerate(urls[:args.shots]):
                found = find_archived_image(base, args.delay)
                st, nb, fn = -404, 0, ""
                if found:
                    ir = get(f"https://web.archive.org/web/{found[0]}im_/{found[1]}", None, args.delay)
                    if ir is not None:
                        st = ir.status_code
                        if st == 200 and ir.headers.get("content-type", "").startswith("image"):
                            nb, fn = len(ir.content), f"{index[a]}_{ts}_{i}.img"
                            (RAW / "images" / fn).write_bytes(ir.content)
                db.execute("insert or replace into rq2_images values (?,?,?,?,?,?,?)", (a, ts, i, base, st, nb, fn))
                db.commit()
            db.execute("insert or replace into rq2_captures values (?,?,?)", (a, ts, len(urls)))
            db.commit()
            print(index[a], ts, "ekran:", len(urls), flush=True)
    print("bitti", flush=True)


if __name__ == "__main__":
    main()
