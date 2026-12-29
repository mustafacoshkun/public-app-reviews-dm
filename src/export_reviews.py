"""Tam veriyi annotate.py girdisine (JSONL) dönüştürür.

Girdi : data/raw/reviews.sqlite (reviews tablosu), apps.yaml (düzey, sektör)
Çıktı : data/processed/full/reviews_all.jsonl  — her satır: review_id, app_id, level, sector, text
        --dedup ile ayrıca:
        data/processed/full/reviews_unique.jsonl — her tekil metin bir kez (review_id = "u0000001" biçiminde anahtar)
        data/processed/full/unique_map.jsonl     — {uid, review_ids}: tekil etiketi yorumlara geri dağıtmak için
Kullanıcı adı / kullanıcı kimliği / hash dışa aktarılmaz (yalnızca metin modele gider).
Sıra: sabit tohumla karıştırılır; toplu iş yarıda kalırsa tamamlanan kısım rastgele bir alt örneklem olur.
Boş metinli yorumlar atlanır.

Kullanım:
  .venv/bin/python src/export_reviews.py [--dedup]
"""
import argparse
import json
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
OUT = ROOT / "data/processed/full"
SEED = 42


def norm(text):
    """Tekilleştirme anahtarı: baş/son boşluk kırpılır, iç boşluklar teke iner, küçük harf."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dedup", action="store_true", help="aynı metni bir kez etiketlemek için tekil dosya da yaz")
    args = ap.parse_args()

    apps = {a["app_id"]: a for a in yaml.safe_load((ROOT / "apps.yaml").read_text())["apps"]}
    db = sqlite3.connect(f"file:{ROOT / CFG['paths']['raw_db']}?mode=ro", uri=True)
    rows = db.execute("SELECT review_id, app_id, content FROM reviews ORDER BY review_id").fetchall()

    recs, empty, unknown = [], 0, Counter()
    for rid, app_id, text in rows:
        if not text or not text.strip():
            empty += 1
            continue
        if app_id not in apps:
            unknown[app_id] += 1
            continue
        a = apps[app_id]
        recs.append({"review_id": rid, "app_id": app_id, "level": a["level"],
                     "sector": a["sector"], "text": text.strip()})
    random.Random(SEED).shuffle(recs)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "reviews_all.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"veritabanı {len(rows)} | boş {empty} | apps.yaml dışı {sum(unknown.values())} {dict(unknown)}")
    print(f"reviews_all.jsonl: {len(recs)} yorum")

    if args.dedup:
        groups = {}
        for r in recs:
            groups.setdefault(norm(r["text"]), []).append(r)
        with open(OUT / "reviews_unique.jsonl", "w", encoding="utf-8") as fu, \
                open(OUT / "unique_map.jsonl", "w", encoding="utf-8") as fm:
            for k, (key, members) in enumerate(groups.items(), 1):
                uid = f"u{k:07d}"
                fu.write(json.dumps({"review_id": uid, "text": members[0]["text"], "n": len(members)},
                                    ensure_ascii=False) + "\n")
                fm.write(json.dumps({"uid": uid, "review_ids": [m["review_id"] for m in members]}) + "\n")
        print(f"reviews_unique.jsonl: {len(groups)} tekil metin ({1 - len(groups) / len(recs):.1%} azalma)")


if __name__ == "__main__":
    main()
