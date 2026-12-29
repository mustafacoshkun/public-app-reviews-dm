"""Altın standart için yorum örneklemi çeker (tabakalı rastgele veya amaçlı).

Tabakalı (pilot ve ana altın standart):
  merkezi 60 = sağlık 20 + eğitim 20 + genel 20
  yerel   40 = ulaşım 15 + genel 15 + altyapı 10
  --n ile ölçeklenir (ör. --n 200 → oranlar aynı kalır).
Amaçlı (--purposive): seyrek durumlar için anahtar kelime ile seçilen ek grup; makalede ayrı raporlanır.

Daha önce herhangi bir örneklemde yer alan yorumlar tekrar seçilmez.
Çıktı: gold/samples/<name>.jsonl (yorum metni içerir; git dışı)

Kullanım:
  .venv/bin/python src/sample_gold.py --name pilot --n 100
  .venv/bin/python src/sample_gold.py --name purposive01 --purposive --n 50
"""
import argparse
import json
import random
import re
import sqlite3
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
SAMPLES = ROOT / "gold/samples"
SEED = CFG["generation"]["seed"]
MIN_LEN = 3

STRATA = {
    ("central", "health"): 20, ("central", "education"): 20, ("central", "general"): 20,
    ("local", "transport"): 15, ("local", "general"): 15, ("local", "infrastructure"): 10,
}
PURPOSIVE_PATTERNS = {
    "uninstall": r"\bsil(dim|eceğim|ecem|iyorum|ip)\b|kaldırdım|yeniden yükle",
    "mandatory": r"zorunlu|mecbur",
    "government": r"devlet(imiz|e|in)?\b|zeval|hükümet|bakanlık",
}


def already_sampled():
    ids = set()
    for f in SAMPLES.glob("*.jsonl"):
        ids |= {json.loads(l)["review_id"] for l in f.read_text().splitlines() if l}
    return ids


def load_pool(con):
    q = """SELECT r.review_id, r.app_id, a.level, a.sector, r.content
           FROM reviews r JOIN apps a USING(app_id)
           WHERE r.content IS NOT NULL AND length(trim(r.content)) >= ?"""
    return con.execute(q, (MIN_LEN,)).fetchall()


def stratified(pool, n, rng, exclude):
    out = []
    for (level, sector), share in STRATA.items():
        k = round(n * share / 100)
        cand = [r for r in pool if r[2] == level and r[3] == sector and r[0] not in exclude]
        out += rng.sample(cand, min(k, len(cand)))
    return out


def purposive(pool, n, rng, exclude):
    per = n // len(PURPOSIVE_PATTERNS)
    out, used = [], set(exclude)
    for key, pat in PURPOSIVE_PATTERNS.items():
        rx = re.compile(pat, re.I)
        cand = [r for r in pool if r[0] not in used and rx.search(r[4])]
        pick = rng.sample(cand, min(per, len(cand)))
        out += [(*r, key) for r in pick]
        used |= {r[0] for r in pick}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--prefix", help="kimlik öneki (harf; varsayılan adın ilk 3 harfi)")
    ap.add_argument("--purposive", action="store_true")
    args = ap.parse_args()

    dest = SAMPLES / f"{args.name}.jsonl"
    if dest.exists():
        raise SystemExit(f"{dest} zaten var; üzerine yazılmaz.")
    con = sqlite3.connect(f"file:{ROOT / CFG['paths']['raw_db']}?mode=ro", uri=True)
    pool = load_pool(con)
    rng = random.Random(f"{SEED}-{args.name}")
    exclude = already_sampled()
    rows = purposive(pool, args.n, rng, exclude) if args.purposive else \
        stratified(pool, args.n, rng, exclude)
    rng.shuffle(rows)

    prefix = args.prefix or args.name[:3]
    used = {json.loads(l)["id"].rstrip("0123456789") for f in SAMPLES.glob("*.jsonl")
            for l in f.read_text(encoding="utf-8").splitlines()[:1] if l}
    if prefix in used:
        raise SystemExit(f"kimlik öneki '{prefix}' başka bir örneklemde kullanılıyor; --prefix verin.")
    with open(dest, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            rec = {"id": f"{prefix}{i:03d}", "review_id": r[0], "app_id": r[1],
                   "level": r[2], "sector": r[3], "text": r[4],
                   "selection": r[5] if len(r) > 5 else "stratified"}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{len(rows)} yorum → {dest}")


if __name__ == "__main__":
    main()
