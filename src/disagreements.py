"""Altın standart ile model etiketleri arasındaki ayrışmaları inceleme için hazırlar.

Çıktı: gold/notes/<batch>_disagreements.json (yorum metni içerir; git dışı)
Etiketleme aracındaki /ayrisma sayfası bu dosyayı gösterir; kararlar gold/notes/<batch>_review.jsonl'e yazılır.

Kullanım:
  .venv/bin/python src/disagreements.py --batch pilot --primary pilot_gemma31b_detailed \\
      --secondary pilot_qwen38_detailed
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_prompt import FLAGS
from evaluate_pilot import cells, load_gold, load_run

ROOT = Path(__file__).resolve().parents[1]


def flagset(x):
    s = {f for f in FLAGS if x.get(f)}
    if x.get("government_attitude"):
        s.add(f"government_attitude:{x['government_attitude']}")
    if x.get("uninstall_type"):
        s.add(f"uninstall_type:{x['uninstall_type']}")
    return s


def show(x):
    if x.get("irrelevant"):
        labs = ["irrelevant"]
    else:
        labs = [f"{l['category']}:{l['sentiment']}" for l in x["labels"]]
    return {"labels": labs, "flags": sorted(flagset(x))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="pilot")
    ap.add_argument("--primary", required=True)
    ap.add_argument("--secondary")
    args = ap.parse_args()

    samples = {json.loads(l)["review_id"]: json.loads(l)
               for l in (ROOT / f"gold/samples/{args.batch}.jsonl").read_text().splitlines() if l}
    gold = load_gold(args.batch)
    p1 = load_run(args.primary)
    p2 = load_run(args.secondary) if args.secondary else {}

    out = []
    for rid, g in gold.items():
        m = p1[rid]
        cat_diff = cells(g) != cells(m)
        flag_diff = flagset(g) != flagset(m)
        if not (cat_diff or flag_diff):
            continue
        rec = {"id": samples[rid]["id"], "text": samples[rid]["text"],
               "kind": "category" if cat_diff else "flags_only",
               "gold": show(g), "primary": show(m)}
        if p2:
            rec["secondary"] = show(p2[rid])
            rec["models_agree"] = cells(p2[rid]) == cells(m)
        out.append(rec)
    out.sort(key=lambda r: (r["kind"] != "category", not r.get("models_agree", False), r["id"]))
    dest = ROOT / f"gold/notes/{args.batch}_disagreements.json"
    dest.write_text(json.dumps({"primary": args.primary, "secondary": args.secondary, "items": out},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(out)} ayrışma → {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
