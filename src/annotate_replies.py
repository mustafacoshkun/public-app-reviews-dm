"""RQ3: geliştirici yanıtlarını türe göre etiketler (redirect / resolve / template / other). Kod kitabı: codebook_reply.txt.

Yalnızca YANIT METNİ modele gider (yorum metni, kullanıcı adı veya kimlik gönderilmez).
  --source gold : gold/samples/reply_gold01.csv (102 yanıt)
  --source full : tüm veride tekil yanıt metinleri (reviews.sqlite'dan; uid = r0000001...)
Çıktı: data/processed/annotations/<run>.jsonl (id, type, run, model, ts, call_tag); devam edebilir.
Ayarlar: temperature 0, sabit seed, düşünme kapalı (llm_client); her çağrı data/raw/llm_calls.sqlite'a kaydedilir.
Kullanım: .venv/bin/python src/annotate_replies.py --source gold --run reply_gold01_gemma31b --endpoint evren --model gemma-4-31b
"""
import argparse
import csv
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm_client import LLMClient

ROOT = Path(__file__).resolve().parents[1]
TYPES = {"redirect", "resolve", "template", "other"}
BATCH = 25


def system_prompt():
    cb = (ROOT / "codebook_reply.txt").read_text(encoding="utf-8")
    return ("Sen Türkiye'deki kamu mobil uygulamalarının mağaza yorumlarına verilen geliştirici/kurum yanıtlarını aşağıdaki kod "
            "kitabına göre sınıflandıran bir uzmansın. Tanımlara ve karar sırasına sıkı sıkıya uy. Yalnızca yanıt metnine bak.\n\n"
            f"{cb}\n\nGirdi, `id` ve `text` alanlı bir JSON listesidir. Her yanıt için bir sınıf ver. Yalnızca şu biçimde geçerli "
            'bir JSON nesnesi döndür: {"results": [{"id": "...", "type": "redirect|resolve|template|other"}]}. Açıklama yazma.')


def load_items(source):
    if source == "gold":
        return [{"id": r["id"], "text": r["text"]} for r in csv.DictReader(open(ROOT / "gold/samples/reply_gold01.csv", encoding="utf-8"))]
    c = sqlite3.connect(ROOT / "data/raw/reviews.sqlite")
    rows = c.execute("select trim(reply_content) t, count(*) n from reviews where reply_content is not null "
                     "and trim(reply_content) != '' group by t order by n desc, t").fetchall()
    return [{"id": f"r{i + 1:07d}", "text": t, "n": n} for i, (t, n) in enumerate(rows)]


def parse(content, ids):
    m = re.search(r"\{.*\}", content, re.S)
    try:
        res = json.loads(m.group(0))["results"]
    except Exception:
        return {}
    out, seen = {}, {}
    for r in res:
        if isinstance(r, dict) and r.get("id") in ids and r.get("type") in TYPES:
            seen[r["id"]] = seen.get(r["id"], 0) + 1
            out[r["id"]] = r["type"]
    return {k: v for k, v in out.items() if seen[k] == 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["gold", "full"], required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--endpoint", default="evren")
    ap.add_argument("--model", default="gemma-4-31b")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    items = load_items(args.source)[: args.limit]
    out = ROOT / "data/processed/annotations" / f"{args.run}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l}
    todo = [x for x in items if x["id"] not in done]
    print(f"{args.run}: {len(items)} yanıt, {len(done)} tamamlanmış, {len(todo)} işlenecek", flush=True)
    client, system = LLMClient(args.endpoint), system_prompt()

    def job(batch, tag):
        user = json.dumps([{"id": b["id"], "text": b["text"]} for b in batch], ensure_ascii=False)
        return dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    model=args.model, tag=tag, max_tokens=2000)

    def write(fh, got):
        for k, v in got.items():
            fh.write(json.dumps({"id": k, "type": v, "run": args.run, "model": args.model,
                                 "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, ensure_ascii=False) + "\n")
        fh.flush()

    chunk = client.max_parallel * 2
    t0, n_ok, n_fail = time.time(), 0, 0
    with open(out, "a", encoding="utf-8") as fh:
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        for c in range(0, len(batches), chunk):
            group = batches[c:c + chunk]
            res = client.chat_many([job(b, f"{args.run}/b{c + j}") for j, b in enumerate(group)])
            failed = []
            for b, r in zip(group, res):
                got = parse(r["content"], {x["id"] for x in b}) if isinstance(r, dict) else {}
                write(fh, got)
                n_ok += len(got)
                failed += [x for x in b if x["id"] not in got]
            if failed:
                res = client.chat_many([job([x], f"{args.run}/single") for x in failed])
                for x, r in zip(failed, res):
                    got = parse(r["content"], {x["id"]}) if isinstance(r, dict) else {}
                    if not got and isinstance(r, dict):
                        m = re.search(r"\{.*\}", r["content"], re.S)
                        try:
                            o = json.loads(m.group(0)) if m else {}
                            if o.get("id") == x["id"] and o.get("type") in TYPES:
                                got = {x["id"]: o["type"]}
                        except ValueError:
                            pass
                    write(fh, got)
                    n_ok += len(got)
                    n_fail += 0 if got else 1
            print(f"  {min((c + chunk) * BATCH, len(todo))}/{len(todo)} | ok {n_ok} başarısız {n_fail} | {time.time() - t0:.0f}s", flush=True)
    print("bitti", flush=True)


if __name__ == "__main__":
    main()
