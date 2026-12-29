"""Yorumları LLM ile kod kitabına göre etiketler (partiler hâlinde, kaldığı yerden devam eder).

Girdi : JSONL; her satırda en az review_id ve text (ör. gold/samples/pilot.jsonl)
Çıktı : data/processed/annotations/<run>.jsonl — her satır bir yorum:
        {review_id, run, endpoint, model, model_routed, variant, prompt_hash, codebook_version,
         result (tam biçim) veya error, call_tag, ts_utc}
Hata akışı: geçersiz yorumlar önce birlikte bir kez yeniden denenir, sonra tek tek; yine olmazsa
error kaydı yazılır (yeniden çalıştırınca hatalılar tekrar denenir).

Kullanım:
  .venv/bin/python src/annotate.py --input gold/samples/pilot.jsonl --endpoint evren \\
      --model gemma-4-31b --variant simple --run pilot_gemma31b_simple
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_prompt as bp
from llm_client import LLMClient

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/processed/annotations"
BATCH_SIZE = __import__("yaml").safe_load((ROOT / "config.yaml").read_text())["generation"]["reviews_per_request"]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_done(path):
    """Başarılı etiketlenmiş review_id'ler (hatalı kayıtlar yeniden denenir)."""
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                r = json.loads(line)
                if "result" in r:
                    done.add(r["review_id"])
    return done


class Annotator:
    def __init__(self, args):
        self.a = args
        self.client = LLMClient(args.endpoint, timeout=600 if args.endpoint in ("vllm", "mlx") else 180)
        self.system = bp.system_prompt(args.variant)
        self.meta = {"run": args.run, "endpoint": args.endpoint, "model": args.model,
                     "variant": args.variant, "prompt_hash": bp.prompt_hash(args.variant),
                     "codebook_version": bp.codebook_version()}
        self.out = OUT_DIR / f"{args.run}.jsonl"
        self.stats = {"ok": 0, "retry_group": 0, "retry_single": 0, "failed": 0}

    def job(self, items, tag):
        batch = [{"id": f"r{i + 1}", "text": it["text"]} for i, it in enumerate(items)]
        return dict(messages=[{"role": "system", "content": self.system},
                              {"role": "user", "content": bp.user_message(batch)}],
                    model=self.a.model, tag=tag, max_tokens=self.a.max_tokens,
                    response_format={"type": "json_object"})

    def check(self, items, resp):
        """Döner: (başarılı [(item, result, model_routed)], başarısız [(item, hata)])."""
        ids = [f"r{i + 1}" for i in range(len(items))]
        if isinstance(resp, Exception):
            return [], [(it, [str(resp)[:200]]) for it in items]
        if resp.get("finish_reason") == "length":
            return [], [(it, ["çıktı max_tokens'ta kesildi"]) for it in items]
        ok, bad = bp.validate_batch(resp["content"], ids, self.a.variant)
        good = [(it, ok[i], resp.get("model")) for i, it in zip(ids, items) if i in ok]
        fail = [(it, bad[i]) for i, it in zip(ids, items) if i in bad]
        return good, fail

    def write(self, f, item, result=None, routed=None, error=None, tag=None):
        rec = {"review_id": item["review_id"], **self.meta, "model_routed": routed,
               "call_tag": tag, "ts_utc": utc_now()}
        if "id" in item:
            rec["sample_id"] = item["id"]
        rec.update({"result": result} if result is not None else {"error": error})
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def run(self, items):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        bs = self.a.batch_size or BATCH_SIZE
        batches = [items[i:i + bs] for i in range(0, len(items), bs)]
        chunk = self.client.max_parallel * 2
        t0 = time.time()
        dead = 0
        with open(self.out, "a", encoding="utf-8") as f:
            for c in range(0, len(batches), chunk):
                ok_before = self.stats["ok"]
                group = batches[c:c + chunk]
                tags = [f"{self.a.run}/b{c + k}" for k in range(len(group))]
                resps = self.client.chat_many([self.job(b, t) for b, t in zip(group, tags)])
                failed = []
                for b, t, r in zip(group, tags, resps):
                    good, fail = self.check(b, r)
                    for it, res, routed in good:
                        self.write(f, it, res, routed, tag=t)
                    self.stats["ok"] += len(good)
                    failed += fail
                if failed:
                    failed = self.retry(f, failed)
                f.flush()
                n = sum(len(b) for b in batches[:c + len(group)])
                print(f"  {n}/{len(items)} yorum | {time.time() - t0:.0f}s | {self.stats} | "
                      f"günlük kalan token: {self.client.quota.get('day_remaining')}", flush=True)
                dead = dead + 1 if self.stats["ok"] == ok_before else 0
                if dead >= self.a.max_dead_chunks:
                    sys.exit(f"DURDU: art arda {dead} parçada hiç başarılı yanıt yok (uç nokta erişilemiyor?). "
                             f"Aynı komutla yeniden başlatınca kaldığı yerden devam eder.")

    def retry(self, f, failed):
        items = [it for it, _ in failed]
        tag = f"{self.a.run}/retry_group"
        self.stats["retry_group"] += len(items)
        resp = self.client.chat_many([self.job(items, tag)])[0]
        good, still = self.check(items, resp)
        for it, res, routed in good:
            self.write(f, it, res, routed, tag=tag)
        self.stats["ok"] += len(good)
        if still:
            jobs = [self.job([it], f"{self.a.run}/retry_single") for it, _ in still]
            self.stats["retry_single"] += len(jobs)
            for (it, _), r in zip(still, self.client.chat_many(jobs)):
                g, b = self.check([it], r)
                if g:
                    self.write(f, it, g[0][1], g[0][2], tag=f"{self.a.run}/retry_single")
                    self.stats["ok"] += 1
                else:
                    self.write(f, it, error=b[0][1], tag=f"{self.a.run}/retry_single")
                    self.stats["failed"] += 1
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--endpoint", required=True, choices=["evren", "vllm", "mlx"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", required=True, choices=bp.VARIANTS)
    ap.add_argument("--run", required=True, help="çıktı adı (data/processed/annotations/<run>.jsonl)")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--limit", type=int, help="yalnızca ilk N yorum (deneme için)")
    ap.add_argument("--batch-size", type=int, default=None, help="istek basina yorum (varsayilan: config.yaml)")
    ap.add_argument("--max-dead-chunks", type=int, default=3,
                    help="art arda bu kadar parçada hiç başarı yoksa dur")
    args = ap.parse_args()

    items = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l]
    if args.limit:
        items = items[:args.limit]
    ann = Annotator(args)
    done = load_done(ann.out)
    todo = [it for it in items if it["review_id"] not in done]
    print(f"{args.run}: {len(items)} yorum, {len(done)} tamamlanmış, {len(todo)} işlenecek "
          f"(prompt {ann.meta['prompt_hash']}, kod kitabı {ann.meta['codebook_version']})")
    if todo:
        ann.run(todo)
    print("bitti:", ann.stats)


if __name__ == "__main__":
    main()
