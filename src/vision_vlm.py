"""RQ2: görsel-dil modelinden anlamsal arayüz özellikleri (üç kurulum: vllm / mlx / evren).

Çıktı: data/processed/rq2_vlm.jsonl (vllm) veya rq2_vlm_<endpoint>.jsonl (görsel başına bir satır; ham yanıt dahil).
Çağrılar llm_client üzerinden data/raw/llm_calls.sqlite'a loglanır. Devam edebilir.
Özellikler: screen_type, design_style, perceived_complexity (1-5), text_amount (low|medium|high).
Sayısal ölçümler (düğme sayısı, kontrast, renk) VLM'den İSTENMEZ; kodla ölçülür (src/vision_features.py).
Kullanım: .venv/bin/python src/vision_vlm.py [--endpoint vllm|mlx|evren] [--model AD] [--workers 3]
"""
import argparse
import base64
import csv
import io
import json
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from wayback_pilot import RAW, ROOT
from llm_client import LLMClient

DEFAULT_MODEL = {"vllm": "qwen3.5-4b-gptq", "mlx": "mlx-community/gemma-4-12B-it-8bit", "evren": "gemma-4-31b"}
PROMPT = ("Bu bir mobil uygulama ekran görüntüsü. Yalnızca geçerli JSON döndür: "
          '{"screen_type": "login|home|list|form|detail|payment|settings|other", '
          '"design_style": "modern|dated|mixed", '
          '"perceived_complexity": 1-5 arası tam sayı (1 çok sade, 5 çok karmaşık), '
          '"text_amount": "low|medium|high"}')
lock = threading.Lock()


def ask(client, model, path):
    im = Image.open(path)
    fmt = (im.format or "PNG").lower()
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    b = base64.b64encode(buf.getvalue()).decode()
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}},
        {"type": "text", "text": PROMPT}]}]
    r = client.chat(msgs, model, tag="rq2_vlm", max_tokens=200)
    return r["content"], fmt


def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0)) if m else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="vllm", choices=list(DEFAULT_MODEL))
    ap.add_argument("--model")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    model = args.model or DEFAULT_MODEL[args.endpoint]
    client = LLMClient(args.endpoint, timeout=300)
    out = ROOT / ("data/processed/rq2_vlm.jsonl" if args.endpoint == "vllm"
                  else f"data/processed/rq2_vlm_{args.endpoint}.jsonl")
    done = set()
    if out.exists():
        done = {d["file"] for d in map(json.loads, filter(None, out.read_text().splitlines())) if "result" in d}
    feats = [r["file"] for r in csv.DictReader(open(ROOT / "data/processed/rq2_image_features.csv"))]
    todo = [f for f in feats if f not in done]
    print(len(todo), "görsel işlenecek", flush=True)

    def work(fn):
        try:
            raw, fmt = ask(client, model, RAW / "images" / fn)
            try:
                res = parse(raw)
            except ValueError:
                res = {}
            rec = {"file": fn, "model": model, "raw": raw, "result": res}
        except Exception as e:
            rec = {"file": fn, "model": model, "error": f"{type(e).__name__}: {str(e)[:150]}"}
        with lock:
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, todo))
    print("bitti", flush=True)


if __name__ == "__main__":
    main()
