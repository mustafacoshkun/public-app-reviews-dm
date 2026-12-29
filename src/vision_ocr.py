"""RQ2: EVREN dots-ocr ile ekran görüntülerinden metin çıkarımı → metin yoğunluğu.

Çıktı: data/processed/rq2_ocr.jsonl (görsel başına: OCR metni, karakter/sözcük sayısı, orijinal görselin megapikseli başına karakter).
EVREN /v1/ocr ucu (dots-ocr sohbet arayüzünü desteklemez); ham OCR metni bu dosyada saklanır.
/v1/ocr llm_client.chat dışında çağrıldığı için llm_calls.sqlite'a loglanmaz; ham metin jsonl'de. Devam edebilir.
Kullanım: .venv/bin/python src/vision_ocr.py [--workers 3] [--limit N]
"""
import argparse
import base64
import csv
import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from wayback_pilot import RAW, ROOT
from llm_client import LLMClient

MODEL = "dots-ocr"
UPSCALE = 3
lock = threading.Lock()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    client = LLMClient("evren", timeout=300)
    out = ROOT / "data/processed/rq2_ocr.jsonl"
    done = set()
    if out.exists():
        done = {d["file"] for d in map(json.loads, filter(None, out.read_text().splitlines())) if "text" in d}
    feats = [r["file"] for r in csv.DictReader(open(ROOT / "data/processed/rq2_image_features.csv"))]
    todo = [f for f in feats if f not in done][: args.limit]
    print(len(todo), "görsel işlenecek", flush=True)

    def work(fn):
        try:
            im = Image.open(RAW / "images" / fn).convert("RGB")
            buf = io.BytesIO()
            im.resize((im.width * UPSCALE, im.height * UPSCALE), Image.LANCZOS).save(buf, "PNG")
            body = {"model": MODEL, "layout": False,
                    "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}
            r = requests.post(client.base_url + "/ocr", headers=client.headers, json=body, timeout=300)
            r.raise_for_status()
            txt = r.json()["text"].strip()
            mpx = im.width * im.height / 1e6
            rec = {"file": fn, "model": MODEL, "text": txt, "n_chars": len(txt.replace(" ", "").replace("\n", "")),
                   "n_words": len(txt.split()), "mpx": round(mpx, 4)}
            rec["chars_per_mpx"] = round(rec["n_chars"] / mpx, 1) if mpx else None
        except Exception as e:
            rec = {"file": fn, "model": MODEL, "error": f"{type(e).__name__}: {str(e)[:150]}"}
        with lock:
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, todo))
    print("bitti", flush=True)


if __name__ == "__main__":
    main()
