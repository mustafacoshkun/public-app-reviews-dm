"""Altın standart için yerel etiketleme aracı (yalnızca standart kütüphane).

Kullanım:
  .venv/bin/python src/label_tool.py --batch pilot
  Tarayıcıda: http://127.0.0.1:8765

Girdi : gold/samples/<batch>.jsonl          (yorum metni; git dışı)
Çıktı : gold/labels/<batch>.jsonl           (review_id + etiketler; depoya girer)
        gold/notes/<batch>.jsonl            (serbest notlar; git dışı)
Her kayıtta etiketleme süresi (saniye) tutulur: insan etiketleme maliyeti, LLM maliyetiyle
karşılaştırılacak.
"""
import argparse
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (Path(__file__).parent / "label_tool.html").read_bytes()
GUIDE = (Path(__file__).parent / "label_guide.html").read_bytes()
REVIEW = (Path(__file__).parent / "review_page.html").read_bytes()
VERDICTS = {"model_right", "gold_right", "codebook_unclear"}
CATEGORIES = ["system_quality", "information_quality", "service_quality", "use",
              "user_satisfaction", "net_benefits", "underlying_service"]
SENTIMENTS = {"positive", "negative", "neutral", "mixed"}
FLAGS = ["mandatory_use", "version_comparison", "feature_request", "ambiguous"]
CODEBOOK_VERSION = "v0.3"


def read_jsonl(path):
    if not path.exists():
        return {}
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
    return {r["id"]: r for r in recs}


def write_jsonl(path, recs):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
                   encoding="utf-8")
    tmp.replace(path)


def validate(lab):
    labels = lab.get("labels", [])
    irrelevant = lab.get("irrelevant", False)
    if irrelevant and labels:
        return "irrelevant diğer kategorilerle birlikte kullanılamaz"
    if not irrelevant and not labels:
        return "en az bir kategori seçin ya da irrelevant işaretleyin"
    for x in labels:
        if x.get("category") not in CATEGORIES or x.get("sentiment") not in SENTIMENTS:
            return f"geçersiz etiket: {x}"
    if lab.get("government_attitude") not in (None, "positive", "negative"):
        return "geçersiz government_attitude"
    if lab.get("uninstall_type") not in (None, "abandonment", "troubleshooting"):
        return "geçersiz uninstall_type"
    return None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            return self._send(200, HTML, "text/html")
        if self.path == "/ayrisma":
            return self._send(200, REVIEW, "text/html")
        if self.path == "/api/review_data":
            dpath = self.server.note_path.with_name(f"{self.server.batch}_disagreements.json")
            if not dpath.exists():
                return self._send(404, {"error": "ayrışma dosyası yok"})
            return self._send(200, {"data": json.loads(dpath.read_text(encoding="utf-8")),
                                    "reviews": read_jsonl(self.server.review_path)})
        if self.path in ("/kilavuz", "/etiketleme01kilavuz.html"):
            return self._send(200, GUIDE, "text/html")
        if self.path == "/api/data":
            items = read_jsonl(self.server.sample_path)
            labels = read_jsonl(self.server.label_path)
            notes = read_jsonl(self.server.note_path)
            out = [{"id": i, "text": it["text"], "label": labels.get(i),
                    "note": notes.get(i, {}).get("note", "")} for i, it in items.items()]
            return self._send(200, {"batch": self.server.batch, "items": out,
                                    "codebook_version": CODEBOOK_VERSION})
        self._send(404, {"error": "yok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/review":
            if body.get("verdict") not in VERDICTS or not body.get("id"):
                return self._send(400, {"error": "geçersiz karar"})
            reviews = read_jsonl(self.server.review_path)
            reviews[body["id"]] = {"id": body["id"], "verdict": body["verdict"],
                                   "note": (body.get("note") or "").strip(),
                                   "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            write_jsonl(self.server.review_path, sorted(reviews.values(), key=lambda r: r["id"]))
            return self._send(200, {"ok": True})
        if self.path != "/api/label":
            return self._send(404, {"error": "yok"})
        items = read_jsonl(self.server.sample_path)
        item = items.get(body.get("id"))
        if not item:
            return self._send(400, {"error": "bilinmeyen id"})
        err = validate(body)
        if err:
            with open(self.server.note_path.with_name(f"{self.server.batch}_rejected.log"), "a") as lf:
                lf.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {item['id']} {err}\n")
            return self._send(400, {"error": err})

        labels = read_jsonl(self.server.label_path)
        prev = labels.get(item["id"], {})
        rec = {
            "id": item["id"], "review_id": item["review_id"],
            "labels": body.get("labels", []), "irrelevant": body.get("irrelevant", False),
            **{f: bool(body.get(f)) for f in FLAGS},
            "government_attitude": body.get("government_attitude"),
            "uninstall_type": body.get("uninstall_type"),
            "seconds": round(prev.get("seconds", 0) + float(body.get("seconds", 0)), 1),
            "codebook_version": CODEBOOK_VERSION,
            "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        labels[item["id"]] = rec
        write_jsonl(self.server.label_path, [labels[k] for k in items if k in labels])

        notes = read_jsonl(self.server.note_path)
        if body.get("note", "").strip():
            notes[item["id"]] = {"id": item["id"], "note": body["note"].strip()}
        else:
            notes.pop(item["id"], None)
        write_jsonl(self.server.note_path, [notes[k] for k in items if k in notes])
        self._send(200, {"ok": True, "n_labeled": len(labels)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="yerel ağdan erişim için 0.0.0.0 (kimlik doğrulama yok; yalnızca güvenilir ağda)")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.batch = args.batch
    srv.sample_path = ROOT / "gold/samples" / f"{args.batch}.jsonl"
    srv.label_path = ROOT / "gold/labels" / f"{args.batch}.jsonl"
    srv.note_path = ROOT / "gold/notes" / f"{args.batch}.jsonl"
    srv.review_path = ROOT / "gold/notes" / f"{args.batch}_review.jsonl"
    if not srv.sample_path.exists():
        raise SystemExit(f"Örneklem yok: {srv.sample_path}")
    print(f"Etiketleme aracı: http://{args.host}:{args.port}  (batch: {args.batch}, Ctrl+C ile kapat)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
