"""RQ4 patlama günü elle doğrulama arayüzü. label_tool_reply.py'nin uyarlaması; yalnız standart kütüphane.

Kullanım (Ubuntu'da):
  .venv/bin/python src/label_tool_burst.py --host 0.0.0.0 --port 8765     # Mac tarayıcısından: http://<ubuntu-ip>:8765
Girdi : gold/samples/rq4_burst_check.csv (src/analysis_rq4.py üretir; en yüksek z'li 10 patlama günü x 5 olumsuz yorum)
        Sürüme yakınlık ve z değeri GÖSTERİLMEZ (kör); yalnız uygulama kodu, tarih ve yorum metni.
Çıktı : gold/labels/rq4_burst_check.jsonl (id=review_id, label, unsure, ts; aynı id için son satır geçerli)
Kısayollar: 1-2 etiket, U emin değilim, ← geri, → ileri. Bitince Ctrl+C.
"""
import argparse
import csv
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gold/samples/rq4_burst_check.csv"
OUT = ROOT / "gold/labels/rq4_burst_check.jsonl"

CLASSES = [
    ("outage", {"tr": ("Kesinti / arıza", "Uygulama açılmıyor, giriş yapılamıyor, hata veriyor, çöküyor, hizmet çalışmıyor (o anki teknik sorun)."),
                "en": ("Outage / malfunction", "App won't open, login fails, errors, crashes, service not working (a technical problem at that time).")}),
    ("not_outage", {"tr": ("Kesinti değil", "Tasarım/güncelleme beğenilmedi, içerik, politika, sonuç/karar, genel memnuniyetsizlik."),
                    "en": ("Not an outage", "Dislikes design/update, content, policy, outcome/decision, general dissatisfaction.")}),
]
UI = {"tr": {"title": "Patlama günü doğrulama (RQ4)", "progress": "Etiketlenen", "unsure": "Emin değilim (U)", "back": "← Geri",
             "next": "İleri →", "done": "Tamamlandı. Sunucuyu durdurabilirsiniz.",
             "guide": "Bu yorum o gün yaşanan bir teknik sorunu (kesinti/arıza) mı anlatıyor?", "item": "Yorum"},
      "en": {"title": "Burst-day check (RQ4)", "progress": "Labeled", "unsure": "Not sure (U)", "back": "← Back", "next": "Next →",
             "done": "All done. You can stop the server.",
             "guide": "Does this review describe a technical problem (outage/malfunction) on that day?", "item": "Review"}}

HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reply labeling</title><style>
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1d2330}
.wrap{max-width:820px;margin:24px auto;padding:0 16px}
h1{font-size:18px;margin:0 0 4px}.guide{color:#555;font-size:13px;margin-bottom:12px}
.bar{height:8px;background:#dde1e8;border-radius:4px;overflow:hidden;margin:6px 0 14px}.bar>i{display:block;height:100%;background:#2d6cdf;width:0}
.card{background:#fff;border-radius:10px;padding:20px;box-shadow:0 1px 3px rgba(0,0,0,.12)}
.meta{color:#666;font-size:13px;margin-bottom:8px}
#text{font-size:19px;line-height:1.5;white-space:pre-wrap;min-height:90px}
.opts{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:16px}
button.opt{text-align:left;padding:12px;border:2px solid #cfd5df;background:#fff;border-radius:8px;cursor:pointer;font-size:15px}
button.opt:hover{border-color:#2d6cdf}button.opt.sel{border-color:#2d6cdf;background:#e8f0fe}
button.opt small{display:block;color:#555;font-size:12px;margin-top:4px;font-weight:normal}
.k{display:inline-block;background:#1d2330;color:#fff;border-radius:4px;padding:0 6px;margin-right:6px;font-size:12px}
.row{display:flex;justify-content:space-between;align-items:center;margin-top:14px;gap:8px}
button.nav{padding:8px 14px;border:1px solid #cfd5df;background:#fff;border-radius:6px;cursor:pointer}
label{font-size:14px}
</style></head><body><div class="wrap">
<h1 id="title"></h1><div class="guide" id="guide"></div>
<div class="bar"><i id="bar"></i></div><div class="meta" id="meta"></div>
<div class="card"><div class="meta" id="idx"></div><div id="text"></div><div class="opts" id="opts"></div>
<div class="row"><button class="nav" id="back"></button><label><input type="checkbox" id="unsure"> <span id="ulabel"></span></label>
<button class="nav" id="next"></button></div></div></div>
<script>
const lang=new URLSearchParams(location.search).get('lang')==='en'?'en':'tr';
let items=[],labels={},i=0,cfg=null;
async function load(){cfg=await (await fetch('/api/config?lang='+lang)).json();
 const d=await (await fetch('/api/items')).json();items=d.items;labels=d.labels;
 document.getElementById('title').textContent=cfg.ui.title;document.getElementById('guide').textContent=cfg.ui.guide;
 document.getElementById('back').textContent=cfg.ui.back;document.getElementById('next').textContent=cfg.ui.next;
 document.getElementById('ulabel').textContent=cfg.ui.unsure;
 const o=document.getElementById('opts');cfg.classes.forEach((c,n)=>{const b=document.createElement('button');b.className='opt';b.id='b_'+c.key;
  b.innerHTML='<span class="k">'+(n+1)+'</span>'+c.name+'<small>'+c.desc+'</small>';b.onclick=()=>choose(c.key);o.appendChild(b)});
 i=items.findIndex(x=>!labels[x.id]);if(i<0)i=0;render()}
function render(){const it=items[i];const done=Object.keys(labels).length;
 document.getElementById('bar').style.width=(100*done/items.length)+'%';
 document.getElementById('meta').textContent=cfg.ui.progress+': '+done+' / '+items.length+(done===items.length?'  — '+cfg.ui.done:'');
 document.getElementById('idx').textContent=cfg.ui.item+' '+(i+1)+' / '+items.length+'  ·  '+it.ctx;
 document.getElementById('text').textContent=it.text;
 const cur=labels[it.id];cfg.classes.forEach(c=>document.getElementById('b_'+c.key).classList.toggle('sel',cur&&cur.label===c.key));
 document.getElementById('unsure').checked=!!(cur&&cur.unsure)}
async function save(key){const it=items[i];const u=document.getElementById('unsure').checked;
 await fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:it.id,label:key,unsure:u})});
 labels[it.id]={label:key,unsure:u}}
async function choose(key){await save(key);if(i<items.length-1)i++;render()}
document.getElementById('back').onclick=()=>{if(i>0){i--;render()}};
document.getElementById('next').onclick=()=>{if(i<items.length-1){i++;render()}};
document.getElementById('unsure').onchange=async()=>{const c=labels[items[i].id];if(c)await save(c.label)};
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'&&e.target.type!=='checkbox')return;
 if(e.key>='1'&&e.key<=String(cfg.classes.length))choose(cfg.classes[+e.key-1].key);else if(e.key==='ArrowLeft')document.getElementById('back').click();
 else if(e.key==='ArrowRight')document.getElementById('next').click();else if(e.key==='u'||e.key==='U'){const u=document.getElementById('unsure');u.checked=!u.checked;u.onchange()}});
load();
</script></body></html>"""


def read_items():
    return [{"id": r["review_id"], "text": r["content"], "ctx": f'{r["app"]} · {r["date"]} · #{r["burst_id"]}'}
            for r in csv.DictReader(open(SRC, encoding="utf-8"))]


def read_labels():
    lab = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line:
                r = json.loads(line)
                lab[r["id"]] = {"label": r["label"], "unsure": r.get("unsure", False)}
    return lab


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self._send(200, HTML, "text/html")
        elif path == "/api/items":
            self._send(200, json.dumps({"items": read_items(), "labels": read_labels()}, ensure_ascii=False))
        elif path == "/api/config":
            lang = "en" if "lang=en" in self.path else "tr"
            cls = [{"key": k, "name": v[lang][0], "desc": v[lang][1]} for k, v in CLASSES]
            self._send(200, json.dumps({"ui": UI[lang], "classes": cls}, ensure_ascii=False))
        else:
            self._send(404, "{}")

    def do_POST(self):
        if self.path != "/api/label":
            return self._send(404, "{}")
        n = int(self.headers.get("Content-Length", 0))
        d = json.loads(self.rfile.read(n))
        if d.get("label") not in {k for k, _ in CLASSES}:
            return self._send(400, '{"error":"bad label"}')
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": d["id"], "label": d["label"], "unsure": bool(d.get("unsure")),
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, ensure_ascii=False) + "\n")
        self._send(200, '{"ok":true}')

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print(f"Etiketleme arayüzü: http://{a.host}:{a.port}  (İngilizce: ?lang=en)  Durdurmak için Ctrl+C", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
