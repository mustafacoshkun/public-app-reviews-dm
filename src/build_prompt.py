"""codebook.txt'den etiketleme istemini üretir ve model yanıtlarını doğrular.

- Yalnızca Bölüm 1-5 kullanılır.
- <!-- prompt:exclude --> blokları ve kaynak gösterimleri (ör. "(pontiki_2014_semeval)") çıkarılır.
- <!-- prompt:detailed-only --> blokları ve `uninstall_type` geçen satırlar yalnızca "detailed" varyantta kalır.
- Üretilen istemler prompts/ altına yazılır (depoya girer; istem değişiklikleri izlenebilir).

Kullanım:
  .venv/bin/python src/build_prompt.py          # prompts/annotate_simple.txt ve annotate_detailed.txt üretir
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODEBOOK = ROOT / "codebook.txt"
PROMPTS = ROOT / "prompts"

CATEGORIES = ["system_quality", "information_quality", "service_quality", "use",
              "user_satisfaction", "net_benefits", "underlying_service"]
SENTIMENTS = ["positive", "negative", "neutral", "mixed"]
FLAGS = ["mandatory_use", "version_comparison", "feature_request", "ambiguous"]
VARIANTS = ("simple", "detailed")

CITATION = re.compile(r"\s*\((?:[^()]*\b[a-z]+_\d{4}_[a-z]+\b[^()]*|yazar onayı[^()]*)\)")
SECTION = re.compile(r"^## (\d+)\. ", re.M)


def codebook_version():
    m = re.search(r"TASLAK (v[\d.]+)|Kod Kitabı.*?(v[\d.]+)", CODEBOOK.read_text())
    return next(g for g in m.groups() if g) if m else "unknown"


def codebook_body(variant):
    assert variant in VARIANTS
    text = CODEBOOK.read_text(encoding="utf-8")
    starts = [(int(m.group(1)), m.start()) for m in SECTION.finditer(text)]
    s1 = next(pos for n, pos in starts if n == 1)
    s6 = next(pos for n, pos in starts if n == 6)
    body = text[s1:s6]
    body = re.sub(r"<!-- prompt:exclude -->.*?<!-- /prompt:exclude -->\n?", "", body, flags=re.S)
    if variant == "simple":
        body = re.sub(r"<!-- prompt:detailed-only -->.*?<!-- /prompt:detailed-only -->\n?", "",
                      body, flags=re.S)
        body = "\n".join(l for l in body.split("\n") if "uninstall_type" not in l)
    body = re.sub(r"<!-- /?prompt:[a-z-]+ -->\n?", "", body)
    body = CITATION.sub("", body)
    body = body.replace(" (yalnızca ayrıntılı varyant, Bölüm 9)", "")
    body = body.replace("Yalnızca ayrıntılı varyant; silme/kaldırma geçiyorsa", "Silme/kaldırma geçiyorsa")
    return re.sub(r"\n{3,}", "\n\n", body).strip()


def output_spec(variant):
    ex = [{"id": "r1", "labels": ["system_quality:negative", "user_satisfaction:positive"],
           "flags": ["version_comparison"]},
          {"id": "r2", "labels": ["irrelevant"]},
          {"id": "r3", "labels": ["net_benefits:positive"], "government_attitude": "positive"}]
    if variant == "detailed":
        ex.append({"id": "r4", "labels": ["system_quality:negative", "use:neutral"],
                   "uninstall_type": "troubleshooting"})
    example = json.dumps({"results": ex}, ensure_ascii=False)
    lines = [
        "## Çıktı biçimi",
        "Girdi, `id` ve `text` alanlarından oluşan bir JSON yorum listesidir. Her yorum için bir sonuç üret.",
        "Yalnızca aşağıdaki biçimde geçerli bir JSON nesnesi döndür; açıklama, markdown veya ek metin yazma.",
        "", example, "",
        "- `labels`: \"kategori:duygu\" biçiminde metinler. Yorum ilgisizse yalnızca [\"irrelevant\"].",
        f"- kategori: {', '.join(CATEGORIES)}",
        f"- duygu: {', '.join(SENTIMENTS)}",
        "- Bir kategori en fazla bir kez yer alır.",
        f"- `flags`: yalnızca true olan işaretler ({', '.join(FLAGS)}); hiçbiri yoksa alanı yazma.",
        "- `government_attitude`: yalnızca varsa yaz (\"positive\" veya \"negative\").",
    ]
    if variant == "detailed":
        lines.append("- `uninstall_type`: yalnızca silme/kaldırma geçiyorsa yaz "
                     "(\"abandonment\" veya \"troubleshooting\").")
    lines.append("- Girdideki her `id` çıktıda tam olarak bir kez, aynı yazımla yer almalıdır.")
    return "\n".join(lines)


def system_prompt(variant):
    head = ("Sen Türkiye'deki kamu mobil uygulamalarına yazılmış Google Play yorumlarını aşağıdaki "
            "kod kitabına göre etiketleyen bir uzmansın. Kod kitabındaki tanımlara, örneklere ve karar "
            "kurallarına sıkı sıkıya uy. Yalnızca yorum metnine bak.")
    return f"{head}\n\n# KOD KİTABI\n\n{codebook_body(variant)}\n\n{output_spec(variant)}\n"


def user_message(batch):
    """batch: [{"id": ..., "text": ...}] → model için kullanıcı mesajı."""
    return json.dumps([{"id": b["id"], "text": b["text"]} for b in batch], ensure_ascii=False)


def prompt_hash(variant):
    return hashlib.sha256(system_prompt(variant).encode()).hexdigest()[:12]


def parse_json(content):
    """Model çıktısından JSON nesnesini çıkarır (```json bloklarını tolere eder)."""
    s = content.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    if not s.startswith("{"):
        i, j = s.find("{"), s.rfind("}")
        if i >= 0 and j > i:
            s = s[i:j + 1]
    return json.loads(s)


def normalize_item(r, variant):
    """Kısa biçimi doğrulayıp tam biçime çevirir. Döner: (tam_sonuç veya None, hata listesi)."""
    errs = []
    labels = r.get("labels")
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        return None, ["labels boş veya metin listesi değil"]
    irrelevant = labels == ["irrelevant"]
    pairs = []
    if not irrelevant:
        for x in labels:
            cat, _, sent = x.partition(":")
            if cat not in CATEGORIES:
                errs.append(f"geçersiz kategori {cat}")
            elif sent not in SENTIMENTS:
                errs.append(f"geçersiz duygu {x}")
            else:
                pairs.append({"category": cat, "sentiment": sent})
        if len({p["category"] for p in pairs}) != len(pairs):
            errs.append("tekrarlanan kategori")
    flags = r.get("flags", [])
    if not isinstance(flags, list) or any(f not in FLAGS for f in flags):
        errs.append(f"geçersiz flags {flags}")
        flags = []
    gov = r.get("government_attitude")
    if gov not in (None, "positive", "negative"):
        errs.append("geçersiz government_attitude")
    uni = r.get("uninstall_type")
    if variant == "detailed" and uni not in (None, "abandonment", "troubleshooting"):
        errs.append("geçersiz uninstall_type")
    if errs:
        return None, errs
    full = {"labels": pairs, "irrelevant": irrelevant, **{f: f in flags for f in FLAGS},
            "government_attitude": gov}
    if variant == "detailed":
        full["uninstall_type"] = uni
    return full, []


def validate_batch(content, batch_ids, variant):
    """Döner: (geçerli sonuçlar {id: tam biçim}, hatalar {id: [..]}). Ayrıştırılamazsa tüm id'ler hatalı."""
    try:
        obj = parse_json(content)
        if isinstance(obj, dict) and "results" in obj:
            results = obj["results"]
        elif isinstance(obj, dict) and len(batch_ids) == 1 and obj.get("id") in batch_ids:
            results = [obj]
        else:
            results = obj["results"] if isinstance(obj, dict) else obj
        assert isinstance(results, list)
    except Exception as e:
        return {}, {i: [f"ayrıştırılamadı: {type(e).__name__}"] for i in batch_ids}
    ok, bad = {}, {}
    seen = {}
    for r in results:
        if isinstance(r, dict) and r.get("id") in batch_ids:
            seen.setdefault(r["id"], []).append(r)
    for i in batch_ids:
        rs = seen.get(i, [])
        if len(rs) != 1:
            bad[i] = ["eksik" if not rs else "tekrarlı id"]
            continue
        full, errs = normalize_item(rs[0], variant)
        if errs:
            bad[i] = errs
        else:
            ok[i] = full
    return ok, bad


def main():
    PROMPTS.mkdir(exist_ok=True)
    ver = codebook_version()
    for v in VARIANTS:
        p = PROMPTS / f"annotate_{v}.txt"
        p.write_text(system_prompt(v), encoding="utf-8")
        print(f"{p.relative_to(ROOT)}  (kod kitabı {ver}, hash {prompt_hash(v)}, "
              f"{len(system_prompt(v))} karakter)")


if __name__ == "__main__":
    main()
