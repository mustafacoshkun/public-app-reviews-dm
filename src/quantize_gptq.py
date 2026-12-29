"""Qwen3.5-4B icin GPTQ (W4A16) nicemleme betigi (llm-compressor).

Calistirma (ayri venv: ~/venvs/quant):
    ~/venvs/quant/bin/python src/quantize_gptq.py \
        --model ~/models/Qwen3.5-4B --out ~/models/Qwen3.5-4B-GPTQ-W4A16

Kalibrasyon verisi: tam veri setinden rastgele yorumlar; gold/ altindaki
ornekler (gold01, gold02, gold02_c2, pilot, train_c2) metin eslesmesiyle
DISARIDA birakilir, boylece degerlendirme sizintisi olmaz.
Yorum metni disinda hicbir kimlik bilgisi kullanilmaz.
Kalibrasyon ornekleri gercek etiketleme istemi (kod kitabi + 20 yorum) biciminde
hazirlanir; nicemleme, modelin gercekte gorecegi girdi dagilimina gore yapilir.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import build_prompt as bp


def load_excluded_texts():
    texts = set()
    for f in (ROOT / "gold" / "samples").glob("*.jsonl"):
        for line in f.open(encoding="utf-8"):
            texts.add(json.loads(line)["text"].strip())
    return texts


def short_system_prompt(variant):
    """Kod kitabi govdesi olmadan: yalniz gorev basligi + cikti semasi (~1K token)."""
    head = system_head()
    return f"{head}\n\n{bp.output_spec(variant)}\n"


def system_head():
    return bp.system_prompt('detailed').split('\n\n# KOD K')[0]


def build_calibration(n_samples, batch_size, seed, variant, short_system=False):
    excluded = load_excluded_texts()
    pool = []
    with (ROOT / "data/processed/full/reviews_unique.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r["text"].strip()
            if len(t) >= 30 and t not in excluded:
                pool.append({"id": r["review_id"], "text": t})
    rng = random.Random(seed)
    rng.shuffle(pool)
    system = short_system_prompt(variant) if short_system else bp.system_prompt(variant)
    samples = []
    for i in range(n_samples):
        batch = pool[i * batch_size:(i + 1) * batch_size]
        samples.append([{"role": "system", "content": system},
                        {"role": "user", "content": bp.user_message(batch)}])
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=20, help="istem basina yorum")
    ap.add_argument("--max-seq-len", type=int, default=6144)
    ap.add_argument("--variant", default="detailed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--short-system", action="store_true", help="kod kitabi olmadan kisa sistem istemi (bellek icin)")
    ap.add_argument("--dry-run", action="store_true", help="yalniz kalibrasyon verisini hazirla ve sayilari yaz")
    args = ap.parse_args()

    model_path = str(Path(args.model).expanduser())
    out_path = str(Path(args.out).expanduser())

    from transformers import AutoProcessor, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    chats = build_calibration(args.samples, args.batch_size, args.seed, args.variant, args.short_system)
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for c in chats]
    lens = [len(tok(t).input_ids) for t in texts]
    print(f"kalibrasyon: {len(texts)} ornek, token min/ort/maks = "
          f"{min(lens)}/{sum(lens) // len(lens)}/{max(lens)}")
    if args.dry_run:
        return

    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from transformers import AutoModelForImageTextToText

    ds = Dataset.from_dict({"text": texts}).map(
        lambda ex: tok(ex["text"], max_length=args.max_seq_len, truncation=True,
                       add_special_tokens=False),
        remove_columns=["text"])

    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cpu")

    processor = AutoProcessor.from_pretrained(model_path)

    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["lm_head", "re:.*visual.*", "re:.*mtp.*"],
    )
    oneshot(
        model=model,
        processor=processor,
        dataset=ds,
        recipe=recipe,
        max_seq_length=args.max_seq_len,
        num_calibration_samples=len(ds),
        pipeline="sequential",
    )
    model.save_pretrained(out_path, save_compressed=True)
    tok.save_pretrained(out_path)
    processor.save_pretrained(out_path)
    print("kaydedildi:", out_path)


if __name__ == "__main__":
    main()
