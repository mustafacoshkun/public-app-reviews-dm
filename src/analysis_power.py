"""Kurum içi GPU ve uç cihaz kurulumlarında ölçülen güçten 10.000 metin başına enerji ve elektrik maliyeti.

Girdi : results/cost/power_gpu_qwen4b.csv (measure_power.py; GPU + işlemci paketi, saniyede bir)
        data/raw/power_mac.txt (macOS powermetrics; CPU + GPU + ANE birleşik gücü, saniyede bir)
        results/cost/power_edge_gemma12b_phases.csv (boşta / yük dönemlerinin UTC zamanları)
        data/processed/annotations/power_*.jsonl (ölçüm çalıştırmalarının geçerli çıktı sayısı)
Fiyat : Eurostat nrg_pc_205, Türkiye, konut dışı, 2026-S1, 20-499 MWh, KDV hariç (doi:10.2908/NRG_PC_205)
Çıktı : results/cost/power_summary.csv
Kullanım: .venv/bin/python src/analysis_power.py
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "results/cost"
PRICE_TRY, PRICE_EUR = 3.975, 0.0763


def n_texts(run):
    rows = [json.loads(x) for x in (ROOT / f"data/processed/annotations/{run}.jsonl").read_text().splitlines() if x]
    return len({r["review_id"] for r in rows}), len({r["review_id"] for r in rows if "result" in r})


def mac_samples():
    ts, out = None, []
    for line in (ROOT / "data/raw/power_mac.txt").read_text().splitlines():
        m = re.match(r"\*\*\* Sampled system activity \((.+?)\) \(", line)
        if m:
            ts = datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z").astimezone(timezone.utc)
        m = re.match(r"Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW", line)
        if m and ts is not None:
            out.append((ts, int(m.group(1)) / 1000))
    return pd.DataFrame(out, columns=["ts", "w"])


def main():
    g = pd.read_csv(C / "power_gpu_qwen4b.csv")
    g["w"] = g.gpu_w + g.cpu_w
    gl = g[g.phase == "load"]
    gpu_secs = gl.t.max() - gl.t.min()
    m = mac_samples()
    ph = pd.read_csv(C / "power_edge_gemma12b_phases.csv")
    win = {r.phase: (pd.Timestamp(r.start_utc, tz="UTC"), pd.Timestamp(r.end_utc, tz="UTC")) for r in ph.itertuples()}
    sel = {k: m[(m.ts >= a) & (m.ts < b)] for k, (a, b) in win.items()}
    mac_secs = (win["load"][1] - win["load"][0]).total_seconds()
    rows = []
    for setting, run, idle_w, load_w, secs, n_samp, comp in [
        ("on_premise_gpu", "power_gpu_qwen4b", g[g.phase == "idle"].w.mean(), gl.w.mean(), gpu_secs, len(gl),
         "GPU board + CPU package (RAPL)"),
        ("edge_device", "power_edge_gemma12b", sel["idle"].w.mean(), sel["load"].w.mean(), mac_secs, len(sel["load"]),
         "CPU + GPU + ANE (powermetrics)")]:
        n, ok = n_texts(run)
        h10k = 10000 / (n / secs * 3600)
        kwh = load_w * h10k / 1000
        rows.append({"setting": setting, "components": comp, "n_texts": n, "n_valid": ok, "load_seconds": secs,
                     "load_samples": n_samp, "idle_w": idle_w, "load_w": load_w, "texts_per_hour": n / secs * 3600,
                     "hours_per_10k": h10k, "kwh_per_10k": kwh, "try_per_10k": kwh * PRICE_TRY,
                     "eur_per_10k": kwh * PRICE_EUR, "price_try_kwh": PRICE_TRY, "price_eur_kwh": PRICE_EUR})
    r = pd.DataFrame(rows)
    r.to_csv(C / "power_summary.csv", index=False)
    print(r.round(3).T.to_string())


if __name__ == "__main__":
    main()
