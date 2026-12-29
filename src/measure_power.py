"""Etiketleme sırasında Ubuntu'da güç ölçümü: GPU (nvidia-smi power.draw) ve işlemci paketi (Intel RAPL), saniyede bir.

Önce --idle saniye boşta ölçer, sonra verilen komutu çalıştırıp bitene kadar ölçer.
Çıktı: results/cost/power_<tag>.csv (phase, t, gpu_w, cpu_w)
Kullanım: .venv/bin/python src/measure_power.py --tag gpu_qwen4b --idle 120 -- <komut ...>
"""
import argparse
import csv
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAPL = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
RAPL_MAX = Path("/sys/class/powercap/intel-rapl:0/max_energy_range_uj")


def gpu_w():
    out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return float(out.splitlines()[0])


def rapl_uj():
    try:
        return int(RAPL.read_text())
    except (PermissionError, FileNotFoundError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--idle", type=int, default=120)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    wrap = int(RAPL_MAX.read_text()) if rapl_uj() is not None else None
    out = ROOT / f"results/cost/power_{a.tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "t", "gpu_w", "cpu_w"])
        t0 = time.time()
        last_e, last_t = rapl_uj(), time.time()

        def sample(phase):
            nonlocal last_e, last_t
            time.sleep(1)
            e, t = rapl_uj(), time.time()
            cpu = None
            if e is not None and last_e is not None:
                d = e - last_e if e >= last_e else e + wrap - last_e
                cpu = d / 1e6 / (t - last_t)
            last_e, last_t = e, t
            w.writerow([phase, round(t - t0, 2), gpu_w(), None if cpu is None else round(cpu, 2)])
            fh.flush()

        end = time.time() + a.idle
        while time.time() < end:
            sample("idle")
        p = subprocess.Popen(cmd, cwd=ROOT)
        while p.poll() is None:
            sample("load")
    print("bitti:", out, "çıkış kodu", p.returncode)


if __name__ == "__main__":
    main()
