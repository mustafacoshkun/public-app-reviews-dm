"""Tüm modeller için tek istemci (OpenAI uyumlu /chat/completions).

Uç noktalar config.yaml'dan okunur: evren, vllm, mlx.
- Düşünme modu her istekte kapatılır (chat_template_kwargs.enable_thinking=false).
- temperature ve seed config'den sabit.
- Her çağrı data/raw/llm_calls.sqlite'a kaydedilir: istem, ham yanıt, model adları, kullanım, süre.
- EVREN kota başlıkları okunur; sınıra yaklaşınca sıfırlanma zamanına kadar beklenir.
- 429'da Retry-After'a uyulur; ağ/5xx hatalarında üstel geri çekilme.

Örnek:
    from llm_client import LLMClient
    c = LLMClient("evren")
    r = c.chat([{"role": "user", "content": "merhaba"}], model="qwen3.8-flash-next", tag="test")
    print(r["content"])
"""
import base64
import json
import mimetypes
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    call_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT, endpoint TEXT, model_requested TEXT, model_routed TEXT,
    tag TEXT, status INTEGER, latency_s REAL, attempt INTEGER,
    prompt_tokens INTEGER, completion_tokens INTEGER, reasoning_tokens INTEGER,
    cached_tokens INTEGER, request_id TEXT,
    request_json TEXT, response_json TEXT, error TEXT
);
CREATE INDEX IF NOT EXISTS idx_calls_tag ON llm_calls(tag);
"""

MINUTE_TOKEN_FLOOR = 100_000
DAILY_TOKEN_FLOOR = 300_000


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def image_part(path):
    """Yerel görseli OpenAI uyumlu image_url parçasına çevirir (base64 data URI)."""
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


class LLMClient:
    def __init__(self, endpoint, log_db=None, timeout=180, max_retries=6):
        ep = CFG["endpoints"][endpoint]
        self.endpoint = endpoint
        self.base_url = ep["base_url"].rstrip("/")
        key_env = ep.get("api_key_env")
        key = os.environ.get(key_env) if key_env else None
        if key_env and not key:
            raise RuntimeError(f"Ortam değişkeni eksik: {key_env}")
        self.headers = {"Content-Type": "application/json"}
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        self.max_parallel = ep.get("max_parallel", 4)
        self.timeout = timeout
        self.max_retries = max_retries
        self.gen = CFG["generation"]

        db = Path(log_db or ROOT / "data/raw/llm_calls.sqlite")
        db.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db, check_same_thread=False)
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()
        self._quota = {}
        self._pause_until = 0.0

    def _update_quota(self, h):
        def num(k):
            v = h.get(k)
            try:
                return float(v) if v is not None else None
            except ValueError:
                return None
        q = {"min_remaining": num("X-RateLimit-Remaining-Tokens"),
             "min_reset": num("X-RateLimit-Reset"),
             "day_remaining": num("X-Evren-Daily-Remaining-Tokens"),
             "day_reset": num("X-Evren-Daily-Reset")}
        with self._lock:
            self._quota.update({k: v for k, v in q.items() if v is not None})
            now = time.time()
            if q["day_remaining"] is not None and q["day_remaining"] < DAILY_TOKEN_FLOOR:
                self._pause_until = max(self._pause_until, (q["day_reset"] or now + 3600) + 5)
                print(f"[kota] günlük token azaldı ({q['day_remaining']:.0f}); "
                      f"{datetime.fromtimestamp(self._pause_until)} saatine kadar bekleniyor", flush=True)
            elif q["min_remaining"] is not None and q["min_remaining"] < MINUTE_TOKEN_FLOOR:
                self._pause_until = max(self._pause_until, (q["min_reset"] or now + 60) + 1)

    def _wait_if_paused(self):
        while True:
            with self._lock:
                wait = self._pause_until - time.time()
            if wait <= 0:
                return
            time.sleep(min(wait, 60))

    @property
    def quota(self):
        with self._lock:
            return dict(self._quota)

    def _log(self, **row):
        cols = ", ".join(row)
        qs = ", ".join("?" for _ in row)
        with self._lock:
            self._db.execute(f"INSERT INTO llm_calls ({cols}) VALUES ({qs})", list(row.values()))
            self._db.commit()

    def chat(self, messages, model, tag=None, max_tokens=4096, response_format=None,
             extra=None):
        payload = {
            "model": model, "messages": messages,
            "temperature": self.gen["temperature"], "seed": self.gen["seed"],
            "max_tokens": max_tokens,
        }
        if not self.gen.get("thinking", False):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if response_format:
            payload["response_format"] = response_format
        if extra:
            payload.update(extra)

        url = f"{self.base_url}/chat/completions"
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            self._wait_if_paused()
            t0 = time.time()
            status, body, err, hdr = None, None, None, {}
            try:
                r = requests.post(url, headers=self.headers, json=payload, timeout=self.timeout)
                status, hdr = r.status_code, r.headers
                body = r.text
                self._update_quota(hdr)
            except requests.RequestException as e:
                err = f"{type(e).__name__}: {e}"
            latency = time.time() - t0

            data = None
            if status == 200:
                try:
                    data = json.loads(body)
                except json.JSONDecodeError as e:
                    err = f"JSONDecodeError: {e}"
            usage = (data or {}).get("usage") or {}
            self._log(
                ts_utc=utc_now(), endpoint=self.endpoint, model_requested=model,
                model_routed=(data or {}).get("model"), tag=tag, status=status,
                latency_s=round(latency, 3), attempt=attempt,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                request_id=hdr.get("X-Request-Id"),
                request_json=json.dumps(payload, ensure_ascii=False),
                response_json=body, error=err)

            if data is not None:
                msg = data["choices"][0]["message"]
                return {"content": msg.get("content") or "", "model": data.get("model"),
                        "usage": usage, "latency_s": latency,
                        "finish_reason": data["choices"][0].get("finish_reason")}

            last_err = err or f"HTTP {status}: {(body or '')[:300]}"
            if status is not None and 400 <= status < 500 and status != 429:
                raise RuntimeError(last_err)
            if status == 429 and hdr.get("Retry-After"):
                wait = float(hdr["Retry-After"])
            else:
                wait = min(4 * 2 ** (attempt - 1), 120)
            print(f"[{self.endpoint}] deneme {attempt} başarısız ({last_err[:120]}); {wait:.0f}s",
                  flush=True)
            time.sleep(wait)
        raise RuntimeError(f"Yeniden deneme sınırı aşıldı: {last_err}")

    def chat_many(self, jobs, max_workers=None):
        """jobs: chat() için kwargs sözlükleri listesi. Sırayı koruyarak sonuç (veya istisna) döner."""
        workers = min(max_workers or self.max_parallel, self.max_parallel)

        def run(job):
            try:
                return self.chat(**job)
            except Exception as e:
                return e
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(run, jobs))
