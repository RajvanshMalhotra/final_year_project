"""One function the rest of the code talks to: generate(messages) -> text.

Groq serves open models behind an OpenAI-style API. To swap the model, change MODEL
(or pass model=...). To swap the provider, change BASE_URL + the key.

The key is read from GROQ_API_KEY, then ~/.groq_key, then Colab secrets. Never printed.
"""
from __future__ import annotations

import json
import os
import pathlib
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")


def _key() -> str:
    if os.environ.get("LLM_API_KEY"):              # e.g. "EMPTY" for our own vLLM server
        return os.environ["LLM_API_KEY"].strip()
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"].strip()
    f = pathlib.Path.home() / ".groq_key"
    if f.exists():
        return f.read_text().strip()
    try:
        from google.colab import userdata  # type: ignore
        return userdata.get("GROQ_API_KEY").strip()
    except Exception:
        raise RuntimeError("No Groq key: set GROQ_API_KEY, write ~/.groq_key, or add a Colab secret GROQ_API_KEY")


def _post(path: str, body: dict | None, timeout: float = 180):
    req = urllib.request.Request(BASE_URL + path, data=json.dumps(body).encode() if body else None,
                                 method="POST" if body else "GET",
                                 headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json",
                                          "User-Agent": "kernel-agent/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# Sarvam Token Factory prices, INR per 1M tokens (input, output), read from the models page on 2 Dec 2026.
SARVAM_PRICE_INR = {"deepseekv4.1-flash-1017": (14.0, 55.0), "glm5.3-flash": (13.5, 45.0), "glm5.3": (126.0, 390.0)}
SPEND_FILE = pathlib.Path(os.environ.get("LLM_SPEND_FILE", pathlib.Path.home() / "gpu_research" / "sarvam_spend.json"))


def _spend_check_and_add(model: str, prompt_tokens, completion_tokens, add: bool) -> float:
    """Hard budget guard. LLM_BUDGET_INR = the cap for THIS run (e.g. 20 for the test). Refuses calls past the cap.
    Spend is recorded per run label (LLM_SPEND_LABEL) and in total, in SPEND_FILE."""
    import fcntl
    cap = float(os.environ.get("LLM_BUDGET_INR", "0") or 0)
    label = os.environ.get("LLM_SPEND_LABEL", "unlabelled")
    SPEND_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SPEND_FILE, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        data = json.loads(f.read() or "{}")
        run = data.setdefault(label, {"inr": 0.0, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        if add:
            pin, pout = SARVAM_PRICE_INR[model]
            cost = ((prompt_tokens or 0) * pin + (completion_tokens or 0) * pout) / 1e6
            run["inr"] += cost; run["calls"] += 1
            run["prompt_tokens"] += prompt_tokens or 0; run["completion_tokens"] += completion_tokens or 0
            data["TOTAL_INR"] = data.get("TOTAL_INR", 0.0) + cost
            f.seek(0); f.truncate(); f.write(json.dumps(data, indent=1))
        elif cap <= 0 or run["inr"] >= cap:
            raise RuntimeError(f"Sarvam budget stop: run '{label}' spent ₹{run['inr']:.2f} of cap ₹{cap:.2f}")
        return run["inr"]


def _sarvam_generate(messages, model, temperature, max_tokens) -> dict:
    """DeepSeek V4.1 Flash served by Sarvam AI, called exactly as in Sarvam's example:
    SarvamAI(api_subscription_key=...).chat.completions_v2(model=..., messages=..., ...)."""
    from sarvamai import SarvamAI
    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not key:
        raise RuntimeError("SARVAM_API_KEY is not set")
    if model not in SARVAM_PRICE_INR:
        raise RuntimeError(f"no price recorded for {model}; add it to SARVAM_PRICE_INR before spending money")
    _spend_check_and_add(model, 0, 0, add=False)          # refuse before the call if the cap is reached
    t0 = time.time()
    r = SarvamAI(api_subscription_key=key).chat.completions_v2(
        model=model, messages=messages, temperature=temperature, top_p=0.95, max_tokens=max_tokens)
    u = getattr(r, "usage", None)
    _spend_check_and_add(model, getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None), add=True)
    return {"text": r.choices[0].message.content or "", "model": model,
            "prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None),
            "seconds": round(time.time() - t0, 2)}


_HF = {}
_HF_LOCK = __import__("threading").Lock()


def _hf_generate(messages, model_dir, temperature, max_tokens, seed) -> dict:
    """Our own trained student (a local Hugging Face model folder) inside the same agent loop."""
    with _HF_LOCK:                                    # one model, one generation at a time
        import torch                                  # imported under the lock: transformers' lazy import is not
        from transformers import AutoModelForCausalLM, AutoTokenizer   # thread-safe (step B r1 crashed on it)
        if model_dir not in _HF:
            tok = AutoTokenizer.from_pretrained(model_dir)
            mdl = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
            _HF[model_dir] = (tok, mdl)
        tok, mdl = _HF[model_dir]
        t0 = time.time()
        # text first, then tokenize (newer transformers return a dict-like object from apply_chat_template)
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            out = mdl.generate(ids, max_new_tokens=min(max_tokens, 2048), do_sample=True, temperature=temperature,
                               top_p=0.95, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        return {"text": text, "model": model_dir, "prompt_tokens": ids.shape[1],
                "completion_tokens": out.shape[1] - ids.shape[1], "seconds": round(time.time() - t0, 2)}


def list_models() -> list[str]:
    return sorted(m["id"] for m in _post("/models", None)["data"])


def generate(messages: list[dict], model: str | None = None, temperature: float = 0.7,
             max_tokens: int = 8192, seed: int | None = None, retries: int = 8, provider: str | None = None) -> dict:
    """Returns {"text", "model", "prompt_tokens", "completion_tokens", "seconds"}.
    provider: 'hf' (our local student), 'sarvam' (teacher via API), or None = LLM_PROVIDER env / OpenAI-style HTTP."""
    provider = provider or os.environ.get("LLM_PROVIDER")
    if provider == "hf":
        return _hf_generate(messages, model or MODEL, temperature, max_tokens, seed)
    if provider == "sarvam":
        wait = 5.0
        for attempt in range(retries):
            try:
                return _sarvam_generate(messages, model or MODEL, temperature, max_tokens)
            except Exception as e:  # SDK raises its own types; back off on any transient failure
                if "budget stop" in str(e):
                    raise                       # never retry past the money cap
                if attempt == retries - 1:
                    raise RuntimeError(f"Sarvam call failed: {str(e)[:300]}") from None
                time.sleep(wait)
                wait = min(wait * 2, 120)
    body = {"model": model or MODEL, "messages": messages, "temperature": temperature,
            "max_completion_tokens": max_tokens}
    if seed is not None:
        body["seed"] = seed
    wait = 5.0
    for attempt in range(retries):
        t0 = time.time()
        try:
            r = _post("/chat/completions", body)
            u = r.get("usage", {})
            return {"text": r["choices"][0]["message"].get("content") or "", "model": r.get("model", body["model"]),
                    "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                    "seconds": round(time.time() - t0, 2)}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < retries - 1:   # rate limit / busy: back off
                ra = e.headers.get("retry-after")
                time.sleep(float(ra) if ra and ra.replace(".", "").isdigit() else wait)
                wait = min(wait * 2, 120)
                continue
            raise RuntimeError(f"LLM HTTP {e.code}: {e.read()[:300]!r}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(wait)
                wait = min(wait * 2, 120)
                continue
            raise
    raise RuntimeError("unreachable")
