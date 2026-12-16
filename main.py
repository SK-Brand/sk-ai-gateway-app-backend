import os
import time
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

APP_NAME = "SK Creation - AI Gateway"
DEVELOPER = "Satyam Kalaskar"
BRAND = "SK Creation"
VERSION = "1.0.0"

KILO_DEFAULT_URL = "https://api.kilo.ai/api/gateway"
OVH_DEFAULT_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
HORDE_DEFAULT_URL = "https://aihorde.net/api/v2"
OPENROUTER_DEFAULT_URL = "https://openrouter.ai/api/v1"
GOOGLE_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
NVIDIA_DEFAULT_URL = "https://integrate.api.nvidia.com/v1"

app = FastAPI(title=APP_NAME, version=VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    provider: Optional[str] = None
    model: Optional[str] = None
    auto_fallback: bool = True
    system_prompt: Optional[str] = None


def is_app_enabled() -> bool:
    return os.getenv("APP_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")


def maintenance_message() -> str:
    return os.getenv(
        "MAINTENANCE_MESSAGE",
        "Gateway is currently paused by SK Creation. Please try again later.",
    )


def check_kill_switch():
    if not is_app_enabled():
        raise HTTPException(status_code=503, detail=maintenance_message())


def get_providers() -> List[Dict[str, Any]]:
    return [
        {
            "id": "kilo",
            "name": "Kilo Gateway",
            "kind": "openai",
            "base_url": os.getenv("KILO_BASE_URL", KILO_DEFAULT_URL).rstrip("/"),
            "api_key": os.getenv("KILO_API_KEY", "").strip(),
            "default_model": os.getenv("KILO_MODEL", "nvidia/nemotron-3-super-free").strip(),
            "timeout": int(os.getenv("KILO_TIMEOUT", "90")),
            "requires_key": False,
            "slow": False,
        },
        {
            "id": "ovh",
            "name": "OVH AI Endpoints",
            "kind": "openai",
            "base_url": os.getenv("OVH_BASE_URL", OVH_DEFAULT_URL).rstrip("/"),
            "api_key": os.getenv("OVH_API_KEY", "").strip(),
            "default_model": os.getenv("OVH_MODEL", "Meta-Llama-3_3-70B-Instruct").strip(),
            "timeout": int(os.getenv("OVH_TIMEOUT", "90")),
            "requires_key": False,
            "slow": False,
        },
        {
            "id": "openrouter",
            "name": "OpenRouter",
            "kind": "openai",
            "base_url": os.getenv("OPENROUTER_BASE_URL", OPENROUTER_DEFAULT_URL).rstrip("/"),
            "api_key": os.getenv("OPENROUTER_API_KEY", "").strip(),
            "default_model": os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free").strip(),
            "timeout": int(os.getenv("OPENROUTER_TIMEOUT", "90")),
            "requires_key": True,
            "slow": False,
        },
        {
            "id": "google",
            "name": "Google AI Studio",
            "kind": "openai",
            "base_url": os.getenv("GOOGLE_BASE_URL", GOOGLE_OPENAI_URL).rstrip("/"),
            "api_key": (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip(),
            "default_model": os.getenv("GOOGLE_MODEL", "gemini-2.5-flash").strip(),
            "timeout": int(os.getenv("GOOGLE_TIMEOUT", "90")),
            "requires_key": True,
            "slow": False,
        },
        {
            "id": "nvidia",
            "name": "NVIDIA NIM",
            "kind": "openai",
            "base_url": os.getenv("NVIDIA_BASE_URL", NVIDIA_DEFAULT_URL).rstrip("/"),
            "api_key": os.getenv("NVIDIA_API_KEY", "").strip(),
            "default_model": os.getenv("NVIDIA_MODEL", "meta/llama-3.1-8b-instruct").strip(),
            "timeout": int(os.getenv("NVIDIA_TIMEOUT", "90")),
            "requires_key": True,
            "slow": False,
        },
        {
            "id": "horde",
            "name": "AI Horde",
            "kind": "horde",
            "base_url": os.getenv("HORDE_BASE_URL", HORDE_DEFAULT_URL).rstrip("/"),
            "api_key": (os.getenv("HORDE_API_KEY") or "0000000000").strip(),
            "default_model": os.getenv("HORDE_MODEL", "").strip(),
            "timeout": int(os.getenv("HORDE_TIMEOUT", "180")),
            "requires_key": False,
            "slow": True,
        },
    ]


def _headers(p: Dict[str, Any]) -> Dict[str, str]:
    h = {"Content-Type": "application/json", "User-Agent": f"SKCreationGateway/{VERSION}"}
    if p["kind"] == "horde":
        h["apikey"] = p["api_key"] or "0000000000"
        h["Client-Agent"] = f"SKCreationGateway:{VERSION}:server"
    elif p.get("api_key"):
        h["Authorization"] = f"Bearer {p['api_key']}"
    if p["id"] == "openrouter":
        h["X-Title"] = APP_NAME
        h["HTTP-Referer"] = "https://skcreation.local"
    return h


def _is_free_model(item: Dict[str, Any]) -> bool:
    pricing = item.get("pricing")
    if isinstance(pricing, dict):
        try:
            if float(pricing.get("prompt", 1)) == 0 and float(pricing.get("completion", 1)) == 0:
                return True
        except Exception:
            pass
    mid = str(item.get("id") or item.get("name") or "").lower()
    return mid.endswith(":free") or "free" in mid


def fetch_provider_models(p: Dict[str, Any]) -> List[str]:
    base = p["base_url"]
    if p["kind"] == "horde":
        r = requests.get(f"{base}/status/models", params={"type": "text"}, headers=_headers(p), timeout=(10, 25))
        r.raise_for_status()
        items = sorted(r.json(), key=lambda m: m.get("count", 0), reverse=True)
        models = [str(m["name"]).strip() for m in items if m.get("name")]
        return list(dict.fromkeys(models))[:50]

    r = requests.get(f"{base}/models", headers=_headers(p), timeout=(10, 25))
    r.raise_for_status()
    data = r.json()
    raw = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
    out: List[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                mid = str(item.get("id") or item.get("name") or "").removeprefix("models/").strip()
                if not mid:
                    continue
                if p["id"] == "kilo" and not p.get("api_key") and not _is_free_model(item):
                    continue
                out.append(mid)
            elif isinstance(item, str) and item.strip():
                out.append(item.strip())
    deduped = list(dict.fromkeys(out))
    return sorted(deduped, key=lambda m: (not _is_free_model({"id": m}), m.lower()))[:100]


def call_openai_provider(p: Dict[str, Any], model: str, messages: List[Dict[str, str]]) -> tuple[str, str]:
    chosen = (model or p["default_model"] or "").strip()
    if not chosen:
        models = fetch_provider_models(p)
        if not models:
            raise RuntimeError("No model specified or available")
        chosen = models[0]
    url = f"{p['base_url']}/chat/completions"
    r = requests.post(url, json={"model": chosen, "messages": messages}, headers=_headers(p), timeout=(12, p["timeout"]))
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {(r.text or '')[:220]}")
    body = r.json()
    content = body["choices"][0]["message"].get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    reply = str(content or "").strip()
    if not reply:
        raise RuntimeError("Empty response")
    return reply, str(body.get("model") or chosen)


def _format_horde_prompt(messages: List[Dict[str, str]]) -> str:
    parts = []
    for m in messages[-12:]:
        role = m["role"].capitalize()
        parts.append(f"{role}: {m['content']}")
    parts.append("Assistant:")
    return "\n".join(parts)


def call_horde_provider(p: Dict[str, Any], model: str, messages: List[Dict[str, str]]) -> tuple[str, str]:
    base = p["base_url"]
    h = _headers(p)
    payload: Dict[str, Any] = {
        "prompt": _format_horde_prompt(messages),
        "slow_workers": True,
        "params": {"max_length": 350, "temperature": 0.7, "top_p": 0.9, "stop_sequence": ["User:"]},
    }
    chosen = (model or p["default_model"] or "").strip()
    if chosen and chosen.lower() != "any available model":
        payload["models"] = [chosen]

    r = requests.post(f"{base}/generate/text/async", json=payload, headers=h, timeout=(12, 30))
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {(r.text or '')[:220]}")
    job_id = r.json().get("id")
    if not job_id:
        raise RuntimeError("No job id from AI Horde")

    deadline = time.time() + min(p["timeout"], 180)
    while time.time() < deadline:
        time.sleep(3)
        st = requests.get(f"{base}/generate/text/status/{job_id}", headers=h, timeout=(10, 20)).json()
        if st.get("faulted"):
            raise RuntimeError("AI Horde job faulted")
        if st.get("done"):
            gens = st.get("generations") or []
            if not gens:
                raise RuntimeError("No generation returned")
            reply = str(gens[0].get("text") or "").split("\nUser:")[0].strip()
            if not reply:
                raise RuntimeError("Empty generation")
            return reply, str(gens[0].get("model") or chosen or "horde")
    raise RuntimeError("AI Horde timed out while queued")


@app.get("/")
def root():
    return {
        "app": APP_NAME,
        "brand": BRAND,
        "developer": DEVELOPER,
        "version": VERSION,
        "enabled": is_app_enabled(),
    }


@app.get("/status")
def status():
    enabled = is_app_enabled()
    providers = get_providers()
    return {
        "enabled": enabled,
        "message": "OK" if enabled else maintenance_message(),
        "brand": BRAND,
        "developer": DEVELOPER,
        "providers": [
            {
                "id": p["id"],
                "name": p["name"],
                "default_model": p["default_model"],
                "requires_key": p["requires_key"],
                "configured": (not p["requires_key"]) or bool(p["api_key"]),
                "slow": p["slow"],
            }
            for p in providers
        ],
    }


@app.get("/models/{provider_id}")
def get_models(provider_id: str):
    check_kill_switch()
    providers = {p["id"]: p for p in get_providers()}
    p = providers.get(provider_id)
    if not p:
        raise HTTPException(status_code=404, detail="Unknown provider")
    if p["requires_key"] and not p["api_key"]:
        return {"provider": p["id"], "models": [p["default_model"]] if p["default_model"] else [], "note": "Server API key not set"}
    try:
        models = fetch_provider_models(p)
        if p["default_model"] and p["default_model"] not in models:
            models = [p["default_model"]] + models
        return {"provider": p["id"], "models": models}
    except Exception as e:
        fallback_list = [p["default_model"]] if p["default_model"] else []
        return {"provider": p["id"], "models": fallback_list, "warning": str(e)[:200]}


@app.post("/chat")
def chat(req: ChatRequest):
    check_kill_switch()
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    providers = get_providers()
    by_id = {p["id"]: p for p in providers}
    primary = by_id.get((req.provider or "kilo").lower()) or providers[0]

    order = [primary]
    if req.auto_fallback:
        others = [
            p for p in providers
            if p["id"] != primary["id"] and ((not p["requires_key"]) or bool(p["api_key"]))
        ]
        others.sort(key=lambda p: p["slow"])
        order.extend(others)

    sys_text = req.system_prompt or (
        f"You are a helpful AI assistant powered by {BRAND} (developed by {DEVELOPER})."
    )
    formatted_msgs = [{"role": "system", "content": sys_text}] + [
        {"role": m.role, "content": m.content} for m in req.messages[-20:]
    ]

    failures: List[Dict[str, str]] = []
    for idx, p in enumerate(order):
        if p["requires_key"] and not p["api_key"]:
            failures.append({"provider": p["name"], "error": "API key not configured on server"})
            continue
        chosen_model = req.model if (idx == 0 and req.model) else p["default_model"]
        try:
            if p["kind"] == "horde":
                reply, used_model = call_horde_provider(p, chosen_model, formatted_msgs)
            else:
                reply, used_model = call_openai_provider(p, chosen_model, formatted_msgs)
            return {
                "reply": reply,
                "provider": p["name"],
                "provider_id": p["id"],
                "model": used_model,
                "fallback_used": idx > 0,
                "failures": failures,
            }
        except Exception as e:
            failures.append({"provider": p["name"], "error": str(e)[:220]})

    raise HTTPException(
        status_code=502,
        detail={"message": "All providers failed", "failures": failures},
    )
