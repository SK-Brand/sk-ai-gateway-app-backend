import os
import time
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

APP_NAME = "SK Creation - AI Gateway"
DEVELOPER = "Satyam Kalaskar"
BRAND = "SK Creation"
VERSION = "1.2.0"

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


class ChatAttachment(BaseModel):
    type: str  # "image" or "file"
    name: str
    mime_type: Optional[str] = None
    data_url: Optional[str] = None  # For images: data:image/jpeg;base64,...
    text_content: Optional[str] = None  # For text/code/document files


class ChatMessage(BaseModel):
    role: str
    content: str
    attachments: Optional[List[ChatAttachment]] = None


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    provider: Optional[str] = None
    model: Optional[str] = None
    auto_fallback: bool = True
    system_prompt: Optional[str] = None
    custom_api_key: Optional[str] = None
    api_keys: Optional[Dict[str, str]] = None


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
            "name": "All Router",
            "kind": "openai",
            "base_url": os.getenv("KILO_BASE_URL", KILO_DEFAULT_URL).rstrip("/"),
            "api_key": os.getenv("KILO_API_KEY", "").strip(),
            "default_model": os.getenv("KILO_MODEL", "nvidia/nemotron-3-super-free").strip(),
            "timeout": int(os.getenv("KILO_TIMEOUT", "90")),
            "requires_key": False,
            "slow": False,
            "supports_vision": True,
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
            "supports_vision": True,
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
            "supports_vision": True,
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
            "supports_vision": True,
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
            "supports_vision": True,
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
            "supports_vision": False,
        },
    ]


def _resolve_provider_key(
    p: Dict[str, Any],
    custom_key: Optional[str] = None,
    api_keys_map: Optional[Dict[str, str]] = None,
) -> str:
    if api_keys_map:
        mapped = api_keys_map.get(p["id"]) or api_keys_map.get(p["name"])
        if isinstance(mapped, str) and mapped.strip():
            return mapped.strip()
    if isinstance(custom_key, str) and custom_key.strip():
        return custom_key.strip()
    return p.get("api_key") or ""


def _effective_provider(
    p: Dict[str, Any],
    custom_key: Optional[str] = None,
    api_keys_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    copy_p = dict(p)
    resolved_key = _resolve_provider_key(p, custom_key=custom_key, api_keys_map=api_keys_map)
    if p["kind"] == "horde":
        copy_p["api_key"] = resolved_key or "0000000000"
    else:
        copy_p["api_key"] = resolved_key
    return copy_p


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


def _is_vision_model(model_id: str) -> bool:
    low = model_id.lower()
    vision_hints = (
        "vision",
        "gemini",
        "gpt-4o",
        "gpt-4-turbo",
        "claude-3",
        "claude-4",
        "qwen2-vl",
        "qwen2.5-vl",
        "qwen-vl",
        "llama-3.2-11b-vision",
        "llama-3.2-90b-vision",
        "llama-4",
        "pixtral",
        "llava",
        "neva",
        "gemma-3",
        "internvl",
        "minicpm-v",
    )
    return any(h in low for h in vision_hints)


def fetch_provider_models_detailed(p: Dict[str, Any]) -> List[Dict[str, Any]]:
    base = p["base_url"]
    has_key = bool(p.get("api_key"))

    if p["kind"] == "horde":
        r = requests.get(
            f"{base}/status/models",
            params={"type": "text"},
            headers=_headers(p),
            timeout=(10, 25),
        )
        r.raise_for_status()
        items = sorted(r.json(), key=lambda m: m.get("count", 0), reverse=True)
        detailed: List[Dict[str, Any]] = []
        seen = set()
        for m in items:
            name = str(m.get("name") or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            count = int(m.get("count") or 0)
            detailed.append({
                "id": name,
                "available": count > 0,
                "vision": False,
                "status": f"Available ({count} workers)" if count > 0 else "Offline",
            })
            if len(detailed) >= 50:
                break
        return detailed

    if p["requires_key"] and not has_key:
        default_m = p.get("default_model") or ""
        return (
            [{
                "id": default_m,
                "available": False,
                "vision": _is_vision_model(default_m),
                "status": "API Key Required",
            }]
            if default_m
            else []
        )

    r = requests.get(f"{base}/models", headers=_headers(p), timeout=(10, 25))
    r.raise_for_status()
    data = r.json()
    raw = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
    out: List[Dict[str, Any]] = []
    seen = set()

    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                mid = str(item.get("id") or item.get("name") or "").removeprefix("models/").strip()
                if not mid or mid in seen:
                    continue
                is_free = _is_free_model(item)
                if p["id"] == "kilo" and not has_key and not is_free:
                    continue
                seen.add(mid)
                vis = _is_vision_model(mid)
                parts = []
                if vis:
                    parts.append("Vision")
                if is_free:
                    parts.append("Free")
                parts.append("Available")
                out.append({
                    "id": mid,
                    "available": True,
                    "vision": vis,
                    "status": " • ".join(parts),
                    "_free": is_free,
                })
            elif isinstance(item, str) and item.strip():
                mid = item.strip()
                if mid in seen:
                    continue
                seen.add(mid)
                is_free = _is_free_model({"id": mid})
                vis = _is_vision_model(mid)
                out.append({
                    "id": mid,
                    "available": True,
                    "vision": vis,
                    "status": ("Vision • " if vis else "") + ("Free • Available" if is_free else "Available"),
                    "_free": is_free,
                })

    out.sort(key=lambda x: (not x.get("_free", False), x["id"].lower()))
    trimmed = out[:100]
    for entry in trimmed:
        entry.pop("_free", None)
    return trimmed


def _build_openai_messages(sys_text: str, messages: List[ChatMessage]) -> List[Dict[str, Any]]:
    formatted: List[Dict[str, Any]] = [{"role": "system", "content": sys_text}]
    for m in messages[-20:]:
        atts = m.attachments or []
        image_atts = [a for a in atts if a.type == "image" and a.data_url]
        file_atts = [a for a in atts if a.type == "file" and a.text_content]

        combined_text = m.content or ""
        if file_atts:
            file_blocks = []
            for f in file_atts:
                snippet = (f.text_content or "")[:24000]
                file_blocks.append(f"[Attached File: {f.name}]\n```\n{snippet}\n```")
            combined_text = (combined_text + "\n\n" + "\n\n".join(file_blocks)).strip()

        if image_atts and m.role == "user":
            content_parts: List[Dict[str, Any]] = []
            if combined_text:
                content_parts.append({"type": "text", "text": combined_text})
            else:
                content_parts.append({"type": "text", "text": "Analyze this image."})
            for img in image_atts[:4]:
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": img.data_url},
                })
            formatted.append({"role": m.role, "content": content_parts})
        else:
            formatted.append({"role": m.role, "content": combined_text})
    return formatted


def _build_plain_messages(sys_text: str, messages: List[ChatMessage]) -> List[Dict[str, str]]:
    formatted: List[Dict[str, str]] = [{"role": "system", "content": sys_text}]
    for m in messages[-20:]:
        atts = m.attachments or []
        file_atts = [a for a in atts if a.type == "file" and a.text_content]
        combined_text = m.content or ""
        if file_atts:
            file_blocks = [
                f"[Attached File: {f.name}]\n{(f.text_content or '')[:12000]}"
                for f in file_atts
            ]
            combined_text = (combined_text + "\n\n" + "\n\n".join(file_blocks)).strip()
        formatted.append({"role": m.role, "content": combined_text})
    return formatted


def call_openai_provider(
    p: Dict[str, Any],
    model: str,
    openai_msgs: List[Dict[str, Any]],
) -> tuple[str, str]:
    chosen = (model or p["default_model"] or "").strip()
    if not chosen:
        models = fetch_provider_models_detailed(p)
        available_models = [m["id"] for m in models if m.get("available")]
        if not available_models:
            raise RuntimeError("No model specified or available")
        chosen = available_models[0]
    url = f"{p['base_url']}/chat/completions"
    r = requests.post(
        url,
        json={"model": chosen, "messages": openai_msgs},
        headers=_headers(p),
        timeout=(12, p["timeout"]),
    )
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
                "supports_vision": p.get("supports_vision", False),
            }
            for p in providers
        ],
    }


@app.get("/models/{provider_id}")
def get_models(
    provider_id: str,
    x_custom_api_key: Optional[str] = Header(default=None, alias="X-Custom-Api-Key"),
    api_key: Optional[str] = Query(default=None),
):
    check_kill_switch()
    providers = {p["id"]: p for p in get_providers()}
    raw_p = providers.get(provider_id)
    if not raw_p:
        raise HTTPException(status_code=404, detail="Unknown provider")

    p = _effective_provider(raw_p, custom_key=x_custom_api_key or api_key)
    try:
        detailed_models = fetch_provider_models_detailed(p)
        default_m = p.get("default_model") or ""
        if default_m and not any(m["id"] == default_m for m in detailed_models):
            is_avail = (not p["requires_key"]) or bool(p.get("api_key"))
            vis = _is_vision_model(default_m)
            detailed_models = [
                {
                    "id": default_m,
                    "available": is_avail,
                    "vision": vis,
                    "status": ("Vision • Available" if vis else "Available") if is_avail else "API Key Required",
                }
            ] + detailed_models
        return {"provider": p["id"], "models": detailed_models}
    except Exception as e:
        default_m = p.get("default_model") or ""
        fallback_list = (
            [{"id": default_m, "available": False, "vision": _is_vision_model(default_m), "status": "Check Failed"}]
            if default_m
            else []
        )
        return {"provider": p["id"], "models": fallback_list, "warning": str(e)[:200]}


@app.post("/chat")
def chat(req: ChatRequest):
    check_kill_switch()
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    has_images = any(
        any(a.type == "image" and a.data_url for a in (m.attachments or []))
        for m in req.messages
    )

    raw_providers = get_providers()
    effective_providers = [
        _effective_provider(
            p,
            custom_key=req.custom_api_key,
            api_keys_map=req.api_keys,
        )
        for p in raw_providers
    ]
    by_id = {p["id"]: p for p in effective_providers}
    primary = by_id.get((req.provider or "kilo").lower()) or effective_providers[0]

    order = [primary]
    if req.auto_fallback:
        others = [
            p
            for p in effective_providers
            if p["id"] != primary["id"]
            and ((not p["requires_key"]) or bool(p["api_key"]))
            and (not has_images or p.get("supports_vision", False))
        ]
        # Prefer Google AI Studio first during fallback if an image is attached
        if has_images:
            others.sort(key=lambda p: (p["id"] != "google", p["slow"]))
        else:
            others.sort(key=lambda p: p["slow"])
        order.extend(others)

    sys_text = req.system_prompt or (
        f"You are a helpful AI assistant powered by {BRAND} (developed by {DEVELOPER})."
    )
    openai_msgs = _build_openai_messages(sys_text, req.messages)
    plain_msgs = _build_plain_messages(sys_text, req.messages)

    failures: List[Dict[str, str]] = []
    for idx, p in enumerate(order):
        if p["requires_key"] and not p["api_key"]:
            failures.append({"provider": p["name"], "error": "API key not configured"})
            continue
        if has_images and not p.get("supports_vision", False):
            failures.append({"provider": p["name"], "error": "Provider does not support image inputs"})
            continue

        chosen_model = req.model if (idx == 0 and req.model) else p["default_model"]
        try:
            if p["kind"] == "horde":
                reply, used_model = call_horde_provider(p, chosen_model, plain_msgs)
            else:
                reply, used_model = call_openai_provider(p, chosen_model, openai_msgs)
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
