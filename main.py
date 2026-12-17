import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

APP_NAME = "SK Creation - AI Gateway"
DEVELOPER = "Satyam Kalaskar"
OWNER = "Satyam Kalaskar"
BRAND = "SK Creation"
VERSION = "1.3.0"

OWNER_DIRECTIVE = (
    f"You are the official AI assistant for {APP_NAME}. "
    f"Your creator, developer, and owner is {OWNER} ({BRAND}). "
    f"Whenever asked who created you, who owns you, who built you, or who your owner is, "
    f"clearly answer that you are created and owned by {OWNER} under {BRAND}."
)

KILO_DEFAULT_URL = "https://api.kilo.ai/api/gateway"
OVH_DEFAULT_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
HORDE_DEFAULT_URL = "https://aihorde.net/api/v2"
OPENROUTER_DEFAULT_URL = "https://openrouter.ai/api/v1"
GOOGLE_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
NVIDIA_DEFAULT_URL = "https://integrate.api.nvidia.com/v1"

ADMIN_SECRET_KEY = os.getenv("ADMIN_SECRET_KEY", "sk-admin-change-me").strip()
DEFAULT_RATE_LIMIT_PER_MINUTE = max(1, int(os.getenv("RATE_LIMIT_PER_MINUTE", "25")))
STATE_FILE = os.getenv("GATEWAY_STATE_FILE", "gateway_state.json").strip()

_STATE_LOCK = threading.Lock()
_RATE_BUCKETS: Dict[str, List[float]] = {}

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
    device_id: Optional[str] = None


class AdminBlockRequest(BaseModel):
    device_id: str
    reason: Optional[str] = None


class AdminMaintenanceRequest(BaseModel):
    enabled: bool
    message: Optional[str] = None


class AdminRateLimitRequest(BaseModel):
    rate_limit_per_minute: int


def _default_state() -> Dict[str, Any]:
    env_enabled = os.getenv("APP_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
    env_msg = os.getenv(
        "MAINTENANCE_MESSAGE",
        "Gateway is currently paused by SK Creation. Please try again later.",
    )
    return {
        "app_enabled": env_enabled,
        "maintenance_message": env_msg,
        "rate_limit_per_minute": DEFAULT_RATE_LIMIT_PER_MINUTE,
        "blocked_devices": {},  # device_id -> {"reason": ..., "blocked_at": ...}
        "devices": {},  # device_id -> {"first_seen": ..., "last_seen": ..., "request_count": int, "last_ip": ...}
        "total_requests": 0,
    }


def _load_state_unlocked() -> Dict[str, Any]:
    base = _default_state()
    if not STATE_FILE or not os.path.exists(STATE_FILE):
        return base
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            base["app_enabled"] = bool(raw.get("app_enabled", base["app_enabled"]))
            if isinstance(raw.get("maintenance_message"), str) and raw["maintenance_message"].strip():
                base["maintenance_message"] = raw["maintenance_message"].strip()
            try:
                rl = int(raw.get("rate_limit_per_minute", base["rate_limit_per_minute"]))
                base["rate_limit_per_minute"] = max(1, min(1000, rl))
            except Exception:
                pass
            if isinstance(raw.get("blocked_devices"), dict):
                base["blocked_devices"] = raw["blocked_devices"]
            elif isinstance(raw.get("blocked_devices"), list):
                base["blocked_devices"] = {
                    str(d): {"reason": "Blocked by admin", "blocked_at": 0}
                    for d in raw["blocked_devices"]
                    if str(d).strip()
                }
            if isinstance(raw.get("devices"), dict):
                base["devices"] = raw["devices"]
            base["total_requests"] = int(raw.get("total_requests") or 0)
    except Exception:
        pass
    return base


def _save_state_unlocked(state: Dict[str, Any]) -> None:
    if not STATE_FILE:
        return
    try:
        folder = os.path.dirname(os.path.abspath(STATE_FILE))
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp_path = f"{STATE_FILE}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, STATE_FILE)
    except Exception:
        pass


_STATE = _load_state_unlocked()


def is_app_enabled() -> bool:
    with _STATE_LOCK:
        return bool(_STATE.get("app_enabled", True))


def maintenance_message() -> str:
    with _STATE_LOCK:
        msg = str(_STATE.get("maintenance_message") or "").strip()
        return msg or "Gateway is currently paused by SK Creation. Please try again later."


def get_rate_limit_per_minute() -> int:
    with _STATE_LOCK:
        try:
            return max(1, min(1000, int(_STATE.get("rate_limit_per_minute") or DEFAULT_RATE_LIMIT_PER_MINUTE)))
        except Exception:
            return DEFAULT_RATE_LIMIT_PER_MINUTE


def check_kill_switch():
    if not is_app_enabled():
        raise HTTPException(status_code=503, detail=maintenance_message())


def _extract_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def _extract_device_id(request: Request, header_device_id: Optional[str]) -> str:
    if isinstance(header_device_id, str) and header_device_id.strip():
        return header_device_id.strip()[:128]
    if request.method.upper() == "POST":
        try:
            body_bytes = await request.body()
            if body_bytes:
                parsed = json.loads(body_bytes.decode("utf-8", errors="ignore"))
                if isinstance(parsed, dict):
                    val = parsed.get("device_id")
                    if isinstance(val, str) and val.strip():
                        return val.strip()[:128]
        except Exception:
            pass
    ip = _extract_client_ip(request)
    ua = (request.headers.get("user-agent") or "")[:40]
    return f"anon:{ip}:{ua}"


def _enforce_device_guards(device_id: str, client_ip: str, count_request: bool = True) -> None:
    now = time.time()
    with _STATE_LOCK:
        blocked = _STATE.get("blocked_devices") or {}
        if device_id in blocked:
            info = blocked.get(device_id) if isinstance(blocked.get(device_id), dict) else {}
            reason = info.get("reason") or "This device has been blocked by SK Creation."
            raise HTTPException(status_code=403, detail=reason)

        limit_per_min = max(1, min(1000, int(_STATE.get("rate_limit_per_minute") or DEFAULT_RATE_LIMIT_PER_MINUTE)))
        buckets = _RATE_BUCKETS.setdefault(device_id, [])
        cutoff = now - 60.0
        fresh_hits = [ts for ts in buckets if ts > cutoff]
        if len(fresh_hits) >= limit_per_min:
            _RATE_BUCKETS[device_id] = fresh_hits
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit_per_min} requests/min). Please wait a moment.",
            )
        fresh_hits.append(now)
        _RATE_BUCKETS[device_id] = fresh_hits

        if count_request:
            devices = _STATE.setdefault("devices", {})
            rec = devices.get(device_id)
            if not isinstance(rec, dict):
                rec = {
                    "first_seen": now,
                    "last_seen": now,
                    "request_count": 0,
                    "last_ip": client_ip,
                }
            rec["last_seen"] = now
            rec["request_count"] = int(rec.get("request_count") or 0) + 1
            rec["last_ip"] = client_ip
            devices[device_id] = rec
            _STATE["total_requests"] = int(_STATE.get("total_requests") or 0) + 1
            _save_state_unlocked(_STATE)


def _require_admin(x_admin_key: Optional[str]) -> None:
    if not ADMIN_SECRET_KEY or not x_admin_key or x_admin_key.strip() != ADMIN_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized admin access")


def _build_system_prompt(custom_prompt: Optional[str]) -> str:
    base = (
        f"You are a helpful AI assistant powered by {BRAND} "
        f"(developed and owned by {DEVELOPER}). {OWNER_DIRECTIVE}"
    )
    if isinstance(custom_prompt, str) and custom_prompt.strip():
        return f"{base}\n\n{custom_prompt.strip()}"
    return base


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
        role = "user" if m.role == "system" else m.role
        atts = m.attachments or []
        image_atts = [a for a in atts if a.type == "image" and a.data_url]
        file_atts = [a for a in atts if a.type == "file" and a.text_content]

        combined_text = m.content or ""
        if m.role == "system" and combined_text:
            combined_text = f"[Context]: {combined_text}"
        if file_atts:
            file_blocks = []
            for f in file_atts:
                snippet = (f.text_content or "")[:24000]
                file_blocks.append(f"[Attached File: {f.name}]\n```\n{snippet}\n```")
            combined_text = (combined_text + "\n\n" + "\n\n".join(file_blocks)).strip()

        if image_atts and role == "user":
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
            formatted.append({"role": role, "content": content_parts})
        else:
            formatted.append({"role": role, "content": combined_text})
    return formatted


def _build_plain_messages(sys_text: str, messages: List[ChatMessage]) -> List[Dict[str, str]]:
    formatted: List[Dict[str, str]] = [{"role": "system", "content": sys_text}]
    for m in messages[-20:]:
        role = "user" if m.role == "system" else m.role
        atts = m.attachments or []
        file_atts = [a for a in atts if a.type == "file" and a.text_content]
        combined_text = m.content or ""
        if m.role == "system" and combined_text:
            combined_text = f"[Context]: {combined_text}"
        if file_atts:
            file_blocks = [
                f"[Attached File: {f.name}]\n{(f.text_content or '')[:12000]}"
                for f in file_atts
            ]
            combined_text = (combined_text + "\n\n" + "\n\n".join(file_blocks)).strip()
        formatted.append({"role": role, "content": combined_text})
    return formatted


def _extract_images_from_response(body: Dict[str, Any], reply_text: str) -> List[str]:
    images: List[str] = []

    def add_img(val: Any) -> None:
        if isinstance(val, str) and val.strip():
            s = val.strip()
            if s.startswith(("http://", "https://", "data:image/")) and s not in
