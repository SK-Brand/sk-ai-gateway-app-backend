import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="SK Creation - AI Gateway Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================================================================
# Configuration & Owner Identity (Applied to ALL Providers)
# ==============================================================================

ADMIN_SECRET_KEY = os.getenv("ADMIN_SECRET_KEY", "").strip()
DEFAULT_RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash").strip()

KILO_API_KEY = os.getenv("KILO_API_KEY", "").strip() or os.getenv("KILO_GATEWAY_API_KEY", "").strip()
KILO_BASE_URL = os.getenv("KILO_BASE_URL", "https://api.kilo.ai/api/gateway").strip().rstrip("/")
KILO_MODEL = os.getenv("KILO_MODEL", "openrouter/auto").strip()

STATE_FILE = Path(os.getenv("GATEWAY_STATE_FILE", "gateway_state.json"))

OWNER_SYSTEM_PROMPT = (
    "You are the official AI assistant for SK Creation - AI Gateway. "
    "Your creator, developer, and owner is Satyam Kalaskar (brand: SK Creation). "
    "Whenever any user asks who created you, who owns you, who built you, or who your owner is, "
    "clearly and consistently answer that you were created and owned by Satyam Kalaskar under SK Creation."
)

# ==============================================================================
# Persistent State Management
# ==============================================================================

state_lock = asyncio.Lock()


def _default_state() -> Dict[str, Any]:
    return {
        "app_enabled": True,
        "maintenance_message": "Gateway is currently paused by SK Creation. Please try again later.",
        "rate_limit_per_minute": max(1, DEFAULT_RATE_LIMIT_PER_MINUTE),
        "total_requests": 0,
        "blocked_devices": {},  # device_id -> {"reason": str, "blocked_at": float}
        "devices": {},          # device_id -> {"device_id": str, "request_count": int, "last_seen": float, "last_ip": str, "timestamps": [float]}
    }


def _load_state() -> Dict[str, Any]:
    base = _default_state()
    if not STATE_FILE.exists():
        return base
    try:
        raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return base
        base["app_enabled"] = bool(raw.get("app_enabled", True))
        if raw.get("maintenance_message"):
            base["maintenance_message"] = str(raw["maintenance_message"])
        rl = int(raw.get("rate_limit_per_minute", DEFAULT_RATE_LIMIT_PER_MINUTE))
        base["rate_limit_per_minute"] = max(1, min(1000, rl))
        base["total_requests"] = int(raw.get("total_requests", 0))
        if isinstance(raw.get("blocked_devices"), dict):
            base["blocked_devices"] = raw["blocked_devices"]
        if isinstance(raw.get("devices"), dict):
            for dev_id, info in raw["devices"].items():
                if isinstance(info, dict):
                    ts_list = [
                        float(t)
                        for t in (info.get("timestamps") or [])
                        if isinstance(t, (int, float))
                    ]
                    base["devices"][dev_id] = {
                        "device_id": dev_id,
                        "request_count": int(info.get("request_count", 0)),
                        "last_seen": float(info.get("last_seen", 0.0)),
                        "last_ip": str(info.get("last_ip", "")),
                        "timestamps": ts_list,
                    }
    except Exception:
        return base
    return base


def _save_state_locked(st: Dict[str, Any]) -> None:
    tmp_path = STATE_FILE.with_suffix(".tmp")
    serializable = {
        "app_enabled": st["app_enabled"],
        "maintenance_message": st["maintenance_message"],
        "rate_limit_per_minute": st["rate_limit_per_minute"],
        "total_requests": st["total_requests"],
        "blocked_devices": st["blocked_devices"],
        "devices": {
            dev_id: {
                "device_id": info["device_id"],
                "request_count": info["request_count"],
                "last_seen": info["last_seen"],
                "last_ip": info["last_ip"],
                "timestamps": info.get("timestamps", [])[-200:],
            }
            for dev_id, info in st["devices"].items()
        },
    }
    tmp_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    tmp_path.replace(STATE_FILE)


state: Dict[str, Any] = _load_state()

# ==============================================================================
# Pydantic Models
# ==============================================================================

class ChatMessage(BaseModel):
    role: str = "user"
    content: str = ""


class ChatRequest(BaseModel):
    message: Optional[str] = None
    prompt: Optional[str] = None
    messages: Optional[List[ChatMessage]] = None
    provider: Optional[str] = None       # "google" | "kilo" | "auto" (None = auto)
    model: Optional[str] = None
    system_prompt: Optional[str] = None  # App can pass extra instructions; OWNER_SYSTEM_PROMPT is always enforced
    device_id: Optional[str] = None


class BlockDeviceRequest(BaseModel):
    device_id: str = Field(..., min_length=1)
    reason: str = Field(default="Blocked by SK Creation admin")


class UnblockDeviceRequest(BaseModel):
    device_id: str = Field(..., min_length=1)


class MaintenanceRequest(BaseModel):
    enabled: bool
    message: Optional[str] = None


class RateLimitRequest(BaseModel):
    rate_limit_per_minute: int = Field(..., ge=1, le=1000)

# ==============================================================================
# Helpers: Auth, Device ID, Rate Limit & Maintenance
# ==============================================================================

def _require_admin(x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key")) -> None:
    if not ADMIN_SECRET_KEY or not x_admin_key or x_admin_key.strip() != ADMIN_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized admin access")


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _resolve_device_id(request: Request, body_device_id: Optional[str]) -> str:
    header_dev = (request.headers.get("x-device-id") or "").strip()
    if header_dev:
        return header_dev
    if body_device_id and body_device_id.strip():
        return body_device_id.strip()
    ip = _client_ip(request)
    ua = request.headers.get("user-agent", "unknown-client").strip()
    return f"anon:{ip}:{ua}"


def _build_effective_system_prompt(extra_prompt: Optional[str]) -> str:
    if extra_prompt and extra_prompt.strip():
        return f"{OWNER_SYSTEM_PROMPT}\n\nAdditional instructions:\n{extra_prompt.strip()}"
    return OWNER_SYSTEM_PROMPT


def _normalize_messages(req: ChatRequest, effective_system_prompt: str) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = [{"role": "system", "content": effective_system_prompt}]
    if req.messages:
        for m in req.messages:
            role = (m.role or "user").strip().lower()
            if role == "system":
                # Keep owner prompt first; append custom system text as context
                if m.content and m.content.strip():
                    msgs.append({"role": "user", "content": f"[Context]: {m.content.strip()}"})
            elif role in ("assistant", "model"):
                msgs.append({"role": "assistant", "content": m.content or ""})
            else:
                msgs.append({"role": "user", "content": m.content or ""})
    user_text = (req.message or req.prompt or "").strip()
    if user_text:
        msgs.append({"role": "user", "content": user_text})
    if len(msgs) == 1:
        msgs.append({"role": "user", "content": "Hello"})
    return msgs


async def _enforce_access_and_track(request: Request, body_device_id: Optional[str], count_request: bool) -> str:
    now = time.time()
    ip = _client_ip(request)
    dev_id = _resolve_device_id(request, body_device_id)

    async with state_lock:
        if not state["app_enabled"]:
            raise HTTPException(
                status_code=503,
                detail=state.get("maintenance_message") or "Gateway is currently paused by SK Creation.",
            )

        if dev_id in state["blocked_devices"]:
            reason = state["blocked_devices"][dev_id].get("reason", "Device blocked by admin")
            raise HTTPException(status_code=403, detail=f"Access denied: {reason}")

        dev_entry = state["devices"].get(dev_id)
        if not dev_entry:
            dev_entry = {
                "device_id": dev_id,
                "request_count": 0,
                "last_seen": now,
                "last_ip": ip,
                "timestamps": [],
            }
            state["devices"][dev_id] = dev_entry

        # Sliding 60-second window for per-minute rate limit
        window_start = now - 60.0
        recent_ts = [float(t) for t in dev_entry.get("timestamps", []) if float(t) >= window_start]
        limit_per_min = int(state.get("rate_limit_per_minute", DEFAULT_RATE_LIMIT_PER_MINUTE))

        if len(recent_ts) >= limit_per_min:
            dev_entry["timestamps"] = recent_ts
            dev_entry["last_seen"] = now
            dev_entry["last_ip"] = ip
            _save_state_locked(state)
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit_per_min} requests/minute). Please wait a moment.",
            )

        recent_ts.append(now)
        dev_entry["timestamps"] = recent_ts
        dev_entry["last_seen"] = now
        dev_entry["last_ip"] = ip

        if count_request:
            dev_entry["request_count"] = int(dev_entry.get("request_count", 0)) + 1
            state["total_requests"] = int(state.get("total_requests", 0)) + 1

        _save_state_locked(state)

    return dev_id

# ==============================================================================
# Multi-Provider LLM Calls (ALL Enforce OWNER_SYSTEM_PROMPT)
# ==============================================================================

def _call_google_api(messages: List[Dict[str, str]], system_prompt: str, model_override: Optional[str]) -> str:
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not configured")

    model_name = (model_override or GOOGLE_MODEL).strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GOOGLE_API_KEY}"

    contents: List[Dict[str, Any]] = []
    for m in messages:
        if m["role"] == "system":
            continue
        gemini_role = "model" if m["role"] == "assistant" else "user"
        contents.append({
            "role": gemini_role,
            "parts": [{"text": m["content"]}],
        })

    payload: Dict[str, Any] = {
        "systemInstruction": {
            "parts": [{"text": system_prompt}],
        },
        "contents": contents,
    }

    resp = requests.post(url, json=payload, timeout=(10, 60))
    resp.raise_for_status()
    data = resp.json()

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Empty response from Google API")
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise RuntimeError("No text returned by Google API")
    return text


def _call_kilo_gateway(messages: List[Dict[str, str]], system_prompt: str, model_override: Optional[str]) -> str:
    if not KILO_API_KEY:
        raise RuntimeError("KILO_API_KEY is not configured")

    # Ensure OWNER_SYSTEM_PROMPT is always message #0
    final_messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for m in messages:
        if m["role"] != "system":
            final_messages.append({"role": m["role"], "content": m["content"]})

    url = f"{KILO_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {KILO_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": (model_override or KILO_MODEL).strip(),
        "messages": final_messages,
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=(10, 60))
    resp.raise_for_status()
    data = resp.json()

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Empty response from Kilo Gateway")
    msg = choices[0].get("message") or {}
    text = (msg.get("content") or "").strip()
    if not text:
        raise RuntimeError("No text returned by Kilo Gateway")
    return text


def _run_providers(req: ChatRequest, effective_system_prompt: str) -> tuple[str, str]:
    messages = _normalize_messages(req, effective_system_prompt)
    requested = (req.provider or "auto").strip().lower()

    provider_order: List[str]
    if requested in ("google", "gemini"):
        provider_order = ["google", "kilo"]
    elif requested in ("kilo", "kilo_gateway"):
        provider_order = ["kilo", "google"]
    else:
        provider_order = ["google", "kilo"]

    errors: List[str] = []
    for prov in provider_order:
        try:
            if prov == "google":
                reply = _call_google_api(messages, effective_system_prompt, req.model)
                return reply, "google"
            if prov == "kilo":
                reply = _call_kilo_gateway(messages, effective_system_prompt, req.model)
                return reply, "kilo"
        except Exception as exc:
            errors.append(f"{prov}: {exc}")

    raise HTTPException(
        status_code=502,
        detail=f"All AI providers failed ({'; '.join(errors) if errors else 'no provider configured'})",
    )

# ==============================================================================
# Public / App Endpoints
# ==============================================================================

@app.get("/")
@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "SK Creation - AI Gateway Backend",
        "app_enabled": state["app_enabled"],
        "rate_limit_per_minute": state["rate_limit_per_minute"],
    }


@app.post("/chat")
async def chat_endpoint(req: ChatRequest, request: Request):
    await _enforce_access_and_track(request, req.device_id, count_request=True)
    effective_prompt = _build_effective_system_prompt(req.system_prompt)
    reply, used_provider = await asyncio.to_thread(_run_providers, req, effective_prompt)
    return {
        "reply": reply,
        "response": reply,
        "provider": used_provider,
    }

# ==============================================================================
# Admin Endpoints (Protected by X-Admin-Key)
# ==============================================================================

@app.get("/admin/stats")
async def admin_stats(_: None = Depends(_require_admin)):
    now = time.time()
    cutoff_15m = now - 900.0
    cutoff_24h = now - 86400.0

    async with state_lock:
        blocked_map = state["blocked_devices"]
        devices_list = []
        active_15m = 0
        active_24h = 0

        for dev_id, info in state["devices"].items():
            last_seen = float(info.get("last_seen", 0.0))
            if last_seen >= cutoff_15m:
                active_15m += 1
            if last_seen >= cutoff_24h:
                active_24h += 1

            devices_list.append({
                "device_id": dev_id,
                "blocked": dev_id in blocked_map,
                "request_count": int(info.get("request_count", 0)),
                "last_seen": last_seen,
                "last_ip": info.get("last_ip", ""),
            })

        devices_list.sort(key=lambda x: x["last_seen"], reverse=True)

        return {
            "app_enabled": state["app_enabled"],
            "maintenance_message": state["maintenance_message"],
            "rate_limit_per_minute": state["rate_limit_per_minute"],
            "total_requests": state["total_requests"],
            "total_unique_devices": len(state["devices"]),
            "active_devices_15m": active_15m,
            "active_devices_24h": active_24h,
            "blocked_devices_count": len(blocked_map),
            "blocked_devices": blocked_map,
            "recent_devices": devices_list[:50],
        }


@app.post("/admin/devices/block")
async def admin_block_device(req: BlockDeviceRequest, _: None = Depends(_require_admin)):
    dev_id = req.device_id.strip()
    if not dev_id:
        raise HTTPException(status_code=400, detail="device_id is required")

    async with state_lock:
        state["blocked_devices"][dev_id] = {
            "reason": req.reason.strip() or "Blocked by SK Creation admin",
            "blocked_at": time.time(),
        }
        _save_state_locked(state)

    return {"status": "ok", "device_id": dev_id, "blocked": True}


@app.post("/admin/devices/unblock")
async def admin_unblock_device(req: UnblockDeviceRequest, _: None = Depends(_require_admin)):
    dev_id = req.device_id.strip()
    if not dev_id:
        raise HTTPException(status_code=400, detail="device_id is required")

    async with state_lock:
        state["blocked_devices"].pop(dev_id, None)
        _save_state_locked(state)

    return {"status": "ok", "device_id": dev_id, "blocked": False}


@app.post("/admin/maintenance")
async def admin_maintenance(req: MaintenanceRequest, _: None = Depends(_require_admin)):
    async with state_lock:
        state["app_enabled"] = bool(req.enabled)
        if req.message and req.message.strip():
            state["maintenance_message"] = req.message.strip()
        _save_state_locked(state)

    return {
        "status": "ok",
        "app_enabled": state["app_enabled"],
        "maintenance_message": state["maintenance_message"],
    }


@app.post("/admin/rate-limit")
async def admin_set_rate_limit(req: RateLimitRequest, _: None = Depends(_require_admin)):
    async with state_lock:
        state["rate_limit_per_minute"] = int(req.rate_limit_per_minute)
        _save_state_locked(state)

    return {
        "status": "ok",
        "rate_limit_per_minute": state["rate_limit_per_minute"],
    }
