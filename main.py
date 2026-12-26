import json, os, re, threading, time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple
import requests
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

APP_NAME = "SK Creation - AI Gateway"
DEVELOPER = "Satyam Kalaskar"
OWNER = "Satyam Kalaskar"
BRAND = "SK Creation"
VERSION = "1.3.9"

APP_STORE_URL = "https://appstore-sk-creation.netlify.app/"
FEEDBACK_URL = "https://my-app-store-sk-ai-gateway-app.netlify.app/"

OWNER_DIRECTIVE = (
    f"You are the official AI assistant for {APP_NAME}. "
    f"Your creator, developer, and owner is {OWNER} ({BRAND}). "
    f"Whenever asked who created you, who owns you, who built you, who your owner is, "
    f"or for owner/app info, clearly answer that you are created and owned by {OWNER} under {BRAND}. "
    f"when ask about brand or owner official SK Creation App Store link ({APP_STORE_URL}) and "
    f"the feedback link ({FEEDBACK_URL}) when relevant or requested."
)

KILO_DEFAULT_URL = "https://api.kilo.ai/api/gateway"
OVH_DEFAULT_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
HORDE_DEFAULT_URL = "https://aihorde.net/api/v2"
OPENROUTER_DEFAULT_URL = "https://openrouter.ai/api/v1"
GOOGLE_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
NVIDIA_DEFAULT_URL = "https://integrate.api.nvidia.com/v1"

GOOGLE_DEFAULT_MODEL = "gemini-3-flash-preview"
KILO_VISION_AUTO_MODEL = os.getenv("KILO_VISION_AUTO_MODEL", "openrouter/free").strip()
KILO_VISION_CACHE_TTL = max(60, int(os.getenv("KILO_VISION_CACHE_TTL", "900")))
MODEL_HEALTH_TTL = max(60, int(os.getenv("MODEL_HEALTH_TTL", "900")))
PROBE_MODEL_HEALTH = os.getenv("PROBE_MODEL_HEALTH", "false").strip().lower() in ("1", "true", "yes", "on")

ADMIN_SECRET_KEY = os.getenv("ADMIN_SECRET_KEY", "sk-admin-change-me").strip()
DEFAULT_RATE_LIMIT_PER_MINUTE = max(1, int(os.getenv("RATE_LIMIT_PER_MINUTE", "25")))
STATE_FILE = os.getenv("GATEWAY_STATE_FILE", "gateway_state.json").strip()

CHAT_TTL_SECONDS = max(60, int(os.getenv("CHAT_TTL_SECONDS", "7200")))
CHAT_MAX_PER_DEVICE = max(5, int(os.getenv("CHAT_MAX_PER_DEVICE", "30")))
CHAT_MAX_CHARS = max(200, int(os.getenv("CHAT_MAX_CHARS", "1500")))

_STATE_LOCK = threading.RLock()
_RATE_BUCKETS: Dict[str, List[float]] = {}
_CHAT_LOCK = threading.Lock()
_CHAT_BUFFER: Dict[str, deque] = {}
_VISION_CACHE_LOCK = threading.Lock()
_KILO_VISION_CACHE: Dict[str, Any] = {"expires_at": 0.0, "models": []}
_MODEL_HEALTH_LOCK = threading.Lock()
# key: f"{provider_id}:{model_id_lower}" -> {"expires_at": float, "reason": str, "status_code": int | None}
_TEMP_UNAVAILABLE_CACHE: Dict[str, Dict[str, Any]] = {}

ALLOWED_ORIGINS = [
    "https://sk-ai-gateway-panel.netlify.app",
    "https://appstore-sk-creation.netlify.app",
    "https://my-app-store-sk-ai-gateway-app.netlify.app",
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5500",
]
extra_origins = [
    o.strip().rstrip("/")
    for o in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]
for origin in extra_origins:
    if origin not in ALLOWED_ORIGINS:
        ALLOWED_ORIGINS.append(origin)

app = FastAPI(title=APP_NAME, version=VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Admin-Key", "X-Device-Id", "X-Custom-Api-Key", "Authorization"],
)


class ChatAttachment(BaseModel):
    type: str
    name: str
    mime_type: Optional[str] = None
    data_url: Optional[str] = None
    text_content: Optional[str] = None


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


def _normalize_model_id(model_id: Optional[str]) -> str:
    return (model_id or "").removeprefix("models/").strip()


def _mark_temp_unavailable(
    provider_id: str,
    model_id: Optional[str],
    reason: str,
    status_code: Optional[int] = None,
    ttl: int = MODEL_HEALTH_TTL,
) -> None:
    mid = _normalize_model_id(model_id).lower()
    if not mid:
        return
    key = f"{provider_id.lower()}:{mid}"
    with _MODEL_HEALTH_LOCK:
        _TEMP_UNAVAILABLE_CACHE[key] = {
            "expires_at": time.time() + max(30, ttl),
            "reason": (reason or "Temporarily unavailable")[:140],
            "status_code": status_code,
        }


def _clear_temp_unavailable(provider_id: str, model_id: Optional[str]) -> None:
    mid = _normalize_model_id(model_id).lower()
    if not mid:
        return
    key = f"{provider_id.lower()}:{mid}"
    with _MODEL_HEALTH_LOCK:
        _TEMP_UNAVAILABLE_CACHE.pop(key, None)


def _get_temp_unavailable(provider_id: str, model_id: Optional[str]) -> Optional[Dict[str, Any]]:
    mid = _normalize_model_id(model_id).lower()
    if not mid:
        return None
    now = time.time()
    key = f"{provider_id.lower()}:{mid}"
    with _MODEL_HEALTH_LOCK:
        rec = _TEMP_UNAVAILABLE_CACHE.get(key)
        if not rec:
            return None
        if float(rec.get("expires_at") or 0.0) <= now:
            _TEMP_UNAVAILABLE_CACHE.pop(key, None)
            return None
        return dict(rec)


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
        "blocked_devices": {},
        "devices": {},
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
            msg = raw.get("maintenance_message")
            if isinstance(msg, str) and msg.strip():
                base["maintenance_message"] = msg.strip()
            try:
                rl = int(raw.get("rate_limit_per_minute", base["rate_limit_per_minute"]))
                base["rate_limit_per_minute"] = max(1, min(1000, rl))
            except Exception:
                pass
            bd = raw.get("blocked_devices")
            if isinstance(bd, dict):
                base["blocked_devices"] = bd
            elif isinstance(bd, list):
                base["blocked_devices"] = {
                    str(d): {"reason": "Blocked by admin", "blocked_at": 0}
                    for d in bd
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
            reason = (info.get("reason") or "").strip() or "This device has been blocked by SK Creation."
            raise HTTPException(
                status_code=403,
                detail={
                    "blocked": True,
                    "device_id": device_id,
                    "reason": reason,
                    "message": reason,
                },
            )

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

        if len(_RATE_BUCKETS) > 5000:
            stale = [k for k, v in _RATE_BUCKETS.items() if not v or max(v) <= cutoff]
            for k in stale[:2000]:
                _RATE_BUCKETS.pop(k, None)

        if count_request:
            devices = _STATE.setdefault("devices", {})
            rec = devices.get(device_id)
            if not isinstance(rec, dict):
                rec = {"first_seen": now, "last_seen": now, "request_count": 0, "last_ip": client_ip}
            rec["last_seen"] = now
            rec["request_count"] = int(rec.get("request_count") or 0) + 1
            rec["last_ip"] = client_ip
            devices[device_id] = rec
            _STATE["total_requests"] = int(_STATE.get("total_requests") or 0) + 1
            _save_state_unlocked(_STATE)


def _require_admin(x_admin_key: Optional[str]) -> None:
    if not ADMIN_SECRET_KEY or not x_admin_key or x_admin_key.strip() != ADMIN_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized admin access")


def _prune_chats_unlocked(now: float) -> None:
    empty_keys = []
    for dev_id, q in _CHAT_BUFFER.items():
        while q and q[0]["expires_at"] <= now:
            q.popleft()
        if not q:
            empty_keys.append(dev_id)
    for k in empty_keys:
        del _CHAT_BUFFER[k]


def _record_chat_turn(
    device_id: str,
    role: str,
    content: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    fallback_used: Optional[bool] = None,
    attachment_names: Optional[List[str]] = None,
) -> None:
    dev = (device_id or "unknown").strip() or "unknown"
    snippet = (content or "").strip()
    if len(snippet) > CHAT_MAX_CHARS:
        snippet = snippet[:CHAT_MAX_CHARS] + "…"
    now = time.time()
    entry: Dict[str, Any] = {
        "ts": now,
        "expires_at": now + CHAT_TTL_SECONDS,
        "role": role,
        "content": snippet,
    }
    if provider:
        entry["provider"] = provider
    if model:
        entry["model"] = model
    if fallback_used is not None:
        entry["fallback_used"] = bool(fallback_used)
    if attachment_names:
        entry["attachments"] = attachment_names[:10]

    with _CHAT_LOCK:
        _prune_chats_unlocked(now)
        q = _CHAT_BUFFER.setdefault(dev, deque(maxlen=CHAT_MAX_PER_DEVICE))
        q.append(entry)


def _build_system_prompt(custom_prompt: Optional[str]) -> str:
    base = (
        f"You are a helpful AI assistant powered by {BRAND} "
        f"(developed and owned by {DEVELOPER}). {OWNER_DIRECTIVE} "
        f"Official App Store: {APP_STORE_URL} | Feedback: {FEEDBACK_URL}"
    )
    if isinstance(custom_prompt, str) and custom_prompt.strip():
        return f"{base}\n\n{custom_prompt.strip()}"
    return base


def get_providers() -> List[Dict[str, Any]]:
    google_model = os.getenv("GOOGLE_MODEL", GOOGLE_DEFAULT_MODEL).strip() or GOOGLE_DEFAULT_MODEL
    return [
        {
            "id": "kilo",
            "name": "All Router",
            "kind": "openai",
            "base_url": os.getenv("KILO_BASE_URL", KILO_DEFAULT_URL).rstrip("/"),
            "api_key": os.getenv("KILO_API_KEY", "").strip(),
            "default_model": os.getenv("KILO_MODEL", "").strip(),
            "vision_auto_model": KILO_VISION_AUTO_MODEL,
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
            "default_model": os.getenv("OVH_MODEL", "").strip(),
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
            "default_model": os.getenv("OPENROUTER_MODEL", "").strip(),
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
            "default_model": google_model,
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
            "default_model": os.getenv("NVIDIA_MODEL", "").strip(),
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


def _resolve_provider_key(
    p: Dict[str, Any],
    custom_key: Optional[str] = None,
    api_keys_map: Optional[Dict[str, str]] = None,
) -> str:
    if api_keys_map:
        mapped = (
            api_keys_map.get(p["id"])
            or api_keys_map.get(p["name"])
            or (api_keys_map.get("all_router") if p["id"] == "kilo" else None)
        )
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
    copy_p["api_key"] = (resolved_key or "0000000000") if p["kind"] == "horde" else resolved_key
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
        h["HTTP-Referer"] = APP_STORE_URL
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


def _model_supports_vision(item: Dict[str, Any]) -> bool:
    mid = str(item.get("id") or item.get("name") or "").lower()
    if any(tok in mid for tok in ("vision", "vl", "4o", "gemini", "pixtral", "llava", "qwen-vl", "gemma-3")):
        return True
    arch = item.get("architecture") if isinstance(item.get("architecture"), dict) else {}
    modalities: List[str] = []
    for key in ("input_modalities", "modality"):
        val = arch.get(key) or item.get(key)
        if isinstance(val, list):
            modalities.extend(str(x).lower() for x in val)
        elif isinstance(val, str):
            modalities.append(val.lower())
    caps = item.get("capabilities")
    if isinstance(caps, dict):
        if caps.get("vision") or caps.get("image") or caps.get("multimodal"):
            return True
    joined = " ".join(modalities)
    return any(tok in joined for tok in ("image", "vision", "multimodal"))


def _extract_live_item_unavailable_reason(item: Dict[str, Any]) -> Optional[str]:
    if item.get("available") is False or item.get("disabled") is True or item.get("deprecated") is True:
        return str(item.get("status_message") or item.get("reason") or "Provider marked unavailable")
    status_val = str(item.get("status") or "").lower()
    if any(tok in status_val for tok in ("unavailable", "offline", "disabled", "deprecated", "down")):
        return str(item.get("status") or "Temporarily unavailable")
    return None


def fetch_kilo_vision_models(kilo_provider: Dict[str, Any]) -> List[str]:
    now = time.time()
    with _VISION_CACHE_LOCK:
        if now < float(_KILO_VISION_CACHE.get("expires_at") or 0.0) and _KILO_VISION_CACHE.get("models"):
            return list(_KILO_VISION_CACHE["models"])

    try:
        r = requests.get(f"{kilo_provider['base_url']}/models", headers=_headers(kilo_provider), timeout=(10, 20))
        r.raise_for_status()
        data = r.json()
        raw = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
        has_key = bool(kilo_provider.get("api_key"))
        vision_ids: List[str] = []
        seen = set()
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                mid = _normalize_model_id(str(item.get("id") or item.get("name") or ""))
                if not mid or mid in seen:
                    continue
                if _extract_live_item_unavailable_reason(item) or _get_temp_unavailable("kilo", mid):
                    continue
                if not has_key and not _is_free_model(item):
                    continue
                if _model_supports_vision(item):
                    seen.add(mid)
                    vision_ids.append(mid)
        if vision_ids:
            with _VISION_CACHE_LOCK:
                _KILO_VISION_CACHE["models"] = vision_ids
                _KILO_VISION_CACHE["expires_at"] = now + KILO_VISION_CACHE_TTL
            return list(vision_ids)
    except Exception as e:
        print(f"[KILO VISION DISCOVERY WARN] {str(e)[:180]}")

    with _VISION_CACHE_LOCK:
        return list(_KILO_VISION_CACHE.get("models") or [])


def _normalize_image_url(att: ChatAttachment) -> Optional[str]:
    raw = (att.data_url or "").strip()
    if not raw:
        return None
    if raw.startswith(("http://", "https://", "data:image/")):
        return raw
    mime = (att.mime_type or "image/jpeg").strip()
    if not mime.startswith("image/"):
        mime = "image/jpeg"
    return f"data:{mime};base64,{raw}"


def _post_with_retry(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: Tuple[int, int],
    retries: int = 2,
) -> requests.Response:
    last_resp: Optional[requests.Response] = None
    for attempt in range(retries + 1):
        r = requests.post(url, json=payload, headers=headers, timeout=timeout)
        last_resp = r
        if r.status_code not in (429, 502, 503, 504) or attempt == retries:
            return r
        retry_after = r.headers.get("Retry-After")
        try:
            delay = min(8.0, max(1.0, float(retry_after))) if retry_after else (1.5 * (attempt + 1))
        except ValueError:
            delay = 1.5 * (attempt + 1)
        time.sleep(delay)
    assert last_resp is not None
    return last_resp


def _probe_openai_model_live(p: Dict[str, Any], model_id: str) -> Optional[str]:
    try:
        r = requests.post(
            f"{p['base_url']}/chat/completions",
            json={"model": model_id, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1},
            headers=_headers(p),
            timeout=(5, 10),
        )
        if r.status_code < 400:
            _clear_temp_unavailable(p["id"], model_id)
            return None
        if r.status_code in (404, 410, 422):
            reason = f"HTTP {r.status_code}"
            _mark_temp_unavailable(p["id"], model_id, reason, status_code=r.status_code)
            return reason
        if r.status_code == 429:
            reason = "Rate limited (429)"
            _mark_temp_unavailable(p["id"], model_id, reason, status_code=429, ttl=180)
            return reason
        body_l = (r.text or "").lower()
        if any(tok in body_l for tok in ("not found", "does not exist", "unavailable", "deprecated", "no endpoints")):
            reason = f"HTTP {r.status_code}"
            _mark_temp_unavailable(p["id"], model_id, reason, status_code=r.status_code)
            return reason
    except Exception:
        return None
    return None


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
        detailed, seen = [], set()
        for m in items:
            name = str(m.get("name") or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            cnt = int(m.get("count") or 0)
            live_unavail = _get_temp_unavailable(p["id"], name)
            is_avail = cnt > 0 and not live_unavail
            if live_unavail:
                status_str = f"Temporarily unavailable • {live_unavail['reason']}"
                reason_out: Optional[str] = live_unavail["reason"]
            elif cnt > 0:
                status_str = f"Available ({cnt} workers)"
                reason_out = None
            else:
                status_str = "Temporarily unavailable • Offline"
                reason_out = "Offline"
            detailed.append({
                "id": name,
                "available": is_avail,
                "unavailable": not is_avail,
                "temporary_unavailable": not is_avail,
                "status": status_str,
                "unavailable_reason": reason_out,
            })
            if len(detailed) >= 50:
                break
        return detailed

    if p["requires_key"] and not has_key:
        dm = _normalize_model_id(p.get("default_model"))
        if not dm:
            return []
        live_unavail = _get_temp_unavailable(p["id"], dm)
        return [{
            "id": dm,
            "available": False,
            "unavailable": True,
            "temporary_unavailable": bool(live_unavail),
            "status": f"Temporarily unavailable • {live_unavail['reason']}" if live_unavail else "API Key Required",
            "unavailable_reason": live_unavail["reason"] if live_unavail else "API Key Required",
        }]

    r = requests.get(f"{base}/models", headers=_headers(p), timeout=(10, 25))
    r.raise_for_status()
    data = r.json()
    raw = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
    out, seen = [], set()

    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                mid = _normalize_model_id(str(item.get("id") or item.get("name") or ""))
                if not mid or mid in seen:
                    continue
                is_free = _is_free_model(item)
                if p["id"] == "kilo" and not has_key and not is_free:
                    continue
                seen.add(mid)
                item_reason = _extract_live_item_unavailable_reason(item)
                live_unavail = _get_temp_unavailable(p["id"], mid)
                reason = live_unavail["reason"] if live_unavail else item_reason
                is_avail = reason is None
                tags = [
                    t for t in (
                        ("Free" if is_free else ""),
                        ("Temporarily unavailable • " + reason if reason else "Available"),
                    ) if t
                ]
                out.append({
                    "id": mid,
                    "available": is_avail,
                    "unavailable": not is_avail,
                    "temporary_unavailable": not is_avail,
                    "status": " • ".join(tags),
                    "unavailable_reason": reason,
                    "_free": is_free,
                })
            elif isinstance(item, str) and item.strip():
                mid = _normalize_model_id(item)
                if mid in seen:
                    continue
                seen.add(mid)
                is_free = _is_free_model({"id": mid})
                live_unavail = _get_temp_unavailable(p["id"], mid)
                reason = live_unavail["reason"] if live_unavail else None
                is_avail = reason is None
                st = (
                    f"{'Free • ' if is_free else ''}Temporarily unavailable • {reason}"
                    if reason
                    else ("Free • Available" if is_free else "Available")
                )
                out.append({
                    "id": mid,
                    "available": is_avail,
                    "unavailable": not is_avail,
                    "temporary_unavailable": not is_avail,
                    "status": st,
                    "unavailable_reason": reason,
                    "_free": is_free,
                })

    if PROBE_MODEL_HEALTH and p["kind"] == "openai":
        for entry in out[:15]:
            if entry["available"]:
                probe_reason = _probe_openai_model_live(p, entry["id"])
                if probe_reason:
                    entry["available"] = False
                    entry["unavailable"] = True
                    entry["temporary_unavailable"] = True
                    entry["unavailable_reason"] = probe_reason
                    entry["status"] = f"Temporarily unavailable • {probe_reason}"

    out.sort(key=lambda x: (not x.get("available", False), not x.get("_free", False), x["id"].lower()))
    trimmed = out[:100]
    for entry in trimmed:
        entry.pop("_free", None)
    return trimmed


def _build_openai_messages(sys_text: str, messages: List[ChatMessage]) -> List[Dict[str, Any]]:
    formatted: List[Dict[str, Any]] = [{"role": "system", "content": sys_text}]
    for m in messages[-20:]:
        role = "user" if m.role == "system" else m.role
        atts = m.attachments or []
        image_urls = [u for a in atts if a.type == "image" for u in [_normalize_image_url(a)] if u]
        file_atts = [a for a in atts if a.type == "file" and a.text_content]

        text = m.content or ""
        if m.role == "system" and text:
            text = f"[Context]: {text}"
        if file_atts:
            blocks = [f"[Attached File: {f.name}]\n```\n{(f.text_content or '')[:24000]}\n```" for f in file_atts]
            text = (text + "\n\n" + "\n\n".join(blocks)).strip()

        if image_urls and role == "user":
            parts: List[Dict[str, Any]] = [{"type": "text", "text": text or "Analyze this image."}]
            for url in image_urls[:4]:
                parts.append({"type": "image_url", "image_url": {"url": url}})
            formatted.append({"role": role, "content": parts})
        else:
            formatted.append({"role": role, "content": text})
    return formatted


def _build_plain_messages(sys_text: str, messages: List[ChatMessage]) -> List[Dict[str, str]]:
    formatted: List[Dict[str, str]] = [{"role": "system", "content": sys_text}]
    for m in messages[-20:]:
        role = "user" if m.role == "system" else m.role
        atts = m.attachments or []
        file_atts = [a for a in atts if a.type == "file" and a.text_content]
        text = m.content or ""
        if m.role == "system" and text:
            text = f"[Context]: {text}"
        if file_atts:
            blocks = [f"[Attached File: {f.name}]\n{(f.text_content or '')[:12000]}" for f in file_atts]
            text = (text + "\n\n" + "\n\n".join(blocks)).strip()
        formatted.append({"role": role, "content": text})
    return formatted


def _extract_images_from_response(body: Dict[str, Any], reply_text: str) -> List[str]:
    images: List[str] = []
    valid_prefixes = ("http://", "https://", "data:image/")

    def add_img(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s.startswith(valid_prefixes) and s not in images:
                images.append(s)
        elif isinstance(val, dict):
            for k in ("url", "image_url", "b64_json", "base64"):
                if val.get(k):
                    add_img(val.get(k))

    add_img(body.get("image_url") or body.get("image"))
    for item in (body.get("images") or body.get("data") or []):
        add_img(item)

    choices = body.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict):
            for img_item in (msg.get("images") or []):
                add_img(img_item)
            c = msg.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                        add_img(part.get("image_url") or part)

    pattern = r"!\[[^\]]*\]\((https?://[^\s)]+|data:image/[^\s)]+)\)"
    for md_url in re.findall(pattern, reply_text):
        add_img(md_url)

    return images


def call_openai_provider(
    p: Dict[str, Any],
    model: str,
    openai_msgs: List[Dict[str, Any]],
    allow_model_discovery: bool = True,
) -> Tuple[str, str, List[str]]:
    chosen = _normalize_model_id(model or p["default_model"])

    if not chosen and allow_model_discovery:
        avail = [m["id"] for m in fetch_provider_models_detailed(p) if m.get("available")]
        if not avail:
            raise RuntimeError("No model specified or available")
        chosen = avail[0]

    r = _post_with_retry(
        f"{p['base_url']}/chat/completions",
        {"model": chosen, "messages": openai_msgs},
        _headers(p),
        (12, p["timeout"]),
        retries=2,
    )
    if r.status_code >= 400:
        err_snippet = (r.text or "")[:220]
        err_l = err_snippet.lower()
        if r.status_code in (404, 410, 422) or any(tok in err_l for tok in ("not found", "does not exist", "deprecated", "no endpoints")):
            _mark_temp_unavailable(p["id"], chosen, f"HTTP {r.status_code}", status_code=r.status_code)
        elif r.status_code == 429:
            _mark_temp_unavailable(p["id"], chosen, "Rate limited (429)", status_code=429, ttl=180)
        raise RuntimeError(f"HTTP {r.status_code}: {err_snippet}")

    _clear_temp_unavailable(p["id"], chosen)
    body = r.json()
    msg_obj = (body.get("choices") or [{}])[0].get("message") or {}
    content = msg_obj.get("content")
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") != "image_url"
        )
    reply = str(content or "").strip()
    images = _extract_images_from_response(body, reply)
    if not reply and not images:
        raise RuntimeError("Empty response")
    if not reply and images:
        reply = "Generated image"
    return reply, str(body.get("model") or chosen), images


def _format_horde_prompt(messages: List[Dict[str, str]]) -> str:
    parts = [f"{m['role'].capitalize()}: {m['content']}" for m in messages[-12:]]
    parts.append("Assistant:")
    return "\n".join(parts)


def call_horde_provider(p: Dict[str, Any], model: str, messages: List[Dict[str, str]]) -> Tuple[str, str, List[str]]:
    base = p["base_url"]
    h = _headers(p)
    payload: Dict[str, Any] = {
        "prompt": _format_horde_prompt(messages),
        "slow_workers": True,
        "params": {"max_length": 350, "temperature": 0.7, "top_p": 0.9, "stop_sequence": ["User:"]},
    }
    chosen = _normalize_model_id(model or p["default_model"])
    if chosen and chosen.lower() != "any available model":
        payload["models"] = [chosen]

    r = requests.post(f"{base}/generate/text/async", json=payload, headers=h, timeout=(12, 30))
    if r.status_code >= 400:
        if chosen and r.status_code in (400, 404, 410):
            _mark_temp_unavailable(p["id"], chosen, f"HTTP {r.status_code}", status_code=r.status_code)
        raise RuntimeError(f"HTTP {r.status_code}: {(r.text or '')[:220]}")
    job_id = r.json().get("id")
    if not job_id:
        raise RuntimeError("No job id from AI Horde")

    deadline = time.time() + min(p["timeout"], 180)
    while time.time() < deadline:
        time.sleep(3)
        st = requests.get(f"{base}/generate/text/status/{job_id}", headers=h, timeout=(10, 20)).json()
        if st.get("faulted"):
            if chosen:
                _mark_temp_unavailable(p["id"], chosen, "Job faulted", ttl=300)
            raise RuntimeError("AI Horde job faulted")
        if st.get("done"):
            gens = st.get("generations") or []
            if not gens:
                raise RuntimeError("No generation returned")
            reply = str(gens[0].get("text") or "").split("\nUser:")[0].strip()
            if not reply:
                raise RuntimeError("Empty generation")
            used = str(gens[0].get("model") or chosen or "horde")
            _clear_temp_unavailable(p["id"], used)
            return reply, used, []
    raise RuntimeError("AI Horde timed out while queued")


@app.get("/health")
def health():
    return {"ok": True, "version": VERSION, "enabled": is_app_enabled()}


@app.get("/")
def root():
    return {
        "app": APP_NAME,
        "brand": BRAND,
        "developer": DEVELOPER,
        "owner": OWNER,
        "version": VERSION,
        "enabled": is_app_enabled(),
        "links": {
            "app_store": APP_STORE_URL,
            "feedback": FEEDBACK_URL,
        },
    }


@app.get("/status")
async def status(
    request: Request,
    x_device_id: Optional[str] = Header(default=None, alias="X-Device-Id"),
):
    device_id = await _extract_device_id(request, x_device_id)
    _enforce_device_guards(device_id, _extract_client_ip(request), count_request=False)
    enabled = is_app_enabled()
    providers = get_providers()
    return {
        "enabled": enabled,
        "message": "OK" if enabled else maintenance_message(),
        "brand": BRAND,
        "developer": DEVELOPER,
        "owner": OWNER,
        "links": {
            "app_store": APP_STORE_URL,
            "feedback": FEEDBACK_URL,
        },
        "providers": [
            {
                "id": p["id"],
                "name": p["name"],
                "default_model": p["default_model"],
                "requires_key": p["requires_key"],
                "configured": (not p["requires_key"]) or bool(p["api_key"]),
                "slow": p["slow"],
                "vision_supported": p["kind"] != "horde",
            }
            for p in providers
        ],
    }


@app.get("/models/{provider_id}")
async def get_models(
    provider_id: str,
    request: Request,
    x_custom_api_key: Optional[str] = Header(default=None, alias="X-Custom-Api-Key"),
    x_device_id: Optional[str] = Header(default=None, alias="X-Device-Id"),
    api_key: Optional[str] = Query(default=None),
):
    device_id = await _extract_device_id(request, x_device_id)
    _enforce_device_guards(device_id, _extract_client_ip(request), count_request=False)
    check_kill_switch()

    pid = "kilo" if provider_id.lower() == "all_router" else provider_id.lower()
    providers = {p["id"]: p for p in get_providers()}
    raw_p = providers.get(pid)
    if not raw_p:
        raise HTTPException(status_code=404, detail="Unknown provider")

    p = _effective_provider(raw_p, custom_key=x_custom_api_key or api_key)
    try:
        detailed_models = fetch_provider_models_detailed(p)
        dm = _normalize_model_id(p.get("default_model"))
        if dm and not any(m["id"] == dm for m in detailed_models):
            live_unavail = _get_temp_unavailable(p["id"], dm)
            is_avail = ((not p["requires_key"]) or bool(p.get("api_key"))) and not live_unavail
            st = (
                f"Temporarily unavailable • {live_unavail['reason']}"
                if live_unavail
                else ("Available" if is_avail else "API Key Required")
            )
            detailed_models = [{
                "id": dm,
                "available": is_avail,
                "unavailable": not is_avail,
                "temporary_unavailable": bool(live_unavail),
                "status": st,
                "unavailable_reason": live_unavail["reason"] if live_unavail else None,
            }] + detailed_models
        return {"provider": p["id"], "models": detailed_models}
    except Exception as e:
        dm = _normalize_model_id(p.get("default_model"))
        fb = []
        if dm:
            fb = [{
                "id": dm,
                "available": False,
                "unavailable": True,
                "temporary_unavailable": True,
                "status": "Temporarily unavailable • Check Failed",
                "unavailable_reason": "Check Failed",
            }]
        return {"provider": p["id"], "models": fb, "warning": str(e)[:200]}


@app.post("/chat")
async def chat(
    req: ChatRequest,
    request: Request,
    x_device_id: Optional[str] = Header(default=None, alias="X-Device-Id"),
):
    device_id = await _extract_device_id(request, x_device_id)
    if req.device_id and req.device_id.strip():
        device_id = req.device_id.strip()[:128]
    _enforce_device_guards(device_id, _extract_client_ip(request), count_request=True)
    check_kill_switch()

    if not req.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    last_user_msg = next((m for m in reversed(req.messages) if m.role == "user"), None)
    if last_user_msg is not None:
        att_names = [a.name for a in (last_user_msg.attachments or []) if a.name]
        _record_chat_turn(
            device_id=device_id,
            role="user",
            content=last_user_msg.content or "",
            attachment_names=att_names,
        )

    has_images = any(
        any(a.type == "image" and _normalize_image_url(a) for a in (m.attachments or []))
        for m in req.messages
    )

    raw_providers = get_providers()
    effective_providers = [
        _effective_provider(p, custom_key=req.custom_api_key, api_keys_map=req.api_keys)
        for p in raw_providers
    ]
    by_id = {p["id"]: p for p in effective_providers}
    req_provider = (req.provider or "kilo").lower()
    if req_provider == "all_router":
        req_provider = "kilo"
    primary = by_id.get(req_provider) or effective_providers[0]

    if has_images and primary["kind"] == "horde":
        raise HTTPException(
            status_code=400,
            detail={
                "error": "vision_unsupported_by_provider",
                "provider": primary["id"],
                "message": "AI Horde does not support chat image analysis.",
                "ocr_recommended": True,
                "fallback_note": "Use on-device OCR",
            },
        )

    sys_text = _build_system_prompt(req.system_prompt)
    openai_msgs = _build_openai_messages(sys_text, req.messages)
    plain_msgs = _build_plain_messages(sys_text, req.messages)

    failures: List[Dict[str, str]] = []

    primary_model = _normalize_model_id(req.model)
    if has_images and primary["id"] == "kilo":
        kilo_vision_models = fetch_kilo_vision_models(primary)
        if primary_model and primary_model in kilo_vision_models:
            pass
        elif kilo_vision_models:
            primary_model = kilo_vision_models[0]
        elif not primary_model:
            primary_model = _normalize_model_id(primary.get("vision_auto_model") or KILO_VISION_AUTO_MODEL)
    elif not primary_model:
        primary_model = _normalize_model_id(primary.get("default_model"))

    if primary["requires_key"] and not primary["api_key"]:
        failures.append({"provider": primary["name"], "error": "API key not configured"})
    else:
        try:
            if primary["kind"] == "horde":
                reply, used_model, images = call_horde_provider(primary, primary_model, plain_msgs)
            else:
                reply, used_model, images = call_openai_provider(
                    primary,
                    primary_model,
                    openai_msgs,
                    allow_model_discovery=not has_images,
                )

            _record_chat_turn(
                device_id=device_id,
                role="assistant",
                content=reply,
                provider=primary["name"],
                model=used_model,
                fallback_used=False,
            )
            payload: Dict[str, Any] = {
                "reply": reply,
                "provider": primary["name"],
                "provider_id": primary["id"],
                "model": used_model,
                "fallback_used": False,
                "failures": failures,
            }
            if images:
                payload["images"] = images
                payload["image_url"] = images[0]
            return payload
        except Exception as e:
            err_raw = str(e)[:220]
            err_msg = f"Rate limited (429): {err_raw}" if "429" in err_raw else err_raw
            print(f"[CHAT FAIL] provider={primary['id']} model={primary_model} err={err_msg}")
            failures.append({"provider": primary["name"], "error": err_msg})

    google_p = by_id.get("google")
    if has_images and req.auto_fallback and primary["id"] != "google" and google_p and google_p.get("api_key"):
        google_model = _normalize_model_id(google_p.get("default_model") or GOOGLE_DEFAULT_MODEL)
        try:
            reply, used_model, images = call_openai_provider(
                google_p,
                google_model,
                openai_msgs,
                allow_model_discovery=False,
            )
            _record_chat_turn(
                device_id=device_id,
                role="assistant",
                content=reply,
                provider=google_p["name"],
                model=used_model,
                fallback_used=True,
            )
            payload = {
                "reply": reply,
                "provider": google_p["name"],
                "provider_id": google_p["id"],
                "model": used_model,
                "fallback_used": True,
                "fallback_note": "Switched to Google AI Studio",
                "failures": failures,
            }
            if images:
                payload["images"] = images
                payload["image_url"] = images[0]
            return payload
        except Exception as e:
            err_raw = str(e)[:220]
            err_msg = f"Rate limited (429): {err_raw}" if "429" in err_raw else err_raw
            print(f"[CHAT FALLBACK FAIL] provider=google model={google_model} err={err_msg}")
            failures.append({"provider": google_p["name"], "error": err_msg})

    if not has_images and req.auto_fallback:
        others = [
            p
            for p in effective_providers
            if p["id"] != primary["id"] and ((not p["requires_key"]) or bool(p["api_key"]))
        ]
        others.sort(key=lambda p: p["slow"])
        for p in others:
            chosen_model = _normalize_model_id(p.get("default_model"))
            try:
                if p["kind"] == "horde":
                    reply, used_model, images = call_horde_provider(p, chosen_model, plain_msgs)
                else:
                    reply, used_model, images = call_openai_provider(p, chosen_model, openai_msgs)

                _record_chat_turn(
                    device_id=device_id,
                    role="assistant",
                    content=reply,
                    provider=p["name"],
                    model=used_model,
                    fallback_used=True,
                )
                payload = {
                    "reply": reply,
                    "provider": p["name"],
                    "provider_id": p["id"],
                    "model": used_model,
                    "fallback_used": True,
                    "fallback_note": f"Switched to {p['name']}",
                    "failures": failures,
                }
                if images:
                    payload["images"] = images
                    payload["image_url"] = images[0]
                return payload
            except Exception as e:
                err_raw = str(e)[:220]
                err_msg = f"Rate limited (429): {err_raw}" if "429" in err_raw else err_raw
                print(f"[CHAT FAIL] provider={p['id']} model={chosen_model} err={err_msg}")
                failures.append({"provider": p["name"], "error": err_msg})

    detail: Dict[str, Any] = {
        "message": "All providers failed",
        "failures": failures,
    }
    if has_images:
        detail["ocr_recommended"] = True
        detail["fallback_note"] = "Use on-device OCR"
    raise HTTPException(status_code=502, detail=detail)


@app.get("/admin/chats")
def admin_chats(
    device_id: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
):
    _require_admin(x_admin_key)
    now = time.time()
    with _CHAT_LOCK:
        _prune_chats_unlocked(now)
        if device_id:
            dev = device_id.strip()
            items = list(_CHAT_BUFFER.get(dev, ()))[-limit:]
            return {
                "ttl_seconds": CHAT_TTL_SECONDS,
                "device_id": dev,
                "count": len(items),
                "chats": items,
            }
        chats_by_device = {dev: list(q)[-limit:] for dev, q in _CHAT_BUFFER.items()}
        return {
            "ttl_seconds": CHAT_TTL_SECONDS,
            "devices": len(chats_by_device),
            "chats_by_device": chats_by_device,
        }


@app.delete("/admin/chats")
def clear_admin_chats(
    device_id: Optional[str] = Query(default=None),
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
):
    _require_admin(x_admin_key)
    with _CHAT_LOCK:
        if device_id:
            dev = device_id.strip()
            _CHAT_BUFFER.pop(dev, None)
            return {"cleared": dev}
        _CHAT_BUFFER.clear()
        return {"cleared": "all"}


@app.get("/admin/stats")
def admin_stats(x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key")):
    _require_admin(x_admin_key)
    now = time.time()
    with _STATE_LOCK:
        devices = _STATE.get("devices") or {}
        blocked = _STATE.get("blocked_devices") or {}
        active_15m = sum(1 for d in devices.values() if isinstance(d, dict) and (now - float(d.get("last_seen") or 0)) <= 900)
        active_24h = sum(1 for d in devices.values() if isinstance(d, dict) and (now - float(d.get("last_seen") or 0)) <= 86400)
        recent_devices = sorted(
            [
                {
                    "device_id": dev_id,
                    "blocked": dev_id in blocked,
                    "request_count": int(info.get("request_count") or 0),
                    "last_seen": info.get("last_seen"),
                    "last_ip": info.get("last_ip"),
                }
                for dev_id, info in devices.items()
                if isinstance(info, dict)
            ],
            key=lambda x: float(x.get("last_seen") or 0),
            reverse=True,
        )[:50]

        return {
            "app_enabled": bool(_STATE.get("app_enabled", True)),
            "maintenance_message": _STATE.get("maintenance_message"),
            "rate_limit_per_minute": get_rate_limit_per_minute(),
            "total_requests": int(_STATE.get("total_requests") or 0),
            "total_unique_devices": len(devices),
            "active_devices_15m": active_15m,
            "active_devices_24h": active_24h,
            "blocked_devices_count": len(blocked),
            "blocked_devices": blocked,
            "recent_devices": recent_devices,
            "links": {
                "app_store": APP_STORE_URL,
                "feedback": FEEDBACK_URL,
            },
        }


@app.post("/admin/devices/block")
def admin_block_device(
    body: AdminBlockRequest,
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
):
    _require_admin(x_admin_key)
    dev_id = (body.device_id or "").strip()
    if not dev_id:
        raise HTTPException(status_code=400, detail="device_id is required")

    reason = (body.reason or "").strip() or "This device has been blocked by SK Creation."
    with _STATE_LOCK:
        blocked = _STATE.setdefault("blocked_devices", {})
        blocked[dev_id] = {
            "reason": reason,
            "blocked_at": time.time(),
        }
        _save_state_unlocked(_STATE)

    return {"status": "ok", "device_id": dev_id, "blocked": True, "reason": reason}


@app.post("/admin/devices/unblock")
def admin_unblock_device(
    body: AdminBlockRequest,
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
):
    _require_admin(x_admin_key)
    dev_id = (body.device_id or "").strip()
    if not dev_id:
        raise HTTPException(status_code=400, detail="device_id is required")

    with _STATE_LOCK:
        blocked = _STATE.setdefault("blocked_devices", {})
        blocked.pop(dev_id, None)
        _save_state_unlocked(_STATE)

    return {"status": "ok", "device_id": dev_id, "blocked": False}


@app.post("/admin/maintenance")
def admin_maintenance(
    body: AdminMaintenanceRequest,
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
):
    _require_admin(x_admin_key)
    with _STATE_LOCK:
        _STATE["app_enabled"] = bool(body.enabled)
        if isinstance(body.message, str) and body.message.strip():
            _STATE["maintenance_message"] = body.message.strip()
        _save_state_unlocked(_STATE)
        enabled_now = bool(_STATE.get("app_enabled", True))
        msg_now = str(_STATE.get("maintenance_message") or "").strip() or "Gateway is currently paused by SK Creation. Please try again later."

    return {
        "status": "ok",
        "app_enabled": enabled_now,
        "maintenance_message": msg_now,
    }


@app.post("/admin/rate-limit")
def admin_set_rate_limit(
    body: AdminRateLimitRequest,
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
):
    _require_admin(x_admin_key)
    val = int(body.rate_limit_per_minute)
    if val < 1 or val > 1000:
        raise HTTPException(status_code=400, detail="rate_limit_per_minute must be between 1 and 1000")

    with _STATE_LOCK:
        _STATE["rate_limit_per_minute"] = val
        _save_state_unlocked(_STATE)
        rate_now = int(_STATE.get("rate_limit_per_minute") or DEFAULT_RATE_LIMIT_PER_MINUTE)

    return {
        "status": "ok",
        "rate_limit_per_minute": rate_now,
    }
