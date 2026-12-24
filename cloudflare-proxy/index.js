export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const corsHeaders = {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization",
    };

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders });
    }

    if (url.pathname === "/health") {
      return new Response(
        JSON.stringify({ status: "ok", mode: "standalone-worker" }),
        { status: 200, headers: { "Content-Type": "application/json", ...corsHeaders } }
      );
    }

    const baseUrl = (env.PROVIDER_BASE_URL || "").replace(/\/+$/, "");
    const apiKey = env.PROVIDER_API_KEY || "";

    if (!baseUrl || !apiKey) {
      return new Response(
        JSON.stringify({ error: "PROVIDER_BASE_URL or PROVIDER_API_KEY missing" }),
        { status: 500, headers: { "Content-Type": "application/json", ...corsHeaders } }
      );
    }

    if (url.pathname === "/models" && request.method === "GET") {
      return new Response(
        JSON.stringify({
          data: [{ id: env.DEFAULT_MODEL || "gpt-4o-mini", object: "model" }],
        }),
        { status: 200, headers: { "Content-Type": "application/json", ...corsHeaders } }
      );
    }

    if (url.pathname !== "/chat" || request.method !== "POST") {
      return new Response(JSON.stringify({ error: "Not found" }), {
        status: 404,
        headers: { "Content-Type": "application/json", ...corsHeaders },
      });
    }

    const controller = new AbortController();
    const timeoutMs = Number(env.REQUEST_TIMEOUT_MS || 20000);
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const body = await request.json();
      const payload = {
        model: body.model || env.DEFAULT_MODEL || "gpt-4o-mini",
        messages: body.messages || [],
        stream: Boolean(body.stream),
      };

      const upstream = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      const resHeaders = new Headers(upstream.headers);
      Object.entries(corsHeaders).forEach(([k, v]) => resHeaders.set(k, v));
      resHeaders.set("X-Served-By", "cloudflare-worker-standalone");

      return new Response(upstream.body, {
        status: upstream.status,
        headers: resHeaders,
      });
    } catch (err) {
      return new Response(
        JSON.stringify({
          error: "Provider request failed",
          detail: err?.name === "AbortError" ? "timeout" : "fetch_failed",
        }),
        { status: 502, headers: { "Content-Type": "application/json", ...corsHeaders } }
      );
    } finally {
      clearTimeout(timer);
    }
  },
};
