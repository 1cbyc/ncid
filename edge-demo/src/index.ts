import { predictIntent, type EdgeBundle } from "./classifier";
import rawWeights from "./model-weights.json";

const weights = rawWeights as unknown as EdgeBundle;

export interface Env {
  ASSETS: Fetcher;
}

const SECURITY_HEADERS: Record<string, string> = {
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "no-referrer",
  "Content-Security-Policy":
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'",
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...SECURITY_HEADERS,
    },
  });
}

function withSecurityHeaders(response: Response): Response {
  const next = new Response(response.body, response);
  for (const [key, value] of Object.entries(SECURITY_HEADERS)) {
    next.headers.set(key, value);
  }
  return next;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const startMs = Date.now();

    if (url.pathname === "/health" && request.method === "GET") {
      return jsonResponse({
        status: "ok",
        model: weights.model,
        runtime: "cloudflare-workers",
      });
    }

    if (url.pathname === "/api/summary" && request.method === "GET") {
      return jsonResponse({
        records: 216,
        human_reviewed: 216,
        test_records: 48,
        model: weights.model,
        macro_f1: 0.414,
        encoder_reference_macro_f1: 0.541,
        calibration: weights.calibration,
        multi_label_challenge: weights.multi_label.challenge_metrics,
        limitations: [
          "Edge demo runs the lightweight NCID v0.1 lexical TF-IDF model for sub-5ms CPU-free edge latency.",
          "Collated and reviewed by a single author; independent multi-annotator agreement is pending.",
          "Temperature scaling is fitted on 24 validation messages only; treat scores as tentative.",
        ],
      });
    }

    if (url.pathname === "/api/predict") {
      if (request.method !== "POST") {
        return jsonResponse({ detail: "Method not allowed." }, 405);
      }
      const rawBody = await request.text();
      if (rawBody.length > 8192) {
        return jsonResponse({ detail: "Message body is too large." }, 413);
      }
      let payload: unknown;
      try {
        payload = JSON.parse(rawBody);
      } catch {
        return jsonResponse({ detail: "Request body must be valid JSON." }, 422);
      }
      if (
        typeof payload !== "object" ||
        payload === null ||
        Array.isArray(payload) ||
        Object.keys(payload).length !== 1 ||
        typeof (payload as Record<string, unknown>).text !== "string"
      ) {
        return jsonResponse({ detail: "Provide a JSON object with a single string field 'text'." }, 422);
      }
      const text = (payload as { text: string }).text;
      if (!text.trim() || text.length > 500) {
        return jsonResponse({ detail: "Enter a message between 1 and 500 characters." }, 422);
      }

      const result = predictIntent(weights, text);
      console.log(
        JSON.stringify({
          event: "predict",
          model: weights.model,
          prediction: result.prediction,
          multi_label_count: result.multi_label_candidates.length,
          chars: text.length,
          latency_ms: Date.now() - startMs,
        }),
      );
      return jsonResponse(result, 200);
    }

    const assetResponse = await env.ASSETS.fetch(request);
    return withSecurityHeaders(assetResponse);
  },
};
