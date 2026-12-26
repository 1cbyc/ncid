import { predictIntent, type EdgeBundle } from "./classifier";
import { extractEntities } from "./entities";
import rawWeights from "./model-weights.json";

const weights = rawWeights as unknown as EdgeBundle & {
  records?: number;
  splits?: { train: number; validation: number; test: number; challenge: number };
};

export interface Env {
  ASSETS: Fetcher;
}

const SECURITY_HEADERS: Record<string, string> = {
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "no-referrer",
  "Content-Security-Policy":
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'",
};

const BENCHMARK_SUMMARY = {
  version: "v0.2",
  records: 408,
  owner_reviewed: 408,
  independent_iaa: "pending",
  splits: { train: 192, validation: 48, test: 96, challenge: 72 },
  selected_by_validation: "tfidf_sgd_log",
  v0_1_reference: {
    records: 216,
    test_records: 48,
    tfidf_test_macro_f1: 0.414,
    minilm_test_macro_f1: 0.541,
  },
  models: [
    { name: "majority", val_f1: 0.0128, test_f1: 0.0128, test_acc: 0.0833, ci_95: [0.0051, 0.0212] },
    { name: "tfidf_cnb", val_f1: 0.4014, test_f1: 0.4843, test_acc: 0.5208, ci_95: [0.383, 0.5572] },
    { name: "tfidf_logreg", val_f1: 0.4792, test_f1: 0.5607, test_acc: 0.5729, ci_95: [0.4588, 0.6346] },
    { name: "tfidf_sgd_log", val_f1: 0.5102, test_f1: 0.5627, test_acc: 0.5833, ci_95: [0.4636, 0.6407] },
    { name: "tfidf_calibrated_svc", val_f1: 0.4753, test_f1: 0.5943, test_acc: 0.6042, ci_95: [0.479, 0.6795] },
  ],
  calibration: weights.calibration,
  multi_label_challenge: weights.multi_label.challenge_metrics,
};

const OPENAPI_SPEC = {
  openapi: "3.1.0",
  info: {
    title: "NCID Edge Inference API",
    version: "0.2.0",
    description:
      "Nigerian Commerce Intent Dataset (NCID) edge API for buyer-intent classification, multi-intent tagging, and Nigerian commerce entity extraction in Nigerian English, Nigerian Pidgin, and code-switched text.",
  },
  servers: [
    { url: "https://ncid.nsisonglabs.com", description: "Nsisong Labs Production Edge" },
    { url: "https://ncid.nsisong.com", description: "Isaac Emmanuel Production Edge" },
  ],
  paths: {
    "/health": { get: { summary: "Health and active edge model metadata" } },
    "/api/summary": { get: { summary: "Dataset and model summary" } },
    "/api/benchmark": { get: { summary: "Measured v0.2 multi-model benchmark report" } },
    "/api/predict": {
      post: {
        summary: "Classify a single Nigerian commerce message and extract entities",
        requestBody: {
          required: true,
          content: {
            "application/json": {
              schema: {
                type: "object",
                required: ["text"],
                properties: { text: { type: "string", minLength: 1, maxLength: 500 } },
              },
            },
          },
        },
      },
    },
    "/api/batch": {
      post: {
        summary: "Classify up to 25 buyer messages in one edge request",
        requestBody: {
          required: true,
          content: {
            "application/json": {
              schema: {
                type: "object",
                required: ["texts"],
                properties: {
                  texts: {
                    type: "array",
                    minItems: 1,
                    maxItems: 25,
                    items: { type: "string", minLength: 1, maxLength: 500 },
                  },
                },
              },
            },
          },
        },
      },
    },
  },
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
        records: weights.records ?? 408,
        runtime: "cloudflare-workers",
      });
    }

    if (url.pathname === "/api/openapi.json" && request.method === "GET") {
      return jsonResponse(OPENAPI_SPEC);
    }

    if (url.pathname === "/api/benchmark" && request.method === "GET") {
      return jsonResponse(BENCHMARK_SUMMARY);
    }

    if (url.pathname === "/api/summary" && request.method === "GET") {
      return jsonResponse({
        records: 408,
        human_reviewed: 408,
        test_records: 96,
        challenge_records: 72,
        model: weights.model,
        macro_f1: 0.5607,
        best_v2_macro_f1: 0.5943,
        v1_encoder_reference_macro_f1: 0.541,
        calibration: weights.calibration,
        multi_label_challenge: weights.multi_label.challenge_metrics,
        limitations: [
          "All 408 v0.2 records are owner-reviewed by Isaac Emmanuel; independent multi-annotator agreement is pending.",
          "Edge API runs the lightweight v0.2 lexical TF-IDF model for sub-5ms edge latency.",
          "Temperature scaling is fitted on 48 validation messages; treat scores as tentative.",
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
      const entities = extractEntities(text);
      const latencyMs = Date.now() - startMs;
      console.log(
        JSON.stringify({
          event: "predict",
          model: weights.model,
          prediction: result.prediction,
          multi_label_count: result.multi_label_candidates.length,
          chars: text.length,
          latency_ms: latencyMs,
        }),
      );
      return jsonResponse({ ...result, entities, latency_ms: latencyMs }, 200);
    }

    if (url.pathname === "/api/batch") {
      if (request.method !== "POST") {
        return jsonResponse({ detail: "Method not allowed." }, 405);
      }
      const rawBody = await request.text();
      if (rawBody.length > 32768) {
        return jsonResponse({ detail: "Batch body is too large." }, 413);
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
        !Array.isArray((payload as Record<string, unknown>).texts)
      ) {
        return jsonResponse({ detail: "Provide a JSON object with an array field 'texts'." }, 422);
      }
      const texts = (payload as { texts: unknown[] }).texts;
      if (texts.length < 1 || texts.length > 25) {
        return jsonResponse({ detail: "Provide between 1 and 25 messages per batch." }, 422);
      }
      const results = [];
      for (const item of texts) {
        if (typeof item !== "string" || !item.trim() || item.length > 500) {
          return jsonResponse({ detail: "Each message must be a non-blank string up to 500 characters." }, 422);
        }
        const pred = predictIntent(weights, item);
        results.push({
          text: item,
          prediction: pred.prediction,
          top_score: pred.alternatives[0].score,
          multi_label_candidates: pred.multi_label_candidates,
          entities: extractEntities(item),
        });
      }
      const latencyMs = Date.now() - startMs;
      console.log(JSON.stringify({ event: "batch", count: results.length, latency_ms: latencyMs }));
      return jsonResponse({ model: weights.model, count: results.length, latency_ms: latencyMs, results }, 200);
    }

    const assetResponse = await env.ASSETS.fetch(request);
    return withSecurityHeaders(assetResponse);
  },
};
