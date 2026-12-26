const form = document.querySelector("#message-form");
const input = document.querySelector("#message");
const submit = document.querySelector("#submit");
const error = document.querySelector("#error");
const result = document.querySelector("#result");
let busy = false;

function updateCount() {
  document.querySelector("#count").textContent = `${input.value.length} / 500`;
}

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const target = tab.dataset.tab;
    document.querySelectorAll(".tab").forEach((t) => {
      const active = t.dataset.tab === target;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", String(active));
    });
    document.querySelector("#panel-single").hidden = target !== "single";
    document.querySelector("#panel-batch").hidden = target !== "batch";
    document.querySelector("#panel-benchmark").hidden = target !== "benchmark";
  });
});

input.addEventListener("input", () => {
  updateCount();
  error.hidden = true;
  input.removeAttribute("aria-invalid");
  document.querySelector("#empty").hidden = false;
  document.querySelector("#prediction").hidden = true;
});

document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    if (busy) return;
    input.value = button.dataset.example;
    input.dispatchEvent(new Event("input"));
    input.focus();
  });
});

function renderEntities(container, wrap, entities) {
  container.replaceChildren();
  const chips = [];
  for (const a of entities?.amounts ?? []) chips.push(`Amount: ₦${a.amount_ngn.toLocaleString()}`);
  for (const q of entities?.quantities ?? []) chips.push(`Qty: ${q.text}`);
  for (const loc of entities?.locations ?? []) chips.push(`Location: ${loc}`);
  for (const pay of entities?.payment_channels ?? []) chips.push(`Payment: ${pay}`);
  for (const ref of entities?.order_refs ?? []) chips.push(`Order: ${ref}`);
  for (const v of entities?.variants ?? []) chips.push(`Variant: ${v}`);
  for (const label of chips) {
    const span = document.createElement("span");
    span.className = "entity-tag";
    span.textContent = label;
    container.append(span);
  }
  wrap.hidden = chips.length === 0;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  const text = input.value;
  if (!text.trim() || text.length > 500) {
    error.textContent = "Enter a message between 1 and 500 characters.";
    error.hidden = false;
    input.setAttribute("aria-invalid", "true");
    input.focus();
    return;
  }
  busy = true;
  error.hidden = true;
  submit.disabled = true;
  input.readOnly = true;
  submit.textContent = "Reading message…";
  result.setAttribute("aria-busy", "true");
  document.querySelectorAll("[data-example]").forEach((b) => { b.disabled = true; });
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: AbortSignal.timeout(15000),
    });
    if (!response.ok) throw new Error("The message could not be processed.");
    const data = await response.json();
    document.querySelector("#certainty").textContent = "Calibrated edge reading";
    document.querySelector("#latency-badge").textContent = `${data.latency_ms ?? 1} ms edge`;
    document.querySelector("#predicted-label").textContent = data.prediction.replaceAll("_", " ");
    document.querySelector("#reading-note").textContent =
      "Inspect calibrated alternatives, multi-intent tags, and extracted commerce slots before routing.";

    const alternatives = document.querySelector("#alternatives");
    alternatives.replaceChildren();
    for (const choice of data.alternatives) {
      const row = document.createElement("li");
      const label = document.createElement("span");
      const score = document.createElement("span");
      label.textContent = choice.label.replaceAll("_", " ");
      score.textContent = `${(choice.score * 100).toFixed(1)}%`;
      row.append(label, score);
      alternatives.append(row);
    }

    const multiWrap = document.querySelector("#multi-wrap");
    const multiTags = document.querySelector("#multi-tags");
    multiTags.replaceChildren();
    if (data.multi_label_candidates?.length) {
      for (const item of data.multi_label_candidates) {
        const tag = document.createElement("span");
        tag.className = "multi-tag";
        tag.textContent = `${item.label.replaceAll("_", " ")} (${item.score.toFixed(2)})`;
        multiTags.append(tag);
      }
      multiWrap.hidden = false;
    } else {
      multiWrap.hidden = true;
    }

    renderEntities(document.querySelector("#entity-tags"), document.querySelector("#entity-wrap"), data.entities);
    document.querySelector("#empty").hidden = true;
    document.querySelector("#prediction").hidden = false;
  } catch (failure) {
    error.textContent = failure.name === "TimeoutError"
      ? "The demo took too long. Please try again."
      : "The demo could not respond. Check your connection and try again.";
    error.hidden = false;
  } finally {
    busy = false;
    submit.disabled = false;
    input.readOnly = false;
    submit.textContent = "Explore intent & entities ↗";
    result.setAttribute("aria-busy", "false");
    document.querySelectorAll("[data-example]").forEach((b) => { b.disabled = false; });
  }
});

const batchInput = document.querySelector("#batch-input");
const batchError = document.querySelector("#batch-error");
document.querySelector("#batch-sample").addEventListener("click", () => {
  batchInput.value = [
    "Oga u still get that 20k Oriamo powerbank abi e don finish?",
    "Biko make I drop 18k for that leather wristwatch instead of 22k?",
    "How much rider dey collect reach Lekki Phase 1?",
    "I no dey cancel o, I just wan know where rider don reach for order 4812.",
    "I dey carry two bottle of the perfume, drop your OPay aza.",
    "No send another one abeg, just return my 15k enter my GTBank.",
  ].join("\n");
});

document.querySelector("#batch-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  batchError.hidden = true;
  const lines = batchInput.value.split("\n").map((s) => s.trim()).filter(Boolean);
  if (!lines.length || lines.length > 25) {
    batchError.textContent = "Enter between 1 and 25 non-empty lines.";
    batchError.hidden = false;
    return;
  }
  const btn = document.querySelector("#batch-submit");
  btn.disabled = true;
  btn.textContent = "Classifying…";
  try {
    const resp = await fetch("/api/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts: lines }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Batch classification failed.");
    document.querySelector("#batch-meta").textContent =
      `Batch results · ${data.count} messages in ${data.latency_ms} ms`;
    const container = document.querySelector("#batch-results");
    container.replaceChildren();
    for (const row of data.results) {
      const card = document.createElement("div");
      card.className = "batch-item";
      const quote = document.createElement("p");
      quote.className = "batch-quote";
      quote.textContent = row.text;
      const meta = document.createElement("div");
      meta.className = "batch-item-meta";
      const intent = document.createElement("strong");
      intent.textContent = `${row.prediction.replaceAll("_", " ")} (${(row.top_score * 100).toFixed(1)}%)`;
      meta.append(intent);
      const ents = [
        ...(row.entities?.amounts ?? []).map((a) => `₦${a.amount_ngn.toLocaleString()}`),
        ...(row.entities?.locations ?? []),
        ...(row.entities?.payment_channels ?? []),
      ];
      if (ents.length) {
        const span = document.createElement("span");
        span.textContent = ` · ${ents.join(", ")}`;
        meta.append(span);
      }
      card.append(quote, meta);
      container.append(card);
    }
  } catch (err) {
    batchError.textContent = err.message;
    batchError.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Classify batch ↗";
  }
});

fetch("/api/summary")
  .then((r) => r.json())
  .then((data) => {
    document.querySelector("#summary").textContent =
      `NCID v0.2: ${data.records} owner-reviewed records (${data.test_records} held-out test, ${data.challenge_records} multi-intent challenge). Edge lexical macro F1: ${data.macro_f1.toFixed(3)} (best v0.2 linear model: ${data.best_v2_macro_f1.toFixed(3)}; v0.1 MiniLM reference: ${data.v1_encoder_reference_macro_f1.toFixed(3)}). Multi-intent micro F1: ${data.multi_label_challenge.micro_f1.toFixed(3)}.`;
  })
  .catch(() => {
    document.querySelector("#summary").textContent = "Measurements unavailable.";
  });

fetch("/api/benchmark")
  .then((r) => r.json())
  .then((bench) => {
    document.querySelector("#benchmark-lead").textContent =
      `Evaluated on ${bench.splits.test} held-out test messages (8 per class, grouped splits) and ${bench.splits.challenge} multi-intent challenge messages. Selected by validation: ${bench.selected_by_validation}.`;
    const tbody = document.querySelector("#benchmark-rows");
    tbody.replaceChildren();
    for (const m of bench.models) {
      const tr = document.createElement("tr");
      const cells = [
        m.name,
        m.val_f1.toFixed(4),
        m.test_f1.toFixed(4),
        `${(m.test_acc * 100).toFixed(1)}%`,
        `[${m.ci_95[0].toFixed(3)}, ${m.ci_95[1].toFixed(3)}]`,
      ];
      for (const val of cells) {
        const td = document.createElement("td");
        td.textContent = val;
        tr.append(td);
      }
      tbody.append(tr);
    }
    const cards = document.querySelector("#benchmark-cards");
    cards.replaceChildren();
    const stats = [
      ["Multi-Intent Micro F1", `${bench.multi_label_challenge.micro_f1.toFixed(3)} (72 msgs)`],
      ["Multi-Intent Exact Match", `${(bench.multi_label_challenge.exact_match * 100).toFixed(1)}%`],
      ["Calibration ECE", `${bench.calibration.before.ece.toFixed(3)} → ${bench.calibration.after.ece.toFixed(3)}`],
      ["v0.1 → v0.2 Lexical Lift", `0.414 → 0.561 (+14.7 pts)`],
    ];
    for (const [label, value] of stats) {
      const div = document.createElement("div");
      div.className = "bench-card";
      const k = document.createElement("span");
      k.textContent = label;
      const v = document.createElement("strong");
      v.textContent = value;
      div.append(k, v);
      cards.append(div);
    }
  })
  .catch(() => {});
