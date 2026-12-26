const form = document.querySelector("#message-form");
const input = document.querySelector("#message");
const submit = document.querySelector("#submit");
const error = document.querySelector("#error");
const result = document.querySelector("#result");
let busy = false;

function updateCount() {
  document.querySelector("#count").textContent = `${input.value.length} / 500`;
}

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
  document.querySelectorAll("[data-example]").forEach((button) => {
    button.disabled = true;
  });
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: AbortSignal.timeout(15000),
    });
    if (!response.ok) {
      throw new Error("The message could not be processed. Please try again.");
    }
    const data = await response.json();
    document.querySelector("#certainty").textContent = "Tentative edge reading";
    document.querySelector("#predicted-label").textContent =
      data.prediction.replaceAll("_", " ");
    document.querySelector("#reading-note").textContent =
      "No abstention threshold met the v0.1 validation bar. Check alternatives and multi-intent tags before routing.";

    const alternatives = document.querySelector("#alternatives");
    alternatives.replaceChildren();
    for (const choice of data.alternatives) {
      const row = document.createElement("li");
      const label = document.createElement("span");
      const score = document.createElement("span");
      label.textContent = choice.label.replaceAll("_", " ");
      score.textContent = `${choice.score.toFixed(3)} cal`;
      row.append(label, score);
      alternatives.append(row);
    }

    const multiWrap = document.querySelector("#multi-wrap");
    const multiTags = document.querySelector("#multi-tags");
    multiTags.replaceChildren();
    if (data.multi_label_candidates && data.multi_label_candidates.length) {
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

    document.querySelector("#empty").hidden = true;
    document.querySelector("#prediction").hidden = false;
  } catch (failure) {
    error.textContent =
      failure.name === "TimeoutError"
        ? "The demo took too long. Please try again."
        : "The demo could not respond. Check your connection and try again.";
    error.hidden = false;
  } finally {
    busy = false;
    submit.disabled = false;
    input.readOnly = false;
    submit.textContent = "Explore intent ↗";
    result.setAttribute("aria-busy", "false");
    document.querySelectorAll("[data-example]").forEach((button) => {
      button.disabled = false;
    });
  }
});

fetch("/api/summary")
  .then((response) => {
    if (!response.ok) throw new Error("Summary unavailable");
    return response.json();
  })
  .then((data) => {
    document.querySelector("#summary").textContent =
      `${data.records} collated examples (${data.human_reviewed} owner-reviewed). Edge lexical macro F1: ${data.macro_f1.toFixed(3)} (frozen MiniLM reference: ${data.encoder_reference_macro_f1.toFixed(3)}) across ${data.test_records} held-out test messages. Multi-intent challenge micro F1: ${data.multi_label_challenge.micro_f1.toFixed(3)}.`;
  })
  .catch(() => {
    document.querySelector("#summary").textContent =
      "Pilot measurements are unavailable. See the project repository for the recorded evaluation.";
  });
