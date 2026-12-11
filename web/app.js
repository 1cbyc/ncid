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
      signal: AbortSignal.timeout(30000),
    });
    if (!response.ok)
      throw new Error("The message could not be processed. Please try again.");
    const data = await response.json();
    document.querySelector("#certainty").textContent =
      data.status === "uncertain" ? "Uncertain reading" : "Tentative reading";
    document.querySelector("#predicted-label").textContent =
      data.prediction.replaceAll("_", " ");
    document.querySelector("#reading-note").textContent =
      !data.threshold_qualified
        ? "No threshold met the pilot’s validation criteria. Treat this reading as uncertain and ask the buyer for clarification."
        : data.status === "uncertain"
          ? "The score is below the pilot’s tentative threshold. Ask the buyer for clarification."
          : "This is a possible reading, not an instruction to act. Check it against the conversation.";
    const alternatives = document.querySelector("#alternatives");
    alternatives.replaceChildren();
    for (const choice of data.alternatives) {
      const row = document.createElement("li");
      const label = document.createElement("span");
      const score = document.createElement("span");
      label.textContent = choice.label.replaceAll("_", " ");
      score.textContent = choice.score.toFixed(3);
      row.append(label, score);
      alternatives.append(row);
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
      `${data.records} synthetic examples. ${data.human_reviewed} human-reviewed. Selected model: ${data.model}. Macro F1: ${data.macro_f1.toFixed(3)} across ${data.test_records} held-out synthetic test messages.`;
  })
  .catch(() => {
    document.querySelector("#summary").textContent =
      "Pilot measurements are unavailable. See the project repository for the recorded evaluation.";
  });
