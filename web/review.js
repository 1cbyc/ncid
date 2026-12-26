let mode = "starter";
let allItems = [];
let filtered = [];
let currentIndex = 0;

const EXCLUSIVE = new Set(["needs_context", "out_of_scope"]);
const reviewerInput = document.querySelector("#reviewer-id");
const filterSelect = document.querySelector("#filter-status");
const form = document.querySelector("#review-form");
const errorEl = document.querySelector("#form-error");
const statusEl = document.querySelector("#form-status");

function applyFilter() {
  const f = filterSelect.value;
  filtered = allItems.filter((item) => {
    if (f === "pending") return !item.decision;
    if (f === "reviewed") return Boolean(item.decision);
    if (f === "unsure") return item.decision === "unsure";
    return true;
  });
  if (currentIndex >= filtered.length) currentIndex = Math.max(0, filtered.length - 1);
  renderCurrent();
}

function updateProgress() {
  const done = allItems.filter((i) => Boolean(i.decision)).length;
  document.querySelector("#progress-text").textContent = `${done} / ${allItems.length} reviewed`;
}

function renderCurrent() {
  errorEl.hidden = true;
  statusEl.hidden = true;
  updateProgress();
  document.querySelector("#item-counter").textContent =
    filtered.length ? `${currentIndex + 1} / ${filtered.length}` : "0 / 0";
  if (!filtered.length) {
    document.querySelector("#item-id-label").textContent = "No items in this filter";
    document.querySelector("#item-text").textContent = "Switch filter to see other items.";
    document.querySelector("#current-meta").replaceChildren();
    return;
  }
  const item = filtered[currentIndex];
  document.querySelector("#item-id-label").textContent = item.item_id;
  document.querySelector("#item-text").textContent = item.text;

  const meta = document.querySelector("#current-meta");
  meta.replaceChildren();
  const tags = [];
  if (mode !== "blind" && item.current_labels?.length) {
    tags.push(`Current: ${item.current_labels.join(", ")}`);
  }
  if (item.current_language_variety) tags.push(`Variety: ${item.current_language_variety}`);
  if (item.split) tags.push(`Split: ${item.split}`);
  if (item.phenomena?.length) tags.push(`Tags: ${item.phenomena.join(", ")}`);
  if (item.decision) tags.push(`Saved: ${item.decision}`);
  for (const text of tags) {
    const span = document.createElement("span");
    span.className = "meta-tag";
    span.textContent = text;
    meta.append(span);
  }

  const decisionVal = item.decision || "keep";
  const decisionRadio = form.querySelector(`input[name="decision"][value="${decisionVal}"]`);
  if (decisionRadio) decisionRadio.checked = true;

  const natVal = item.naturalness || "natural";
  const natRadio = form.querySelector(`input[name="naturalness"][value="${natVal}"]`);
  if (natRadio) natRadio.checked = true;

  const activeLabels = new Set(item.labels?.length ? item.labels : []);
  form.querySelectorAll('input[name="labels"]').forEach((box) => {
    box.checked = activeLabels.has(box.value);
  });

  document.querySelector("#language-variety").value = item.language_variety || "";
  document.querySelector("#corrected-text").value = item.corrected_text || "";
  document.querySelector("#notes").value = item.notes || "";
  if (item.reviewer_id && !reviewerInput.value) reviewerInput.value = item.reviewer_id;
}

function buildLabelGrid(labels) {
  const grid = document.querySelector("#label-grid");
  grid.replaceChildren();
  for (const label of labels) {
    const wrap = document.createElement("label");
    wrap.className = "label-chip";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.name = "labels";
    box.value = label;
    box.addEventListener("change", () => {
      if (!box.checked) return;
      if (EXCLUSIVE.has(label)) {
        grid.querySelectorAll('input[name="labels"]').forEach((other) => {
          if (other.value !== label) other.checked = false;
        });
      } else {
        grid.querySelectorAll('input[name="labels"]').forEach((other) => {
          if (EXCLUSIVE.has(other.value)) other.checked = false;
        });
      }
    });
    const text = document.createElement("span");
    text.textContent = label.replaceAll("_", " ");
    wrap.append(box, text);
    grid.append(wrap);
  }
}

document.querySelector("#prev-btn").addEventListener("click", () => {
  if (currentIndex > 0) {
    currentIndex -= 1;
    renderCurrent();
  }
});
document.querySelector("#next-btn").addEventListener("click", () => {
  if (currentIndex < filtered.length - 1) {
    currentIndex += 1;
    renderCurrent();
  }
});
filterSelect.addEventListener("change", () => {
  currentIndex = 0;
  applyFilter();
});

document.addEventListener("keydown", (event) => {
  if (event.altKey && event.key === "ArrowLeft") {
    document.querySelector("#prev-btn").click();
  } else if (event.altKey && event.key === "ArrowRight") {
    document.querySelector("#next-btn").click();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorEl.hidden = true;
  statusEl.hidden = true;
  if (!filtered.length) return;
  const item = filtered[currentIndex];
  const reviewerId = reviewerInput.value.trim();
  if (!reviewerId) {
    errorEl.textContent = "Enter your reviewer alias before saving.";
    errorEl.hidden = false;
    reviewerInput.focus();
    return;
  }
  const decision = form.querySelector('input[name="decision"]:checked')?.value || "keep";
  const naturalness = form.querySelector('input[name="naturalness"]:checked')?.value || "natural";
  const labels = Array.from(form.querySelectorAll('input[name="labels"]:checked')).map((b) => b.value);
  const payload = {
    item_id: item.item_id,
    reviewer_id: reviewerId,
    decision,
    labels,
    language_variety: document.querySelector("#language-variety").value,
    naturalness,
    corrected_text: document.querySelector("#corrected-text").value,
    notes: document.querySelector("#notes").value,
  };
  try {
    const response = await fetch("/api/items", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json();
    if (!response.ok) {
      throw new Error(body.detail || "Could not save review.");
    }
    item.decision = mode === "blind" ? "annotated" : decision;
    item.labels = labels;
    item.naturalness = naturalness;
    item.language_variety = payload.language_variety;
    item.corrected_text = payload.corrected_text;
    item.notes = payload.notes;
    item.reviewer_id = reviewerId;
    statusEl.textContent = `Saved ${item.item_id} (${body.review_date}).`;
    statusEl.hidden = false;
    updateProgress();
    if (currentIndex < filtered.length - 1) {
      currentIndex += 1;
      renderCurrent();
    }
  } catch (err) {
    errorEl.textContent = err.message;
    errorEl.hidden = false;
  }
});

async function init() {
  const [metaRes, itemsRes] = await Promise.all([fetch("/api/meta"), fetch("/api/items")]);
  const meta = await metaRes.json();
  const data = await itemsRes.json();
  mode = meta.mode;
  document.querySelector("#mode-badge").textContent = `${meta.mode} · ${meta.target}`;
  if (mode === "blind") {
    document.querySelector("#decision-group").hidden = true;
  }
  if (mode === "draft_jsonl") {
    document.querySelector("#reject-opt").hidden = false;
  }
  buildLabelGrid(meta.labels);
  allItems = data.items;
  applyFilter();
}

init();
