const state = {
  cases: [],
  caseId: null,
  model: "2.5d",
  maskMode: "filtered",
  modality: "t2f",
  viewMode: "single", // single | compare-models | compare-filter
  z: 77,
  depth: 155,
  opacity: 0.6,
  showLabels: { 1: true, 2: true, 3: true },
  statsByModel: {},
  frameCache: new Map(),
  activeRequestId: 0,
  predicting: false,
};

// A new prediction takes a few minutes on a small shared CPU (about 3.5 minutes
// on Render Free). Saved results load in seconds. Predictions therefore start
// only from the Run button, unless a saved result already exists.
const EXPECTED_WAIT = "usually 3–4 minutes on the free server";

const LABEL_COLORS = {
  1: [239, 68, 68],   // Necrotic / non-enhancing core (#EF4444)
  2: [245, 158, 11],  // Oedema / infiltrated tissue (#F59E0B)
  3: [56, 189, 248],  // Enhancing tumour (#38BDF8)
};

const LABEL_NAMES = {
  0: "Background",
  1: "Necrotic / Non-enhancing Core",
  2: "Oedema / Infiltrated Tissue",
  3: "Enhancing Tumour",
};

const MODALITY_LABELS = {
  t2f: "T2-FLAIR",
  t1c: "T1c",
  t2w: "T2w",
  t1n: "T1n",
};

const $ = (id) => document.getElementById(id);

function decodePngToPixels(b64) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const off = document.createElement("canvas");
      off.width = img.width;
      off.height = img.height;
      const ctx = off.getContext("2d");
      ctx.drawImage(img, 0, 0);
      const data = ctx.getImageData(0, 0, img.width, img.height).data;
      resolve({ width: img.width, height: img.height, data });
    };
    img.onerror = reject;
    img.src = "data:image/png;base64," + b64;
  });
}

function renderPane(canvasId, frame) {
  const canvas = $(canvasId);
  if (!frame || !frame.mri) return;
  const { width, height, data: mriData } = frame.mri;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  const out = ctx.createImageData(width, height);
  const dst = out.data;
  const maskData = frame.mask ? frame.mask.data : null;
  const alpha = state.opacity;

  for (let i = 0; i < width * height; i++) {
    const idx = i * 4;
    const gray = mriData[idx];
    let r = gray, g = gray, b = gray;
    if (maskData) {
      const lbl = maskData[idx];
      if (lbl > 0 && state.showLabels[lbl] && LABEL_COLORS[lbl]) {
        const [cr, cg, cb] = LABEL_COLORS[lbl];
        r = r * (1 - alpha) + cr * alpha;
        g = g * (1 - alpha) + cg * alpha;
        b = b * (1 - alpha) + cb * alpha;
      }
    }
    dst[idx] = r;
    dst[idx + 1] = g;
    dst[idx + 2] = b;
    dst[idx + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
  canvas._maskData = maskData;
  canvas._dims = { width, height };
}

async function fetchSliceFrame(caseId, z, modality, model, maskMode) {
  const key = `${caseId}|${z}|${modality}|${model}|${maskMode}`;
  if (state.frameCache.has(key)) return state.frameCache.get(key);

  const url = `/api/slice/${encodeURIComponent(caseId)}?z=${z}&modality=${modality}&model=${encodeURIComponent(model)}&mask_mode=${maskMode}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(await res.text());
  const payload = await res.json();
  const mri = await decodePngToPixels(payload.mri_png);
  const mask = payload.mask_png ? await decodePngToPixels(payload.mask_png) : null;
  const frame = { mri, mask, depth: payload.depth };
  if (state.frameCache.size > 400) state.frameCache.clear();
  state.frameCache.set(key, frame);
  return frame;
}

async function updateViewport() {
  if (!state.caseId) return;
  const reqId = ++state.activeRequestId;

  const isSplit = state.viewMode !== "single";
  $("canvas-grid").className = isSplit ? "canvas-grid split" : "canvas-grid single";
  $("pane-secondary").classList.toggle("hidden", !isSplit);

  let modelA = state.model;
  let filterA = state.maskMode;
  let modelB = state.model === "2.5d" ? "2d" : "2.5d";
  let filterB = state.maskMode;

  if (state.viewMode === "compare-models") {
    modelA = "2.5d";
    modelB = "2d";
    filterA = state.maskMode;
    filterB = state.maskMode;
  } else if (state.viewMode === "compare-filter") {
    modelA = state.model;
    modelB = state.model;
    filterA = "filtered";
    filterB = "raw";
  }

  $("hud-case-a").textContent = state.caseId;
  $("hud-model-a").textContent = modelA === "2.5d" ? "2.5D U-Net" : "2D U-Net";
  $("hud-filter-a").textContent = filterA === "filtered" ? "Filtered" : "Raw";
  $("hud-filter-a").classList.toggle("raw", filterA === "raw");
  $("hud-mod-a").textContent = MODALITY_LABELS[state.modality];
  $("hud-slice-a").textContent = `Z = ${state.z} / ${state.depth - 1}`;

  if (isSplit) {
    $("hud-case-b").textContent = state.caseId;
    $("hud-model-b").textContent = modelB === "2.5d" ? "2.5D U-Net" : "2D U-Net";
    $("hud-filter-b").textContent = filterB === "filtered" ? "Filtered" : "Raw";
    $("hud-filter-b").classList.toggle("raw", filterB === "raw");
    $("hud-mod-b").textContent = MODALITY_LABELS[state.modality];
    $("hud-slice-b").textContent = `Z = ${state.z} / ${state.depth - 1}`;
  }

  $("slice-label").textContent = `Slice ${state.z} / ${state.depth - 1}`;
  $("slider-slice").value = state.z;

  try {
    const frameA = await fetchSliceFrame(state.caseId, state.z, state.modality, modelA, filterA);
    if (reqId !== state.activeRequestId) return;
    renderPane("canvas-a", frameA);

    if (isSplit) {
      const frameB = await fetchSliceFrame(state.caseId, state.z, state.modality, modelB, filterB);
      if (reqId !== state.activeRequestId) return;
      renderPane("canvas-b", frameB);
    }
  } catch (err) {
    console.error(err);
  }
}

function formatCm3(mm3) {
  return `${(mm3 / 1000).toFixed(1)} cm³`;
}

function updateStatsPanel() {
  const key = `${state.caseId}:${state.model}`;
  const entry = state.statsByModel[key];
  const pill = $("filter-pill");
  if (!entry) {
    $("stat-wt-vol").textContent = "—";
    $("stat-l1-vol").textContent = "—";
    $("stat-l2-vol").textContent = "—";
    $("stat-l3-vol").textContent = "—";
    pill.classList.add("hidden");
    drawSparkline([]);
    return;
  }

  const active = entry[state.maskMode];
  $("stat-wt-vol").textContent = `${(active.whole_tumour_mm3 / 1000).toFixed(2)} cm³`;
  $("stat-l1-vol").textContent = formatCm3(active.necrotic_mm3);
  $("stat-l2-vol").textContent = formatCm3(active.oedema_mm3);
  $("stat-l3-vol").textContent = formatCm3(active.enhancing_mm3);

  if (entry.removed_components > 0) {
    pill.textContent = `-${entry.removed_components} islands`;
    pill.classList.remove("hidden");
  } else {
    pill.classList.add("hidden");
  }

  drawSparkline(active.slice_counts);
}

function drawSparkline(counts) {
  const canvas = $("sparkline-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!counts || !counts.length) return;
  const maxVal = Math.max(...counts, 1);
  const barW = canvas.width / counts.length;
  for (let i = 0; i < counts.length; i++) {
    const h = (counts[i] / maxVal) * (canvas.height - 4);
    if (h <= 0) continue;
    ctx.fillStyle = i === state.z ? "rgba(56, 189, 248, 0.95)" : "rgba(56, 189, 248, 0.32)";
    ctx.fillRect(i * barW, canvas.height - h, Math.max(1, barW - 0.5), h);
  }
}

function setPredictStatus(message, isError = false) {
  const el = $("predict-status");
  el.textContent = message || "";
  el.classList.toggle("hidden", !message);
  el.classList.toggle("error-text", isError);
}

function formatElapsed(seconds) {
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function caseEntry(caseId) {
  return state.cases.find((c) => c.id === caseId);
}

function hasResult(caseId, modelName) {
  if (state.statsByModel[`${caseId}:${modelName}`]) return true;
  const entry = caseEntry(caseId);
  return Boolean(entry && (modelName === "2.5d" ? entry.has_25d : entry.has_2d));
}

function modelsInView() {
  return state.viewMode === "compare-models" ? ["2.5d", "2d"] : [state.model];
}

function missingModels() {
  return modelsInView().filter((m) => !hasResult(state.caseId, m));
}

function showMissingHint() {
  const missing = missingModels();
  if (!state.caseId || !missing.length) {
    setPredictStatus("");
    return;
  }
  const names = missing.map((m) => m.toUpperCase()).join(" and ");
  setPredictStatus(`No ${names} result for this case yet. Click Run Segmentation to start (${EXPECTED_WAIT} per model).`);
}

async function runPrediction(modelName, jumpToPeak = false) {
  if (!state.caseId || state.predicting) return false;
  state.predicting = true;
  const caseId = state.caseId;
  const label = `${modelName.toUpperCase()} U-Net on ${caseId}`;
  const saved = hasResult(caseId, modelName);
  const started = Date.now();
  const tick = () => {
    const seconds = Math.floor((Date.now() - started) / 1000);
    $("loading-text").textContent = saved
      ? `Loading saved ${label}…`
      : `Running ${label}… ${formatElapsed(seconds)} elapsed (${EXPECTED_WAIT}). Keep this page open.`;
    $("predict-btn-label").textContent = saved ? "Loading…" : `Running… ${formatElapsed(seconds)}`;
  };
  tick();
  const timer = setInterval(tick, 1000);
  $("loading-overlay").classList.remove("hidden");
  $("btn-run-predict").disabled = true;
  setPredictStatus("");

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case_id: caseId, model: modelName }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => null);
      throw new Error(err?.detail || `The server answered ${res.status}.`);
    }
    const data = await res.json();
    state.statsByModel[`${caseId}:${modelName}`] = data.stats;
    const entry = caseEntry(caseId);
    if (entry) entry[modelName === "2.5d" ? "has_25d" : "has_2d"] = true;
    state.frameCache.clear();

    if (caseId === state.caseId) {
      if (jumpToPeak && data.stats?.[state.maskMode]?.peak_slice != null) {
        state.z = data.stats[state.maskMode].peak_slice;
      }
      updateStatsPanel();
      await updateViewport();
    }
    return true;
  } catch (err) {
    console.error(err);
    const reason = err instanceof TypeError
      ? "The connection to the server was lost. The server may have restarted; try again."
      : err.message;
    setPredictStatus(`${modelName.toUpperCase()} prediction failed: ${reason}`, true);
    return false;
  } finally {
    clearInterval(timer);
    state.predicting = false;
    $("loading-overlay").classList.add("hidden");
    $("btn-run-predict").disabled = false;
    $("predict-btn-label").textContent = "Run Segmentation";
  }
}

// Load saved results for the models in view; never start a new prediction.
async function loadSavedResults(jumpToPeak = false) {
  if (!state.caseId) return;
  for (const m of modelsInView()) {
    if (hasResult(state.caseId, m) && !state.statsByModel[`${state.caseId}:${m}`]) {
      await runPrediction(m, jumpToPeak && m === state.model);
    }
  }
  updateStatsPanel();
  await updateViewport();
  showMissingHint();
}

// Run button: predict every model in view that has no result yet, or rerun the
// selected model when all results already exist.
async function runRequestedPredictions() {
  const missing = missingModels();
  const queue = missing.length ? missing : [state.model];
  for (const m of queue) {
    const ok = await runPrediction(m, m === state.model);
    if (!ok) return; // Keep the error message visible.
  }
  showMissingHint();
}

function bindCanvasHover(canvasId, cursorId) {
  const canvas = $(canvasId);
  canvas.addEventListener("mousemove", (e) => {
    if (!canvas._dims || !canvas._maskData) return;
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor(((e.clientX - rect.left) / rect.width) * canvas._dims.width);
    const y = Math.floor(((e.clientY - rect.top) / rect.height) * canvas._dims.height);
    if (x < 0 || y < 0 || x >= canvas._dims.width || y >= canvas._dims.height) return;
    const lbl = canvas._maskData[(y * canvas._dims.width + x) * 4];
    $(cursorId).textContent = lbl > 0 ? LABEL_NAMES[lbl] : "";
  });
  canvas.addEventListener("mouseleave", () => {
    $(cursorId).textContent = "";
  });
}

async function init() {
  const casesRes = await fetch("/api/cases");
  const { cases } = await casesRes.json();
  state.cases = cases;

  const sel = $("case-select");
  sel.innerHTML = "";
  for (const c of cases) {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = c.name;
    sel.appendChild(opt);
  }

  if (cases.length > 0) {
    state.caseId = cases[0].id;
    sel.value = state.caseId;
    await loadSavedResults(true);
  } else {
    setPredictStatus("Upload a case to begin.");
  }
}

// Event Listeners
$("case-select").addEventListener("change", async (e) => {
  state.caseId = e.target.value;
  updateStatsPanel();
  await loadSavedResults(true);
});

$("btn-run-predict").addEventListener("click", () => runRequestedPredictions());

document.querySelectorAll("[data-model]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll("[data-model]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.model = btn.dataset.model;
    await loadSavedResults(false);
  });
});

document.querySelectorAll("[data-mask-mode]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll("[data-mask-mode]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.maskMode = btn.dataset.maskMode;
    updateStatsPanel();
    await updateViewport();
  });
});

document.querySelectorAll("[data-modality]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll("[data-modality]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.modality = btn.dataset.modality;
    await updateViewport();
  });
});

document.querySelectorAll("[data-view-mode]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll("[data-view-mode]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.viewMode = btn.dataset.viewMode;
    await loadSavedResults(false);
  });
});

$("slider-slice").addEventListener("input", async (e) => {
  state.z = parseInt(e.target.value, 10);
  const entry = state.statsByModel[`${state.caseId}:${state.model}`];
  if (entry) drawSparkline(entry[state.maskMode].slice_counts);
  await updateViewport();
});

$("btn-prev-slice").addEventListener("click", () => {
  state.z = Math.max(0, state.z - 1);
  updateViewport();
});
$("btn-next-slice").addEventListener("click", () => {
  state.z = Math.min(state.depth - 1, state.z + 1);
  updateViewport();
});
$("btn-peak-slice").addEventListener("click", () => {
  const entry = state.statsByModel[`${state.caseId}:${state.model}`];
  if (entry?.[state.maskMode]?.peak_slice != null) {
    state.z = entry[state.maskMode].peak_slice;
    drawSparkline(entry[state.maskMode].slice_counts);
    updateViewport();
  }
});

$("slider-opacity").addEventListener("input", (e) => {
  state.opacity = parseInt(e.target.value, 10) / 100;
  $("val-opacity").textContent = `${e.target.value}%`;
  updateViewport();
});

document.querySelectorAll(".legend-item[data-label]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const lbl = parseInt(btn.dataset.label, 10);
    state.showLabels[lbl] = !state.showLabels[lbl];
    btn.classList.toggle("active", state.showLabels[lbl]);
    updateViewport();
  });
});

// Keyboard shortcuts
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
    e.preventDefault();
    state.z = Math.max(0, state.z - 1);
    updateViewport();
  } else if (e.key === "ArrowRight" || e.key === "ArrowUp") {
    e.preventDefault();
    state.z = Math.min(state.depth - 1, state.z + 1);
    updateViewport();
  } else if (e.code === "Space") {
    e.preventDefault();
    const next = state.maskMode === "filtered" ? "raw" : "filtered";
    document.querySelector(`[data-mask-mode="${next}"]`)?.click();
  } else if (e.key.toLowerCase() === "m") {
    const next = state.model === "2.5d" ? "2d" : "2.5d";
    document.querySelector(`[data-model="${next}"]`)?.click();
  }
});

// Modals
$("btn-benchmarks").addEventListener("click", () => $("modal-benchmarks").classList.remove("hidden"));
$("btn-upload").addEventListener("click", () => $("modal-upload").classList.remove("hidden"));
document.querySelectorAll(".close-modal").forEach((btn) => {
  btn.addEventListener("click", () => $(btn.dataset.close).classList.add("hidden"));
});

$("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("upload-error").classList.add("hidden");
  const formData = new FormData(e.target);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Upload failed" }));
      throw new Error(err.detail || "Upload failed");
    }
    const { case_id } = await res.json();
    $("modal-upload").classList.add("hidden");
    e.target.reset();
    const opt = document.createElement("option");
    opt.value = case_id;
    opt.textContent = case_id;
    $("case-select").appendChild(opt);
    $("case-select").value = case_id;
    state.cases.push({ id: case_id, name: case_id, source: "uploaded", has_25d: false, has_2d: false });
    state.caseId = case_id;
    updateStatsPanel();
    await updateViewport();
    showMissingHint();
  } catch (err) {
    $("upload-error").textContent = err.message;
    $("upload-error").classList.remove("hidden");
  }
});

bindCanvasHover("canvas-a", "hud-cursor-a");
bindCanvasHover("canvas-b", "hud-cursor-b");
init();
