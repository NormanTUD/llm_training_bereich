const S = {
  status: null,
  config: null,
  spaces: [],
  dataset: null,
  training: null,
  overview: null,
  draftConfig: null,
  hpErrors: [],
  checkpoints: [],
  modelSummary: null,
  modelSummaryTimer: null,
  modelSummaryLoading: false,
  liveLoadedBuild: null,
  liveReady: false,
  lastModelStep: null,
  space: null,
  points: null,
  rawPoints: null,
  genBackground: null,
  generation: null,
  lastGenBody: null,
  autoScoreBuild: null,
  selectedToken: null,
  selectedGen: null,
  selection: {
    space: "residual",
    layer: 1,
    mode: "full",
    n_bins: 4,
    sample: 5000,
    colorBy: "split",
    showVoronoi: true,
    showDensity: true,
    view3d: false,
  },
  rot3d: { rx: -0.35, ry: 0.55 },
  loadedReady: false,
  loadingReady: false,
  configDirty: false,
  configFingerprint: null,
  pollBusy: false,
  spaceReq: 0,
  rawReq: 0,
  step: 0,
  playing: false,
  playTimer: null,
  lastTab: "home",
  voronoiLayers: [],
  voronoiLayerData: null,
  voronoiSpace: "residual",
  voronoiSelectedLayer: null,
  voronoiK: 64,
  voronoiSample: 6000,
  voronoiColor: "coarse",
  voronoiShowCells: true,
  voronoiShowTokens: true,
  voronoiReq: 0,
  voronoiLoading: false,
  voronoiSource: null,
  voronoiKInitialized: false,
  clusterApplyTimer: null,
  rawTimer: null,
  voroKTimer: null,
  layerPca: null,
  layerPcaLoading: false,
  layerPcaSpace: "",
  layerPcaSample: 1200,
  layerPcaK: 64,
  layerPcaToken: null,
  layerPcaColor: "coarse",
  layerPcaShowVoronoi: true,
  layerPcaShowTokens: false,
  layerPcaShowGen: true,
  layerPcaReq: 0,
  universe: null,
  universeLoading: false,
  universeReq: 0,
  universeK: 64,
  universeSpace: "residual",
  universeShowBubbles: true,
  universeShowPaths: true,
  universeShowLabels: true,
  universeRot: { rx: -0.28, ry: 0.62, zoom: 1 },
  qaLoaded: false,
  qaData: null,
  autosaveInfo: null,
  autosavePrompted: false,
  gpuSmiLoading: false,
  gpuHistory: [],
  gpuHistoryStart: null,
  lastGpu: null,
  runs: [],
  nextStepAction: null,
  networkInfo: null,
};

const $ = (id) => document.getElementById(id);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const STAGE_LABELS = {
  data: "Daten",
  tokenizer: "Tokenizer",
  training: "Training",
  activations: "Aktivierungen",
  stats: "Statistik / PCA / kNN",
  clusters: "Cluster",
  metrics: "Metriken",
  voronoi: "Voronoi",
  ready: "Bereit",
};

function clamp(v, a, b) {
  return Math.max(a, Math.min(b, v));
}

function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "-∞";
  const a = Math.abs(v);
  if (a >= 10000) return Math.round(v).toLocaleString("de-DE");
  if (a >= 100) return v.toFixed(1);
  if (a >= 10) return v.toFixed(2);
  return v.toFixed(digits);
}

function texNum(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "?";
  return fmtNum(v, digits);
}

function fmtPct(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return `${(100 * v).toFixed(digits)}%`;
}

function fmtProb(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (v === 0) return "0";
  if (Math.abs(v) < 0.001) return Number(v).toExponential(2);
  return fmtNum(v, 4);
}

function fmtDuration(seconds) {
  seconds = Math.max(0, Number(seconds) || 0);
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  if (m < 60) return `${m}m ${s}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

function fmtBytes(n) {
  n = Number(n) || 0;
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i++;
  }
  return `${n.toFixed(1)} ${units[i]}`;
}

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function shortSpec(key) {
  const [space, layer] = key.split(":L");
  const map = { residual: "res", attention: "attn", mlp: "mlp", logits: "logit" };
  return `${map[space] || space}:${layer}`;
}

function debounce(fn, ms) {
  let t = null;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

function renderMath(root = document) {
  if (!window.temml) return;
  $$(".math[data-tex]", root).forEach((el) => {
    if (el.dataset.rendered === "1") return;
    const tex = el.getAttribute("data-tex") || "";
    el.innerHTML = "";
    try {
      temml.render(tex, el, { throwOnError: false, displayMode: el.classList.contains("block") });
      el.dataset.rendered = "1";
    } catch (err) {
      el.textContent = tex;
    }
  });
}

function mathBlock(tex) {
  const div = document.createElement("div");
  div.className = "math block";
  try {
    if (window.temml) temml.render(tex, div, { throwOnError: false, displayMode: true });
    else div.textContent = tex;
  } catch (err) {
    div.textContent = tex;
  }
  return div;
}

function toast(message, kind = "info") {
  const el = document.createElement("div");
  el.className = "tooltip";
  el.style.left = "50%";
  el.style.top = "86px";
  el.style.transform = "translateX(-50%)";
  el.style.borderColor = kind === "error" ? "var(--danger)" : "var(--line-2)";
  el.textContent = message;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

function getAuthToken() {
  try {
    const urlToken = new URLSearchParams(window.location.search).get("token");
    if (urlToken) {
      localStorage.setItem("zara_auth_token", urlToken);
      return urlToken;
    }
    return localStorage.getItem("zara_auth_token") || "";
  } catch (err) {
    return "";
  }
}

async function api(path, opts = {}) {
  const { _authRetried, ...fetchOpts } = opts;
  const token = getAuthToken();
  const headers = { "Content-Type": "application/json", ...(fetchOpts.headers || {}) };
  if (token) headers["X-Auth-Token"] = token;
  const res = await fetch(path, { ...fetchOpts, headers });
  if (res.status === 401 && !_authRetried) {
    const entered = window.prompt("API-Token eingeben:");
    if (entered) {
      try { localStorage.setItem("zara_auth_token", entered.trim()); } catch (e) {}
      return api(path, { ...opts, _authRetried: true });
    }
  }
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch (err) {
    throw new Error(text || `HTTP ${res.status}`);
  }
  if (!res.ok) {
    const err = new Error(data?.error || text || `HTTP ${res.status}`);
    err.status = res.status;
    err.readiness = data?.readiness || null;
    throw err;
  }
  return data;
}

function clickTab(tab) {
  const btn = document.querySelector(`#tabs button[data-tab="${tab}"]`);
  if (btn) btn.click();
}

function initTabs() {
  $$("#tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      S.lastTab = tab;
      $$("#tabs button").forEach((b) => b.classList.toggle("active", b === btn));
      $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
      renderMath($(`tab-${tab}`));
      if (window.scrollY > 0) window.scrollTo({ top: 0, behavior: "smooth" });
      if (tab === "qa") {
        loadQaInfo();
        loadQaBrowser();
      }
      if (tab === "home") {
        loadQaInfo();
        if (S.status) renderHomeStatus(S.status);
      }
      if (tab === "space" && S.points) renderSpaceCharts();
      if (tab === "voronoi") {
        if (S.voronoiLayerData) renderVoronoi();
        else loadVoronoiLayers();
      }
      if (tab === "generator") {
        if (S.generation) {
          renderGenerationCharts();
          renderGenVoronoi();
        }
        if (!S.universe) loadUniverse();
      }
      if (tab === "training") {
        if (S.training) renderTraining();
        else if (S.status) renderTrainingLive(S.status);
        loadRuns();
      }
      if (tab === "model") {
        if (S.modelSummary) renderModelSummary(S.modelSummary);
        loadModelSummary(S.configDirty);
      }
      if (tab === "layerpca") {
        if (S.layerPca) renderLayerPca();
        else loadLayerPca();
      }
      if (tab === "pipeline" && S.status) renderLiveTraining(S.status);
      if (tab === "data" && S.dataset) renderDataset();
    });
  });
}

function initControls() {
  $("btnTrain").addEventListener("click", () => applyDraftAndStart("train"));
  $("btnLoad").addEventListener("click", () => startAction("load"));
  $("btnRetrain").addEventListener("click", () => applyDraftAndStart("retrain"));
  $("btnRefreshData").addEventListener("click", () => applyDraftAndStart("refresh"));
  $("btnStop").addEventListener("click", stopRun);
  $("btnExplainer").addEventListener("click", () => window.open("/explainer", "_blank"));
  $("btnLiveSample").addEventListener("click", () => triggerLiveBuild(false));
  $("btnLiveFull").addEventListener("click", () => triggerLiveBuild(true));
  $("btnSaveCheckpoint").addEventListener("click", saveCheckpoint);
  $("btnModelSummary").addEventListener("click", () => loadModelSummary(S.configDirty));
  if ($("btnGotoLpca")) $("btnGotoLpca").addEventListener("click", () => clickTab("layerpca"));
  if ($("btnGotoVoronoi")) $("btnGotoVoronoi").addEventListener("click", () => clickTab("voronoi"));

  if ($("lpcaSpaceSelect")) $("lpcaSpaceSelect").addEventListener("change", () => {
    S.layerPcaSpace = $("lpcaSpaceSelect").value;
    loadLayerPca();
  });
  if ($("lpcaSampleSelect")) $("lpcaSampleSelect").addEventListener("change", () => {
    S.layerPcaSample = Number($("lpcaSampleSelect").value) || 1200;
    loadLayerPca();
  });
  if ($("lpcaKInput")) {
    let t = null;
    $("lpcaKInput").addEventListener("input", () => {
      clearTimeout(t);
      t = setTimeout(() => {
        S.layerPcaK = Number($("lpcaKInput").value) || 64;
        loadLayerPca();
      }, 500);
    });
  }
  if ($("lpcaColorSelect")) $("lpcaColorSelect").addEventListener("change", () => {
    S.layerPcaColor = $("lpcaColorSelect").value;
    if (S.layerPca) renderLayerPcaCharts();
  });
  if ($("lpcaTokenInput")) {
    let t = null;
    $("lpcaTokenInput").addEventListener("input", () => {
      clearTimeout(t);
      t = setTimeout(() => {
        const raw = $("lpcaTokenInput").value.trim();
        S.layerPcaToken = raw === "" ? null : Math.max(0, Number(raw));
        loadLayerPca();
      }, 350);
    });
  }
  if ($("lpcaShowVoronoi")) $("lpcaShowVoronoi").addEventListener("change", () => {
    S.layerPcaShowVoronoi = $("lpcaShowVoronoi").checked;
    if (S.layerPca) renderLayerPcaCharts();
  });
  if ($("lpcaShowTokens")) $("lpcaShowTokens").addEventListener("change", () => {
    S.layerPcaShowTokens = $("lpcaShowTokens").checked;
    if (S.layerPca) renderLayerPcaCharts();
  });
  if ($("lpcaShowGen")) $("lpcaShowGen").addEventListener("change", () => {
    S.layerPcaShowGen = $("lpcaShowGen").checked;
    if (S.layerPca) renderLayerPcaCharts();
  });
  if ($("btnLpcaReload")) $("btnLpcaReload").addEventListener("click", loadLayerPca);
  $("btnValidateConfig").addEventListener("click", validateConfigForm);
  $("btnApplyConfig").addEventListener("click", saveConfigForm);
  $("btnSaveConfig").addEventListener("click", () => saveConfig("clusters"));
  $("btnRetrainConfig").addEventListener("click", () => saveConfig("retrain"));
  $("configEditor").addEventListener("input", () => {
    S.configDirty = true;
    $("configError").classList.add("hidden");
  });

  $("spaceSelect").addEventListener("change", () => {
    populateLayers();
    onSelectionChange();
  });
  $("layerSelect").addEventListener("change", onSelectionChange);
  $("clusterMode").addEventListener("change", () => {
    const mode = $("clusterMode").value;
    const cl = S.config?.clustering || {};
    if (mode === "kmeans") $("nBinsInput").value = cl.kmeans_clusters || 64;
    else if (mode === "pq") $("nBinsInput").value = cl.pq_codebook_size || 16;
    else $("nBinsInput").value = cl.n_bins || 4;
    updateSelectionFromControls();
    scheduleClusterApply();
  });
  $("nBinsInput").addEventListener("input", () => {
    updateSelectionFromControls();
    scheduleClusterApply();
  });
  $("sampleSize").addEventListener("change", () => {
    updateSelectionFromControls();
    loadSpace();
  });
  $("colorBy").addEventListener("change", () => {
    updateSelectionFromControls();
    if (S.points) renderSpaceCharts();
  });
  $("showVoronoi").addEventListener("change", () => {
    updateSelectionFromControls();
    if (S.points) renderSpaceCharts();
  });
  $("showDensity").addEventListener("change", () => {
    updateSelectionFromControls();
    if (S.points) renderSpaceCharts();
  });
  $("view3d").addEventListener("change", () => {
    updateSelectionFromControls();
    if (S.points) renderSpaceCharts();
  });
  $("btnApplyClusters").addEventListener("click", applyClusterControls);
  $("btnReloadSpace").addEventListener("click", loadSpace);
  $("btnRawPoints").addEventListener("click", loadRawPoints);
  ["rawDimX", "rawDimY"].forEach((id) => {
    $(id).addEventListener("input", () => {
      clearTimeout(S.rawTimer);
      S.rawTimer = setTimeout(loadRawPoints, 250);
    });
  });
  $("voroSpaceSelect").addEventListener("change", () => {
    S.voronoiSpace = $("voroSpaceSelect").value || "residual";
    const layers = S.voronoiLayers
      .filter((x) => (x.space || "residual") === S.voronoiSpace)
      .map((x) => Number(x.layer));
    S.voronoiSelectedLayer = layers.includes(1) ? 1 : layers[0] ?? null;
    populateVoroSpacesAndLayers();
    loadVoronoiLayer();
  });
  $("voroLayerSelect").addEventListener("change", () => {
    S.voronoiSelectedLayer = Number($("voroLayerSelect").value);
    loadVoronoiLayer();
  });
  $("voroKInput").addEventListener("input", () => {
    clearTimeout(S.voroKTimer);
    S.voroKTimer = setTimeout(() => {
      S.voronoiK = Number($("voroKInput").value) || 64;
      loadVoronoiLayers();
    }, 500);
  });
  $("voroSampleSelect").addEventListener("change", () => {
    S.voronoiSample = Number($("voroSampleSelect").value) || 6000;
    loadVoronoiLayer();
  });
  $("voroColorSelect").addEventListener("change", () => {
    S.voronoiColor = $("voroColorSelect").value;
    renderVoronoiCharts();
  });
  $("voroShowCells").addEventListener("change", () => {
    S.voronoiShowCells = $("voroShowCells").checked;
    renderVoronoiCharts();
  });
  if ($("voroShowTokens")) $("voroShowTokens").addEventListener("change", () => {
    S.voronoiShowTokens = $("voroShowTokens").checked;
    renderVoronoiCharts();
  });
  $("btnRawTop").addEventListener("click", () => {
    const std = S.space?.dim_stats?.std;
    if (!std) return;
    const idx = std.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
    $("rawDimX").value = idx[0]?.[1] ?? 0;
    $("rawDimY").value = idx[1]?.[1] ?? 1;
    loadRawPoints();
  });

  $("btnGenerate").addEventListener("click", () => runGeneration(false));
  if ($("btnAsk")) $("btnAsk").addEventListener("click", () => runAsk());
  if ($("btnHomePretrain")) $("btnHomePretrain").addEventListener("click", () => applyDraftAndStart("pretrain"));
  if ($("btnHomePosttrain")) $("btnHomePosttrain").addEventListener("click", () => applyDraftAndStart("posttrain"));
  if ($("btnHomeLoad")) $("btnHomeLoad").addEventListener("click", () => startAction("load"));
  if ($("btnHomeStop")) $("btnHomeStop").addEventListener("click", stopRun);
  if ($("btnHomeQa")) $("btnHomeQa").addEventListener("click", () => clickTab("qa"));
  if ($("btnHomeOpenQa")) $("btnHomeOpenQa").addEventListener("click", () => clickTab("qa"));
  if ($("btnHomeAsk")) $("btnHomeAsk").addEventListener("click", () => runHomeAsk());
  if ($("btnHomeAnalyze")) $("btnHomeAnalyze").addEventListener("click", startFullAnalysis);
  if ($("btnAnalyzeFull")) $("btnAnalyzeFull").addEventListener("click", startFullAnalysis);
  if ($("btnAutosaveResume")) $("btnAutosaveResume").addEventListener("click", () => handleAutosave("resume"));
  if ($("btnAutosaveLoad")) $("btnAutosaveLoad").addEventListener("click", () => handleAutosave("load"));
  if ($("btnAutosaveDiscard")) $("btnAutosaveDiscard").addEventListener("click", () => handleAutosave("discard"));
  if ($("btnAutosaveClose")) $("btnAutosaveClose").addEventListener("click", hideAutosaveModal);
  $$(".nav-tile[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => clickTab(btn.dataset.goto));
  });
  if ($("btnFlowData")) $("btnFlowData").addEventListener("click", () => clickTab("data"));
  if ($("btnFlowPretrain")) $("btnFlowPretrain").addEventListener("click", () => applyDraftAndStart("pretrain"));
  if ($("btnFlowPosttrain")) $("btnFlowPosttrain").addEventListener("click", () => applyDraftAndStart("posttrain"));
  if ($("btnFlowAnalyze")) $("btnFlowAnalyze").addEventListener("click", startFullAnalysis);
  if ($("btnFlowQa")) $("btnFlowQa").addEventListener("click", () => clickTab("qa"));
  if ($("btnRunsReload")) $("btnRunsReload").addEventListener("click", loadRuns);
  if ($("btnCompareRuns")) $("btnCompareRuns").addEventListener("click", renderRunComparison);
  if ($("btnToggleSidebar")) $("btnToggleSidebar").addEventListener("click", () => {
    const shell = document.querySelector(".app-shell");
    if (!shell) return;
    const collapsed = shell.classList.toggle("sidebar-collapsed");
    try { localStorage.setItem("zara_sidebar", collapsed ? "0" : "1"); } catch (e) {}
    setTimeout(() => window.dispatchEvent(new Event("resize")), 120);
  });
  if ($("btnQaSearch")) $("btnQaSearch").addEventListener("click", () => loadQaBrowser(true));
  if ($("btnQaReset")) $("btnQaReset").addEventListener("click", () => {
    if ($("qaSearchInput")) $("qaSearchInput").value = "";
    if ($("qaKindSelect")) $("qaKindSelect").value = "";
    if ($("qaStyleSelect")) $("qaStyleSelect").value = "";
    loadQaBrowser(true);
  });
  if ($("qaSearchInput")) $("qaSearchInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadQaBrowser(true);
  });
  ["qaKindSelect", "qaStyleSelect"].forEach((id) => {
    if ($(id)) $(id).addEventListener("change", () => loadQaBrowser(true));
  });
  if ($("btnApplyPreset")) $("btnApplyPreset").addEventListener("click", applyConfigPreset);
  if ($("btnExportConfig")) $("btnExportConfig").addEventListener("click", exportConfig);
  if ($("importConfigFile")) $("importConfigFile").addEventListener("change", importConfig);
  if ($("btnNextStep")) $("btnNextStep").addEventListener("click", () => {
    if (typeof S.nextStepAction === "function") S.nextStepAction();
  });
  if ($("btnHomeResumePretrain")) $("btnHomeResumePretrain").addEventListener("click", () => resumeStageFromButton("pretrain"));
  if ($("btnHomeResumePosttrain")) $("btnHomeResumePosttrain").addEventListener("click", () => resumeStageFromButton("posttrain"));
  if ($("btnResumeLast")) $("btnResumeLast").addEventListener("click", resumeLatestTraining);
  if ($("btnWarmStart")) $("btnWarmStart").addEventListener("click", () => applyDraftAndStart("warmstart"));
  if ($("btnRunExport")) $("btnRunExport").addEventListener("click", exportRunZip);
  if ($("importRunFile")) $("importRunFile").addEventListener("change", importRunZip);
  if ($("btnUniverseBuild")) $("btnUniverseBuild").addEventListener("click", () => buildUniverse(true));
  if ($("btnUniverseReload")) $("btnUniverseReload").addEventListener("click", () => loadUniverse());
  ["universeBubbles", "universePaths", "universeLabels"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("change", () => {
      S.universeShowBubbles = $("universeBubbles")?.checked ?? true;
      S.universeShowPaths = $("universePaths")?.checked ?? true;
      S.universeShowLabels = $("universeLabels")?.checked ?? true;
      if (S.universe) renderUniverseCharts();
    });
  });
  if ($("universeSpace")) $("universeSpace").addEventListener("change", () => {
    S.universeSpace = $("universeSpace").value || "residual";
    if (S.universe) renderUniverseCharts();
  });
  $("genStepSlider").addEventListener("input", () => {
    S.step = Number($("genStepSlider").value);
    stopPlay();
    renderGeneration();
  });
  $("btnPlay").addEventListener("click", togglePlay);

  window.addEventListener("resize", debounce(() => {
    if (S.lastTab === "space" && S.points) renderSpaceCharts();
    if (S.lastTab === "generator" && S.generation) renderGenerationCharts();
    if (S.lastTab === "training" && S.training) renderTraining();
    if (S.lastTab === "layerpca" && S.layerPca) renderLayerPcaCharts();
    if (S.lastTab === "generator" && S.universe) renderUniverseCharts();
    if (S.lastTab === "home") renderGpuHistoryChart();
  }, 140));
}


function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function getPath(obj, path) {
  return path.split(".").reduce((cur, key) => (cur == null ? undefined : cur[key]), obj);
}

function setPath(obj, path, value) {
  const parts = path.split(".");
  let cur = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    if (cur[parts[i]] == null || typeof cur[parts[i]] !== "object") cur[parts[i]] = {};
    cur = cur[parts[i]];
  }
  cur[parts[parts.length - 1]] = value;
}

function divisorsOf(n) {
  n = Math.max(1, Math.round(Number(n) || 1));
  const out = [];
  for (let i = 1; i <= n; i++) {
    if (n % i === 0) out.push(i);
  }
  return out;
}

const HP_SCHEMA = [
  {
    section: "Daten",
    fields: [
      { path: "data.val_fraction", label: "Val-Anteil", type: "float", min: 0, max: 0.95, step: 0.01, help: "0.08 = 8% Holdout" },
      { path: "data.split_mode", label: "Split-Modus", type: "select", options: ["contiguous", "random", "none"] },
      { path: "data.max_chars", label: "Max. Zeichen (0=alle)", type: "int", min: 0, step: 1000 },
      { path: "data.qa_count", label: "QA-Anzahl", type: "int", min: 10 },
      { path: "data.min_paragraph_chars", label: "Min. Paragraph-Zeichen", type: "int", min: 1 },
      { path: "data.spotlight_text", label: "Spotlight-Satz", type: "text", help: "wird beim Training wiederholt" },
      { path: "data.spotlight_repeats", label: "Spotlight-Wiederholungen", type: "int", min: 0 },
      { path: "data.use_training_context", label: "Trainingskontext automatisch", type: "bool", help: "Kontext für exakte Trainingsphrasen aus dem Buch" },
      { path: "data.min_context_chars", label: "Min. Kontextzeichen", type: "int", min: 1 },
      { path: "data.min_context_tokens", label: "Min. Kontext-Tokens", type: "int", min: 1 },
      { path: "data.seed", label: "Data-Seed", type: "int", min: 0 },
    ],
  },
  {
    section: "Tokenizer",
    fields: [
      { path: "tokenizer.vocab_size", label: "BPE-Vokabular", type: "int", min: 128, step: 128 },
      { path: "tokenizer.min_frequency", label: "Min. Frequenz", type: "int", min: 1 },
    ],
  },
  {
    section: "Modell",
    fields: [
      { path: "model.context_length", label: "Kontextlänge", type: "int", min: 8 },
      { path: "model.n_layers", label: "Layer", type: "int", min: 1, max: 64 },
      { path: "model.d_model", label: "d_model (Dims)", type: "int", min: 8, step: 8, help: "Breite des Residualstreams" },
      { path: "model.n_heads", label: "Heads", type: "divisors", help: "muss d_model teilen" },
      { path: "model.d_ff", label: "d_ff (MLP)", type: "int", min: 8, step: 8, help: "mindestens d_model" },
      { path: "model.dropout", label: "Dropout", type: "float", min: 0, max: 0.95, step: 0.01 },
      { path: "model.label_smoothing", label: "Label Smoothing", type: "float", min: 0, max: 0.49, step: 0.01 },
      { path: "model.tie_weights", label: "Weight Tying", type: "bool" },
      { path: "model.init_std", label: "Init-Std", type: "float", min: 0.0001, step: 0.001 },
    ],
  },
  {
    section: "Training",
    fields: [
      { path: "train.device", label: "Device", type: "select", options: ["auto", "cpu", "cuda", "mps"] },
      { path: "train.batch_size", label: "Batchsize (Fallback/fix)", type: "int", min: 1 },
      { path: "train.auto_batch_size", label: "Batch auto aus RAM", type: "bool", help: "setzt Batchsize automatisch aus RAM-Budget" },
      { path: "train.batch_ram_fraction", label: "RAM-Anteil (0.7 = 70%)", type: "float", min: 0.05, max: 0.95, step: 0.05, help: "max. Anteil des physischen RAMs; Swap wird abgezogen" },
      { path: "train.gpu_memory_fraction", label: "GPU-VRAM-Anteil (0.8 = 80%)", type: "float", min: 0.1, max: 0.95, step: 0.05, help: "Zielauslastung des freien GPU-Speichers" },
      { path: "train.auto_steps_from_batch", label: "Schritte aus Batch/Eppchen", type: "bool", help: "begrenzt max_steps automatisch auf Ziel-Epochen" },
      { path: "train.target_epochs_pretrain", label: "Ziel-Epochen Pre", type: "float", min: 1, step: 1 },
      { path: "train.target_epochs_posttrain", label: "Ziel-Epochen Post", type: "float", min: 1, step: 1 },
      { path: "train.min_steps_pretrain", label: "Min. Pre-Steps", type: "int", min: 1, help: "Batch wird begrenzt, damit genug Optimizer-Updates möglich sind" },
      { path: "train.min_steps_posttrain", label: "Min. Post-Steps", type: "int", min: 1 },
      { path: "train.batch_size_max", label: "Max. Batch (auto)", type: "int", min: 1, help: "Obergrenze für die Auto-Batch-Größe" },
      { path: "train.max_steps", label: "Max. Steps", type: "int", min: 1 },
      { path: "train.eval_interval", label: "Eval-Intervall", type: "int", min: 1, help: "Checkpoint-Intervall" },
      { path: "train.eval_batches", label: "Eval-Batches", type: "int", min: 1 },
      { path: "train.learning_rate", label: "Learning Rate (Start)", type: "float", min: 0.000001, step: 0.00001 },
      { path: "train.adaptive_lr", label: "Adaptive LR (Loss-Slope)", type: "bool", help: "reduziert LR, wenn der Loss stagniert (Ableitung)" },
      { path: "train.lr_min_factor", label: "LR Min-Faktor", type: "float", min: 0.001, max: 1, step: 0.01 },
      { path: "train.lr_decay", label: "LR Decay", type: "float", min: 0.05, max: 0.99, step: 0.05 },
      { path: "train.lr_patience", label: "LR Stagnation-Steps", type: "int", min: 1 },
      { path: "train.lr_stagnation_threshold", label: "Slope-Schwelle (rel.)", type: "float", min: 0.000001, step: 0.0001 },
      { path: "train.lr_ema_alpha", label: "Slope-EMA Alpha", type: "float", min: 0.001, max: 1, step: 0.01 },
      { path: "train.val_lr_patience", label: "Val-LR Patience", type: "int", min: 1, help: "Eval-Runden mit stagnierendem Val-Loss bis LR sinkt" },
      { path: "train.val_lr_stagnation_threshold", label: "Val-Slope-Schwelle", type: "float", min: 0.000001, step: 0.0001 },
      { path: "train.weight_decay", label: "Weight Decay", type: "float", min: 0, step: 0.001 },
      { path: "train.warmup_steps", label: "Warmup", type: "int", min: 0 },
      { path: "train.grad_clip", label: "Grad Clip", type: "float", min: 0, step: 0.1 },
      { path: "train.epoch_sampler", label: "Epoch-Sampler", type: "bool", help: "jedes Trainingsfenster pro Epoche genau einmal" },
      { path: "train.patience", label: "Patience (0=aus)", type: "int", min: 0 },
      { path: "train.convergence_stop", label: "Konvergenz-Stopp", type: "bool", help: "trainiert bis keine signifikante Verbesserung mehr kommt" },
      { path: "train.convergence_patience", label: "Konvergenz-Patience", type: "int", min: 1, help: "Evals ohne signifikante Verbesserung" },
      { path: "train.min_improvement_abs", label: "Val min. Verbesserung (abs)", type: "float", min: 0, step: 0.001 },
      { path: "train.min_improvement_rel", label: "Val min. Verbesserung (rel)", type: "float", min: 0, step: 0.001 },
      { path: "train.min_train_improvement_abs", label: "Train min. Verbesserung (abs)", type: "float", min: 0, step: 0.001 },
      { path: "train.min_train_improvement_rel", label: "Train min. Verbesserung (rel)", type: "float", min: 0, step: 0.001 },
      { path: "train.min_train_loss_slope", label: "Train-Slope-Schwelle", type: "float", min: 0, step: 0.00001, help: "Training läuft weiter, solange der geglättete Loss-Slope negativer ist" },
      { path: "train.extend_steps_chunk", label: "Steps verlängern um", type: "int", min: 1 }, 
      { path: "train.checkpoint_selection", label: "Aktives Checkpoint", type: "select", options: ["last", "best"] },
      { path: "train.autosave", label: "Autosave (weiter trainieren)", type: "bool", help: "speichert Modell, Optimizer, RNG und Loss-Kurve" },
      { path: "train.autosave_interval", label: "Autosave-Intervall", type: "int", min: 1, help: "Steps zwischen Autosaves" },
      { path: "train.autosave_keep", label: "Autosave-Versionen behalten", type: "int", min: 1 },
      { path: "train.qa_val_fraction", label: "QA-Val-Anteil", type: "float", min: 0, max: 0.5, step: 0.01 },
      { path: "train.qa_test_fraction", label: "QA-Test-Anteil", type: "float", min: 0, max: 0.5, step: 0.01, help: "separater Paragraph-disjunkter Test-Split" },
      { path: "train.qa_curriculum", label: "QA-Kurriculum", type: "bool", help: "erste Epoche mit kurzen Fragen beginnen" },
      { path: "train.num_threads", label: "CPU-Threads", type: "int", min: 1 },
      { path: "train.log_interval", label: "Log-Intervall", type: "int", min: 1 },
      { path: "train.seed", label: "Train-Seed", type: "int", min: 0 },
    ],
  },
  {
    section: "Aktivierungen",
    fields: [
      { path: "activations.overlap", label: "Fenster-Overlap", type: "float", min: 0, max: 0.95, step: 0.05 },
      { path: "activations.mlp_mode", label: "MLP-Modus", type: "select", options: ["hidden", "out"] },
      { path: "activations.storage_dtype", label: "Storage", type: "select", options: ["float16", "float32"] },
      { path: "activations.knn_k", label: "kNN k", type: "int", min: 1 },
      { path: "activations.knn_ref_size", label: "kNN Referenz", type: "int", min: 32 },
      { path: "activations.knn_calib_size", label: "kNN Kalibrierung", type: "int", min: 16 },
      { path: "activations.metric_sample", label: "Metrik-Stichprobe", type: "int", min: 64 },
      { path: "activations.stats_sample", label: "Stats-Stichprobe", type: "int", min: 64 },
      { path: "activations.pca_store_dims", label: "PCA-Dims", type: "int", min: 2 },
      { path: "activations.pca_fit_sample", label: "PCA-Fit-Stichprobe", type: "int", min: 64 },
      { path: "activations.exclude_special", label: "Special Tokens ausschließen", type: "bool" },
      { path: "activations.seed", label: "Activation-Seed", type: "int", min: 0 },
    ],
  },
  {
    section: "Clustering",
    fields: [
      { path: "clustering.grid_mode", label: "Grid-Modus", type: "select", options: ["full", "pca", "pq", "kmeans"] },
      { path: "clustering.n_bins", label: "n_bins", type: "int", min: 2 },
      { path: "clustering.pca_grid_dims", label: "PCA-Grid-Dims", type: "int", min: 2 },
      { path: "clustering.pq_blocks", label: "PQ-Blöcke", type: "int", min: 1 },
      { path: "clustering.pq_codebook_size", label: "PQ-Codebook", type: "int", min: 2 },
      { path: "clustering.kmeans_clusters", label: "k-Means k", type: "int", min: 2 },
      { path: "clustering.kmeans_dims", label: "k-Means Dims", type: "int", min: 0 },
      { path: "clustering.kmeans_iterations", label: "k-Means Iterationen", type: "int", min: 1 },
      { path: "clustering.kmeans_sample", label: "k-Means Stichprobe", type: "int", min: 64 },
      { path: "clustering.bin_low_q", label: "Bin q_low (%)", type: "float", min: 0, max: 100, step: 0.1 },
      { path: "clustering.bin_high_q", label: "Bin q_high (%)", type: "float", min: 0, max: 100, step: 0.1 },
      { path: "clustering.sweep_sample", label: "Sweep-Stichprobe", type: "int", min: 64 },
      { path: "clustering.viz_bins", label: "Viz-Bins", type: "int", min: 2 },
      { path: "clustering.viz_dims", label: "Viz-Dims", type: "select", options: [2, 3] },
      { path: "clustering.sweep_n_bins", label: "Sweep n_bins", type: "list", help: "Komma-getrennt, z.B. 2,4,8,16,32" },
      { path: "clustering.seed", label: "Cluster-Seed", type: "int", min: 0 },
    ],
  },
  {
    section: "Metriken",
    fields: [
      { path: "metrics.weights.coverage", label: "Gewicht Coverage", type: "float", min: 0, step: 0.05 },
      { path: "metrics.weights.cell", label: "Gewicht Zell-Distanz", type: "float", min: 0, step: 0.05 },
      { path: "metrics.weights.knn", label: "Gewicht kNN", type: "float", min: 0, step: 0.05 },
      { path: "metrics.weights.global", label: "Gewicht global", type: "float", min: 0, step: 0.05 },
      { path: "metrics.weights.range", label: "Gewicht Range", type: "float", min: 0, step: 0.05 },
      { path: "metrics.aggregate", label: "Aggregation", type: "select", options: ["max", "mean", "both"] },
      { path: "metrics.cell_distance_space", label: "Zell-Distanzraum", type: "select", options: ["auto", "full", "pca"] },
      { path: "metrics.knn_distance_space", label: "kNN-Distanzraum", type: "select", options: ["auto", "full", "pca"] },
      { path: "metrics.p_cell_empty", label: "p_cell für leere Zelle", type: "float", min: 0, max: 1, step: 0.05 },
    ],
  },
  {
    section: "Voronoi (Residual)",
    fields: [
      { path: "voronoi.enabled", label: "Voronoi aktiv", type: "bool" },
      { path: "voronoi.k_per_layer", label: "k Regionen pro Layer", type: "int", min: 2, help: "grobe k-Means-Voronoi; exakte Punkt-Voronoi nutzt alle Punkte" },
      { path: "voronoi.kmeans_sample", label: "k-Means Stichprobe", type: "int", min: 64 },
      { path: "voronoi.kmeans_iterations", label: "k-Means Iterationen", type: "int", min: 1 },
      { path: "voronoi.exact_calibration_samples", label: "NN-Kalibrierung", type: "int", min: 8 },
      { path: "voronoi.exact_knn_k", label: "Seed-kNN k", type: "int", min: 1 },
      { path: "voronoi.build_full", label: "Auf allen Daten bauen", type: "bool" },
      { path: "voronoi.build_live", label: "Live bauen", type: "bool" },
      { path: "voronoi.viz_sample", label: "Viz-Stichprobe", type: "int", min: 100 },
    ],
  },
  {
    section: "Live-Feature-Space",
    fields: [
      { path: "live.enabled", label: "Live aktiv", type: "bool" },
      { path: "live.sample_tokens", label: "Live-Stichprobe", type: "int", min: 64, help: "zusammenhängendes Token-Fenster" },
      { path: "live.auto_every_checkpoint", label: "Auto alle N Checkpoints", type: "int", min: 1 },
      { path: "live.keep_builds", label: "Builds behalten", type: "int", min: 1 },
      { path: "live.include_val", label: "Val einbeziehen", type: "bool" },
    ],
  },
];

function renderHPForm() {
  const form = $("hpForm");
  if (!form) return;
  const cfg = S.draftConfig || S.config;
  if (!cfg) return;
  form.innerHTML = "";
  HP_SCHEMA.forEach((section) => {
    const sec = document.createElement("div");
    sec.className = "hp-section";
    const h = document.createElement("h3");
    h.textContent = section.section;
    sec.appendChild(h);
    const grid = document.createElement("div");
    grid.className = "hp-grid";
    section.fields.forEach((f) => {
      const wrap = document.createElement("div");
      wrap.className = "hp-field";
      wrap.dataset.path = f.path;
      const lab = document.createElement("label");
      lab.textContent = f.label;
      wrap.appendChild(lab);
      const cur = getPath(cfg, f.path);
      let input;
      if (f.type === "bool") {
        input = document.createElement("input");
        input.type = "checkbox";
        input.checked = !!cur;
      } else if (f.type === "select") {
        input = document.createElement("select");
        f.options.forEach((opt) => {
          const o = document.createElement("option");
          o.value = String(opt);
          o.textContent = String(opt);
          input.appendChild(o);
        });
        input.value = String(cur);
      } else if (f.type === "list") {
        input = document.createElement("input");
        input.type = "text";
        input.value = Array.isArray(cur) ? cur.join(",") : String(cur ?? "");
      } else if (f.type === "divisors") {
        input = document.createElement("select");
        const dm = Number(getPath(cfg, "model.d_model")) || 64;
        divisorsOf(dm).forEach((d) => {
          const o = document.createElement("option");
          o.value = String(d);
          o.textContent = String(d);
          input.appendChild(o);
        });
        if (!Array.from(input.options).some((o) => o.value === String(cur))) {
          const o = document.createElement("option");
          o.value = String(cur);
          o.textContent = String(cur);
          input.appendChild(o);
        }
        input.value = String(cur);
      } else if (f.type === "text") {
        input = document.createElement("input");
        input.type = "text";
        input.value = cur ?? "";
      } else {
        input = document.createElement("input");
        input.type = "number";
        if (f.min !== undefined) input.min = f.min;
        if (f.max !== undefined) input.max = f.max;
        if (f.step !== undefined) input.step = f.step;
        input.value = cur ?? "";
      }
      input.dataset.path = f.path;
      input.dataset.type = f.type;
      const apply = () => {
        let val;
        if (f.type === "bool") val = input.checked;
        else if (f.type === "int") val = parseInt(input.value, 10);
        else if (f.type === "float") val = parseFloat(input.value);
        else if (f.type === "select" && f.options.length && typeof f.options[0] === "number") val = Number(input.value);
        else if (f.type === "divisors") val = Number(input.value);
        else if (f.type === "list") val = input.value.split(",").map((x) => parseInt(x.trim(), 10)).filter((x) => !Number.isNaN(x));
        else val = input.value;
        if (typeof val === "number" && Number.isNaN(val)) val = 0;
        setPath(cfg, f.path, val);
        if (f.path === "model.d_model") {
          const dm = Math.max(1, Number(val) || 1);
          const heads = Number(getPath(cfg, "model.n_heads")) || 1;
          const divs = divisorsOf(dm);
          if (!divs.includes(heads)) setPath(cfg, "model.n_heads", divs[divs.length - 1] || 1);
          if (Number(getPath(cfg, "model.d_ff")) < dm) setPath(cfg, "model.d_ff", dm);
        }
        S.configDirty = true;
        updateJSONEditorFromDraft();
        S.hpErrors = validateDraft();
        showHPErrors(S.hpErrors);
        scheduleModelSummary();
        if (f.path === "model.d_model") renderHPForm();
      };
      input.addEventListener("change", apply);
      wrap.appendChild(input);
      if (f.help) {
        const help = document.createElement("span");
        help.className = "hp-help";
        help.textContent = f.help;
        wrap.appendChild(help);
      }
      grid.appendChild(wrap);
    });
    sec.appendChild(grid);
    if (section.section === "Voronoi (Residual)") {
      const checks = document.createElement("div");
      checks.className = "hp-checks";
      ["residual", "attention", "mlp", "logits"].forEach((space) => {
        const lab = document.createElement("label");
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = (cfg.voronoi.spaces || []).includes(space);
        cb.addEventListener("change", () => {
          const set = new Set(cfg.voronoi.spaces || []);
          if (cb.checked) set.add(space);
          else set.delete(space);
          cfg.voronoi.spaces = Array.from(set);
          S.configDirty = true;
          updateJSONEditorFromDraft();
          S.hpErrors = validateDraft();
          showHPErrors(S.hpErrors);
        });
        lab.appendChild(cb);
        lab.appendChild(document.createTextNode(" " + space));
        checks.appendChild(lab);
      });
      sec.appendChild(checks);
    }
    if (section.section === "Aktivierungen") {
      const checks = document.createElement("div");
      checks.className = "hp-checks";
      ["residual", "attention", "mlp", "logits"].forEach((space) => {
        const lab = document.createElement("label");
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = (cfg.activations.spaces || []).includes(space);
        cb.addEventListener("change", () => {
          const set = new Set(cfg.activations.spaces || []);
          if (cb.checked) set.add(space);
          else set.delete(space);
          cfg.activations.spaces = Array.from(set);
          S.configDirty = true;
          updateJSONEditorFromDraft();
          S.hpErrors = validateDraft();
          showHPErrors(S.hpErrors);
          scheduleModelSummary();
        });
        lab.appendChild(cb);
        lab.appendChild(document.createTextNode(" " + space));
        checks.appendChild(lab);
      });
      sec.appendChild(checks);
    }
    form.appendChild(sec);
  });
  showHPErrors(S.hpErrors || []);
}

function validateDraft() {
  const cfg = S.draftConfig || S.config;
  if (!cfg) return [];
  const errors = [];
  const req = (cond, path, message) => {
    if (!cond) errors.push({ path, message });
  };
  const num = (path) => Number(getPath(cfg, path));
  req(num("data.val_fraction") >= 0 && num("data.val_fraction") < 1, "data.val_fraction", "Val-Anteil muss in [0, 1) liegen.");
  req(num("tokenizer.vocab_size") >= 128, "tokenizer.vocab_size", "Vokabular muss >= 128 sein.");
  req(num("data.spotlight_repeats") >= 0, "data.spotlight_repeats", "Spotlight-Wiederholungen müssen >= 0 sein.");
  req(num("model.context_length") >= 8, "model.context_length", "Kontextlänge muss >= 8 sein.");
  req(num("model.n_layers") >= 1, "model.n_layers", "Mindestens 1 Layer.");
  req(num("model.d_model") >= 8, "model.d_model", "d_model muss >= 8 sein.");
  req(num("model.n_heads") >= 1, "model.n_heads", "Mindestens 1 Head.");
  req(num("model.d_model") % num("model.n_heads") === 0, "model.n_heads", "Heads müssen d_model ohne Rest teilen.");
  req(num("model.d_ff") >= num("model.d_model"), "model.d_ff", "d_ff muss >= d_model sein.");
  req(num("train.batch_size") >= 1, "train.batch_size", "Batchsize muss >= 1 sein.");
  req(num("train.batch_size_max") >= 1, "train.batch_size_max", "Max. Batch muss >= 1 sein.");
  req(num("train.batch_ram_fraction") >= 0.05 && num("train.batch_ram_fraction") <= 0.95, "train.batch_ram_fraction", "RAM-Anteil muss in [0.05, 0.95] liegen.");
  req(num("train.gpu_memory_fraction") >= 0.1 && num("train.gpu_memory_fraction") <= 0.95, "train.gpu_memory_fraction", "GPU-VRAM-Anteil muss in [0.1, 0.95] liegen.");
  req(num("train.target_epochs_pretrain") > 0, "train.target_epochs_pretrain", "Ziel-Epochen Pre muss > 0 sein.");
  req(num("train.target_epochs_posttrain") > 0, "train.target_epochs_posttrain", "Ziel-Epochen Post muss > 0 sein.");
  req(num("train.min_steps_pretrain") >= 1, "train.min_steps_pretrain", "Min. Pre-Steps muss >= 1 sein.");
  req(num("train.min_steps_posttrain") >= 1, "train.min_steps_posttrain", "Min. Post-Steps muss >= 1 sein.");
  req(num("train.max_steps") >= 1, "train.max_steps", "Max. Steps muss >= 1 sein.");
  req(num("train.eval_interval") >= 1, "train.eval_interval", "Eval-Intervall muss >= 1 sein.");
  req(num("train.eval_batches") >= 1, "train.eval_batches", "Eval-Batches muss >= 1 sein.");
  req(num("train.learning_rate") > 0, "train.learning_rate", "Learning Rate muss > 0 sein.");
  req(num("train.lr_min_factor") > 0 && num("train.lr_min_factor") <= 1, "train.lr_min_factor", "LR Min-Faktor muss in (0, 1] liegen.");
  req(num("train.lr_decay") > 0 && num("train.lr_decay") < 1, "train.lr_decay", "LR Decay muss in (0, 1) liegen.");
  req(num("train.lr_patience") >= 1, "train.lr_patience", "LR Stagnation-Steps muss >= 1 sein.");
  req(num("train.convergence_patience") >= 1, "train.convergence_patience", "Konvergenz-Patience muss >= 1 sein.");
  req(num("train.min_improvement_abs") >= 0, "train.min_improvement_abs", "Min. Verbesserung abs muss >= 0 sein.");
  req(num("train.min_improvement_rel") >= 0, "train.min_improvement_rel", "Min. Verbesserung rel muss >= 0 sein.");
  req(num("train.min_train_improvement_abs") >= 0, "train.min_train_improvement_abs", "Train min. Verbesserung abs muss >= 0 sein.");
  req(num("train.min_train_improvement_rel") >= 0, "train.min_train_improvement_rel", "Train min. Verbesserung rel muss >= 0 sein.");
  req(num("train.min_train_loss_slope") >= 0, "train.min_train_loss_slope", "Train-Slope-Schwelle muss >= 0 sein.");
  req(num("train.extend_steps_chunk") >= 1, "train.extend_steps_chunk", "Verlängerungsschritt muss >= 1 sein.");
  req(num("train.val_lr_patience") >= 1, "train.val_lr_patience", "Val-LR Patience muss >= 1 sein.");
  req(num("train.val_lr_stagnation_threshold") >= 0, "train.val_lr_stagnation_threshold", "Val-Slope-Schwelle muss >= 0 sein.");
  req(num("train.lr_stagnation_threshold") >= 0, "train.lr_stagnation_threshold", "Slope-Schwelle muss >= 0 sein.");
  req(num("train.lr_ema_alpha") > 0 && num("train.lr_ema_alpha") <= 1, "train.lr_ema_alpha", "Slope-EMA Alpha muss in (0, 1] sein.");
  req(num("train.autosave_interval") >= 1, "train.autosave_interval", "Autosave-Intervall muss >= 1 sein.");
  req(num("train.autosave_keep") >= 1, "train.autosave_keep", "Autosave-Versionen müssen >= 1 sein.");
  req(num("train.qa_test_fraction") >= 0 && num("train.qa_test_fraction") < 1, "train.qa_test_fraction", "QA-Test-Anteil muss in [0, 1) liegen.");
  req(num("train.qa_val_fraction") + num("train.qa_test_fraction") < 1, "train.qa_val_fraction", "QA-Val + QA-Test muss < 1 sein.");
  req(Array.isArray(cfg.activations.spaces) && cfg.activations.spaces.length > 0, "activations.spaces", "Mindestens einen Space auswählen.");
  req(num("clustering.n_bins") >= 2, "clustering.n_bins", "n_bins muss >= 2 sein.");
  req(num("clustering.pca_grid_dims") >= 2, "clustering.pca_grid_dims", "PCA-Grid-Dims muss >= 2 sein.");
  req(num("clustering.bin_low_q") < num("clustering.bin_high_q"), "clustering.bin_low_q", "q_low muss kleiner als q_high sein.");
  req(Array.isArray(cfg.clustering.sweep_n_bins) && cfg.clustering.sweep_n_bins.length > 0, "clustering.sweep_n_bins", "Sweep n_bins darf nicht leer sein.");
  const w = cfg.metrics.weights || {};
  const wsum = Object.values(w).reduce((a, b) => a + Number(b || 0), 0);
  req(wsum > 0, "metrics.weights.coverage", "Mindestens ein Metrik-Gewicht muss > 0 sein.");
  Object.entries(w).forEach(([k, v]) => req(Number(v) >= 0, "metrics.weights." + k, "Gewichte müssen >= 0 sein."));
  req(Array.isArray(cfg.voronoi.spaces) && cfg.voronoi.spaces.length > 0, "voronoi.spaces", "Mindestens einen Voronoi-Space auswählen.");
  req(num("voronoi.k_per_layer") >= 2, "voronoi.k_per_layer", "k Regionen muss >= 2 sein.");
  req(num("voronoi.kmeans_sample") >= num("voronoi.k_per_layer"), "voronoi.kmeans_sample", "k-Means-Stichprobe muss >= k sein.");
  req(num("live.sample_tokens") >= 64, "live.sample_tokens", "Live-Stichprobe muss >= 64 sein.");
  req(num("live.auto_every_checkpoint") >= 1, "live.auto_every_checkpoint", "Auto-Intervall muss >= 1 sein.");
  return errors;
}

function showHPErrors(errors) {
  S.hpErrors = errors || [];
  const box = $("hpErrors");
  $$(".hp-field.invalid").forEach((el) => el.classList.remove("invalid"));
  (errors || []).forEach((e) => {
    if (!e.path) return;
    const field = document.querySelector(`.hp-field[data-path="${e.path}"]`);
    if (field) field.classList.add("invalid");
  });
  if (!box) return;
  if (!errors || !errors.length) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  box.innerHTML = `<div><strong>Bitte korrigieren:</strong></div><ul>${errors.map((e) => `<li>${escapeHtml(e.message)}</li>`).join("")}</ul>`;
  box.classList.remove("hidden");
}

function updateJSONEditorFromDraft() {
  if (document.activeElement === $("configEditor")) return;
  if (S.draftConfig) $("configEditor").value = JSON.stringify(S.draftConfig, null, 2);
}

function setDraftFromConfig(config, force = false) {
  if (!config) return;
  const fp = JSON.stringify(config);
  S.config = config;
  if (S.configDirty && !force) return;
  if (fp === S.configFingerprint && !force) return;
  S.configFingerprint = fp;
  S.draftConfig = deepClone(config);
  S.configDirty = false;
  renderHPForm();
  if (document.activeElement !== $("configEditor")) {
    $("configEditor").value = JSON.stringify(config, null, 2);
  }
}

function syncDraftFromEditor() {
  if (!S.configDirty) return true;
  try {
    S.draftConfig = JSON.parse($("configEditor").value);
    renderHPForm();
    return true;
  } catch (err) {
    showHPErrors([{ path: "", message: `JSON-Fehler: ${err.message}` }]);
    return false;
  }
}

async function applyDraftAndStart(action) {
  if (!syncDraftFromEditor()) return;
  const cfg = S.draftConfig || S.config;
  if (!cfg) {
    toast("Keine Config geladen.", "error");
    return;
  }
  const errors = validateDraft();
  showHPErrors(errors);
  if (errors.length) {
    toast("Config ist ungültig — siehe Hyperparameter-Fehler.", "error");
    return;
  }
  const labels = {
    train: "Pre-Training starten",
    retrain: "Pre-Training neu trainieren",
    refresh: "Daten neu laden und Pre-Training starten",
    pretrain: "Pre-Training gestartet",
    posttrain: "Post-Training gestartet",
    warmstart: "Warmstart aus geladenem Modell gestartet",
  };
  try {
    const res = await api("/api/config", {
      method: "POST",
      body: JSON.stringify({ patch: cfg, action }),
    });
    S.configDirty = false;
    S.config = res.status?.config || cfg;
    resetReadyViews();
    loadModelSummary(false);
    toast(`${labels[action] || action} gestartet.`);
    pollStatus();
  } catch (err) {
    if (err.readiness) renderReadiness(err.readiness);
    showHPErrors([{ path: "", message: String(err.message || err) }]);
    toast(String(err.message || err), "error");
  }
}

async function validateConfigForm() {
  if (!syncDraftFromEditor()) return;
  const cfg = S.draftConfig || S.config;
  if (!cfg) return;
  const errors = validateDraft();
  showHPErrors(errors);
  if (errors.length) return;
  try {
    const res = await api("/api/config/validate", {
      method: "POST",
      body: JSON.stringify({ patch: cfg }),
    });
    setDraftFromConfig(res.config, true);
    loadModelSummary(false);
    toast("Config ist gültig.");
  } catch (err) {
    showHPErrors([{ path: "", message: String(err.message || err) }]);
    toast(String(err.message || err), "error");
  }
}

async function saveConfigForm() {
  if (!syncDraftFromEditor()) return;
  const cfg = S.draftConfig || S.config;
  if (!cfg) return;
  const errors = validateDraft();
  showHPErrors(errors);
  if (errors.length) return;
  try {
    const res = await api("/api/config", {
      method: "POST",
      body: JSON.stringify({ patch: cfg, action: "save" }),
    });
    S.config = res.status?.config || cfg;
    S.configDirty = false;
    setDraftFromConfig(S.config, true);
    loadModelSummary(false);
    toast("Config gespeichert. Training startet erst auf Knopfdruck.");
    pollStatus();
  } catch (err) {
    if (err.readiness) renderReadiness(err.readiness);
    showHPErrors([{ path: "", message: String(err.message || err) }]);
    toast(String(err.message || err), "error");
  }
}

async function triggerLiveBuild(full) {
  try {
    const res = await api("/api/live/build", {
      method: "POST",
      body: JSON.stringify({ full: !!full }),
    });
    toast(res.message || (full ? "Full-Live-Build gestartet." : "Live-Stichprobe gestartet."));
    if (res.readiness) renderReadiness(res.readiness);
    pollStatus();
  } catch (err) {
    if (err.readiness) renderReadiness(err.readiness);
    toast(String(err.message || err), "error");
  }
}

async function loadCheckpoints() {
  if (S.checkpointsLoading) return;
  S.checkpointsLoading = true;
  try {
    const res = await api("/api/checkpoints");
    S.checkpoints = res.checkpoints || [];
    renderCheckpoints();
  } catch (err) {
    S.checkpoints = [];
    renderCheckpoints();
  } finally {
    S.checkpointsLoading = false;
  }
}

function renderCheckpoints() {
  const table = $("checkpointTable");
  if (!table) return;
  const rows = S.checkpoints || [];
  table.innerHTML = `
    <thead><tr><th>Name</th><th>Art</th><th>Step</th><th>Val Loss</th><th>Größe</th><th></th></tr></thead>
    <tbody>
      ${rows.map((c) => `
        <tr>
          <td>${escapeHtml(c.name)}</td>
          <td>${escapeHtml(c.kind || "")}</td>
          <td class="num">${c.step ?? "–"}</td>
          <td class="num">${fmtNum(c.val_loss, 4)}</td>
          <td class="num">${fmtBytes(c.size)}</td>
          <td><button class="btn small ckpt-load" data-name="${escapeHtml(c.name)}" ${S.status?.running ? "disabled" : ""}>Laden</button></td>
        </tr>`).join("") || `<tr><td colspan="6" class="hint">Noch keine Checkpoints.</td></tr>`}
    </tbody>`;
  $$(".ckpt-load", table).forEach((btn) => {
    btn.addEventListener("click", () => loadCheckpoint(btn.dataset.name));
  });
}

async function saveCheckpoint() {
  const name = $("ckptName").value;
  try {
    const res = await api("/api/checkpoints/save", {
      method: "POST",
      body: JSON.stringify({ name }),
    });
    S.checkpoints = res.checkpoints || [];
    renderCheckpoints();
    $("ckptStatus").textContent = `Gespeichert: ${res.checkpoint?.name || name}`;
    toast("Checkpoint gespeichert.");
  } catch (err) {
    toast(String(err.message || err), "error");
  }
}

async function loadCheckpoint(name) {
  try {
    toast(`Checkpoint '${name}' wird geladen; Live-Feature-Space startet.`);
    await api("/api/checkpoints/load", {
      method: "POST",
      body: JSON.stringify({ name }),
    });
    resetReadyViews();
    S.liveLoadedBuild = null;
    toast("Checkpoint geladen; Live-Feature-Space startet.");
    pollStatus();
  } catch (err) {
    if (err.readiness) renderReadiness(err.readiness);
    toast(String(err.message || err), "error");
  }
}

function renderReadiness(r) {
  const box = $("readinessBox");
  if (!box) return;
  if (!r) {
    box.classList.add("hidden");
    return;
  }
  // During normal training the live dashboard/ticker already shows all useful info.
  if (
    (r.ready && !r.error) ||
    (r.stage === "training" && !r.error && !r.stopped)
  ) {
    box.classList.add("hidden");
    return;
  }
  box.className = (r.error ? "error-box" : "warn-box") + " compact-alert";
  box.innerHTML = `
    <div class="alert-title">${escapeHtml(r.title || "Status")}</div>
    <div class="alert-detail">${escapeHtml(r.detail || "")}</div>
    <div class="alert-action"><strong>Was tun:</strong> ${escapeHtml(r.actionable || "")}</div>
  `;
  box.classList.remove("hidden");
}

function renderLiveFeature(st) {
  const live = st.live || {};
  const r = st.readiness || {};
  const meta = live.meta || {};
  const running = !!r.live_running;
  if ($("liveFeatureHint")) {
    $("liveFeatureHint").textContent = running
      ? `läuft · ${live.stage || ""}${live.ready ? " · alte Scores bleiben sichtbar" : ""}`
      : live.ready
        ? `bereit · Step ${meta.checkpoint_step ?? "?"} · ${meta.sample_tokens ?? "?"} Tokens${meta.full ? " (alle)" : " (Stichprobe)"}`
        : "noch nicht berechnet";
  }
  if ($("liveFeatureProgress")) {
    $("liveFeatureProgress").style.width = `${100 * (live.overall_progress || 0)}%`;
  }
  if ($("liveFeatureStatus")) {
    const kv = [
      ["Status", running ? (live.ready ? "läuft (alte Scores sichtbar)" : "läuft") : live.ready ? "bereit" : "ausstehend"],
      ["Stage", live.stage || "–"],
      ["Meldung", live.message || "–"],
      ["Checkpoint-Step", meta.checkpoint_step ?? st.model_step ?? "–"],
      ["Tokens", meta.sample_tokens ?? "–"],
      ["Modus", meta.full ? "alle Daten" : "Stichprobe"],
      ["Build", meta.build_id || "–"],
      ["Fehler", live.error ? "ja (Log ansehen)" : "nein"],
    ];
    $("liveFeatureStatus").innerHTML = kv.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
  }
  if ($("btnLiveSample")) $("btnLiveSample").disabled = !st.model_ready || running;
  if ($("btnLiveFull")) $("btnLiveFull").disabled = !st.model_ready || running;
}

async function loadLiveReady(st) {
  if (st.ready) return;
  const buildId = st.live?.meta?.build_id;
  if (!buildId || buildId === S.liveLoadedBuild) return;
  S.liveLoadedBuild = buildId;
  S.liveReady = true;
  try {
    const [spaces, overview] = await Promise.all([api("/api/spaces"), api("/api/overview")]);
    S.spaces = spaces;
    S.overview = overview;
    populateSpaceSelects();
    renderOverview();
    S.points = null;
    S.space = null;
    S.rawPoints = null;
    S.universe = null;
    if (S.status) await loadSpace();
    if (S.lastTab === "generator") loadUniverse();
    if (S.generation && S.lastGenBody && S.autoScoreBuild !== buildId) {
      S.autoScoreBuild = buildId;
      toast("Neues Modell/Cluster bereit — Analyse wird automatisch neu gemessen.", "ok");
      runGeneration(false, S.lastGenBody);
    }
  } catch (err) {
    if (err.readiness) renderReadiness(err.readiness);
  }
}

async function pollStatus() {
  if (S.pollBusy) return;
  S.pollBusy = true;
  try {
    const st = await api("/api/status");
    S.status = st;
    renderStatus(st);
    if (st.ready && !S.loadedReady && !S.loadingReady) loadAllReady();
    if (!st.ready && S.loadedReady) S.loadedReady = false;
    if (!st.ready && st.live?.ready) loadLiveReady(st);
    if (st.model_step !== S.lastModelStep) {
      S.lastModelStep = st.model_step;
      S.universe = null;
      loadCheckpoints();
    }
    if (!["idle", "data", "ready"].includes(st.stage) && !S.dataset) loadDatasetOnly();
    if (
      st.voronoi?.layers > 0
      && !S.voronoiLoading
      && (!S.voronoiLayers.length || S.voronoiSource !== st.voronoi.source)
    ) {
      loadVoronoiLayers();
    }
  } catch (err) {
    $("statusBadge").textContent = "offline";
    $("statusBadge").className = "badge err";
    $("statusMessage").textContent = String(err.message || err);
  } finally {
    S.pollBusy = false;
  }
}

async function startFullAnalysis() {
  try {
    const res = await api("/api/analysis/run", { method: "POST", body: JSON.stringify({}) });
    resetReadyViews();
    toast(res.message || "Analyse auf allen Daten gestartet.");
    pollStatus();
  } catch (err) {
    if (err.readiness) renderReadiness(err.readiness);
    toast(`Analyse fehlgeschlagen: ${err.message || err}`, "error");
  }
}

async function startResumeStage(stage, extraSteps = 0) {
  try {
    const res = await api("/api/start", {
      method: "POST",
      body: JSON.stringify({ action: "resume", stage, extra_steps: Math.max(0, Number(extraSteps) || 0) }),
    });
    resetReadyViews();
    toast(
      extraSteps > 0
        ? `${stage === "posttrain" ? "Post-Training" : "Pre-Training"}: weiter +${extraSteps} Steps.`
        : `${stage === "posttrain" ? "Post-Training" : "Pre-Training"}: weiter ab gespeichertem Step.`
    );
    pollStatus();
  } catch (err) {
    if (err.readiness) renderReadiness(err.readiness);
    toast(`Weitertrainieren fehlgeschlagen: ${err.message || err}`, "error");
  }
}

function resumeStageFromButton(stage) {
  const info = S.status?.autosaves?.[stage];
  if (!info) {
    toast("Kein Autosave für diese Stufe vorhanden.", "error");
    return;
  }
  if (info.compatible === false) {
    toast(`Autosave nicht kompatibel: ${info.incompatible_reason || "Config geändert"}`, "error");
    return;
  }
  const atHardCap = info.step != null && info.max_steps != null && Number(info.step) >= Number(info.max_steps);
  startResumeStage(stage, atHardCap ? 500 : 0);
}

function resumeLatestTraining() {
  const autos = S.status?.autosaves || {};
  const items = Object.values(autos).filter((a) => a && a.compatible !== false);
  if (!items.length) {
    const anyIncompat = Object.values(autos).some((a) => a && a.compatible === false);
    toast(anyIncompat ? "Autosave ist mit der aktuellen Config nicht kompatibel." : "Kein Autosave vorhanden.", "error");
    return;
  }
  items.sort((a, b) => Number(b.saved_at_ts || 0) - Number(a.saved_at_ts || 0));
  resumeStageFromButton(items[0].stage);
}

function renderWorkflow(st) {
  const stages = st.training_stages || {};
  const running = !!st.running;
  const analysisActive = !!st.analysis_active;
  const trainingStage = st.training_stage;
  const preReady = !!stages.pretrain_ready;
  const postReady = !!stages.posttrain_ready;
  const preActive = running && !analysisActive && trainingStage === "pretrain";
  const postActive = running && !analysisActive && trainingStage === "posttrain";
  const dataDone = Boolean(st.dataset?.n_paragraphs) || preReady || !!st.model_ready;
  const analysisDone = !!st.ready;
  const qaCount = Number(S.qaData?.count || 0);
  const qaReady = !!st.model_ready && qaCount > 0;
  const steps = [
    {
      key: "Data", done: dataDone, active: !dataDone,
      status: dataDone ? "geladen" : "offen",
      button: "btnFlowData", label: "Daten ansehen", disabled: false,
    },
    {
      key: "Pretrain", done: preReady, active: preActive || (!preReady && dataDone && !running),
      status: preActive ? "läuft" : preReady ? "fertig" : "offen",
      button: "btnFlowPretrain", label: preReady ? "Neu starten" : "Starten",
      disabled: running,
    },
    {
      key: "Posttrain", done: postReady, active: postActive || (!postReady && preReady && !running),
      status: postActive ? "läuft" : postReady ? "fertig" : (preReady ? "offen" : "wartet auf Pre"),
      button: "btnFlowPosttrain", label: postReady ? "Neu starten" : "Starten",
      disabled: running || (!preReady && !postReady),
    },
    {
      key: "Analysis", done: analysisDone, active: analysisActive || (!analysisDone && (preReady || postReady) && !running),
      status: analysisActive ? "läuft" : analysisDone ? "fertig" : "ausstehend",
      button: "btnFlowAnalyze",
      label: analysisActive ? "Analyse läuft ..." : (analysisDone ? "Bereits berechnet" : "Analyse starten"),
      disabled: running || analysisDone,
    },
    {
      key: "Qa", done: qaReady, active: !qaReady && !!st.model_ready,
      status: qaReady ? "bereit" : (st.model_ready ? "QA fehlt" : "wartet auf Modell"),
      button: "btnFlowQa", label: "Frage stellen",
      disabled: !st.model_ready,
    },
  ];
  steps.forEach((s) => {
    const el = $(`flowStep${s.key}`);
    if (el) {
      el.className = `flow-step ${s.done ? "done" : (s.active ? "active" : "pending")}`;
    }
    const badge = $(`flowStatus${s.key}`);
    if (badge) {
      badge.textContent = s.status;
      badge.className = "badge " + (s.done ? "ok" : (s.active ? "warn" : "muted"));
    }
    const btn = $(s.button);
    if (btn) {
      btn.textContent = s.label;
      btn.disabled = !!s.disabled;
      btn.title = s.disabled ? `Nicht verfügbar: ${s.status}` : "";
    }
  });
  let next;
  if (!dataDone) {
    next = { title: "Daten ansehen / laden", desc: "Prüfe Korpus und Tokenizer, bevor du trainierst.", label: "Daten öffnen", action: () => clickTab("data") };
  } else if (!preReady) {
    next = { title: "Pre-Training starten", desc: "Modell lernt zuerst den Zarathustra-Text (Stufe 1).", label: "Pre-Training starten", action: () => applyDraftAndStart("pretrain") };
  } else if (!postReady) {
    next = { title: "Post-Training starten", desc: "Modell lernt Fragen & Antworten mit Answer-Only-Loss (Stufe 2).", label: "Post-Training starten", action: () => applyDraftAndStart("posttrain") };
  } else if (!analysisDone) {
    next = { title: "Analyse auf allen Daten starten", desc: "Aktivierungen, Cluster, Metriken und Voronoi einmal auf dem ganzen Korpus berechnen.", label: "Analyse starten", action: () => startFullAnalysis() };
  } else {
    next = { title: "Fragen an das Modell stellen", desc: "Alles ist bereit — teste das trainierte Modell im Fragen-Tab.", label: "Frage stellen", action: () => clickTab("qa") };
  }
  S.nextStepAction = next.action;
  if ($("homeNextTitle")) $("homeNextTitle").textContent = next.title;
  if ($("homeNextDesc")) $("homeNextDesc").textContent = next.desc;
  if ($("btnNextStep")) $("btnNextStep").textContent = next.label;
}

function renderTrainingPlan(st) {
  const box = $("trainingPlan");
  if (!box || !st.training_plan) return;
  const p = st.training_plan;
  const bp = st.batch_plan || {};
  const rows = [
    ["Pre-Schritte", `${p.max_steps}${p.configured_max_steps && p.configured_max_steps !== p.max_steps ? ` (auto statt ${p.configured_max_steps})` : ""}`],
    ["Post-Schritte", `${p.qa_max_steps}${p.configured_qa_max_steps && p.configured_qa_max_steps !== p.qa_max_steps ? ` (auto statt ${p.configured_qa_max_steps})` : ""}`],
    ["Effektive Batch-Größe", `${p.effective_batch_size}${bp.auto ? " (auto)" : ""}`],
    ["QA-Batch (effektiv)", p.qa_effective_batch_size ?? "–"],
    ["Kontext", p.context_length],
    ["Tokens / Step", Number(p.tokens_per_step || 0).toLocaleString("de-DE")],
    ["Train-Tokens / Epoche", p.train_tokens_epoch ? Number(p.train_tokens_epoch).toLocaleString("de-DE") : "–"],
    ["Epochen (Pre, ca.)", p.epochs_pretrain_estimate != null ? fmtNum(p.epochs_pretrain_estimate, 1) : "–"],
    ["QA-Train-Beispiele", p.qa_train_examples || "–"],
    ["Device", p.device],
  ];
  box.innerHTML = rows.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
}

function renderHomeStatus(st) {
  if (!st) return;
  const set = (id, value) => { if ($(id)) $(id).textContent = String(value ?? "–"); };
  const ds = st.dataset || {};
  const r = st.readiness || {};
  const label = st.error
    ? "Fehler"
    : st.stopped
      ? "Gestoppt"
      : st.stop_requested
        ? "Stoppt ..."
        : st.analysis_active
          ? "Analyse läuft"
          : st.ready
            ? "Bereit"
            : st.analysis_pending
              ? "Analyse ausstehend"
              : st.live?.ready
                ? "Live bereit"
                : st.model_ready
                  ? "Modell bereit"
                  : (st.stage || "idle");
  set("homeStatusValue", label);
  set("homeStageValue", `${st.stage || "idle"} · ${st.message || ""}`);
  set("homeModelValue", st.model_ready ? `Step ${st.model_step ?? "?"}` : "nicht geladen");
  set("homeCorpusValue", ds.n_paragraphs ? `${Number(ds.n_paragraphs).toLocaleString("de-DE")} Absätze` : "–");
  if (S.qaData?.count != null) set("homeQaValue", `${Number(S.qaData.count).toLocaleString("de-DE")} Paare`);
  const bp = st.batch_plan || {};
  const effectiveBatch = st.extra?.batch_size ?? bp.batch_size;
  if ($("homeBatchValue")) {
    const autoTag = bp.auto ? " (auto)" : " (fix)";
    $("homeBatchValue").textContent = effectiveBatch != null ? `${effectiveBatch}${autoTag}` : "–";
  }
  if ($("homeBatchHint")) {
    const hint = $("homeBatchHint");
    if (bp.device_type === "cuda" && bp.gpu_available) {
      const pct = Math.round(100 * (bp.gpu_memory_fraction || 0.8));
      hint.textContent =
        `GPU: ${bp.gpu_name || "CUDA"} · Budget ${fmtBytes(bp.usable_bytes)} · ` +
        `${pct}% von ${fmtBytes(bp.gpu_free_bytes)} frei (${fmtBytes(bp.gpu_total_bytes)} gesamt)`;
      hint.title =
        `GPU-VRAM frei: ${fmtBytes(bp.gpu_free_bytes)} · benutzt: ${fmtBytes(bp.gpu_used_bytes)} · ` +
        `Ziel: ${pct}% · Modell+Optimizer: ${fmtBytes(bp.model_and_optimizer_bytes)} · ` +
        `pro Sample: ${fmtBytes(bp.activation_bytes_per_sample)} · ` +
        `geschätzt für Batch: ${fmtBytes(bp.batch_memory_estimate_bytes)} · ` +
        `Limit-Faktor: ${bp.limiting_factor} · AMP: ${bp.gpu_bf16 ? "bf16" : "fp16"}`;
    } else if (bp.ram_total_bytes > 0) {
      const pct = Math.round(100 * (bp.batch_ram_fraction || 0.7));
      hint.textContent =
        `Budget ${fmtBytes(bp.usable_bytes)} · ${pct}% von ${fmtBytes(bp.ram_total_bytes)} RAM · ` +
        `Swap ${fmtBytes(bp.swap_used_bytes)} abgezogen`;
      hint.title =
        `RAM verfügbar: ${fmtBytes(bp.ram_available_bytes)} · Prozess: ${fmtBytes(bp.process_rss_bytes)} · ` +
        `Modell+Optimizer: ${fmtBytes(bp.model_and_optimizer_bytes)} · ` +
        `pro Sample: ${fmtBytes(bp.activation_bytes_per_sample)} · ` +
        `geschätzt für Batch: ${fmtBytes(bp.batch_memory_estimate_bytes)} · ` +
        `RAM-Limit: ${fmtBytes(bp.ram_cap_bytes)} · Limit-Faktor: ${bp.limiting_factor}`;
    } else {
      hint.textContent = "RAM-Info nicht verfügbar (Fallback auf Config-Batch).";
    }
  }
  if ($("homeOverallProgress")) $("homeOverallProgress").style.width = `${100 * (st.overall_progress || 0)}%`;
  if ($("homeOverallLabel")) $("homeOverallLabel").textContent = `${Math.round(100 * (st.overall_progress || 0))}%`;

  const box = $("homeReadiness");
  if (box) {
    // Home already has workflow/next-step cards; only surface real errors/stops here.
    const show = r && (r.error || r.stopped);
    if (!show) {
      box.classList.add("hidden");
    } else {
      box.className = (r.error ? "error-box" : "warn-box") + " compact-alert";
      box.innerHTML = `
        <div class="alert-title">${escapeHtml(r.title || "Status")}</div>
        <div class="alert-detail">${escapeHtml(r.detail || "")}</div>
        <div class="alert-action"><strong>Was tun:</strong> ${escapeHtml(r.actionable || "")}</div>
      `;
      box.classList.remove("hidden");
    }
  }
  const busy = !!st.running;
  ["btnHomeLoad", "btnHomePretrain", "btnHomePosttrain"].forEach((id) => {
    if ($(id)) $(id).disabled = busy;
  });
  const analysisBusy = busy || !!st.analysis_active;
  ["btnHomeAnalyze", "btnAnalyzeFull"].forEach((id) => {
    if (!$(id)) return;
    $(id).disabled = analysisBusy || !!st.ready;
    $(id).textContent = st.analysis_active
      ? "Analyse läuft ..."
      : (st.ready ? "Analyse bereits berechnet" : "Analyse auf allen Daten");
  });
  if ($("btnHomeStop")) {
    $("btnHomeStop").disabled = !st.running && !r.live_running;
    $("btnHomeStop").textContent = st.stop_requested ? "Stop angefordert ..." : "Stoppen";
  }
  renderWorkflow(st);
  renderHomeLive(st);
}

async function loadRuns() {
  try {
    const res = await api("/api/runs");
    S.runs = res.runs || [];
    renderRuns();
  } catch (err) {
    S.runs = [];
    renderRuns();
  }
}

function runLabel(r) {
  const stage = r.stage === "posttrain" ? "Post" : r.stage === "pretrain" ? "Pre" : "Analyse";
  const bits = [`#${r.id}`, stage];
  if (r.steps != null) bits.push(`Step ${r.steps}`);
  if (r.best_val_loss != null) bits.push(`Val ${fmtNum(r.best_val_loss, 4)}`);
  if (r.qa_eval?.exact_match != null) bits.push(`Exact ${fmtPct(r.qa_eval.exact_match)}`);
  return bits.join(" · ");
}

function renderRuns() {
  const table = $("runHistoryTable");
  if (!table) return;
  const runs = S.runs || [];
  const rows = runs.slice().reverse().map((r) => {
    const qa = r.qa_eval || {};
    const ts = r.saved_at_ts ? new Date(r.saved_at_ts * 1000).toLocaleString("de-DE") : (r.timestamp || "–");
    const stage = r.stage === "posttrain" ? "Post-Training" : r.stage === "pretrain" ? "Pre-Training" : "Analyse";
    return `<tr>
      <td class="num">${r.id ?? "–"}</td>
      <td>${escapeHtml(ts)}</td>
      <td>${escapeHtml(stage)}</td>
      <td class="num">${r.steps ?? "–"}${r.max_steps ? " / " + r.max_steps : ""}</td>
      <td class="num">${fmtNum(r.best_val_loss, 4)}</td>
      <td class="num">${fmtNum(r.val_perplexity ?? qa.perplexity, 2)}</td>
      <td class="num">${fmtNum(r.best_train_loss, 4)}</td>
      <td class="num">${r.elapsed != null ? fmtDuration(r.elapsed) : "–"}</td>
      <td class="num">${r.effective_batch_size ?? "–"}</td>
      <td class="num">${r.num_parameters ? r.num_parameters.toLocaleString("de-DE") : "–"}</td>
      <td class="num">${qa.token_accuracy != null ? fmtPct(qa.token_accuracy) : "–"}</td>
      <td class="num">${qa.exact_match != null ? fmtPct(qa.exact_match) : "–"}</td>
      <td>${escapeHtml(r.device || "–")}</td>
    </tr>`;
  }).join("");
  table.innerHTML = `
    <thead><tr>
      <th>ID</th><th>Zeit</th><th>Stage</th><th>Steps</th><th>Best Val</th><th>PPL</th>
      <th>Train Loss</th><th>Dauer</th><th>Batch</th><th>Parameter</th>
      <th>QA Token-Acc</th><th>QA Exact</th><th>Device</th>
    </tr></thead>
    <tbody>${rows || `<tr><td colspan="13" class="hint">Noch keine Runs.</td></tr>`}</tbody>`;
  const opts = runs.map((r) => `<option value="${r.id}">${escapeHtml(runLabel(r))}</option>`).join("");
  ["runCompareA", "runCompareB"].forEach((id) => {
    const sel = $(id);
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = opts || `<option value="">–</option>`;
    if (prev && runs.some((r) => String(r.id) === prev)) sel.value = prev;
  });
  if ($("runCompareA") && $("runCompareB") && runs.length >= 2) {
    if (!$("runCompareA").value) $("runCompareA").value = String(runs[runs.length - 2].id);
    if (!$("runCompareB").value) $("runCompareB").value = String(runs[runs.length - 1].id);
  }
}

function renderRunComparison() {
  const box = $("runCompareResult");
  if (!box) return;
  const a = S.runs.find((r) => String(r.id) === $("runCompareA")?.value);
  const b = S.runs.find((r) => String(r.id) === $("runCompareB")?.value);
  if (!a || !b) {
    box.innerHTML = `<div class="hint">Bitte zwei Runs auswählen.</div>`;
    return;
  }
  const get = (r, path) => path.split(".").reduce((cur, k) => (cur == null ? undefined : cur[k]), r);
  const metrics = [
    ["Steps", "steps", "int"],
    ["Best Val Loss", "best_val_loss", "num"],
    ["Letzter Val Loss", "last_val_loss", "num"],
    ["Val Perplexity", "val_perplexity", "num"],
    ["Best Train Loss", "best_train_loss", "num"],
    ["Dauer", "elapsed", "dur"],
    ["Batch-Größe", "effective_batch_size", "int"],
    ["Parameter", "num_parameters", "int"],
    ["QA Token-Accuracy", "qa_eval.token_accuracy", "pct"],
    ["QA Exact-Match", "qa_eval.exact_match", "pct"],
    ["QA Perplexity", "qa_eval.perplexity", "num"],
    ["QA Acc noisy", "qa_eval.by_style.noisy.token_accuracy", "pct"],
    ["QA Acc clean", "qa_eval.by_style.clean.token_accuracy", "pct"],
    ["QA Test Exact", "qa_test_eval.exact_match", "pct"],
    ["QA Test Token-Acc", "qa_test_eval.token_accuracy", "pct"],
    ["QA Gen Exact", "qa_test_eval.generation.exact_match", "pct"],
    ["QA Gen F1", "qa_test_eval.generation.token_f1", "num"],
    ["QA Gen Grounded", "qa_test_eval.generation.source_grounded_rate", "pct"],
  ];
  const fmt = (v, kind) => {
    if (v == null) return "–";
    if (kind === "pct") return fmtPct(v);
    if (kind === "dur") return fmtDuration(v);
    if (kind === "int") return Number(v).toLocaleString("de-DE");
    return fmtNum(v, 4);
  };
  const rows = metrics.map(([label, path, kind]) => {
    const va = get(a, path);
    const vb = get(b, path);
    let delta = "–";
    if (va != null && vb != null) {
      const d = Number(vb) - Number(va);
      delta = kind === "pct" ? `${d >= 0 ? "+" : ""}${fmtPct(d)}` : `${d >= 0 ? "+" : ""}${fmtNum(d, 4)}`;
    }
    return `<div class="k">${escapeHtml(label)}</div>
      <div class="v">A: ${escapeHtml(fmt(va, kind))} · B: ${escapeHtml(fmt(vb, kind))} · Δ ${escapeHtml(delta)}</div>`;
  }).join("");
  box.innerHTML = rows;
  const drawCompare = (canvasId, valueKey, yLabel) => {
    const canvas = $(canvasId);
    if (!canvas) return;
    const series = [];
    [[a, "#60a5fa", "A"], [b, "#c084fc", "B"]].forEach(([run, color, tag]) => {
      const hist = run.history || [];
      const pts = hist
        .filter((e) => e[valueKey] != null)
        .map((e) => [Number(e.step), Number(e[valueKey])]);
      if (pts.length) series.push({ name: `${tag} ${valueKey}`, color, points: pts });
    });
    drawLineChart(canvas, series, { xLabel: "step", yLabel, empty: "Keine Kurvendaten in der Run-Historie." });
  };
  drawCompare("runCompareChart", "val_loss", "val loss");
  drawCompare("runCompareLrChart", "lr", "learning rate");
}

async function exportRunZip() {
  try {
    const token = getAuthToken();
    const url = "/api/runs/export?models=0" + (token ? `&token=${encodeURIComponent(token)}` : "");
    const a = document.createElement("a");
    a.href = url;
    a.download = "";
    a.click();
    toast("Run-Export wird heruntergeladen.");
  } catch (err) {
    toast(String(err.message || err), "error");
  }
}

function importRunZip(ev) {
  const file = ev.target?.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const dataUrl = String(reader.result || "");
      const b64 = dataUrl.includes(",") ? dataUrl.split(",", 1)[1] : dataUrl;
      const res = await api("/api/runs/import", {
        method: "POST",
        body: JSON.stringify({ zip_base64: b64 }),
      });
      toast(`Run importiert (${(res.imported || []).length} Dateien). Seite neu laden für volle Wirkung.`);
      loadRuns();
      pollStatus();
    } catch (err) {
      toast(`Run-Import fehlgeschlagen: ${err.message || err}`, "error");
    } finally {
      ev.target.value = "";
    }
  };
  reader.readAsDataURL(file);
}

function renderHomeStageCard(st, stageKey) {
  const isPre = stageKey === "pretrain";
  const prefix = isPre ? "homePre" : "homePost";
  const stages = st.training_stages || {};
  const summary = stages[isPre ? "pretrain" : "posttrain"] || {};
  const running = !!st.running;
  const active = running && st.training_stage === stageKey;
  const liveHist = st.live_history || [];
  const summaryHist = (summary.live_history && summary.live_history.length)
    ? summary.live_history
    : (summary.history || []);
  const hist = active && liveHist.length ? liveHist : summaryHist;
  const chart = $(`${prefix}LossChart`);
  if (chart) {
    const series = [];
    if (hist.length) {
      series.push({ name: "train", color: isPre ? "#60a5fa" : "#c084fc", points: hist.map((e) => [e.step, e.train_loss]) });
      const val = hist.filter((e) => e.val_loss != null).map((e) => [e.step, e.val_loss]);
      if (val.length) series.push({ name: "val", color: "#fbbf24", points: val });
    }
    drawLineChart(chart, series, {
      xLabel: "step",
      yLabel: "loss",
      empty: active
        ? "Warte auf den ersten Loss ..."
        : (isPre ? "Noch kein Pre-Training." : "Noch kein Post-Training."),
    });
  }
  const preIsRunning = running && st.training_stage === "pretrain";
  const preReady = !!stages.pretrain_ready && !preIsRunning;
  const ready = !!stages[isPre ? "pretrain_ready" : "posttrain_ready"] && !preIsRunning;
  const badge = $(`${prefix}Badge`);
  if (badge) {
    if (active) {
      badge.textContent = "läuft";
      badge.className = "badge warn";
    } else if (ready) {
      badge.textContent = "fertig";
      badge.className = "badge ok";
    } else if (!isPre && !preReady) {
      badge.textContent = "wartet auf Pre";
      badge.className = "badge warn";
    } else {
      badge.textContent = "ausstehend";
      badge.className = "badge muted";
    }
  }
  const btn = $(isPre ? "btnHomePretrain" : "btnHomePosttrain");
  if (btn) {
    btn.disabled = running;
    btn.textContent = ready
      ? (isPre ? "Pre-Training neu starten" : "Post-Training neu starten")
      : (isPre ? "Pre-Training starten" : "Post-Training starten");
  }
  const resumeBtn = $(isPre ? "btnHomeResumePretrain" : "btnHomeResumePosttrain");
  const autoInfo = (st.autosaves || {})[stageKey];
  if (resumeBtn) {
    const compatible = !!autoInfo && autoInfo.compatible !== false;
    resumeBtn.disabled = running || !compatible;
    if (autoInfo) {
      const atHardCap = autoInfo.step != null && autoInfo.max_steps != null && Number(autoInfo.step) >= Number(autoInfo.max_steps);
      resumeBtn.textContent = compatible
        ? (atHardCap ? `Weiter (+500, ab Step ${autoInfo.step ?? "?"})` : `Weiter trainieren (ab Step ${autoInfo.step ?? "?"})`)
        : "Autosave inkompatibel";
      resumeBtn.title = compatible
        ? `Autosave: Step ${autoInfo.step ?? "?"}/${autoInfo.max_steps ?? "?"} · ${autoInfo.status || "?"}`
        : `Nicht kompatibel: ${autoInfo.incompatible_reason || "Config geändert"}`;
    } else {
      resumeBtn.textContent = "Weiter trainieren";
      resumeBtn.title = "Kein Autosave vorhanden";
    }
  }
  const hint = $(`${prefix}Hint`);
  if (hint) {
    if (active) {
      hint.textContent = st.message || "läuft ...";
    } else if (isPre) {
      hint.textContent = "Manueller Start, unabhängig von Stufe 2.";
    } else {
      hint.textContent = preReady
        ? "Startet erst auf Klick und nutzt das Pre-Training als Basis."
        : "Zuerst muss das Pre-Training abgeschlossen sein.";
    }
  }
  const box = $(`${prefix}Metrics`);
  if (!box) return;
  const extra = st.extra || {};
  let kv;
  if (active) {
    kv = [
      ["Status", "läuft"],
      ["Step", extra.step ?? "–"],
      ["Train Loss", fmtNum(extra.train_loss, 4)],
      ["Val Loss", fmtNum(extra.val_loss, 4)],
      ["LR", extra.lr != null ? Number(extra.lr).toExponential(2) : "–"],
      ["Laufzeit", fmtDuration(st.elapsed)],
    ];
  } else if (ready || summary.steps != null) {
    kv = [
      ["Status", ready ? "fertig" : "gespeichert"],
      ["Schritte", summary.steps != null ? `${summary.steps} / ${summary.max_steps ?? "?"}` : "–"],
      ["Best Step", summary.best_step ?? "–"],
      ["Best Val Loss", fmtNum(summary.best_val_loss, 4)],
      ["Val Loss (letzt)", fmtNum(summary.last_val_loss, 4)],
      ["Val PPL", summary.last_val_loss != null ? fmtNum(Math.exp(summary.last_val_loss), 2) : "–"],
      ["Laufzeit", summary.elapsed != null ? fmtDuration(summary.elapsed) : "–"],
    ];
    if (!isPre && summary.qa_eval) {
      kv.push(["QA Token-Acc", fmtPct(summary.qa_eval.token_accuracy)]);
      kv.push(["QA Exact-Match", fmtPct(summary.qa_eval.exact_match)]);
      const bs = summary.qa_eval.by_style || {};
      if (bs.clean) kv.push(["QA Acc clean", fmtPct(bs.clean.token_accuracy)]);
      if (bs.noisy) kv.push(["QA Acc noisy", fmtPct(bs.noisy.token_accuracy)]);
      if (summary.qa_test_eval) {
        kv.push(["QA Test Exact", fmtPct(summary.qa_test_eval.exact_match)]);
        kv.push(["QA Test Token-Acc", fmtPct(summary.qa_test_eval.token_accuracy)]);
        if (summary.qa_test_eval.generation) {
          kv.push(["QA Gen Exact", fmtPct(summary.qa_test_eval.generation.exact_match)]);
          kv.push(["QA Gen F1", fmtNum(summary.qa_test_eval.generation.token_f1, 3)]);
          kv.push(["QA Gen Grounded", fmtPct(summary.qa_test_eval.generation.source_grounded_rate)]);
        }
      }
    }
  } else {
    kv = [["Status", isPre ? "noch nicht trainiert" : (preReady ? "noch nicht trainiert" : "wartet auf Pre-Training")]];
  }
  box.innerHTML = kv.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
}

function renderHomeLive(st) {
  if (!st) return;
  renderHomeStageCard(st, "pretrain");
  renderHomeStageCard(st, "posttrain");

  const live = st.live || {};
  const meta = live.meta || {};
  const r = st.readiness || {};
  const liveRunning = !!r.live_running;
  if ($("homeLiveFeatureBadge")) {
    const b = $("homeLiveFeatureBadge");
    b.textContent = liveRunning ? "läuft" : live.ready ? "bereit" : "ausstehend";
    b.className = "badge " + (liveRunning ? "warn" : live.ready ? "ok" : "muted");
  }
  if ($("homeLiveFeatureProgress")) {
    $("homeLiveFeatureProgress").style.width = `${100 * (live.overall_progress || 0)}%`;
  }
  if ($("homeLiveFeatureStatus")) {
    const kv = [
      ["Status", liveRunning ? (live.ready ? "läuft (alte Scores sichtbar)" : "läuft") : live.ready ? "bereit" : "ausstehend"],
      ["Stage", live.stage || "–"],
      ["Meldung", live.message || "–"],
      ["Checkpoint-Step", meta.checkpoint_step ?? st.model_step ?? "–"],
      ["Tokens", meta.sample_tokens ?? "–"],
      ["Modus", meta.full ? "alle Daten" : "Stichprobe"],
    ];
    $("homeLiveFeatureStatus").innerHTML = kv.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
  }
  if ($("homeLiveLog")) {
    const lines = (st.logs || []).slice(-24);
    $("homeLiveLog").textContent = lines.join("\n") || "Noch keine Logs.";
    $("homeLiveLog").scrollTop = $("homeLiveLog").scrollHeight;
  }
}

function renderStatus(st) {
  const badge = $("statusBadge");
  badge.textContent = st.error
    ? "error"
    : st.stopped
      ? "stopped"
      : st.stop_requested
        ? "stopping"
        : st.ready
          ? "ready"
          : st.live?.ready
            ? "live-ready"
            : st.model_ready
              ? "model-ready"
              : st.stage;
  badge.className = "badge " + (st.error ? "err" : st.ready || st.live?.ready ? "ok" : st.stopped || st.stop_requested || st.model_ready || st.running ? "warn" : "");
  $("statusMessage").textContent = st.message || "";
  $("deviceBadge").textContent = `${st.device || "?"} · ${st.run_dir || ""}`;
  const topbar = document.querySelector(".topbar");
  if (topbar) topbar.style.setProperty("--progress", String(Math.max(0, Math.min(1, Number(st.overall_progress || 0)))));
  const extra = st.extra || {};
  const dot = $("liveDot");
  if (dot) {
    dot.className = "live-dot" + (st.error ? " err" : st.running ? " running" : st.ready || st.model_ready ? " ok" : "");
  }
  if ($("tickerMain")) $("tickerMain").textContent = st.message || st.stage || "Idle";
  if ($("tickerStep")) $("tickerStep").textContent = extra.step != null ? `Step ${extra.step}` : "Step –";
  if ($("tickerLoss")) $("tickerLoss").textContent = extra.train_loss != null ? `Loss ${fmtNum(extra.train_loss, 4)}` : "Loss –";
  if ($("tickerVal")) $("tickerVal").textContent = extra.val_loss != null ? `Val ${fmtNum(extra.val_loss, 4)}` : "Val –";
  if ($("tickerLr")) $("tickerLr").textContent = extra.lr != null ? `LR ${Number(extra.lr).toExponential(2)}` : "LR –";
  if ($("tickerGpu") && S.lastGpu) {
    $("tickerGpu").textContent = `GPU ${fmtNum(S.lastGpu.util, 0)}% · VRAM ${S.lastGpu.vram.toFixed(0)}%`;
  }
  $("elapsedBadge").textContent = fmtDuration(st.elapsed);
  $("overallProgress").style.width = `${100 * (st.overall_progress || 0)}%`;
  $("overallProgressLabel").textContent = `${Math.round(100 * (st.overall_progress || 0))}%`;

  const stageList = $("stageList");
  stageList.innerHTML = "";
  (st.stages || []).forEach((stage) => {
    const div = document.createElement("div");
    div.className = `stage ${stage.status || "pending"}`;
    div.innerHTML = `
      <span class="dot"></span>
      <span class="stage-name">${escapeHtml(STAGE_LABELS[stage.name] || stage.name)}</span>
      <span class="stage-progress">${Math.round(100 * (stage.progress || 0))}%</span>
    `;
    stageList.appendChild(div);
  });

  const ds = st.dataset || {};
  const art = st.artifacts || {};
  const kv = [
    ["Stage", st.stage],
    ["Meldung", st.message],
    ["Device", st.device],
    ["Run-Dir", st.run_dir],
    ["Laufzeit", fmtDuration(st.elapsed)],
    ["Artefakte", `${art.files?.length ?? 0} Dateien · ${art.total_size_human || fmtBytes(art.total_size || 0)}`],
    ["Batch", st.batch_plan
      ? `${st.extra?.batch_size ?? st.batch_plan.batch_size}${st.batch_plan.auto ? " (auto)" : " (fix)"} · Budget ${fmtBytes(st.batch_plan.usable_bytes)} von ${st.batch_plan.gpu_available ? fmtBytes(st.batch_plan.gpu_total_bytes) + " VRAM" : fmtBytes(st.batch_plan.ram_total_bytes) + " RAM"}`
      : "–"],
    ["GPU", st.gpu?.available
      ? `${st.gpu.name} · ${fmtBytes(st.gpu.free_bytes)} frei / ${fmtBytes(st.gpu.total_bytes)}`
      : (st.device === "cpu" ? "keine GPU verfügbar (CPU)" : String(st.device || "–"))],
    ["Korpus", ds.words ? `${ds.words.toLocaleString("de-DE")} Wörter · ${ds.n_paragraphs} Paragraphen` : "–"],
    ["Fehler", st.error ? "ja (siehe Log)" : "nein"],
  ];
  const visibleKv = kv.filter(([k]) => k !== "GPU" || Boolean(st.gpu?.available));
  $("statusDetails").innerHTML = visibleKv.map(([k, v]) => `
    <div class="k">${escapeHtml(k)}</div>
    <div class="v">${escapeHtml(String(v ?? "–"))}</div>
  `).join("");

  const log = $("pipelineLog");
  log.textContent = (st.logs || []).join("\n");
  if ($("autoScrollLog").checked) log.scrollTop = log.scrollHeight;

  if (st.config) setDraftFromConfig(st.config);

  renderLiveTraining(st);
  renderLiveFeature(st);
  renderReadiness(st.readiness);
  renderTrainingPlan(st);
  if ($("networkWarn")) {
    const srv = st.config?.server || {};
    const exposed = srv.host === "0.0.0.0" || srv.host === "::";
    const noToken = !String(srv.auth_token || "").trim();
    if (exposed && noToken) {
      const pub = S.networkInfo?.public_ip;
      const port = srv.port || 8765;
      $("networkWarn").textContent = pub
        ? `Netzwerk: öffentlich http://${pub}:${port} · kein API-Token`
        : `Netzwerk: ${srv.host}:${srv.port || "?"} · kein API-Token`;
      $("networkWarn").title = pub ? `Öffentliche IP: ${pub} (Port ggf. im Router freigeben)` : "";
      $("networkWarn").classList.remove("hidden");
    } else {
      $("networkWarn").classList.add("hidden");
    }
  }
  renderHomeStatus(st);
  if (S.lastTab === "training" && !S.training) renderTrainingLive(st);

  const r = st.readiness || {};
  const gr = $("genReadiness");
  if (gr) {
    if (st.model_ready) {
      gr.textContent = st.ready
        ? "Modell und volle Feature-Space-Artefakte sind bereit."
        : st.live?.ready
          ? `Live-Scores verfügbar (Step ${r.live_checkpoint_step ?? "?"}, ${r.live_tokens ?? "?"} Tokens). Volle Scores folgen nach Abschluss der Pipeline.`
          : `Modell geladen. ${r.actionable || "Live-Feature-Space wird vorbereitet."}`;
    } else {
      gr.textContent = r.title ? `${r.title} ${r.actionable || ""}` : "Modell wird noch trainiert. Nach dem ersten Checkpoint kann vervollständigt werden.";
    }
  }
  if (!st.ready && !st.live?.ready) {
    const w = $("spaceWarning");
    if (w) {
      w.innerHTML = `<strong>${escapeHtml(r.title || "Feature Space noch nicht bereit")}</strong><br>${escapeHtml(r.detail || "")}<br><strong>Was tun:</strong> ${escapeHtml(r.actionable || "")}`;
      w.classList.remove("hidden");
    }
  } else if (!st.ready && st.live?.ready && !S.points) {
    const w = $("spaceWarning");
    if (w) {
      w.innerHTML = `<strong>${escapeHtml(r.title || "Live-Scores verfügbar")}</strong><br>${escapeHtml(r.detail || "")}<br><strong>Was tun:</strong> ${escapeHtml(r.actionable || "")}`;
      w.classList.remove("hidden");
    }
  }
  const busy = st.running;
  ["btnTrain", "btnRetrain", "btnRefreshData", "btnLoad", "btnApplyClusters", "btnApplyConfig", "btnSaveConfig", "btnRetrainConfig"].forEach((id) => {
    if ($(id)) $(id).disabled = busy;
  });
  if ($("btnValidateConfig")) $("btnValidateConfig").disabled = false;
  if ($("btnStop")) {
    $("btnStop").disabled = !st.running && !r.live_running;
    $("btnStop").textContent = st.stop_requested ? "Stop angefordert ..." : "Stoppen";
  }
  if ($("btnResumeLast")) {
    const autos = Object.values(st.autosaves || {});
    const anyCompatible = autos.some((a) => a && a.compatible !== false);
    const anyIncompat = autos.some((a) => a && a.compatible === false);
    $("btnResumeLast").disabled = busy || !anyCompatible;
    $("btnResumeLast").title = anyCompatible
      ? "Weitertrainieren ab letztem Autosave"
      : (anyIncompat ? "Autosave ist mit der aktuellen Config nicht kompatibel" : "Kein Autosave vorhanden");
  }
  if ($("btnSaveCheckpoint")) $("btnSaveCheckpoint").disabled = !st.model_ready;
  if ($("btnLiveSample")) $("btnLiveSample").disabled = !st.model_ready || !!r.live_running;
  if ($("btnLiveFull")) $("btnLiveFull").disabled = !st.model_ready || !!r.live_running;
  $$(".ckpt-load").forEach((b) => { b.disabled = !!st.running; });
  if (st.error) $("statusMessage").title = st.error;
}

function clearCanvas(id) {
  const c = $(id);
  if (!c) return;
  const ctx = c.getContext("2d");
  if (ctx) ctx.clearRect(0, 0, c.width, c.height);
}

function resetReadyViews() {
  S.points = null;
  S.space = null;
  S.rawPoints = null;
  S.overview = null;
  S.training = null;
  S.generation = null;
  S.selectedGen = null;
  S.layerPca = null;
  S.layerPcaToken = null;
  S.step = 0;
  S.loadedReady = false;
  S.liveLoadedBuild = null;
  S.liveReady = false;
  ["spaceScatter", "rawScatter", "clusterBars", "sweepChart", "dimStatsChart", "genHeatmap", "genScatter"].forEach(clearCanvas);
  if ($("sourceBadge")) {
    $("sourceBadge").textContent = "";
    $("sourceBadge").className = "badge muted";
  }
  if ($("clusterTable")) $("clusterTable").innerHTML = "";
  if ($("overviewTable")) $("overviewTable").innerHTML = "";
  if ($("genOutput")) $("genOutput").textContent = "Pipeline läuft — bitte warten.";
  if ($("genOverall")) $("genOverall").innerHTML = "";
  if ($("genTable")) $("genTable").innerHTML = "";
  if ($("genFormula")) $("genFormula").innerHTML = `<span class="hint">Noch keine Generierung.</span>`;
}

async function stopRun() {
  try {
    const res = await api("/api/stop", { method: "POST", body: JSON.stringify({}) });
    toast(res.message || "Stop angefordert.");
    pollStatus();
  } catch (err) {
    toast(String(err.message || err), "error");
  }
}

async function startAction(action) {
  try {
    const res = await api("/api/start", { method: "POST", body: JSON.stringify({ action }) });
    resetReadyViews();
    toast(res.mode ? `Pipeline: ${res.mode}` : "Pipeline gestartet");
    pollStatus();
  } catch (err) {
    toast(String(err.message || err), "error");
  }
}

async function loadConfigEditor() {
  try {
    const cfg = await api("/api/config");
    setDraftFromConfig(cfg, true);
    loadCheckpoints();
    loadDatasetOnly();
    loadModelSummary(false);
  } catch (err) {
    $("configEditor").value = "";
  }
}

async function saveConfig(action) {
  const errBox = $("configError");
  let parsed = null;
  try {
    parsed = JSON.parse($("configEditor").value);
  } catch (err) {
    errBox.textContent = `JSON-Fehler: ${err.message}`;
    errBox.classList.remove("hidden");
    return;
  }
  errBox.classList.add("hidden");
  try {
    const res = await api("/api/config", { method: "POST", body: JSON.stringify({ patch: parsed, action }) });
    S.configDirty = false;
    resetReadyViews();
    S.config = res.status?.config || parsed;
    toast(action === "retrain" ? "Retraining gestartet" : "Cluster/Metriken werden neu berechnet");
    pollStatus();
  } catch (err) {
    errBox.textContent = String(err.message || err);
    errBox.classList.remove("hidden");
  }
}

async function loadAllReady() {
  S.loadingReady = true;
  try {
    const [spaces, dataset, training, config, overview] = await Promise.all([
      api("/api/spaces"),
      api("/api/dataset"),
      api("/api/training"),
      api("/api/config"),
      api("/api/overview"),
    ]);
    S.spaces = spaces;
    S.dataset = dataset;
    S.training = training;
    S.config = config;
    S.overview = overview;
    S.liveReady = false;
    if (!S.configDirty) setDraftFromConfig(config);
    loadCheckpoints();
    loadModelSummary(false);
    populateSpaceSelects();
    populateLpcaSpaces();
    populateUniverseSpaces(S.spaces || []);
    S.universeK = Number(config.voronoi?.k_per_layer || S.universeK || 64);
    S.layerPca = null;
    S.universe = null;
    renderDataset();
    renderTraining();
    renderOverview();
    await loadSpace();
    if (S.lastTab === "generator" && S.generation) renderGenerationCharts();
    S.loadedReady = true;
  } catch (err) {
    if (err.readiness) renderReadiness(err.readiness);
    toast(`Laden fehlgeschlagen: ${err.message || err}`, "error");
  } finally {
    S.loadingReady = false;
  }
}

function populateSpaceSelects() {
  const spaceSel = $("spaceSelect");
  const layerSel = $("layerSelect");
  const spaces = [...new Set((S.spaces || []).map((s) => s.space))];
  if (!spaces.length) return;
  if (!spaces.includes(S.selection.space)) {
    S.selection.space = spaces.includes("residual") ? "residual" : spaces[0];
  }
  spaceSel.innerHTML = spaces.map((s) => `<option value="${escapeHtml(s)}">${escapeHtml(s)}</option>`).join("");
  spaceSel.value = S.selection.space;
  populateLayers();

  const cfg = S.config || {};
  const cl = cfg.clustering || {};
  if (cl.grid_mode) S.selection.mode = cl.grid_mode;
  if (cl.n_bins) S.selection.n_bins = cl.n_bins;
  $("clusterMode").value = S.selection.mode;
  if (S.selection.mode === "kmeans") $("nBinsInput").value = cl.kmeans_clusters || S.selection.n_bins;
  else if (S.selection.mode === "pq") $("nBinsInput").value = cl.pq_codebook_size || S.selection.n_bins;
  else $("nBinsInput").value = cl.n_bins || S.selection.n_bins;
}

function populateLayers() {
  const space = $("spaceSelect").value;
  const layerSel = $("layerSelect");
  const layers = (S.spaces || []).filter((s) => s.space === space).map((s) => s.layer).sort((a, b) => a - b);
  if (!layers.length) {
    layerSel.innerHTML = "";
    return;
  }
  if (!layers.includes(Number(S.selection.layer))) {
    S.selection.layer = layers.includes(1) ? 1 : layers[0];
  }
  layerSel.innerHTML = layers.map((l) => `<option value="${l}">Layer ${l}</option>`).join("");
  layerSel.value = String(S.selection.layer);
}

function updateSelectionFromControls() {
  const mode = $("clusterMode").value;
  const n = Number($("nBinsInput").value) || 4;
  S.selection.space = $("spaceSelect").value || S.selection.space;
  S.selection.layer = Number($("layerSelect").value) || S.selection.layer;
  S.selection.mode = mode;
  S.selection.n_bins = n;
  S.selection.sample = Number($("sampleSize").value) || 5000;
  S.selection.colorBy = $("colorBy").value;
  S.selection.showVoronoi = $("showVoronoi").checked;
  S.selection.showDensity = $("showDensity").checked;
  S.selection.view3d = $("view3d").checked;
}

function onSelectionChange() {
  updateSelectionFromControls();
  loadSpace();
}

async function applyClusterControls() {
  updateSelectionFromControls();
  const mode = S.selection.mode;
  const n = S.selection.n_bins;
  if (S.status?.live?.ready && !S.status?.ready) {
    if (S.status.running) {
      toast("Training läuft. Live-Cluster-Änderungen erst nach dem Training oder über einen neuen Live-Build.", "error");
      return;
    }
    if (!S.draftConfig) S.draftConfig = deepClone(S.config);
    if (mode === "kmeans") S.draftConfig.clustering.kmeans_clusters = n;
    else if (mode === "pq") S.draftConfig.clustering.pq_codebook_size = n;
    else S.draftConfig.clustering.n_bins = n;
    S.draftConfig.clustering.grid_mode = mode;
    S.configDirty = true;
    updateJSONEditorFromDraft();
    await saveConfigForm();
    if (S.configDirty) return;
    await triggerLiveBuild(false);
    return;
  }
  const patch = { clustering: {} };
  if (mode === "kmeans") patch.clustering.kmeans_clusters = n;
  else if (mode === "pq") patch.clustering.pq_codebook_size = n;
  else patch.clustering.n_bins = n;
  patch.clustering.grid_mode = mode;
  try {
    const res = await api("/api/config", { method: "POST", body: JSON.stringify({ patch, action: "clusters" }) });
    resetReadyViews();
    toast(`Cluster-Modus ${mode} · n=${n} wird berechnet`);
    pollStatus();
  } catch (err) {
    toast(String(err.message || err), "error");
  }
}

async function loadDatasetOnly() {
  if (S.dataset || S.datasetLoading) return;
  S.datasetLoading = true;
  try {
    S.dataset = await api("/api/dataset");
    renderDataset();
  } catch (err) {
    S.dataset = null;
  } finally {
    S.datasetLoading = false;
  }
}

function renderLiveTraining(st) {
  if (!st) return;
  const hist = st.live_history || [];
  const extra = st.extra || {};
  const chart = $("liveLossChart");
  if (chart) {
    const series = [];
    if (hist.length) {
      series.push({ name: "train", color: "#60a5fa", points: hist.map((e) => [e.step, e.train_loss]) });
      const val = hist.filter((e) => e.val_loss != null).map((e) => [e.step, e.val_loss]);
      if (val.length) series.push({ name: "val", color: "#fbbf24", points: val });
    }
    drawLineChart(chart, series, {
      xLabel: "step",
      yLabel: "loss",
      empty: st.stage === "training" ? "Warte auf den ersten Loss ..." : "Noch kein Training.",
    });
  }
  if ($("liveStageHint")) $("liveStageHint").textContent = st.message || "";
  if ($("liveMetrics")) {
    const kv = [
      ["Stage", st.stage],
      ["Step", extra.step ?? "–"],
      ["Train Loss", fmtNum(extra.train_loss, 4)],
      ["Val Loss", fmtNum(extra.val_loss, 4)],
      ["LR", extra.lr != null ? Number(extra.lr).toExponential(2) : "–"],
      ["Elapsed", fmtDuration(st.elapsed)],
    ];
    $("liveMetrics").innerHTML = kv.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
  }
}

function renderTrainingLive(st) {
  if (!st) return;
  const hist = st.live_history || [];
  const extra = st.extra || {};
  drawLossChart(hist);
  $("trainingSummaryHint").textContent = "Live-Ansicht";
  $("trainingStats").innerHTML = [
    ["Stage", st.stage],
    ["Step", extra.step ?? "–"],
    ["Train Loss", fmtNum(extra.train_loss, 4)],
    ["Val Loss", fmtNum(extra.val_loss, 4)],
    ["LR", extra.lr != null ? Number(extra.lr).toExponential(2) : "–"],
    ["Elapsed", fmtDuration(st.elapsed)],
    ["Status", st.model_ready ? "Modell geladen" : "Training läuft"],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
  const rows = hist.slice(-80).reverse();
  $("historyTable").innerHTML = `
    <thead><tr><th>Step</th><th>Train</th><th>Val</th><th>LR</th><th>Zeit</th></tr></thead>
    <tbody>${rows.map((e) => `
      <tr>
        <td class="num">${e.step}</td>
        <td class="num">${fmtNum(e.train_loss, 4)}</td>
        <td class="num">${fmtNum(e.val_loss, 4)}</td>
        <td class="num">${e.lr != null ? Number(e.lr).toExponential(2) : "–"}</td>
        <td class="num">${fmtDuration(e.elapsed)}</td>
      </tr>`).join("")}</tbody>`;
}


function fmtBig(n) {
  n = Number(n) || 0;
  if (Math.abs(n) >= 1e12) return `${(n / 1e12).toFixed(2)} T`;
  if (Math.abs(n) >= 1e9) return `${(n / 1e9).toFixed(2)} B`;
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(2)} M`;
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)} K`;
  return String(Math.round(n));
}

async function loadModelSummary(useDraft = false) {
  if (S.modelSummaryLoading) return;
  S.modelSummaryLoading = true;
  try {
    let data;
    if (useDraft && S.draftConfig) {
      data = await api("/api/model/summary", {
        method: "POST",
        body: JSON.stringify({ patch: S.draftConfig }),
      });
      if ($("modelSummaryHint")) $("modelSummaryHint").textContent = "für Formular-Entwurf";
    } else {
      data = await api("/api/model/summary");
      if ($("modelSummaryHint")) $("modelSummaryHint").textContent = "für aktuelle Config";
    }
    S.modelSummary = data;
    renderModelSummary(data);
  } catch (err) {
    if (err.readiness) renderReadiness(err.readiness);
    if ($("modelSummaryHint")) {
      $("modelSummaryHint").textContent = `Summary nicht verfügbar: ${err.message || err}`;
    }
  } finally {
    S.modelSummaryLoading = false;
  }
}

function scheduleModelSummary() {
  clearTimeout(S.modelSummaryTimer);
  S.modelSummaryTimer = setTimeout(() => loadModelSummary(true), 650);
}

function renderModelSummary(d) {
  if (!$("modelSummary")) return;
  if (!d) {
    $("modelSummary").innerHTML = `<div class="hint">Noch keine Modell-Summary geladen.</div>`;
    return;
  }
  const c = d.config || {};
  const kv = [
    ["Parameter gesamt", Number(d.total_params || 0).toLocaleString("de-DE")],
    ["Trainierbar", Number(d.trainable_params || 0).toLocaleString("de-DE")],
    ["Nicht trainierbar", Number(d.non_trainable_params || 0).toLocaleString("de-DE")],
    ["Modell fp32", fmtBytes(d.param_bytes_fp32 || 0)],
    ["Modell fp16", fmtBytes(d.param_bytes_fp16 || 0)],
    ["AdamW-Zustand ca.", fmtBytes(d.adamw_state_bytes_estimate || 0)],
    ["Layer", c.n_layers],
    ["Heads", c.n_heads],
    ["d_model", c.d_model],
    ["d_ff", c.d_ff],
    ["Kontext", c.context_length],
    ["Vokabular", d.vocab_size],
    ["Dropout", fmtNum(c.dropout, 2)],
    ["Weight Tying", d.tied_weights ? "ja (lm_head = tok_emb)" : "nein"],
    ["Aktives Checkpoint", `${d.checkpoint_selection || "?"}${d.model_source ? ` (${d.model_source}, Step ${d.model_step ?? "?"})` : ""}`],
    ["Embedding-Params", Number(d.embedding_params || 0).toLocaleString("de-DE")],
    ["Block-Params", Number(d.block_params || 0).toLocaleString("de-DE")],
    ["Final-Norm-Params", Number(d.final_norm_params || 0).toLocaleString("de-DE")],
    ["Head-Params", Number(d.head_params || 0).toLocaleString("de-DE")],
    ["Forward-FLOPs/Token ca.", fmtBig(d.forward_flops_per_token_estimate || 0)],
    ["KV-Cache/Token fp16", fmtBytes(d.kv_cache_bytes_per_token_fp16 || 0)],
    ["KV-Cache Kontext fp16", fmtBytes(d.kv_cache_bytes_context_fp16 || 0)],
  ];
  $("modelSummary").innerHTML = kv.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");

  const blockRows = (d.blocks || []).map((b) => `
    <tr>
      <td class="num">${b.layer}</td>
      <td class="num">${Number(b.params).toLocaleString("de-DE")}</td>
      <td class="num">${Number(b.attn).toLocaleString("de-DE")}</td>
      <td class="num">${Number(b.mlp).toLocaleString("de-DE")}</td>
      <td class="num">${Number(b.norm).toLocaleString("de-DE")}</td>
    </tr>`).join("");
  $("modelBlockTable").innerHTML = `
    <thead><tr><th>Layer</th><th>Params</th><th>Attention</th><th>MLP</th><th>Norm</th></tr></thead>
    <tbody>${blockRows}</tbody>`;

  const moduleRows = (d.modules || []).map((m) => `
    <tr>
      <td>${escapeHtml(m.name)}</td>
      <td class="num">${escapeHtml((m.shape || []).join(" × "))}</td>
      <td class="num">${Number(m.params).toLocaleString("de-DE")}</td>
    </tr>`).join("");
  $("modelModuleTable").innerHTML = `
    <thead><tr><th>Modul</th><th>Shape</th><th>Params</th></tr></thead>
    <tbody>${moduleRows}</tbody>`;

  const lm = d.loaded_model || {};
  const loaded = !!lm.present;
  if ($("modelSourceBadge")) {
    $("modelSourceBadge").textContent = loaded ? `geladen · Step ${lm.step ?? "?"}` : "kein Modell";
    $("modelSourceBadge").className = "badge " + (loaded ? "ok" : "muted");
  }
  if ($("modelLoadedHint")) {
    $("modelLoadedHint").textContent = loaded
      ? `Aktiv: ${lm.source || "unbekannte Quelle"}${lm.live_ready ? " · Live-Spaces berechnet" : ""}`
      : "Noch kein Checkpoint geladen. Die Summary zeigt den aktuellen Config-Entwurf.";
  }
  if ($("modelLoadedInfo")) {
    const rows = loaded ? [
      ["Status", "geladen"],
      ["Checkpoint", lm.source || "–"],
      ["Step", lm.step ?? "–"],
      ["Val Loss", fmtNum(lm.val_loss, 4)],
      ["Parameter (Modell)", Number(lm.total_params || 0).toLocaleString("de-DE")],
      ["Trainierbar (Modell)", Number(lm.trainable_params || 0).toLocaleString("de-DE")],
      ["Vokabular", lm.vocab_size ?? "–"],
      ["Live-Spaces", lm.live_ready ? `${(lm.live_specs || []).length} Layer` : "noch nicht berechnet"],
    ] : [
      ["Status", "kein Modell geladen"],
      ["Hinweis", "Training starten oder Checkpoint laden"],
      ["Config", `${c.n_layers ?? "?"} Layer · d_model ${c.d_model ?? "?"}`],
    ];
    $("modelLoadedInfo").innerHTML = rows
      .map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`)
      .join("");
  }
  if ($("modelSpecTable")) {
    const specs = (d.active_specs && d.active_specs.length)
      ? d.active_specs
      : (lm.live_specs || []);
    $("modelSpecTable").innerHTML = specs.length
      ? `<thead><tr><th>Space</th><th>Layer</th><th>Dim</th><th>Label</th></tr></thead>
         <tbody>${specs.map((s) => `<tr>
           <td>${escapeHtml(s.space)}</td>
           <td class="num">L${s.layer}</td>
           <td class="num">${s.dim}</td>
           <td>${escapeHtml(s.label || "")}</td>
         </tr>`).join("")}</tbody>`
      : `<tbody><tr><td class="hint">Noch keine aktiven Feature-Spaces.</td></tr></tbody>`;
  }
}


function lpcaSpecLabel(spec) {
  const space = spec.space === "mlp" ? "FFN / MLP" : spec.space === "residual" ? "Residual" : spec.space;
  return `${space} · L${spec.layer}`;
}

function populateLpcaSpaces(extraSpecs = []) {
  const sel = $("lpcaSpaceSelect");
  if (!sel) return;
  const spaces = new Set((S.spaces || []).map((s) => s.space));
  extraSpecs.forEach((s) => spaces.add(s.space));
  const list = [...spaces].filter(Boolean);
  sel.innerHTML = `<option value="">Alle Spaces</option>` +
    list.map((space) => `<option value="${escapeHtml(space)}">${escapeHtml(space)}</option>`).join("");
  sel.value = list.includes(S.layerPcaSpace) ? S.layerPcaSpace : "";
  S.layerPcaSpace = sel.value;
}

async function loadLayerPca() {
  if (S.layerPcaLoading) return;
  const req = ++S.layerPcaReq;
  S.layerPcaLoading = true;
  if ($("lpcaLoading")) $("lpcaLoading").textContent = "lade PCA ...";
  try {
    const params = new URLSearchParams({
      sample: String(S.layerPcaSample || 1200),
      k: String(S.layerPcaK || 64),
    });
    if (S.layerPcaSpace) params.set("space", S.layerPcaSpace);
    if (S.layerPcaToken != null && Number.isFinite(Number(S.layerPcaToken))) {
      params.set("token", String(Math.max(0, Math.round(Number(S.layerPcaToken)))));
    }
    const data = await api(`/api/pca/layers?${params.toString()}`);
    if (req !== S.layerPcaReq) return;
    S.layerPca = data;
    populateLpcaSpaces(data.specs || []);
    if ($("lpcaWarning")) $("lpcaWarning").classList.add("hidden");
    renderLayerPca();
  } catch (err) {
    if (req !== S.layerPcaReq) return;
    if ($("lpcaWarning")) {
      const r = err.readiness || {};
      $("lpcaWarning").innerHTML = err.readiness
        ? `<strong>${escapeHtml(r.title || "PCA noch nicht bereit")}</strong><br>${escapeHtml(r.detail || "")}<br><strong>Was tun:</strong> ${escapeHtml(r.actionable || "")}`
        : escapeHtml(String(err.message || err));
      $("lpcaWarning").classList.remove("hidden");
    }
  } finally {
    if (req === S.layerPcaReq) {
      S.layerPcaLoading = false;
      if ($("lpcaLoading")) $("lpcaLoading").textContent = "";
    }
  }
}

function renderLayerPca() {
  const data = S.layerPca;
  const grid = $("lpcaGrid");
  if (!grid) return;
  const specs = data?.specs || [];
  if (!specs.length) {
    grid.innerHTML = `<div class="card"><div class="hint">Noch keine PCA-Layer verfügbar. Starte ein Training oder lade ein Modell.</div></div>`;
    renderLayerPcaTables();
    return;
  }
  grid.innerHTML = specs.map((spec, i) => {
    const pca = spec.pca_explained || [];
    const regions = spec.has_voronoi
      ? `${spec.cells?.length ?? 0} Voronoi-Regionen · k=${spec.k}`
      : `${spec.cells?.length ?? 0} PCA-Grid-Zellen`;
    const sel = spec.selected;
    return `<div class="card pca-card">
      <div class="card-head">
        <h2>${escapeHtml(lpcaSpecLabel(spec))}</h2>
        <span class="badge ${spec.has_voronoi ? "ok" : "warn"}">${spec.has_voronoi ? "Voronoi" : "PCA-Grid"}</span>
      </div>
      <canvas id="lpcaCanvas${i}" class="chart mini"></canvas>
      <div class="pca-meta">
        <span class="badge muted">${spec.dim}D</span>
        <span class="badge muted">${Number(spec.n_train || 0).toLocaleString("de-DE")} train · ${Number(spec.n_val || 0).toLocaleString("de-DE")} val</span>
        <span class="badge muted">${regions}</span>
        <span class="badge muted">PC1 ${pca[0] != null ? fmtPct(pca[0]) : "–"} · PC2 ${pca[1] != null ? fmtPct(pca[1]) : "–"}</span>
        ${sel ? `<span class="badge ok">Token-Region ${sel.cluster_id ?? "–"} · ${fmtPct(sel.cell_fraction)}</span>` : ""}
      </div>
    </div>`;
  }).join("");
  renderLayerPcaCharts();
  renderLayerPcaTables();
}

function genTrajectoryForSpec(key) {
  if (!S.generation) return [];
  const out = [];
  (S.generation.tokens || []).forEach((token, i) => {
    const item = token.voronoi?.[key];
    if (!item || !item.pca) return;
    out.push({
      x: item.pca[0],
      y: item.pca[1],
      z: item.pca[2] ?? 0,
      score: 1 - (item.exact?.nn_percentile ?? 1),
      p_nn: item.exact?.nn_percentile,
      d_nn: item.exact?.d_nn,
      cluster_id: item.coarse?.cluster_id,
      cell_fraction: item.coarse?.cell_fraction,
      p_cell: item.coarse?.p_cell,
      coverage: true,
      token: token.display ?? token.token,
      kind: token.kind,
      step: i,
      tokenIndex: i,
      specKey: key,
      voro: true,
    });
  });
  return out;
}

function renderLayerPcaCharts() {
  const data = S.layerPca;
  if (!data) return;
  (data.specs || []).forEach((spec, i) => {
    const canvas = $(`lpcaCanvas${i}`);
    if (!canvas) return;
    const key = `${spec.space}:L${spec.layer}`;
    const cells = (spec.cells || []).map((c) => ({
      key: c.cluster_id,
      center: c.center,
      count: c.count,
      fraction: c.fraction,
    }));
    const traj = S.layerPcaShowGen ? genTrajectoryForSpec(key) : [];
    const pca = spec.pca_explained || [];
    const densityMax = Math.max(0.0001, ...(spec.points || []).map((p) => Number(p.cell_fraction) || 0));
    drawScatter(canvas, {
      background: spec.background,
      points: spec.points || [],
      viz: { cells, dims: 2, density: null },
      colorBy: S.layerPcaColor,
      densityMax,
      showVoronoi: S.layerPcaShowVoronoi,
      showDensity: false,
      showTokens: S.layerPcaShowTokens,
      trajectory: traj,
      trajectoryColor: (p) => likenessColor(p.score ?? 0),
      highlight: spec.selected ? { x: spec.selected.x, y: spec.selected.y, token: spec.selected.token } : null,
      xLabel: `PC1${pca[0] != null ? ` (${fmtPct(pca[0])})` : ""}`,
      yLabel: `PC2${pca[1] != null ? ` (${fmtPct(pca[1])})` : ""}`,
      onMetricClick: (item) => {
        if (item.idx == null) return;
        S.layerPcaToken = item.idx;
        if ($("lpcaTokenInput")) $("lpcaTokenInput").value = String(item.idx);
        loadLayerPca();
      },
      onTrajectoryClick: (item) => selectGenToken(item.tokenIndex, item.specKey),
    });
  });
}

function renderLayerPcaTables() {
  const data = S.layerPca;
  const specs = data?.specs || [];
  const token = data?.token;
  if ($("lpcaTokenHint")) {
    $("lpcaTokenHint").textContent = token
      ? `Token "${token.token}" · Index ${token.idx} · ${token.split === 1 ? "val" : token.split === 0 ? "train" : "?"}`
      : "Klicke einen Punkt in einer Karte oder setze einen Token-Index.";
  }
  if ($("lpcaLayerHint")) {
    $("lpcaLayerHint").textContent = `${specs.length} Layer · Quelle ${data?.source === "live" ? "Live" : "Volle Daten"}`;
  }
  if ($("lpcaNeighborHint")) {
    $("lpcaNeighborHint").textContent = token
      ? "Nächste Voronoi-Regionen in der PCA-Ebene; grün = Region des Tokens."
      : "Nachbarschaft in der PCA-Ebene";
  }

  if ($("lpcaTokenTable")) {
    if (!token) {
      $("lpcaTokenTable").innerHTML = `<tbody><tr><td class="hint">Kein Token gewählt.</td></tr></tbody>`;
    } else {
      const rows = specs.map((spec) => {
        const sel = spec.selected;
        if (!sel) {
          return `<tr><td>${escapeHtml(lpcaSpecLabel(spec))}</td><td class="num">–</td><td class="num">–</td><td class="num">–</td><td class="num">–</td><td>–</td><td class="num">–</td><td class="hint">–</td></tr>`;
        }
        const ex = sel.exact || {};
        const neighbors = (sel.neighbors || [])
          .filter((n) => !n.is_selected)
          .slice(0, 4)
          .map((n) => `#${n.cluster_id}${n.token ? ` ${n.token}` : ""} (${fmtPct(n.fraction)})`)
          .join(" · ");
        return `<tr>
          <td>${escapeHtml(lpcaSpecLabel(spec))}</td>
          <td class="num">${sel.cluster_id ?? "–"}</td>
          <td class="num">${fmtPct(sel.cell_fraction)}</td>
          <td class="num">${fmtNum(sel.distance, 3)}</td>
          <td class="num">${sel.p_cell != null ? fmtNum(sel.p_cell, 3) : "–"}</td>
          <td>${ex.seed_token != null ? escapeHtml(ex.seed_token) : "–"}</td>
          <td class="num">${ex.d_nn != null ? fmtNum(ex.d_nn, 4) : "–"}</td>
          <td class="hint">${neighbors || "–"}</td>
        </tr>`;
      }).join("");
      $("lpcaTokenTable").innerHTML = `
        <thead><tr><th>Layer</th><th>Region</th><th>Zellanteil</th><th>Distanz</th><th>p_cell</th><th>Exakter Seed</th><th>d_nn</th><th>Nachbarregionen</th></tr></thead>
        <tbody>${rows}</tbody>`;
    }
  }

  if ($("lpcaLayerTable")) {
    const rows = specs.map((spec) => {
      const pca = spec.pca_explained || [];
      const sel = spec.selected;
      return `<tr>
        <td>${escapeHtml(lpcaSpecLabel(spec))}</td>
        <td class="num">${spec.dim}</td>
        <td class="num">${Number(spec.n_train || 0).toLocaleString("de-DE")}</td>
        <td class="num">${Number(spec.n_val || 0).toLocaleString("de-DE")}</td>
        <td class="num">${spec.cells?.length ?? 0}</td>
        <td class="num">${fmtPct(pca[0])}</td>
        <td class="num">${fmtPct(pca[1])}</td>
        <td class="num">${sel ? sel.cluster_id ?? "–" : "–"}</td>
        <td class="num">${sel ? fmtPct(sel.cell_fraction) : "–"}</td>
      </tr>`;
    }).join("");
    $("lpcaLayerTable").innerHTML = `
      <thead><tr><th>Layer</th><th>Dim</th><th>Train</th><th>Val</th><th>Regionen</th><th>PC1</th><th>PC2</th><th>Token-Region</th><th>Zellanteil</th></tr></thead>
      <tbody>${rows}</tbody>`;
  }

  if ($("lpcaNeighbors")) {
    if (!token) {
      $("lpcaNeighbors").innerHTML = `<span class="hint">Kein Token gewählt.</span>`;
    } else {
      const chips = specs.filter((s) => s.selected).map((spec) => {
        const sel = spec.selected;
        return (sel.neighbors || []).slice(0, 6).map((n) => `
          <span class="region-chip ${n.is_selected ? "selected" : ""}">
            <span class="swatch" style="background:${catColor(n.cluster_id)}"></span>
            <strong>${escapeHtml(lpcaSpecLabel(spec))}</strong> · Region ${n.cluster_id}
            <span class="mono">${n.token ? `${escapeHtml(String(n.token).trim())} · ` : ""}${fmtPct(n.fraction)} · d ${fmtNum(n.distance_2d, 3)}</span>
          </span>`).join("");
      }).join("");
      $("lpcaNeighbors").innerHTML = chips || `<span class="hint">Keine Regionen gefunden.</span>`;
    }
  }
}

function frequencyColor(t, alpha = 1) {
  t = clamp(Number(t) || 0, 0, 1);
  const hue = 215 - 165 * t;
  const light = 45 + 18 * t;
  return alpha >= 1 ? `hsl(${hue} 88% ${light}%)` : `hsla(${hue}, 88%, ${light}%, ${alpha})`;
}

function populateUniverseSpaces(specs = []) {
  const sel = $("universeSpace");
  if (!sel) return;
  const order = S.config?.activations?.spaces || ["residual", "attention", "mlp", "logits"];
  const spaces = [...new Set(specs.map((s) => s.space))].sort(
    (a, b) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99)
  );
  sel.innerHTML = spaces.map((space) => {
    const label = space === "residual" ? "Residualstrom" : space === "mlp" ? "FFN / MLP" : space;
    return `<option value="${escapeHtml(space)}">${escapeHtml(label)}</option>`;
  }).join("");
  if (!spaces.includes(S.universeSpace)) {
    S.universeSpace = spaces.includes("residual") ? "residual" : spaces[0] || "residual";
  }
  sel.value = S.universeSpace;
}

async function loadUniverse() {
  if (S.universeLoading) return;
  const req = ++S.universeReq;
  S.universeLoading = true;
  if ($("universeStatus")) $("universeStatus").textContent = "lade Layer/PCA ...";
  try {
    const k = Number(S.universeK || S.config?.voronoi?.k_per_layer || 64);
    const params = new URLSearchParams({
      dims: "3",
      points: "0",
      max_points: "all",
      sample: "200",
      k: String(k),
    });
    const data = await api(`/api/pca/layers?${params.toString()}`);
    if (req !== S.universeReq) return;
    S.universe = data;
    populateUniverseSpaces(data.specs || []);
    if ($("universeSource")) {
      const full = data.source === "full" || data.source_meta?.full;
      $("universeSource").textContent = `${data.source === "live" ? "Live" : "Volle Daten"} · ${data.specs?.length || 0} Layer`;
      $("universeSource").className = "badge " + (data.source === "full" ? "ok" : "warn");
    }
    if ($("universeStatus")) $("universeStatus").textContent = "";
    renderUniverseCharts();
  } catch (err) {
    if (req !== S.universeReq) return;
    if ($("universeStatus")) $("universeStatus").textContent = `Universum nicht verfügbar: ${err.message || err}`;
  } finally {
    if (req === S.universeReq) S.universeLoading = false;
  }
}

async function buildUniverse() {
  const fullReady = Boolean(S.status?.ready || (S.status?.live?.ready && S.status?.live?.meta?.full));
  if (fullReady) {
    await loadUniverse();
    toast("Universum aus den aktuellen vollen Daten neu geladen.", "ok");
    return;
  }
  if (!S.status?.model_ready) {
    toast("Kein Modell geladen. Training starten oder Checkpoint laden.", "error");
    return;
  }
  try {
    if ($("btnUniverseBuild")) $("btnUniverseBuild").disabled = true;
    await api("/api/live/build", { method: "POST", body: JSON.stringify({ full: true }) });
    toast("Volles Universum für das aktuelle Modell wird im Hintergrund berechnet.", "ok");
    pollStatus();
  } catch (err) {
    toast(`Universum-Berechnung fehlgeschlagen: ${err.message || err}`, "error");
  } finally {
    if ($("btnUniverseBuild")) $("btnUniverseBuild").disabled = false;
  }
}

function renderUniverseCharts() {
  const data = S.universe;
  const canvas = $("genUniverse");
  if (!canvas) return;
  if (!data || !(data.specs || []).length) {
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#080d13";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#92a2b5";
    ctx.font = "13px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Noch keine Layer-Daten. Training/Checkpoint laden oder Universum berechnen.", w / 2, h / 2);
    return;
  }
  drawUniverse3D(canvas, {
    specs: data.specs,
    generation: S.generation,
    space: S.universeSpace,
    showBubbles: S.universeShowBubbles,
    showPaths: S.universeShowPaths,
    showLabels: S.universeShowLabels,
  });
  if ($("universeLegend")) {
    const items = [
      ["seltene Region", frequencyColor(0)],
      ["häufige Region", frequencyColor(1)],
      ["aktueller Token-Pfad", "#fbbf24"],
      ["Layer-Würfel", "rgba(146,162,181,0.55)"],
    ];
    $("universeLegend").innerHTML = items.map(([label, color]) => `
      <span class="item"><span class="swatch" style="background:${color}"></span>${escapeHtml(label)}</span>
    `).join("");
  }
  if ($("universeHint")) {
    const token = S.generation?.tokens?.[S.selectedGen?.i];
    if (token) {
      const pathSpecs = (data.specs || [])
        .filter((spec) => spec.space === S.universeSpace)
        .sort((a, b) => Number(a.layer) - Number(b.layer));
      const parts = pathSpecs.map((spec) => {
        const key = `${spec.space}:L${spec.layer}`;
        const voro = token.voronoi?.[key];
        const grid = token.specs?.[key];
        const cid = voro?.coarse?.cluster_id ?? grid?.cluster_id;
        const frac = voro?.coarse?.cell_fraction ?? grid?.cell_fraction;
        return `L${spec.layer}: Region ${cid ?? "–"}${frac != null ? ` (${fmtPct(frac)})` : ""}`;
      });
      $("universeHint").textContent = parts.length
        ? `Pfad "${String(token.display ?? token.token ?? "").trim()}" · ${parts.join(" · ")}`
        : "Layer-Würfel mit PCA-Seifenblasen";
    } else {
      $("universeHint").textContent = "Layer-Würfel mit PCA-Seifenblasen · Klick/Play im Generator zeigt den Token-Pfad";
    }
  }
}

function universeSpecKey(spec) {
  return `${spec.space}:L${spec.layer}`;
}

function drawUniverse3D(canvas, opts) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (w < 20 || h < 20) return;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#070b10";
  ctx.fillRect(0, 0, w, h);

  const specs = (opts.specs || []).filter((s) => (s.cells || []).length || s.has_voronoi);
  if (!specs.length) return;
  const spaceOrder = S.config?.activations?.spaces || ["residual", "attention", "mlp", "logits"];
  const layerIndices = [...new Set(specs.map((s) => Number(s.layer)))].sort((a, b) => a - b);
  const spaceList = [...new Set(specs.map((s) => s.space))].sort(
    (a, b) => (spaceOrder.indexOf(a) + 1 || 99) - (spaceOrder.indexOf(b) + 1 || 99)
  );
  const cubeSize = 1.0;
  const gapX = 0.28;
  const gapY = 0.38;
  const positions = new Map();
  specs.forEach((spec) => {
    const li = layerIndices.indexOf(Number(spec.layer));
    const si = spaceList.indexOf(spec.space);
    const x = (si - (spaceList.length - 1) / 2) * (cubeSize + gapX);
    const y = (li - (layerIndices.length - 1) / 2) * (cubeSize + gapY);
    positions.set(universeSpecKey(spec), { x, y, z: 0, spec, li, si });
  });

  const allGenTokens = opts.generation?.tokens || [];
  const stepLimit = Number.isFinite(Number(S.step)) ? Number(S.step) : allGenTokens.length;
  const genTokens = allGenTokens.slice(0, Math.max(0, stepLimit));
  const bounds = new Map();
  specs.forEach((spec) => {
    const key = universeSpecKey(spec);
    const pts = [];
    (spec.cells || []).forEach((cell) => {
      const c = cell.center3 || cell.center || [];
      if (c.length >= 3) pts.push([Number(c[0]), Number(c[1]), Number(c[2])]);
      else if (c.length >= 2) pts.push([Number(c[0]), Number(c[1]), 0]);
    });
    genTokens.forEach((token) => {
      const item = token.specs?.[key];
      if (item?.pca?.length >= 2) {
        pts.push([Number(item.pca[0]), Number(item.pca[1]), Number(item.pca[2] ?? 0)]);
      }
    });
    if (!pts.length) {
      bounds.set(key, { min: [-1, -1, -1], max: [1, 1, 1] });
      return;
    }
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    pts.forEach((p) => {
      for (let d = 0; d < 3; d++) {
        if (Number.isFinite(p[d])) {
          min[d] = Math.min(min[d], p[d]);
          max[d] = Math.max(max[d], p[d]);
        }
      }
    });
    for (let d = 0; d < 3; d++) {
      if (!Number.isFinite(min[d]) || !Number.isFinite(max[d]) || max[d] - min[d] < 1e-9) {
        min[d] = -1;
        max[d] = 1;
      }
      const pad = (max[d] - min[d]) * 0.06;
      min[d] -= pad;
      max[d] += pad;
    }
    bounds.set(key, { min, max });
  });

  const norm = (spec, pca) => {
    const key = universeSpecKey(spec);
    const b = bounds.get(key);
    const out = [0, 0, 0];
    for (let d = 0; d < 3; d++) {
      const v = Number(pca?.[d] ?? 0);
      out[d] = ((v - b.min[d]) / (b.max[d] - b.min[d])) - 0.5;
    }
    return out;
  };

  const extent = Math.max(
    1.2,
    ((Math.max(1, layerIndices.length) - 1) * (cubeSize + gapY) + cubeSize) / 2,
    ((Math.max(1, spaceList.length) - 1) * (cubeSize + gapX) + cubeSize) / 2
  );
  const { rx, ry, zoom } = S.universeRot;
  const cosY = Math.cos(ry), sinY = Math.sin(ry);
  const cosX = Math.cos(rx), sinX = Math.sin(rx);
  const cx = w / 2;
  const cy = h / 2 + 8;
  const scale = Math.min(w, h) * 0.42 * zoom / extent;
  const project = (p) => {
    const x1 = p[0] * cosY + p[2] * sinY;
    const z1 = -p[0] * sinY + p[2] * cosY;
    const y1 = p[1] * cosX - z1 * sinX;
    const z2 = p[1] * sinX + z1 * cosX;
    const persp = 1 / (1 - z2 * 0.10);
    return { px: cx + x1 * scale * persp, py: cy - y1 * scale * persp, depth: z2, persp };
  };
  const local = (pos, p) => [pos.x + p[0], pos.y + p[1], pos.z + p[2]];

  const cubeCorners = [
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
  ];
  const cubeEdges = [
    [0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7],
  ];

  positions.forEach((pos) => {
    const corners = cubeCorners.map((c) => project(local(pos, c)));
    ctx.strokeStyle = "rgba(120,150,180,0.26)";
    ctx.lineWidth = 1;
    cubeEdges.forEach(([a, b]) => {
      ctx.beginPath();
      ctx.moveTo(corners[a].px, corners[a].py);
      ctx.lineTo(corners[b].px, corners[b].py);
      ctx.stroke();
    });
    if (opts.showLabels) {
      const labelPos = project(local(pos, [0, 0.63, 0]));
      ctx.fillStyle = "rgba(203,213,225,0.85)";
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "center";
      const n = pos.spec.space === "mlp" ? "FFN" : pos.spec.space;
      ctx.fillText(`${n} L${pos.spec.layer}`, labelPos.px, labelPos.py);
    }
  });

  const globalMaxFraction = Math.max(
    0.0001,
    ...specs.flatMap((spec) => (spec.cells || []).map((c) => Number(c.fraction) || 0))
  );
  const bubbleDraws = [];
  if (opts.showBubbles) {
    positions.forEach((pos) => {
      (pos.spec.cells || []).forEach((cell) => {
        const c = cell.center3 || cell.center || [];
        if (c.length < 2) return;
        const p = local(pos, norm(pos.spec, c));
        const projected = project(p);
        const frac = Number(cell.fraction) || 0;
        const t = Math.sqrt(frac / globalMaxFraction);
        const radiusWorld = 0.028 + 0.12 * Math.sqrt(frac / globalMaxFraction);
        const radiusPx = Math.max(1.5, radiusWorld * scale * projected.persp);
        bubbleDraws.push({
          px: projected.px,
          py: projected.py,
          r: radiusPx,
          depth: projected.depth,
          color: frequencyColor(t),
          cell,
          spec: pos.spec,
        });
      });
    });
    bubbleDraws.sort((a, b) => a.depth - b.depth);
    bubbleDraws.forEach((b) => {
      const t = Math.sqrt((Number(b.cell?.fraction) || 0) / globalMaxFraction);
      const grad = ctx.createRadialGradient(b.px - b.r * 0.32, b.py - b.r * 0.32, b.r * 0.12, b.px, b.py, b.r);
      grad.addColorStop(0, frequencyColor(t, 0.92));
      grad.addColorStop(1, frequencyColor(t, 0.24));
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(b.px, b.py, b.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.18)";
      ctx.lineWidth = 0.7;
      ctx.stroke();
    });
  }

  const pathSpecs = specs
    .filter((spec) => spec.space === opts.space)
    .sort((a, b) => Number(a.layer) - Number(b.layer));
  if (opts.showPaths && genTokens.length && pathSpecs.length) {
    const paths = [];
    genTokens.forEach((token, ti) => {
      const pts = [];
      pathSpecs.forEach((spec) => {
        const item = token.specs?.[universeSpecKey(spec)];
        const pca = item?.pca;
        if (!pca || pca.length < 2) return;
        const pos = positions.get(universeSpecKey(spec));
        if (!pos) return;
        pts.push({
          ...project(local(pos, norm(spec, pca))),
          spec,
          item,
        });
      });
      if (pts.length > 1) paths.push({ token, ti, pts });
    });
    paths.forEach(({ token, ti, pts }) => {
      const current = S.selectedGen?.i === ti || (S.selectedGen == null && ti === genTokens.length - 1);
      ctx.strokeStyle = current ? "rgba(251,191,36,0.95)" : "rgba(147,197,253,0.22)";
      ctx.lineWidth = current ? 2.4 : 0.9;
      ctx.beginPath();
      pts.forEach((p, i) => {
        if (i === 0) ctx.moveTo(p.px, p.py);
        else ctx.lineTo(p.px, p.py);
      });
      ctx.stroke();
      if (current) {
        pts.forEach((p) => {
          ctx.fillStyle = "#fbbf24";
          ctx.strokeStyle = "#0b0f14";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(p.px, p.py, 4, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        });
        const last = pts[pts.length - 1];
        const label = String(token.display ?? token.token ?? "").trim();
        if (label && last) {
          ctx.font = "10px ui-monospace, monospace";
          ctx.textAlign = "left";
          ctx.lineWidth = 3;
          ctx.strokeStyle = "rgba(8,13,19,0.9)";
          ctx.strokeText(label, last.px + 7, last.py - 7);
          ctx.fillStyle = "#fde68a";
          ctx.fillText(label, last.px + 7, last.py - 7);
        }
      }
    });
  }

  ctx.fillStyle = "rgba(146,162,181,0.9)";
  ctx.font = "10px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("3D · ziehen zum Drehen · Mausrad zoomt · Doppelklick reset", 12, 18);

  canvas._universeBubbles = bubbleDraws;
  attachUniverseInteractions(canvas);
}

function attachUniverseInteractions(canvas) {
  const tip = $("tooltip");
  canvas.onmousedown = () => { canvas._dragMoved = 0; };
  canvas.onmousemove = (ev) => {
    if (ev.buttons === 1) {
      const dx = ev.movementX || 0;
      const dy = ev.movementY || 0;
      canvas._dragMoved = (canvas._dragMoved || 0) + Math.abs(dx) + Math.abs(dy);
      S.universeRot.ry += dx * 0.008;
      S.universeRot.rx = clamp(S.universeRot.rx + dy * 0.008, -1.45, 1.45);
      renderUniverseCharts();
      return;
    }
    const bubbles = canvas._universeBubbles || [];
    if (!bubbles.length) return;
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    let best = null;
    let bestD = Infinity;
    for (const b of bubbles) {
      const d = (b.px - mx) ** 2 + (b.py - my) ** 2;
      if (d <= b.r * b.r && d < bestD) {
        bestD = d;
        best = b;
      }
    }
    if (!best) {
      tip.classList.add("hidden");
      canvas.style.cursor = "grab";
      return;
    }
    canvas.style.cursor = "pointer";
    const cell = best.cell || {};
    tip.innerHTML = `<div><strong>${escapeHtml(best.spec.space)} L${best.spec.layer}</strong> · Region ${cell.cluster_id ?? "–"}</div>
      <div class="mono">${cell.token ? `${escapeHtml(String(cell.token).trim())} · ` : ""}Häufigkeit ${fmtPct(cell.fraction)}</div>
      <div class="mono">${Number(cell.count || 0).toLocaleString("de-DE")} Tokens</div>`;
    tip.style.left = `${ev.clientX + 14}px`;
    tip.style.top = `${ev.clientY + 14}px`;
    tip.classList.remove("hidden");
  };
  canvas.onmouseleave = () => { tip.classList.add("hidden"); canvas.style.cursor = "grab"; };
  canvas.onwheel = (ev) => {
    ev.preventDefault();
    const factor = ev.deltaY < 0 ? 1.1 : 0.9;
    S.universeRot.zoom = clamp(S.universeRot.zoom * factor, 0.35, 3.2);
    renderUniverseCharts();
  };
  canvas.ondblclick = () => {
    S.universeRot = { rx: -0.28, ry: 0.62, zoom: 1 };
    renderUniverseCharts();
  };
  canvas.style.cursor = "grab";
}

function scheduleClusterApply() {
  clearTimeout(S.clusterApplyTimer);
  S.clusterApplyTimer = setTimeout(() => {
    if (S.status?.running) {
      loadSpace();
    } else {
      applyClusterControls();
    }
  }, 700);
}

function densityColor(v) {
  v = clamp(Number(v) || 0, 0, 1);
  const hue = 210 - 80 * v;
  return `hsl(${hue} 82% ${42 + 28 * v}%)`;
}

function hitColor(v) {
  v = clamp(Number(v) || 0, 0, 1);
  const hue = 215 - 65 * v;
  return `hsl(${hue} 85% ${48 + 18 * v}%)`;
}

async function loadVoronoiLayers() {
  if (S.voronoiLoading) return;
  S.voronoiLoading = true;
  if ($("voroLoading")) $("voroLoading").textContent = "lade Voronoi ...";
  try {
    if (!S.voronoiKInitialized && S.config?.voronoi?.k_per_layer) {
      S.voronoiK = Number(S.config.voronoi.k_per_layer);
      S.voronoiKInitialized = true;
    }
    const res = await api(`/api/voronoi/layers?k=${S.voronoiK}`);
    S.voronoiLayers = res.layers || [];
    S.voronoiSource = res.source || null;
    if (!S.voronoiLayers.length) {
      if ($("voroWarning")) {
        const r = res.readiness || {};
        $("voroWarning").innerHTML = `<strong>${escapeHtml(r.title || "Voronoi noch nicht bereit")}</strong><br>${escapeHtml(r.detail || "")}<br><strong>Was tun:</strong> ${escapeHtml(r.actionable || "")}`;
        $("voroWarning").classList.remove("hidden");
      }
      return;
    }
    if ($("voroWarning")) $("voroWarning").classList.add("hidden");
    const spaces = [...new Set(S.voronoiLayers.map((x) => x.space || "residual"))];
    if (!spaces.includes(S.voronoiSpace)) {
      S.voronoiSpace = spaces.includes("residual") ? "residual" : spaces[0];
    }
    populateVoroSpacesAndLayers();
    if ($("voroKInput") && !document.activeElement?.matches?.("#voroKInput")) {
      $("voroKInput").value = String(S.voronoiK);
    }
    if ($("voroSourceBadge")) {
      $("voroSourceBadge").textContent = `${res.source === "live" ? "Live" : "Volle Daten"} · ${S.voronoiLayers.length} Layer · ${spaces.length} Spaces`;
      $("voroSourceBadge").className = "badge " + (res.source === "live" ? "warn" : "ok");
    }
    await loadVoronoiLayer();
  } catch (err) {
    if (err.readiness) {
      if ($("voroWarning")) {
        const r = err.readiness;
        $("voroWarning").innerHTML = `<strong>${escapeHtml(r.title || "Voronoi nicht bereit")}</strong><br>${escapeHtml(r.detail || "")}<br><strong>Was tun:</strong> ${escapeHtml(r.actionable || "")}`;
        $("voroWarning").classList.remove("hidden");
      }
    } else if ($("voroWarning")) {
      $("voroWarning").textContent = String(err.message || err);
      $("voroWarning").classList.remove("hidden");
    }
  } finally {
    S.voronoiLoading = false;
    if ($("voroLoading")) $("voroLoading").textContent = "";
  }
}

function populateVoroSpacesAndLayers() {
  const spaceSel = $("voroSpaceSelect");
  if (!spaceSel) return;
  const spaces = [...new Set(S.voronoiLayers.map((x) => x.space || "residual"))];
  spaceSel.innerHTML = spaces
    .map((space) => `<option value="${space}">${space === "residual" ? "Residualstrom" : space === "mlp" ? "FFN / MLP" : space}</option>`)
    .join("");
  spaceSel.value = S.voronoiSpace;
  const layers = S.voronoiLayers
    .filter((x) => (x.space || "residual") === S.voronoiSpace)
    .map((x) => Number(x.layer))
    .sort((a, b) => a - b);
  if (!layers.includes(Number(S.voronoiSelectedLayer))) {
    S.voronoiSelectedLayer = layers.includes(1) ? 1 : layers[0] ?? null;
  }
  const sel = $("voroLayerSelect");
  sel.innerHTML = S.voronoiLayers
    .filter((x) => (x.space || "residual") === S.voronoiSpace)
    .sort((a, b) => Number(a.layer) - Number(b.layer))
    .map((x) => `<option value="${x.layer}">${S.voronoiSpace === "mlp" ? "FFN" : S.voronoiSpace} L${x.layer} · k=${x.k}</option>`)
    .join("");
  if (S.voronoiSelectedLayer != null) sel.value = String(S.voronoiSelectedLayer);
}

async function loadVoronoiLayer() {
  if (!S.voronoiLayers.length) return;
  const layer = Number($("voroLayerSelect").value || S.voronoiSelectedLayer);
  const space = $("voroSpaceSelect")?.value || S.voronoiSpace || "residual";
  const k = Number($("voroKInput").value) || S.voronoiK || 64;
  const sample = Number($("voroSampleSelect").value) || S.voronoiSample || 6000;
  S.voronoiSpace = space;
  S.voronoiSelectedLayer = layer;
  S.voronoiK = k;
  S.voronoiSample = sample;
  const req = ++S.voronoiReq;
  S.voronoiLoading = true;
  if ($("voroLoading")) $("voroLoading").textContent = "aktualisiere Regionen ...";
  try {
    const data = await api(`/api/voronoi/layer?space=${encodeURIComponent(space)}&layer=${layer}&k=${k}&sample=${sample}&pca_dims=2`);
    if (req !== S.voronoiReq) return;
    S.voronoiLayerData = data;
    renderVoronoi();
    if ($("voroWarning")) $("voroWarning").classList.add("hidden");
  } catch (err) {
    if (req !== S.voronoiReq) return;
    if (err.readiness) {
      if ($("voroWarning")) {
        const r = err.readiness;
        $("voroWarning").innerHTML = `<strong>${escapeHtml(r.title || "Voronoi nicht bereit")}</strong><br>${escapeHtml(r.detail || "")}<br><strong>Was tun:</strong> ${escapeHtml(r.actionable || "")}`;
        $("voroWarning").classList.remove("hidden");
      }
    } else if ($("voroWarning")) {
      $("voroWarning").textContent = String(err.message || err);
      $("voroWarning").classList.remove("hidden");
    }
  } finally {
    if (req === S.voronoiReq) {
      S.voronoiLoading = false;
      if ($("voroLoading")) $("voroLoading").textContent = "";
    }
  }
}

function renderVoronoi() {
  if (!S.voronoiLayerData) return;
  renderVoronoiInfo();
  renderVoronoiCharts();
  renderVoronoiClusterTable();
  renderVoronoiHitMap();
  renderVoronoiLayerTable();
  renderVoronoiSeedTable();
}

function renderVoronoiCharts() {
  renderVoronoiScatter();
  renderVoronoiLegend();
}

function voronoiTrajectory() {
  if (!S.generation || !S.voronoiLayerData) return [];
  const layer = S.voronoiLayerData.layer;
  const space = S.voronoiLayerData.space || "residual";
  const key = `${space}:L${layer}`;
  const out = [];
  S.generation.tokens.forEach((token, i) => {
    const item = token.voronoi?.[key];
    if (!item || !item.pca) return;
    out.push({
      x: item.pca[0],
      y: item.pca[1],
      z: item.pca[2] ?? 0,
      score: 1 - (item.exact?.nn_percentile ?? 1),
      p_nn: item.exact?.nn_percentile,
      d_nn: item.exact?.d_nn,
      cluster_id: item.coarse?.cluster_id,
      cell_fraction: item.coarse?.cell_fraction,
      p_cell: item.coarse?.p_cell,
      coverage: true,
      token: token.display ?? token.token,
      kind: token.kind,
      step: i,
      tokenIndex: i,
      specKey: key,
      voro: true,
    });
  });
  return out;
}

function renderVoronoiScatter() {
  const data = S.voronoiLayerData;
  if (!data) return;
  const traj = voronoiTrajectory();
  const points = data.points || [];
  const cells = (data.cells || []).map((c) => ({
    key: c.cluster_id,
    center: c.center,
    count: c.count,
    fraction: c.fraction,
  }));
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const add = (x, y) => {
    if (Number.isFinite(x)) { minX = Math.min(minX, x); maxX = Math.max(maxX, x); }
    if (Number.isFinite(y)) { minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
  };
  points.forEach((p) => add(p.x, p.y));
  cells.forEach((c) => { add(c.center?.[0], c.center?.[1]); });
  traj.forEach((p) => add(p.x, p.y));
  if (!Number.isFinite(minX)) { minX = -1; maxX = 1; minY = -1; maxY = 1; }
  const densityMax = Math.max(0.0001, ...points.map((p) => Number(p.cell_fraction) || 0));
  const viz = {
    cells,
    low: [minX, minY],
    high: [maxX, maxY],
    dims: 2,
    density: null,
  };
  const pca = data.pca_explained || [];
  drawScatter($("voroScatter"), {
    background: null,
    points,
    viz,
    bounds: { x: [minX, maxX], y: [minY, maxY] },
    colorBy: S.voronoiColor,
    densityMax,
    showVoronoi: S.voronoiShowCells,
    showDensity: false,
    showTokens: S.voronoiShowTokens,
    trajectoryColor: (p) => likenessColor(p.score ?? 0),
    trajectory: traj,
    xLabel: `PC1${pca[0] != null ? ` (${fmtPct(pca[0])})` : ""}`,
    yLabel: `PC2${pca[1] != null ? ` (${fmtPct(pca[1])})` : ""}`,
    onMetricClick: (item) => inspectVoroPoint(item),
    onTrajectoryClick: (item) => selectGenToken(item.tokenIndex, item.specKey),
  });
  const spaceLabel = (data.space || "residual") === "mlp" ? "FFN / MLP" : (data.space || "residual") === "residual" ? "Residualstrom" : data.space;
  $("voroTitle").textContent = `Voronoi · ${spaceLabel} L${data.layer} · k=${data.k}`;
  $("voroHint").textContent = `${sourcesLabel(data)} · ${Number(data.n_train).toLocaleString("de-DE")} exakte Trainingspunkte · ${data.cells?.length ?? 0} Regionen`;
}

function sourcesLabel(data) {
  return data.source === "live" ? "Live" : "Volle Daten";
}

function renderVoronoiInfo() {
  const data = S.voronoiLayerData;
  if (!data) return;
  const ex = data.exact_calibration || {};
  $("voroExactInfo").innerHTML = [
    ["Trainingspunkte", Number(data.n_train).toLocaleString("de-DE")],
    ["Dimension", data.dim],
    ["Kalibrierung", `${ex.n ?? 0} Trainingspunkte`],
    ["NN p10", fmtNum(ex.p10, 4)],
    ["NN Median", fmtNum(ex.median, 4)],
    ["NN p90", fmtNum(ex.p90, 4)],
    ["Quelle", sourcesLabel(data)],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
  $("voroCoarseInfo").innerHTML = [
    ["k Regionen", data.k],
    ["Belegte Regionen", data.cells?.length ?? 0],
    ["Größte Region", fmtPct(data.cells?.[0]?.fraction)],
    ["PCA erklärt", (data.pca_explained || []).map((v) => fmtPct(v)).join(" / ")],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
}

function inspectVoroPoint(item) {
  if (!$("voroPointInfo")) return;
  $("voroPointInfo").innerHTML = `
    <div><strong>${escapeHtml(item.token || "")}</strong> <span class="mono">#${item.token_id ?? "?"}</span></div>
    <div>Grobe Region <strong>${item.cluster_id ?? "–"}</strong> · Zellanteil ${fmtPct(item.cell_fraction)}</div>
  `;
}

function renderVoronoiClusterTable() {
  const data = S.voronoiLayerData;
  if (!data || !$("voroClusterTable")) return;
  const key = `${data.space || "residual"}:L${data.layer}`;
  const genLayer = S.generation?.voronoi?.layers?.[key];
  const hitMap = new Map((genLayer?.hit_clusters || []).map((c) => [c.cluster_id, c]));
  const rows = (data.cells || []).map((c) => {
    const hit = hitMap.get(c.cluster_id);
    return `<tr>
      <td class="num">${c.cluster_id}</td>
      <td>${escapeHtml(String(c.token ?? "").trim() || "–")}</td>
      <td class="num">${Number(c.count).toLocaleString("de-DE")}</td>
      <td class="num">${fmtPct(c.fraction)}</td>
      <td class="num">${fmtNum(c.radius_q95, 3)}</td>
      <td class="num">${fmtNum(c.mean_distance, 3)}</td>
      <td class="num">${hit ? hit.hit_count : "–"}</td>
      <td>${hit ? "ja" : "nein"}</td>
    </tr>`;
  }).join("");
  $("voroClusterTable").innerHTML = `
    <thead><tr><th>Region</th><th>Beispiel-Token</th><th>Train count</th><th>Anteil</th><th>Radius q95</th><th>Mean dist</th><th>Gen hits</th><th>Getroffen</th></tr></thead>
    <tbody>${rows}</tbody>`;
}

function renderVoronoiHitMap() {
  const layers = S.voronoiLayers
    .filter((x) => (x.space || "residual") === S.voronoiSpace)
    .sort((a, b) => Number(a.layer) - Number(b.layer));
  if (!layers.length) return;
  const cols = Math.max(...layers.map((l) => Number(l.k) || 0));
  const rowLabels = layers.map((l) => `${(l.space || "residual") === "mlp" ? "FFN" : "L"}${l.layer}`);
  const trainCounts = layers.map((l) => {
    const arr = new Array(cols).fill(0);
    (l.cells || []).forEach((c) => { if (c.cluster_id < cols) arr[c.cluster_id] = c.count; });
    return arr;
  });
  const hitCounts = layers.map((l) => {
    const arr = new Array(cols).fill(0);
    const gen = S.generation?.voronoi?.layers?.[`${l.space || "residual"}:L${l.layer}`];
    (gen?.hit_clusters || []).forEach((c) => { if (c.cluster_id < cols) arr[c.cluster_id] = c.hit_count; });
    return arr;
  });
  drawVoroHitMatrix($("voroHitHeatmap"), layers, rowLabels, cols, trainCounts, hitCounts, {
    onLayerClick: (layer) => {
      S.voronoiSelectedLayer = Number(layer);
      $("voroLayerSelect").value = String(layer);
      loadVoronoiLayer();
    },
  });
  const hit = S.generation?.voronoi?.layers;
  if (hit) {
    const totalHit = Object.values(hit).reduce((a, l) => a + l.n_hit, 0);
    const totalRegions = Object.values(hit).reduce((a, l) => a + l.k, 0);
    $("voroHitHint").textContent = `Generierung trifft ${totalHit} von ${totalRegions} Regionen über alle Layer. Grau = unbelegt, Blau = Training, Grün = getroffen.`;
  } else {
    $("voroHitHint").textContent = "Noch keine Generierung — Blau zeigt die Trainingsbelegung pro Region.";
  }
}

function drawVoroHitMatrix(canvas, layers, rowLabels, cols, trainCounts, hitCounts, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (w < 20 || h < 20) return;
  ctx.clearRect(0, 0, w, h);
  const left = 46, top = 22, right = 8, bottom = 8;
  const rows = rowLabels.length;
  const cw = (w - left - right) / cols;
  const ch = (h - top - bottom) / rows;
  const maxTrain = Math.max(1, ...trainCounts.flat());
  const maxHit = Math.max(1, ...hitCounts.flat());
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const train = trainCounts[i][j];
      const hit = hitCounts[i][j];
      const x = left + j * cw;
      const y = top + i * ch;
      if (hit > 0) {
        ctx.fillStyle = hitColor(hit / maxHit);
      } else if (train > 0) {
        ctx.fillStyle = `rgba(96,165,250,${0.08 + 0.32 * (train / maxTrain)})`;
      } else {
        ctx.fillStyle = "rgba(255,255,255,0.025)";
      }
      ctx.fillRect(x + 0.5, y + 0.5, Math.max(0.8, cw - 1), Math.max(0.8, ch - 1));
    }
  }
  ctx.font = "9px ui-monospace, monospace";
  ctx.fillStyle = "#92a2b5";
  ctx.textAlign = "right";
  rowLabels.forEach((label, i) => {
    ctx.fillText(label, left - 6, top + ch * (i + 0.65));
  });
  ctx.textAlign = "center";
  const step = Math.max(1, Math.floor(cols / 16));
  for (let j = 0; j < cols; j += step) {
    ctx.fillText(String(j), left + cw * (j + 0.5), top - 8);
  }
  canvas._voroHit = { layers, rowLabels, cols, cw, ch, left, top, trainCounts, hitCounts };
  canvas.onmousemove = (ev) => {
    const hm = canvas._voroHit;
    if (!hm) return;
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    const j = Math.floor((mx - hm.left) / hm.cw);
    const i = Math.floor((my - hm.top) / hm.ch);
    if (i < 0 || j < 0 || i >= hm.rowLabels.length || j >= hm.cols) {
      $("tooltip").classList.add("hidden");
      return;
    }
    const tip = $("tooltip");
    tip.innerHTML = `<div><strong>Layer L${hm.layers[i].layer}</strong> · Region ${j}</div>
      <div class="mono">Training: ${Number(hm.trainCounts[i][j]).toLocaleString("de-DE")}</div>
      <div class="mono">Generierung: ${hm.hitCounts[i][j]} Treffer</div>`;
    tip.style.left = `${ev.clientX + 14}px`;
    tip.style.top = `${ev.clientY + 14}px`;
    tip.classList.remove("hidden");
    canvas.style.cursor = "pointer";
  };
  canvas.onmouseleave = () => { $("tooltip").classList.add("hidden"); canvas.style.cursor = "default"; };
  canvas.onclick = (ev) => {
    const hm = canvas._voroHit;
    if (!hm || !opts.onLayerClick) return;
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    const i = Math.floor((my - hm.top) / hm.ch);
    if (i < 0 || i >= hm.rowLabels.length) return;
    opts.onLayerClick(hm.layers[i].layer);
  };
}

function renderVoronoiLayerTable() {
  if (!$("voroLayerTable")) return;
  const layers = S.voronoiLayers.sort((a, b) => {
    const sa = a.space || "residual", sb = b.space || "residual";
    if (sa !== sb) return sa.localeCompare(sb);
    return Number(a.layer) - Number(b.layer);
  });
  const rows = layers.map((l) => {
    const space = l.space || "residual";
    const gen = S.generation?.voronoi?.layers?.[`${space}:L${l.layer}`];
    return `<tr>
      <td>${space === "residual" ? "Residual" : space === "mlp" ? "FFN" : space}</td>
      <td class="num">L${l.layer}</td>
      <td class="num">${l.k}</td>
      <td class="num">${Number(l.n_train).toLocaleString("de-DE")}</td>
      <td class="num">${(l.cells || []).length}</td>
      <td class="num">${gen ? gen.n_hit : "–"}</td>
      <td class="num">${gen ? gen.n_unhit : "–"}</td>
      <td class="num">${gen ? fmtPct(gen.hit_fraction) : "–"}</td>
      <td class="num">${gen ? fmtPct(gen.coverage_exact) : "–"}</td>
      <td class="num">${gen ? fmtPct(gen.coverage_coarse) : "–"}</td>
      <td class="num">${gen ? fmtNum(gen.gap_ratio_mean, 3) : "–"}</td>
      <td class="num">${gen ? fmtPct(gen.nn_percentile_mean) : "–"}</td>
      <td class="num">${gen ? fmtNum(gen.coarse_p_cell_mean, 3) : "–"}</td>
      <td class="num">${gen ? fmtPct(gen.cell_fraction_mean) : "–"}</td>
    </tr>`;
  }).join("");
  $("voroLayerTable").innerHTML = `
    <thead><tr><th>Space</th><th>Layer</th><th>k</th><th>Train</th><th>Belegt</th><th>Gen hits</th><th>Unhit</th><th>Hit-Rate</th><th>Coverage exakt</th><th>Coverage coarse</th><th>Gap-Ratio</th><th>NN-Perzentil</th><th>Coarse p_cell</th><th>Zellanteil</th></tr></thead>
    <tbody>${rows}</tbody>`;
}

function renderVoronoiSeedTable() {
  if (!$("voroSeedTable")) return;
  const data = S.voronoiLayerData;
  if (!data) return;
  const key = `${data.space || "residual"}:L${data.layer}`;
  const gen = S.generation?.voronoi?.layers?.[key];
  const seeds = gen?.seed_hits || [];
  if (!seeds.length) {
    $("voroSeedTable").innerHTML = `<tbody><tr><td class="hint">Noch keine Generierung für diesen Layer.</td></tr></tbody>`;
    $("voroSeedHint").textContent = "";
    return;
  }
  $("voroSeedHint").textContent = `${gen.n_unique_seeds} verschiedene exakte Seeds getroffen`;
  $("voroSeedTable").innerHTML = `
    <thead><tr><th>Seed-Token</th><th>Treffer</th><th>Mean d_nn</th><th>Seed-kNN</th></tr></thead>
    <tbody>${seeds.map((s) => `<tr>
      <td>${escapeHtml(s.seed_token ?? "")}</td>
      <td class="num">${s.hit_count}</td>
      <td class="num">${fmtNum(s.mean_d_nn, 4)}</td>
      <td class="num">${fmtNum(s.seed_knn_distance, 4)}</td>
    </tr>`).join("")}</tbody>`;
}

function renderVoronoiLegend() {
  if (!$("voroLegend")) return;
  const items = [
    ["Grobe Region", "linear-gradient(90deg,#6ee7b7,#60a5fa,#c084fc)"],
    ["Zellanteil", "linear-gradient(90deg,#1d4ed8,#22c55e)"],
    ["Generierung nah", likenessColor(0.9)],
    ["Generierung fern", likenessColor(0.1)],
    ["Unbelegt", "rgba(255,255,255,0.08)"],
  ];
  $("voroLegend").innerHTML = items.map(([label, color]) => `
    <span class="item"><span class="swatch" style="background:${color}"></span>${escapeHtml(label)}</span>
  `).join("");
}

function renderGenVoronoi() {
  const g = S.generation;
  if (!$("genVoroHeatmap") || !$("genVoroLayerTable")) return;
  if (!g?.voronoi?.layers || !Object.keys(g.voronoi.layers).length) {
    const c = $("genVoroHeatmap");
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.fillStyle = "#92a2b5";
    ctx.font = "13px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Keine Voronoi-Daten für diese Generierung.", c.width / 2, c.height / 2);
    $("genVoroLayerTable").innerHTML = "";
    $("genVoroHint").textContent = "";
    return;
  }
  const keys = Object.keys(g.voronoi.layers).sort((a, b) => {
    const [sa, la] = a.split(":L");
    const [sb, lb] = b.split(":L");
    if (sa !== sb) return sa.localeCompare(sb);
    return Number(la) - Number(lb);
  });
  const layers = keys.map((key) => {
    const [space, layer] = key.split(":L");
    return { key, space, layer: Number(layer), ...g.voronoi.layers[key] };
  });
  const cols = Math.max(...layers.map((l) => Number(l.k) || 0));
  const rowLabels = layers.map((l) => `${l.space === "mlp" ? "FFN" : l.space === "residual" ? "L" : l.space}${l.layer}`);
  const trainCounts = layers.map((l) => {
    const arr = new Array(cols).fill(0);
    const meta = S.voronoiLayers.find((x) => (x.space || "residual") === l.space && Number(x.layer) === l.layer);
    (meta?.cells || []).forEach((c) => { if (c.cluster_id < cols) arr[c.cluster_id] = c.count; });
    return arr;
  });
  const hitCounts = layers.map((l) => {
    const arr = new Array(cols).fill(0);
    (l.hit_clusters || []).forEach((c) => { if (c.cluster_id < cols) arr[c.cluster_id] = c.hit_count; });
    return arr;
  });
  drawVoroHitMatrix($("genVoroHeatmap"), layers, rowLabels, cols, trainCounts, hitCounts, {});
  const totalHit = layers.reduce((a, l) => a + l.n_hit, 0);
  const totalRegions = layers.reduce((a, l) => a + l.k, 0);
  $("genVoroHint").textContent = `${totalHit}/${totalRegions} Regionen getroffen · Quelle ${g.voronoi.source === "live" ? "Live" : "Volle Daten"}`;
  $("genVoroLayerTable").innerHTML = `
    <thead><tr><th>Space</th><th>Layer</th><th>k</th><th>Getroffen</th><th>Unbesucht</th><th>Hit-Rate</th><th>Coverage exakt</th><th>Coverage coarse</th><th>Gap</th><th>NN-Perzentil</th><th>Coarse p_cell</th><th>Zellanteil</th><th>Seeds</th></tr></thead>
    <tbody>${layers.map((l) => `<tr>
      <td>${l.space === "residual" ? "Residual" : l.space === "mlp" ? "FFN" : l.space}</td>
      <td class="num">L${l.layer}</td>
      <td class="num">${l.k}</td>
      <td class="num">${l.n_hit}</td>
      <td class="num">${l.n_unhit}</td>
      <td class="num">${fmtPct(l.hit_fraction)}</td>
      <td class="num">${fmtPct(l.coverage_exact)}</td>
      <td class="num">${fmtPct(l.coverage_coarse)}</td>
      <td class="num">${fmtNum(l.gap_ratio_mean, 3)}</td>
      <td class="num">${fmtPct(l.nn_percentile_mean)}</td>
      <td class="num">${fmtNum(l.coarse_p_cell_mean, 3)}</td>
      <td class="num">${fmtPct(l.cell_fraction_mean)}</td>
      <td class="num">${l.n_unique_seeds}</td>
    </tr>`).join("")}</tbody>`;
}

function renderDataset() {
  if (!S.dataset) return;
  const d = S.dataset.dataset || {};
  const t = S.dataset.tokens || {};
  const tk = S.dataset.tokenizer || {};
  const kv = [
    ["Zeichen", d.chars?.toLocaleString("de-DE")],
    ["Wörter", d.words?.toLocaleString("de-DE")],
    ["Paragraphen", d.n_paragraphs?.toLocaleString("de-DE")],
    ["Train-Paragraphen", d.n_train_paragraphs?.toLocaleString("de-DE")],
    ["Val-Paragraphen", d.n_val_paragraphs?.toLocaleString("de-DE")],
    ["Split-Modus", d.split_mode],
    ["max_chars", d.max_chars],
    ["Text-Hash", d.text_sha256?.slice(0, 16)],
  ];
  $("datasetStats").innerHTML = kv.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");

  const tc = Number(d.train_chars) || 0;
  const vc = Number(d.val_chars) || 0;
  const total = tc + vc || 1;
  const tp = 100 * tc / total;
  const vp = 100 * vc / total;
  $("splitBar").innerHTML = `
    <div class="train" style="width:${tp}%"><span class="label">${tp.toFixed(1)}% train</span></div>
    <div class="val" style="width:${vp}%"><span class="label">${vp > 6 ? vp.toFixed(1) + "% val" : ""}</span></div>
  `;
  $("splitStats").innerHTML = [
    ["Train-Fraction", fmtPct((d.train_chars || 0) / (d.paragraph_chars || 1))],
    ["Val-Fraction", fmtPct((d.val_chars || 0) / (d.paragraph_chars || 1))],
    ["Tokens gesamt", t.n_tokens_full?.toLocaleString("de-DE")],
    ["Tokens Train", t.n_tokens_train?.toLocaleString("de-DE")],
    ["Tokens Val", t.n_tokens_val?.toLocaleString("de-DE")],
    ["Special Tokens", t.n_special?.toLocaleString("de-DE")],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");

  $("tokenStats").innerHTML = [
    ["Vokabular", tk.vocab_size ?? t.vocab_size],
    ["Min. Frequenz", S.config?.tokenizer?.min_frequency],
    ["BOS", t.special_ids?.["<bos>"]],
    ["EOS", t.special_ids?.["<eos>"]],
    ["UNK", t.special_ids?.["<unk>"]],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");

  const sample = S.dataset.tokenizer || {};
  const ids = sample.sample_ids || [];
  const toks = sample.sample_tokens || [];
  $("tokenizerSample").innerHTML = ids.map((id, i) => `
    <span class="token-chip"><span class="id">${id}</span><span class="txt">${escapeHtml(toks[i] ?? "")}</span></span>
  `).join("") || `<span class="hint">Noch keine Tokenizer-Daten.</span>`;

  $("textPreview").textContent = d.preview || "Noch kein Text geladen.";
}

function renderTraining() {
  if (!S.training) return;
  const hist = S.training.history || {};
  const entries = hist.history || [];
  const meta = S.training.model_meta || {};
  const tr = meta.training || {};
  drawLossChart(entries);
  $("trainingSummaryHint").textContent = tr.best_val_loss != null
    ? `bestes val_loss ${fmtNum(tr.best_val_loss, 4)} @ step ${tr.best_step}`
    : "";

  const kv = [
    ["Parameter", (tr.num_parameters || meta.num_parameters || 0).toLocaleString("de-DE")],
    ["Device", tr.device || S.status?.device],
    ["Schritte", tr.steps ?? hist.steps],
    ["Best Step", tr.best_step ?? hist.best_step],
    ["Best Val Loss", fmtNum(tr.best_val_loss ?? hist.best_val_loss, 4)],
    ["Last Val Loss", fmtNum(tr.last_val_loss ?? hist.last_val_loss, 4)],
    ["Early Stop", tr.stopped_early ? "ja" : "nein"],
    ["Dauer", fmtDuration(tr.elapsed ?? hist.elapsed)],
    ["Val vorhanden", hist.have_val ? "ja" : "nein"],
  ];
  $("trainingStats").innerHTML = kv.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
  $("checkpointList").innerHTML = (S.training.checkpoints || []).map((c) => `
    <div class="k">${escapeHtml(c.name)}</div><div class="v">${fmtBytes(c.size)}</div>
  `).join("");

  const rows = entries.slice(-80).reverse();
  $("historyTable").innerHTML = `
    <thead><tr><th>Step</th><th>Train</th><th>Val</th><th>LR</th><th>Zeit</th></tr></thead>
    <tbody>${rows.map((e) => `
      <tr>
        <td class="num">${e.step}</td>
        <td class="num">${fmtNum(e.train_loss, 4)}</td>
        <td class="num">${fmtNum(e.val_loss, 4)}</td>
        <td class="num">${e.lr != null ? e.lr.toExponential(2) : "–"}</td>
        <td class="num">${fmtDuration(e.elapsed)}</td>
      </tr>`).join("")}</tbody>
  `;
}

async function loadSpace() {
  if (!S.loadedReady && !S.status?.ready && !S.status?.live?.ready) return;
  updateSelectionFromControls();
  const req = ++S.spaceReq;
  const sel = S.selection;
  const q = `space=${encodeURIComponent(sel.space)}&layer=${sel.layer}&mode=${encodeURIComponent(sel.mode)}&n_bins=${sel.n_bins}`;
  $("scatterTitle").textContent = `lade ${sel.space} · Layer ${sel.layer} ...`;
  $("scatterHint").textContent = "";
  try {
    const [details, points] = await Promise.all([
      api(`/api/space?${q}`),
      api(`/api/space/points?${q}&sample=${sel.sample}`),
    ]);
    if (req !== S.spaceReq) return;
    S.space = details;
    S.points = points;
    renderSpaceDetails();
    renderSpaceCharts();
    loadRawPoints();
  } catch (err) {
    if (err.readiness) {
      renderReadiness(err.readiness);
      const w = $("spaceWarning");
      if (w) {
        w.innerHTML = `<strong>${escapeHtml(err.readiness.title || "Feature Space nicht bereit")}</strong><br>${escapeHtml(err.readiness.detail || "")}<br><strong>Was tun:</strong> ${escapeHtml(err.readiness.actionable || "")}`;
        w.classList.remove("hidden");
      }
    } else {
      toast(`Space laden fehlgeschlagen: ${err.message || err}`, "error");
    }
  }
}

function renderOverview() {
  if (!S.overview) return;
  const o = S.overview.overall || {};
  const tr = o.train || {};
  const va = o.val || {};
  const trm = o.train_max || {};
  const vam = o.val_max || {};
  const srcLabel = S.overview.source === "live"
    ? `Live · Step ${S.overview.source_meta?.checkpoint_step ?? "?"} · ${S.overview.source_meta?.sample_tokens ?? "?"} Tokens${S.overview.source_meta?.full ? " · alle" : ""}`
    : "Volle Artefakte";
  $("overviewSummary").innerHTML = [
    ["Quelle", srcLabel],
    ["Modus", `${S.overview.cluster_mode} · n=${S.overview.n_bins}`],
    ["Train-Stichprobe", S.overview.train_sample_size?.toLocaleString("de-DE")],
    ["Val-Stichprobe", S.overview.val_sample_size?.toLocaleString("de-DE")],
    ["Train mean", fmtNum(tr.mean, 4)],
    ["Train p90", fmtNum(tr.p90, 4)],
    ["Train p99", fmtNum(tr.p99, 4)],
    ["Train worst-layer mean", fmtNum(trm.mean, 4)],
    ["Train worst-layer p99", fmtNum(trm.p99, 4)],
    ["Val mean", fmtNum(va.mean, 4)],
    ["Val p90", fmtNum(va.p90, 4)],
    ["Val p99", fmtNum(va.p99, 4)],
    ["Val worst-layer mean", fmtNum(vam.mean, 4)],
    ["Val worst-layer p99", fmtNum(vam.p99, 4)],
    ["Gewichte", Object.entries(S.overview.weights || {}).map(([k, v]) => `${k}=${fmtNum(v, 2)}`).join(" · ")],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");

  const rows = (S.overview.specs || []).map((s) => {
    const t = s.train || {};
    const v = s.val || {};
    return `<tr>
      <td>${escapeHtml(s.space)}</td>
      <td class="num">${s.layer}</td>
      <td>${escapeHtml(s.mode || "")}</td>
      <td class="num">${s.n_clusters ?? "–"}</td>
      <td class="num">${fmtNum(t.mean)}</td>
      <td class="num">${fmtNum(t.p90)}</td>
      <td class="num">${fmtNum(t.p99)}</td>
      <td class="num">${fmtNum(v.mean)}</td>
      <td class="num">${fmtNum(v.p90)}</td>
      <td class="num">${fmtNum(v.p99)}</td>
      <td class="num">${fmtPct(s.train_coverage_rate)}</td>
      <td class="num">${fmtPct(s.val_coverage_rate)}</td>
    </tr>`;
  }).join("");
  $("overviewTable").innerHTML = `
    <thead><tr>
      <th>Space</th><th>Layer</th><th>Modus</th><th>Cluster</th>
      <th>Train mean</th><th>Train p90</th><th>Train p99</th>
      <th>Val mean</th><th>Val p90</th><th>Val p99</th>
      <th>Cov train</th><th>Cov val</th>
    </tr></thead>
    <tbody>${rows}</tbody>`;
}

function renderSpaceDetails() {
  if (!S.space) return;
  const d = S.space;
  const c = d.cluster || {};
  const m = d.metrics || {};
  if ($("sourceBadge")) {
    $("sourceBadge").textContent = d.source === "live"
      ? `Live · Step ${d.source_meta?.checkpoint_step ?? "?"} · ${d.source_meta?.sample_tokens ?? "?"} Tokens${d.source_meta?.full ? " · alle" : ""}`
      : "Volle Artefakte";
    $("sourceBadge").className = "badge " + (d.source === "live" ? "warn" : "ok");
  }
  const title = `${d.space} · Layer ${d.layer} · dim ${d.dim}`;
  $("scatterTitle").textContent = `PCA-Projektion · ${title}`;
  $("scatterHint").textContent = `${d.n_train.toLocaleString("de-DE")} Train · ${d.n_val.toLocaleString("de-DE")} Val`;

  $("clusterSummary").innerHTML = [
    ["Modus", c.mode],
    ["n_bins / K", d.n_bins],
    ["Cluster", c.n_clusters?.toLocaleString("de-DE")],
    ["Effektiv", fmtNum(c.n_clusters_effective, 2)],
    ["Entropie", fmtNum(c.entropy, 3)],
    ["Coverage 90%", `${c.coverage_90?.toLocaleString("de-DE")} Cluster`],
    ["Coverage 50%", `${c.coverage_50?.toLocaleString("de-DE")} Cluster`],
    ["Train-Tokens", c.n_train?.toLocaleString("de-DE")],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");

  const tr = m.train || {};
  const va = m.val || {};
  $("metricsSummary").innerHTML = [
    ["Train mean", fmtNum(tr.mean, 4)],
    ["Train median", fmtNum(tr.median, 4)],
    ["Train p90", fmtNum(tr.p90, 4)],
    ["Train p99", fmtNum(tr.p99, 4)],
    ["Val mean", fmtNum(va.mean, 4)],
    ["Val median", fmtNum(va.median, 4)],
    ["Val p90", fmtNum(va.p90, 4)],
    ["Val p99", fmtNum(va.p99, 4)],
    ["Coverage train", fmtPct(m.train_coverage_rate)],
    ["Coverage val", fmtPct(m.val_coverage_rate)],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");

  const kn = d.knn || {};
  $("metricsHint").textContent = `Gewichte: ${Object.entries(d.weights || {}).map(([k, v]) => `${k}=${fmtNum(v, 2)}`).join(" · ")} · kNN: ${kn.space} ${kn.dims}d, k=${kn.k}, ref=${kn.ref_size}, calib=${kn.calib_size}`;

  const pca = d.pca_explained || [];
  $("scatterHint").textContent += pca.length ? ` · PC1 ${fmtPct(pca[0])} / PC2 ${fmtPct(pca[1] || 0)}` : "";

  const warnings = [];
  if (d.source === "live" && d.readiness) {
    warnings.push(`${d.readiness.title || "Live-Scores"} ${d.readiness.detail || ""} Was tun: ${d.readiness.actionable || ""}`);
  }
  if (d.stale_metrics) warnings.push("Die Punkt-Metriken stammen noch vom zuletzt berechneten Cluster-Modus. Klicke „Cluster neu berechnen“, damit Punkte und Cluster zusammenpassen.");
  if (d.mode === "full" && (c.n_clusters || 0) > 0.8 * (d.n_train || 1)) warnings.push(`Full-Space-Grid: ${c.n_clusters?.toLocaleString("de-DE")} Zellen bei ${d.n_train?.toLocaleString("de-DE")} Train-Tokens. Fast jeder Token hat eine eigene Zelle — das ist der Fluch der Dimensionen.`);
  if (d.mode === "pq" || d.mode === "kmeans") warnings.push("PQ/k-Means nutzen ggf. PCA-Koordinaten und Standardisierung. Details stehen in der Formel-Doku.");
  if (warnings.length) {
    $("spaceWarning").innerHTML = warnings.map((w) => `<div>${escapeHtml(w)}</div>`).join("<br>");
    $("spaceWarning").classList.remove("hidden");
  } else {
    $("spaceWarning").classList.add("hidden");
  }

  const sweep = d.sweep || {};
  const hint = sweepHint(sweep);
  $("sweepHint").textContent = hint;
  $("dimStatsHint").textContent = `${d.dim} Dimensionen · q_low/q_high = ${fmtNum(d.bin_low_q, 1)}% / ${fmtNum(d.bin_high_q, 1)}% · PCA erklärt ${pca.slice(0, 3).map((v) => fmtPct(v)).join(" / ")} der Top-Komponenten.`;
  $("rawDimX").max = Math.max(0, d.dim - 1);
  $("rawDimY").max = Math.max(0, d.dim - 1);
  if (Number($("rawDimX").value) >= d.dim) $("rawDimX").value = 0;
  if (Number($("rawDimY").value) >= d.dim) $("rawDimY").value = Math.min(1, d.dim - 1);
  renderClusterTable(c, d);
}

function renderClusterTable(c, d) {
  if (!$("clusterTable")) return;
  const rows = c.top_clusters || [];
  if ($("clusterTableHint")) {
    $("clusterTableHint").textContent = `${d.source === "live" ? "Live" : "Voll"} · ${Number(c.n_train || 0).toLocaleString("de-DE")} Train-Tokens · Modus ${c.mode || d.mode} · ${Number(c.n_clusters || 0).toLocaleString("de-DE")} Cluster`;
  }
  $("clusterTable").innerHTML = `
    <thead><tr><th>Cluster-ID</th><th>Token-Count</th><th>Anteil</th></tr></thead>
    <tbody>
      ${rows.map((r) => `<tr>
        <td class="num">${r.cluster_id}</td>
        <td class="num">${Number(r.count).toLocaleString("de-DE")}</td>
        <td class="num">${fmtPct(r.fraction)}</td>
      </tr>`).join("") || `<tr><td colspan="3" class="hint">Keine Cluster-Daten.</td></tr>`}
    </tbody>`;
}

function sweepHint(sweep) {
  const pts = sweep.points || [];
  if (!pts.length) return "";
  const targets = [16, 32, 64, 128, 256];
  const parts = [];
  targets.forEach((t) => {
    const hit = pts.reduce((best, p) => (
      Math.abs(p.n_clusters - t) < Math.abs(best.n_clusters - t) ? p : best
    ), pts[0]);
    if (hit && hit.n_clusters >= t * 0.6 && hit.n_clusters <= t * 1.6) {
      parts.push(`~${t} Cluster → n_bins ${hit.n_bins}`);
    }
  });
  if (!parts.length) return "Kein n_bins der Sweep-Liste trifft eine sinnvolle Ziel-Clusterzahl. Im Full-Space-Grid ist das normal; nutze PCA/PQ/k-Means oder ein anderes n_bins.";
  return `Sweep auf ${pts[0].n_sample?.toLocaleString("de-DE")} Tokens: ${parts.join(" · ")}.`;
}

function renderSpaceCharts() {
  if (!S.points || !S.space) return;
  drawSpaceScatter();
  drawClusterBars();
  drawSweepChart();
  drawDimStatsChart();
  renderScatterLegend();
  renderRawScatter();
}

function pcaLabels() {
  const pca = S.points?.pca_explained || S.space?.pca_explained || [];
  return [
    `PC1${pca[0] != null ? ` (${fmtPct(pca[0])})` : ""}`,
    `PC2${pca[1] != null ? ` (${fmtPct(pca[1])})` : ""}`,
  ];
}

function buildTrajectory() {
  if (!S.generation) return [];
  const key = `${S.selection.space}:L${S.selection.layer}`;
  const traj = [];
  const n = Math.min(S.step, S.generation.tokens.length);
  for (let i = 0; i < n; i++) {
    const t = S.generation.tokens[i];
    const spec = t.specs?.[key];
    if (!spec || !spec.pca) continue;
    traj.push({
      x: spec.pca[0],
      y: spec.pca[1],
      z: spec.pca[2] ?? 0,
      score: spec.score,
      coverage: spec.coverage,
      token: t.token,
      kind: t.kind,
      step: i,
      tokenIndex: i,
      specKey: key,
    });
  }
  return traj;
}

function drawSpaceScatter() {
  if (!S.points) return;
  const pts = S.points;
  const [xLabel, yLabel] = pcaLabels();
  const traj = buildTrajectory();
  const common = {
    background: pts.background,
    points: pts.points,
    viz: pts.viz,
    bounds: pts.bounds,
    colorBy: S.selection.colorBy,
    showVoronoi: S.selection.showVoronoi,
    showDensity: S.selection.showDensity,
    trajectory: traj,
    xLabel,
    yLabel,
    zLabel: "PC3",
    onMetricClick: (item) => inspectIndex(item.idx),
    onTrajectoryClick: (item) => selectGenToken(item.tokenIndex, item.specKey),
  };
  if (S.selection.view3d) {
    drawScatter3D($("spaceScatter"), common);
    return;
  }
  drawScatter($("spaceScatter"), common);
}

function drawScatter3D(canvas, opts) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (w < 20 || h < 20) return;
  ctx.clearRect(0, 0, w, h);
  const bg = opts.background || { x: [], y: [], z: [], split: [] };
  const pts = opts.points || [];
  const traj = opts.trajectory || [];
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity, zmin = Infinity, zmax = -Infinity;
  const add = (x, y, z) => {
    if (Number.isFinite(x)) { xmin = Math.min(xmin, x); xmax = Math.max(xmax, x); }
    if (Number.isFinite(y)) { ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); }
    if (Number.isFinite(z)) { zmin = Math.min(zmin, z); zmax = Math.max(zmax, z); }
  };
  (bg.x || []).forEach((x, i) => add(x, bg.y?.[i], bg.z?.[i] ?? 0));
  pts.forEach((p) => add(p.x, p.y, p.z ?? 0));
  traj.forEach((p) => add(p.x, p.y, p.z ?? 0));
  if (!Number.isFinite(xmin) || !Number.isFinite(ymin) || !Number.isFinite(zmin)) {
    xmin = -1; xmax = 1; ymin = -1; ymax = 1; zmin = -1; zmax = 1;
  }
  const pad = (a, b) => { const d = (b - a) || 1; return [a - d * 0.08, b + d * 0.08]; };
  [xmin, xmax] = pad(xmin, xmax);
  [ymin, ymax] = pad(ymin, ymax);
  [zmin, zmax] = pad(zmin, zmax);
  const nx = (v) => ((v - xmin) / (xmax - xmin)) * 2 - 1;
  const ny = (v) => ((v - ymin) / (ymax - ymin)) * 2 - 1;
  const nz = (v) => ((v - zmin) / (zmax - zmin)) * 2 - 1;
  const { rx, ry } = S.rot3d;
  const cosY = Math.cos(ry), sinY = Math.sin(ry);
  const cosX = Math.cos(rx), sinX = Math.sin(rx);
  const cx = w / 2;
  const cy = h / 2 + 10;
  const R = Math.min(w, h) * 0.34;
  const proj = (x, y, z) => {
    const x1 = x * cosY + z * sinY;
    const z1 = -x * sinY + z * cosY;
    const y1 = y * cosX - z1 * sinX;
    const z2 = y * sinX + z1 * cosX;
    const persp = 1 / (2.5 - z2 * 0.5);
    return { px: cx + x1 * R * persp * 1.6, py: cy - y1 * R * persp * 1.6, depth: z2 };
  };
  ctx.fillStyle = "#080d13";
  ctx.fillRect(0, 0, w, h);
  const o = proj(0, 0, 0);
  const ax = proj(1, 0, 0), ay = proj(0, 1, 0), az = proj(0, 0, 1);
  ctx.strokeStyle = "rgba(146,162,181,0.55)";
  ctx.lineWidth = 1.2;
  [[ax, opts.xLabel || "PC1"], [ay, opts.yLabel || "PC2"], [az, opts.zLabel || "PC3"]].forEach(([p, label]) => {
    ctx.beginPath(); ctx.moveTo(o.px, o.py); ctx.lineTo(p.px, p.py); ctx.stroke();
    ctx.fillStyle = "#c7d3e2";
    ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(label, p.px, p.py - 6);
  });
  const drawList = [];
  const bgSplit = bg.split || [];
  for (let i = 0; i < (bg.x || []).length; i++) {
    const p = proj(nx(bg.x[i]), ny(bg.y?.[i] ?? 0), nz(bg.z?.[i] ?? 0));
    drawList.push({
      ...p,
      color: bgSplit[i] === 1 ? "rgba(251,191,36,0.32)" : "rgba(96,165,250,0.26)",
      size: 1.8,
      interactive: false,
    });
  }
  const colorBy = opts.colorBy || "split";
  pts.forEach((item) => {
    const p = proj(nx(item.x), ny(item.y), nz(item.z ?? 0));
    let color = scoreColor(item.score);
    if (colorBy === "split") color = item.split === 1 ? "#fbbf24" : "#60a5fa";
    else if (colorBy === "coverage") color = item.coverage ? "#34d399" : "#fb7185";
    else if (colorBy === "cluster") color = catColor(item.cluster_id ?? 0);
    else if (colorBy === "coarse") color = catColor(item.cluster_id ?? 0);
    else if (colorBy === "density") color = densityColor((item.cell_fraction ?? 0) / (opts.densityMax || 1));
    else if (colorBy === "p_global") color = globalColor(item.p_global ?? 0);
    drawList.push({ ...p, color, size: 3.2, item, kind: "metric", interactive: true });
  });
  drawList.sort((a, b) => a.depth - b.depth);
  drawList.forEach((p) => {
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.px, p.py, p.size, 0, Math.PI * 2);
    ctx.fill();
  });
  const plotPoints = drawList.filter((p) => p.interactive).map((p) => ({ px: p.px, py: p.py, item: p.item, kind: p.kind }));
  if (traj.length) {
    ctx.strokeStyle = "rgba(255,255,255,0.55)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    traj.forEach((p, i) => {
      const q = proj(nx(p.x), ny(p.y), nz(p.z ?? 0));
      if (i === 0) ctx.moveTo(q.px, q.py);
      else ctx.lineTo(q.px, q.py);
    });
    ctx.stroke();
    traj.forEach((item) => {
      const q = proj(nx(item.x), ny(item.y), nz(item.z ?? 0));
      ctx.fillStyle = opts.trajectoryColor ? opts.trajectoryColor(item) : scoreColor(item.score ?? 0);
      ctx.strokeStyle = "#0b0f14";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(q.px, q.py, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      plotPoints.push({ px: q.px, py: q.py, item, kind: "trajectory" });
    });
  }
  ctx.fillStyle = "#92a2b5";
  ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("3D PCA · ziehen zum Drehen · Voronoi/Dichte nur in 2D", 12, 18);
  canvas._plot = { points: plotPoints };
  attachScatterInteractions(canvas, {
    ...opts,
    onRotate: (dx, dy) => {
      $("tooltip").classList.add("hidden");
      S.rot3d.ry += dx * 0.008;
      S.rot3d.rx = clamp(S.rot3d.rx + dy * 0.008, -1.45, 1.45);
      drawSpaceScatter();
    },
  });
}

function drawScatter(canvas, opts) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (w < 20 || h < 20) return;
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 58, r: 18, t: 18, b: 46 };
  const bg = opts.background || { x: [], y: [], split: [] };
  const pts = opts.points || [];
  const traj = opts.trajectory || [];
  const viz = opts.viz || null;
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  const addX = (v) => { if (Number.isFinite(v)) { xmin = Math.min(xmin, v); xmax = Math.max(xmax, v); } };
  const addY = (v) => { if (Number.isFinite(v)) { ymin = Math.min(ymin, v); ymax = Math.max(ymax, v); } };
  (bg.x || []).forEach(addX);
  (bg.y || []).forEach(addY);
  pts.forEach((p) => { addX(p.x); addY(p.y); });
  traj.forEach((p) => { addX(p.x); addY(p.y); });
  if (viz && viz.low && viz.high) {
    addX(viz.low[0]); addX(viz.high[0]);
    addY(viz.low[1]); addY(viz.high[1]);
  }
  if (!Number.isFinite(xmin) || !Number.isFinite(ymin)) {
    xmin = -1; xmax = 1; ymin = -1; ymax = 1;
  }
  if (opts.bounds) {
    xmin = opts.bounds.x[0]; xmax = opts.bounds.x[1];
    ymin = opts.bounds.y[0]; ymax = opts.bounds.y[1];
  }
  const dx = xmax - xmin || 1;
  const dy = ymax - ymin || 1;
  xmin -= dx * 0.05; xmax += dx * 0.05;
  ymin -= dy * 0.05; ymax += dy * 0.05;
  const mapX = (v) => pad.l + (v - xmin) / (xmax - xmin) * (w - pad.l - pad.r);
  const mapY = (v) => h - pad.b - (v - ymin) / (ymax - ymin) * (h - pad.t - pad.b);
  const invX = (px) => xmin + (px - pad.l) / (w - pad.l - pad.r) * (xmax - xmin);
  const invY = (py) => ymin + (h - pad.b - py) / (h - pad.t - pad.b) * (ymax - ymin);

  ctx.fillStyle = "#080d13";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(42,54,68,0.75)";
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillStyle = "#92a2b5";
  const nx = 5, ny = 5;
  for (let i = 0; i <= nx; i++) {
    const x = pad.l + (w - pad.l - pad.r) * i / nx;
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    const val = xmin + (xmax - xmin) * i / nx;
    ctx.textAlign = "center";
    ctx.fillText(fmtNum(val, 2), x, h - pad.b + 14);
  }
  for (let i = 0; i <= ny; i++) {
    const y = pad.t + (h - pad.t - pad.b) * i / ny;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    const val = ymax - (ymax - ymin) * i / ny;
    ctx.textAlign = "right";
    ctx.fillText(fmtNum(val, 2), pad.l - 6, y + 3);
  }
  ctx.strokeStyle = "rgba(58,74,92,0.9)";
  ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);

  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  ctx.clip();

  if (opts.showDensity && viz && viz.density) {
    const dens = viz.density;
    const counts = dens.counts || [];
    let maxC = 1;
    counts.forEach((row) => row.forEach((v) => { maxC = Math.max(maxC, v); }));
    const xe = dens.x_edges || [];
    const ye = dens.y_edges || [];
    for (let i = 0; i < counts.length; i++) {
      for (let j = 0; j < counts[i].length; j++) {
        const c = counts[i][j];
        if (!c) continue;
        const x0 = mapX(xe[i]), x1 = mapX(xe[i + 1]);
        const y0 = mapY(ye[j + 1]), y1 = mapY(ye[j]);
        const a = 0.035 + 0.22 * (c / maxC);
        ctx.fillStyle = `rgba(96,165,250,${a})`;
        ctx.fillRect(x0, y0, Math.max(0.5, x1 - x0), Math.max(0.5, y1 - y0));
      }
    }
  }

  if (opts.showVoronoi && viz && viz.cells && viz.cells.length) {
    const cells = viz.cells;
    const step = Math.max(4, Math.floor((w - pad.l - pad.r) / 170));
    for (let px = pad.l; px < w - pad.r; px += step) {
      for (let py = pad.t; py < h - pad.b; py += step) {
        const x = invX(px + step / 2);
        const y = invY(py + step / 2);
        let best = -1;
        let bestD = Infinity;
        for (let i = 0; i < cells.length; i++) {
          const c = cells[i].center;
          if (!c || c.length < 2) continue;
          const ddx = x - c[0], ddy = y - c[1];
          const d = ddx * ddx + ddy * ddy;
          if (d < bestD) { bestD = d; best = i; }
        }
        if (best >= 0) {
          ctx.fillStyle = catColor(cells[best].key, 0.055);
          ctx.fillRect(px, py, step, step);
        }
      }
    }
    ctx.strokeStyle = "rgba(255,255,255,0.18)";
    cells.forEach((c) => {
      if (!c.center || c.center.length < 2) return;
      const x = mapX(c.center[0]), y = mapY(c.center[1]);
      ctx.beginPath();
      ctx.moveTo(x - 2, y); ctx.lineTo(x + 2, y);
      ctx.moveTo(x, y - 2); ctx.lineTo(x, y + 2);
      ctx.stroke();
    });
  }

  const bgSplit = bg.split || [];
  for (let i = 0; i < (bg.x || []).length; i++) {
    const x = mapX(bg.x[i]), y = mapY(bg.y[i]);
    const sp = bgSplit[i] === 1 ? 1 : 0;
    ctx.fillStyle = sp ? "rgba(251,191,36,0.30)" : "rgba(96,165,250,0.26)";
    ctx.fillRect(x - 1, y - 1, 2.2, 2.2);
  }

  const plotPoints = [];
  const colorBy = opts.colorBy || "split";
  pts.forEach((p) => {
    let color = scoreColor(p.score);
    if (colorBy === "split") color = p.split === 1 ? "#fbbf24" : "#60a5fa";
    else if (colorBy === "coverage") color = p.coverage ? "#34d399" : "#fb7185";
    else if (colorBy === "cluster") color = catColor(p.cluster_id ?? 0);
    else if (colorBy === "coarse") color = catColor(p.cluster_id ?? 0);
    else if (colorBy === "density") color = densityColor((p.cell_fraction ?? 0) / (opts.densityMax || 1));
    else if (colorBy === "p_global") color = globalColor(p.p_global ?? 0);
    else if (colorBy === "score") color = scoreColor(p.score ?? 0);
    const x = mapX(p.x), y = mapY(p.y);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
    plotPoints.push({ px: x, py: y, item: p, kind: "metric" });
  });

  if (traj.length) {
    ctx.strokeStyle = "rgba(255,255,255,0.55)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    traj.forEach((p, i) => {
      const x = mapX(p.x), y = mapY(p.y);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    traj.forEach((p) => {
      const x = mapX(p.x), y = mapY(p.y);
      ctx.fillStyle = opts.trajectoryColor ? opts.trajectoryColor(p) : scoreColor(p.score ?? 0);
      ctx.strokeStyle = "#0b0f14";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      plotPoints.push({ px: x, py: y, item: p, kind: "trajectory" });
    });
  }

  if (opts.highlight && Number.isFinite(opts.highlight.x) && Number.isFinite(opts.highlight.y)) {
    const hx = mapX(opts.highlight.x);
    const hy = mapY(opts.highlight.y);
    ctx.strokeStyle = "rgba(251,191,36,0.30)";
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.arc(hx, hy, 13, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(hx, hy, 8, 0, Math.PI * 2);
    ctx.stroke();
    const hl = String(opts.highlight.token || "").replace(/\s+/g, " ").trim().slice(0, 18);
    if (hl) {
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(8,13,19,0.9)";
      ctx.strokeText(hl, hx + 11, hy - 11);
      ctx.fillStyle = "#fde68a";
      ctx.fillText(hl, hx + 11, hy - 11);
    }
  }

  if (opts.showTokens) {
    const label = (x, y, text) => {
      const clean = String(text || "").replace(/\s+/g, " ").trim();
      if (!clean) return;
      const clipped = clean.length > 18 ? clean.slice(0, 17) + "…" : clean;
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(8,13,19,0.88)";
      ctx.strokeText(clipped, x + 5, y - 4);
      ctx.fillStyle = "rgba(231,238,246,0.92)";
      ctx.fillText(clipped, x + 5, y - 4);
    };
    const every = Math.max(1, Math.ceil(pts.length / 45));
    pts.forEach((p, i) => {
      if (i % every === 0) label(mapX(p.x), mapY(p.y), p.token);
    });
    traj.forEach((p) => label(mapX(p.x), mapY(p.y), p.token));
  }

  ctx.restore();

  ctx.fillStyle = "#c7d3e2";
  ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(opts.xLabel || "x", pad.l + (w - pad.l - pad.r) / 2, h - 8);
  ctx.save();
  ctx.translate(14, pad.t + (h - pad.t - pad.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(opts.yLabel || "y", 0, 0);
  ctx.restore();

  if (!pts.length && !traj.length && !(bg.x || []).length) {
    ctx.fillStyle = "#92a2b5";
    ctx.font = "13px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Keine Punkte geladen.", pad.l + (w - pad.l - pad.r) / 2, pad.t + (h - pad.t - pad.b) / 2);
  }

  canvas._plot = { points: plotPoints, mapX, mapY, invX, invY };
  attachScatterInteractions(canvas, opts);
}

function attachScatterInteractions(canvas, opts) {
  const tip = $("tooltip");
  canvas.onmousedown = () => {
    canvas._dragMoved = 0;
  };
  canvas.onmousemove = (ev) => {
    const plot = canvas._plot;
    if (!plot) return;
    if (opts.onRotate && ev.buttons === 1) {
      const dx = ev.movementX || 0;
      const dy = ev.movementY || 0;
      canvas._dragMoved = (canvas._dragMoved || 0) + Math.abs(dx) + Math.abs(dy);
      opts.onRotate(dx, dy);
      return;
    }
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    let best = null;
    let bestD = 12 * 12;
    for (const p of plot.points) {
      const d = (p.px - mx) ** 2 + (p.py - my) ** 2;
      if (d < bestD) { bestD = d; best = p; }
    }
    if (!best) {
      tip.classList.add("hidden");
      canvas.style.cursor = "crosshair";
      return;
    }
    canvas.style.cursor = "pointer";
    const item = best.item;
    let html = "";
    if (item.voro) {
      html = `
        <div><strong>${escapeHtml(item.token || "")}</strong> <span class="muted">#${item.token_id ?? "?"}</span></div>
        <div class="mono">Region ${item.cluster_id ?? "–"} · Zellanteil ${fmtPct(item.cell_fraction)}</div>
        ${item.p_nn != null ? `<div class="mono">d_nn ${fmtNum(item.d_nn)} · p_nn ${fmtPct(item.p_nn)}</div>` : ""}
        ${item.tokenIndex != null ? `<div class="mono">${item.kind} · step ${item.step}</div>` : ""}
      `;
    } else if (best.kind === "trajectory") {
      html = `
        <div><strong>${escapeHtml(item.token || "")}</strong> <span class="muted">(${item.kind})</span></div>
        <div class="mono">step ${item.step} · score ${fmtNum(item.score)}</div>
        <div class="mono">coverage ${item.coverage ? "ja" : "nein"}</div>
      `;
    } else {
      html = `
        <div><strong>${escapeHtml(item.token || "")}</strong> <span class="muted">#${item.idx}</span></div>
        <div class="mono">${item.split === 1 ? "val" : "train"} · score ${fmtNum(item.score)}</div>
        <div class="mono">cluster ${item.cluster_id ?? "–"} · coverage ${item.coverage ? "ja" : "nein"}</div>
        <div class="mono">p_cell ${fmtNum(item.p_cell)} · p_global ${fmtNum(item.p_global)} · p_knn ${fmtNum(item.p_knn)}</div>
      `;
    }
    tip.innerHTML = html;
    tip.style.left = `${ev.clientX + 14}px`;
    tip.style.top = `${ev.clientY + 14}px`;
    tip.classList.remove("hidden");
  };
  canvas.onmouseleave = () => {
    tip.classList.add("hidden");
    canvas.style.cursor = "crosshair";
  };
  canvas.onclick = (ev) => {
    const plot = canvas._plot;
    if (!plot) return;
    if ((canvas._dragMoved || 0) > 5) {
      canvas._dragMoved = 0;
      return;
    }
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    let best = null;
    let bestD = 12 * 12;
    for (const p of plot.points) {
      const d = (p.px - mx) ** 2 + (p.py - my) ** 2;
      if (d < bestD) { bestD = d; best = p; }
    }
    if (!best) return;
    if (best.kind === "trajectory" && opts.onTrajectoryClick) opts.onTrajectoryClick(best.item);
    else if (best.kind === "metric" && opts.onMetricClick && (best.item.idx != null || best.item.voro)) opts.onMetricClick(best.item);
  };
}

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, rect.width);
  const h = Math.max(1, rect.height);
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function scoreColor(v) {
  v = clamp(Number(v) || 0, 0, 1);
  const hue = 140 - 140 * v;
  return `hsl(${hue} 82% 56%)`;
}

function likenessColor(v) {
  v = clamp(Number(v) || 0, 0, 1);
  const hue = 140 * v;
  return `hsl(${hue} 82% 56%)`;
}

function globalColor(v) {
  v = clamp(Number(v) || 0, 0, 1);
  const hue = 210 - 190 * v;
  return `hsl(${hue} 78% 58%)`;
}

function catColor(seed, alpha = 1) {
  const n = Number(seed) || 0;
  const hue = Math.abs((n * 47 + 13) % 360);
  return `hsla(${hue} 68% 58% / ${alpha})`;
}

function drawLossChart(entries) {
  const series = [];
  if (entries.length) {
    series.push({ name: "train", color: "#60a5fa", points: entries.map((e) => [e.step, e.train_loss]) });
    if (entries.some((e) => e.val_loss != null)) {
      series.push({ name: "val", color: "#fbbf24", points: entries.map((e) => [e.step, e.val_loss]) });
    }
  }
  drawLineChart($("lossChart"), series, { xLabel: "step", yLabel: "loss", empty: "Noch kein Training." });
}

function drawLineChart(canvas, series, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (w < 20 || h < 20) return;
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 54, r: 16, t: 16, b: 38 };
  const good = (series || []).map((s) => ({
    ...s,
    points: (s.points || []).filter((p) => Number.isFinite(p[0]) && Number.isFinite(p[1])),
  })).filter((s) => s.points.length);
  if (!good.length) {
    ctx.fillStyle = "#92a2b5";
    ctx.font = "13px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(opts.empty || "Keine Daten.", w / 2, h / 2);
    return;
  }
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  good.forEach((s) => s.points.forEach(([x, y]) => {
    xmin = Math.min(xmin, x); xmax = Math.max(xmax, x);
    ymin = Math.min(ymin, y); ymax = Math.max(ymax, y);
  }));
  if (opts.logY) {
    ymin = Math.log10(Math.max(1e-6, ymin));
    ymax = Math.log10(Math.max(1e-6, ymax));
  }
  if (!Number.isFinite(xmin)) return;
  const dx = xmax - xmin || 1, dy = ymax - ymin || 1;
  xmin -= dx * 0.03; xmax += dx * 0.03;
  ymin -= dy * 0.06; ymax += dy * 0.06;
  const mapX = (v) => pad.l + (v - xmin) / (xmax - xmin) * (w - pad.l - pad.r);
  const mapY = (v) => {
    const yv = opts.logY ? Math.log10(Math.max(1e-6, v)) : v;
    return h - pad.b - (yv - ymin) / (ymax - ymin) * (h - pad.t - pad.b);
  };
  ctx.strokeStyle = "rgba(42,54,68,0.8)";
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillStyle = "#92a2b5";
  for (let i = 0; i <= 4; i++) {
    const x = pad.l + (w - pad.l - pad.r) * i / 4;
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(fmtNum(xmin + (xmax - xmin) * i / 4, 1), x, h - pad.b + 14);
    const y = pad.t + (h - pad.t - pad.b) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    const val = ymax - (ymax - ymin) * i / 4;
    ctx.textAlign = "right";
    ctx.fillText(fmtNum(opts.logY ? 10 ** val : val, 2), pad.l - 6, y + 3);
  }
  ctx.strokeStyle = "rgba(58,74,92,0.9)";
  ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  good.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    s.points.forEach(([x, y], i) => {
      const px = mapX(x), py = mapY(y);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    if (s.points.length <= 120) {
      ctx.fillStyle = s.color;
      s.points.forEach(([x, y]) => {
        ctx.beginPath();
        ctx.arc(mapX(x), mapY(y), 2.2, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  });
  let lx = pad.l + 8;
  const ly = pad.t + 12;
  ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "left";
  good.forEach((s) => {
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, ly - 8, 9, 3);
    ctx.fillStyle = "#c7d3e2";
    ctx.fillText(s.name, lx + 14, ly - 2);
    lx += 22 + ctx.measureText(s.name).width;
  });
  ctx.fillStyle = "#c7d3e2";
  ctx.textAlign = "center";
  ctx.fillText(opts.xLabel || "x", pad.l + (w - pad.l - pad.r) / 2, h - 8);
  ctx.save();
  ctx.translate(14, pad.t + (h - pad.t - pad.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(opts.yLabel || "y", 0, 0);
  ctx.restore();
}

function drawClusterBars() {
  if (!S.space) return;
  const c = S.space.cluster || {};
  const top = c.top_clusters || [];
  const items = top.slice(0, 20).map((x) => ({
    label: `#${x.cluster_id}`,
    value: x.count,
    sub: fmtPct(x.fraction),
    color: catColor(x.cluster_id),
  }));
  drawBarChart($("clusterBars"), items, { empty: "Keine Cluster." });
}

function drawBarChart(canvas, items, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (w < 20 || h < 20) return;
  ctx.clearRect(0, 0, w, h);
  if (!items.length) {
    ctx.fillStyle = "#92a2b5";
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(opts.empty || "Keine Daten.", w / 2, h / 2);
    return;
  }
  const pad = { l: 64, r: 42, t: 10, b: 10 };
  const max = Math.max(...items.map((i) => i.value), 1);
  const bh = (h - pad.t - pad.b) / items.length;
  ctx.font = "10px ui-monospace, monospace";
  items.forEach((it, i) => {
    const y = pad.t + i * bh;
    const bw = (w - pad.l - pad.r) * (it.value / max);
    ctx.fillStyle = it.color;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(pad.l, y + bh * 0.18, bw, bh * 0.64);
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#c7d3e2";
    ctx.textAlign = "right";
    ctx.fillText(it.label, pad.l - 6, y + bh * 0.62);
    ctx.textAlign = "left";
    ctx.fillText(`${it.value.toLocaleString("de-DE")}`, pad.l + bw + 6, y + bh * 0.62);
    if (it.sub) {
      ctx.fillStyle = "#92a2b5";
      ctx.fillText(it.sub, pad.l + bw + 6 + 36, y + bh * 0.62);
    }
  });
}

function drawSweepChart() {
  if (!S.space) return;
  const sweep = S.space.sweep || {};
  const pts = sweep.points || [];
  const series = [];
  if (pts.length) {
    series.push({ name: "n_clusters", color: "#6ee7b7", points: pts.map((p) => [p.n_bins, p.n_clusters]) });
    series.push({ name: "effektiv", color: "#60a5fa", points: pts.map((p) => [p.n_bins, p.effective_clusters]) });
  }
  drawLineChart($("sweepChart"), series, {
    xLabel: "n_bins",
    yLabel: "Cluster (log)",
    logY: true,
    empty: "Kein Sweep verfügbar.",
  });
}

function drawDimStatsChart() {
  if (!S.space) return;
  const ds = S.space.dim_stats || {};
  const std = ds.std || [];
  const d = std.length;
  if (!d) return;
  const { ctx, w, h } = setupCanvas($("dimStatsChart"));
  if (w < 20 || h < 20) return;
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 44, r: 12, t: 14, b: 30 };
  const order = std.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const dims = order.slice(0, Math.min(64, d)).map((x) => x[1]).sort((a, b) => a - b);
  const z = (i, v) => {
    const m = ds.mean?.[i] ?? 0;
    const s = std[i] || 1;
    return clamp((v - m) / s, -6, 6);
  };
  const values = [];
  dims.forEach((i) => {
    values.push(z(i, ds.min[i]), z(i, ds.max[i]), z(i, ds.q_low[i]), z(i, ds.q_high[i]));
  });
  let ymin = Math.min(...values, -1);
  let ymax = Math.max(...values, 1);
  const dy = ymax - ymin || 1;
  ymin -= dy * 0.05; ymax += dy * 0.05;
  const mapX = (j) => pad.l + (w - pad.l - pad.r) * (dims.length === 1 ? 0.5 : j / (dims.length - 1));
  const mapY = (v) => h - pad.b - (v - ymin) / (ymax - ymin) * (h - pad.t - pad.b);
  ctx.strokeStyle = "rgba(42,54,68,0.8)";
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillStyle = "#92a2b5";
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (h - pad.t - pad.b) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    const val = ymax - (ymax - ymin) * i / 4;
    ctx.textAlign = "right";
    ctx.fillText(val.toFixed(1), pad.l - 5, y + 3);
  }
  ctx.strokeStyle = "rgba(110,231,183,0.35)";
  ctx.beginPath(); ctx.moveTo(pad.l, mapY(0)); ctx.lineTo(w - pad.r, mapY(0)); ctx.stroke();
  dims.forEach((i, j) => {
    const x = mapX(j);
    const selected = i === Number($("rawDimX").value) || i === Number($("rawDimY").value);
    ctx.strokeStyle = selected ? "#fb7185" : "rgba(146,162,181,0.65)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, mapY(z(i, ds.min[i])));
    ctx.lineTo(x, mapY(z(i, ds.max[i])));
    ctx.stroke();
    ctx.strokeStyle = selected ? "#fbbf24" : "#6ee7b7";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(x, mapY(z(i, ds.q_low[i])));
    ctx.lineTo(x, mapY(z(i, ds.q_high[i])));
    ctx.stroke();
    ctx.fillStyle = "#e7edf5";
    ctx.beginPath();
    ctx.arc(x, mapY(0), 1.8, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.fillStyle = "#c7d3e2";
  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "center";
  const stepLabel = Math.max(1, Math.floor(dims.length / 8));
  dims.forEach((i, j) => {
    if (j % stepLabel === 0 || j === dims.length - 1) {
      ctx.fillText(String(i), mapX(j), h - 10);
    }
  });
  ctx.fillStyle = "#92a2b5";
  ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText("Dimension (z-skaliert, Top-Varianz)", pad.l + (w - pad.l - pad.r) / 2, h - 1);
}

async function loadRawPoints() {
  if (!S.space) return;
  updateSelectionFromControls();
  const req = ++S.rawReq;
  const sel = S.selection;
  const dx = Number($("rawDimX").value) || 0;
  const dy = Number($("rawDimY").value) || 0;
  try {
    const data = await api(`/api/space/raw_points?space=${encodeURIComponent(sel.space)}&layer=${sel.layer}&dim_x=${dx}&dim_y=${dy}&sample=${sel.sample}`);
    if (req !== S.rawReq) return;
    S.rawPoints = data;
    renderRawScatter();
  } catch (err) {
    toast(`Rohdimensionen laden fehlgeschlagen: ${err.message || err}`, "error");
  }
}

function renderRawScatter() {
  if (!S.rawPoints) return;
  const r = S.rawPoints;
  drawScatter($("rawScatter"), {
    background: r.background,
    points: r.points,
    viz: null,
    bounds: r.bounds,
    colorBy: S.selection.colorBy === "coverage" || S.selection.colorBy === "cluster" ? "split" : S.selection.colorBy,
    showVoronoi: false,
    showDensity: false,
    trajectory: [],
    xLabel: `Dim ${r.dim_x}`,
    yLabel: `Dim ${r.dim_y}`,
    onMetricClick: (item) => inspectIndex(item.idx),
  });
}

function renderScatterLegend() {
  const colorBy = S.selection.colorBy;
  const items = [];
  if (colorBy === "split") {
    items.push(["Train", "#60a5fa"], ["Val", "#fbbf24"], ["Query", "#c084fc"]);
  } else if (colorBy === "score") {
    items.push(["0 niedrig", scoreColor(0)], ["0.5", scoreColor(0.5)], ["1 hoch", scoreColor(1)]);
  } else if (colorBy === "coverage") {
    items.push(["abgedeckt", "#34d399"], ["nicht abgedeckt", "#fb7185"]);
  } else if (colorBy === "p_global") {
    items.push(["zentral", globalColor(0)], ["Rand", globalColor(1)]);
  } else {
    items.push(["Cluster-ID", "linear-gradient(90deg,#6ee7b7,#60a5fa,#c084fc)"]);
  }
  items.push(["Voronoi-Zentren", "rgba(255,255,255,0.45)"]);
  if (S.generation) items.push(["Generierungs-Trajektorie", "rgba(255,255,255,0.7)"]);
  $("scatterLegend").innerHTML = items.map(([label, color]) => `
    <span class="item"><span class="swatch" style="background:${color}"></span>${escapeHtml(label)}</span>
  `).join("");
}

async function inspectIndex(idx) {
  const sel = S.selection;
  try {
    const data = await api(`/api/token?space=${encodeURIComponent(sel.space)}&layer=${sel.layer}&index=${idx}&mode=${encodeURIComponent(sel.mode)}&n_bins=${sel.n_bins}`);
    S.selectedToken = data;
    renderTokenInspector(data, $("tokenInspector"));
  } catch (err) {
    toast(`Inspector fehlgeschlagen: ${err.message || err}`, "error");
  }
}

function renderAllSpecsTable(container, allSpecs) {
  const keys = Object.keys(allSpecs || {});
  if (!keys.length) return;
  const h = document.createElement("h3");
  h.textContent = "Alle Layer / Spaces";
  container.appendChild(h);
  const div = document.createElement("div");
  div.className = "table-wrap";
  const rows = keys.map((k) => {
    const s = allSpecs[k] || {};
    return `<tr>
      <td>${escapeHtml(k)}</td>
      <td class="num">${s.cluster_id ?? "–"}</td>
      <td class="num">${fmtNum(s.cell_count)}</td>
      <td class="num">${fmtPct(s.cell_fraction)}</td>
      <td>${s.coverage ? "ja" : "nein"}</td>
      <td class="num">${fmtNum(s.dist_cell)}</td>
      <td class="num">${fmtNum(s.p_cell)}</td>
      <td class="num">${fmtNum(s.score)}</td>
    </tr>`;
  }).join("");
  div.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Layer/Space</th><th>Cluster</th><th>n_cell</th><th>Anteil</th><th>Coverage</th><th>Dist</th><th>p_cell</th><th>Score</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
  container.appendChild(div);
}

function renderTokenInspector(data, target) {
  const s = data.score || {};
  const cfg = data.config || {};
  const w = cfg.metrics?.weights || {};
  const cov = s.coverage ? 1 : 0;
  const covTerm = 1 - cov;
  const terms = [];
  const denParts = [];
  const push = (name, value) => {
    if (value == null || Number.isNaN(value)) return;
    const ww = Number(w[name] ?? 0);
    if (ww <= 0) return;
    terms.push(`${texNum(ww, 2)}\\cdot ${texNum(value)}`);
    denParts.push(texNum(ww, 2));
  };
  push("coverage", covTerm);
  push("cell", s.p_cell);
  push("knn", s.p_knn);
  push("global", s.p_global);
  push("range", s.range_fraction);
  const den = denParts.length ? denParts.join(" + ") : "1";
  const formula = `S \\approx \\frac{${terms.join(" + ") || "0"}}{${den}} \\approx ${texNum(s.score)}`;

  target.innerHTML = `
    <div class="score-label">Token</div>
    <div class="token-big">${escapeHtml(data.token)}</div>
    <div class="hint">id ${data.token_id} · idx ${data.index} · ${data.split === 1 ? "val" : "train"} · ${data.space} L${data.layer}</div>
    <hr>
    <div class="score-label">Composite-Novelty</div>
    <div class="score-big" style="color:${scoreColor(s.score)}">${fmtNum(s.score, 4)}</div>
    <div class="hint">${s.coverage ? "Zelle war im Training belegt." : "Zelle war im Training NICHT belegt."} · Cluster ${s.cluster_id} · ${s.cell_count} Tokens in der Zelle</div>
    <hr>
    <div class="kv">
      <div class="k">p_cell</div><div class="v">${fmtNum(s.p_cell)}</div>
      <div class="k">p_global</div><div class="v">${fmtNum(s.p_global)}</div>
      <div class="k">p_knn</div><div class="v">${fmtNum(s.p_knn)}</div>
      <div class="k">range_fraction</div><div class="v">${fmtNum(s.range_fraction)}</div>
      <div class="k">d_global</div><div class="v">${fmtNum(s.d_global)}</div>
      <div class="k">d_knn</div><div class="v">${fmtNum(s.d_knn)}</div>
      <div class="k">dist_cell</div><div class="v">${fmtNum(s.dist_cell)}</div>
      <div class="k">Cluster-Modus</div><div class="v">${escapeHtml(s.cluster_mode)} · n=${s.cluster_n_bins} · ${s.cluster_n_clusters} Cluster</div>
      <div class="k">PCA</div><div class="v">${(data.pca || []).map((v) => fmtNum(v)).join(", ")}</div>
    </div>
  `;
  target.appendChild(mathBlock(formula));
  if ((data.values || []).length && data.dim_stats) {
    const n = Number(data.n_bins) || 0;
    if (n > 1) {
      const x0 = data.values[0];
      const lo = data.dim_stats.q_low?.[0];
      const hi = data.dim_stats.q_high?.[0];
      if (lo != null && hi != null && hi > lo) {
        const u = clamp((x0 - lo) / (hi - lo), 0, 1);
        const b = Math.min(n - 1, Math.floor(n * u));
        const tex = `\\tilde{x}_0 = \\operatorname{clip}\\!\\left(\\frac{${texNum(x0)}-${texNum(lo)}}{${texNum(hi)}-${texNum(lo)}},\,0,\,1\\right)=${texNum(u)}, \\quad b_0=\\min(${n - 1},\\lfloor ${n}\\cdot ${texNum(u)}\\rfloor)=${b}`;
        target.appendChild(mathBlock(tex));
      }
    }
  }
  const rows = (data.values || []).slice(0, 8).map((v, i) => `
    <tr>
      <td class="num">${i}</td>
      <td class="num">${fmtNum(v)}</td>
      <td class="num">${fmtNum(data.dim_stats.mean?.[i])}</td>
      <td class="num">${fmtNum(data.dim_stats.std?.[i])}</td>
      <td class="num">${fmtNum(data.dim_stats.q_low?.[i])}</td>
      <td class="num">${fmtNum(data.dim_stats.q_high?.[i])}</td>
    </tr>`).join("");
  if (rows) {
    const div = document.createElement("div");
    div.className = "table-wrap";
    div.innerHTML = `
      <table class="data-table">
        <thead><tr><th>dim</th><th>x</th><th>mean</th><th>std</th><th>q_low</th><th>q_high</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
    target.appendChild(div);
  }
  if (data.all_specs) renderAllSpecsTable(target, data.all_specs);
}

function renderGenAllLayers() {
  const table = $("genAllLayers");
  if (!table) return;
  if (!S.generation || !S.selectedGen) {
    table.innerHTML = `<tbody><tr><td class="hint">Klicke ein Token in Tabelle, Heatmap oder Trajektorie.</td></tr></tbody>`;
    return;
  }
  const t = S.generation.tokens[S.selectedGen.i];
  const specs = t?.specs || {};
  const voroKeys = Object.keys(t?.voronoi || {});
  const keys = Array.from(new Set([...Object.keys(specs), ...voroKeys])).sort();
  if (!keys.length) {
    table.innerHTML = `<tbody><tr><td class="hint">Für dieses Token liegen noch keine Feature-Space- oder Voronoi-Scores vor.</td></tr></tbody>`;
    return;
  }
  const rows = keys.map((k) => {
    const s = specs[k] || {};
    const v = t.voronoi?.[k] || {};
    const exact = v.exact || {};
    const coarse = v.coarse || {};
    return `<tr>
      <td>${escapeHtml(k)}</td>
      <td class="num">${s.cluster_id ?? "–"}</td>
      <td class="num">${fmtNum(s.cell_count)}</td>
      <td class="num">${fmtPct(s.cell_fraction)}</td>
      <td>${s.coverage ? "ja" : "nein"}</td>
      <td class="num">${fmtNum(s.dist_cell)}</td>
      <td class="num">${fmtNum(s.p_cell)}</td>
      <td class="num">${fmtNum(s.p_global)}</td>
      <td class="num">${fmtNum(s.p_knn)}</td>
      <td class="num">${fmtNum(s.range_fraction)}</td>
      <td class="num">${fmtNum(s.score)}</td>
      <td class="num">${coarse.cluster_id ?? "–"}</td>
      <td class="num">${fmtNum(exact.d_nn, 4)}</td>
      <td class="num">${exact.nn_percentile == null ? "–" : fmtPct(exact.nn_percentile)}</td>
      <td class="num">${fmtPct(coarse.cell_fraction)}</td>
      <td class="num">${fmtNum(coarse.p_cell, 3)}</td>
      <td>${exact.covered_exact ? "ja" : "nein"}</td>
      <td class="num">${fmtNum(exact.coverage_ratio, 3)}</td>
      <td class="num">${exact.coverage_ratio == null ? "–" : fmtNum(Math.max(0, exact.coverage_ratio - 1), 3)}</td>
      <td>${coarse.covered_coarse ? "ja" : "nein"}</td>
      <td>${escapeHtml(exact.seed_token ?? "–")}</td>
    </tr>`;
  }).join("");
  table.innerHTML = `
    <thead><tr>
      <th>Layer/Space</th><th>Cluster</th><th>n_cell</th><th>Anteil</th><th>Grid-Coverage</th>
      <th>Dist</th><th>p_cell</th><th>p_global</th><th>p_knn</th><th>Range</th><th>Score</th>
      <th>Voro-Region</th><th>d_nn</th><th>p_nn</th><th>Zellanteil</th><th>Voro p_cell</th>
      <th>Voro exakt</th><th>r=d_nn/seed</th><th>Gap</th><th>Voro coarse</th><th>Seed</th>
    </tr></thead>
    <tbody>${rows}</tbody>`;
}

function hideAutosaveModal() {
  const m = $("autosaveModal");
  if (m) m.classList.add("hidden");
}

async function loadQaBrowser(force = false) {
  const wrap = $("qaBrowserList");
  if (!wrap) return;
  const params = new URLSearchParams();
  params.set("limit", "60");
  const q = ($("qaSearchInput")?.value || "").trim();
  const kind = $("qaKindSelect")?.value || "";
  const style = $("qaStyleSelect")?.value || "";
  if (q) params.set("q", q);
  if (kind) params.set("kind", kind);
  if (style) params.set("style", style);
  try {
    const res = await api(`/api/qa?${params.toString()}`);
    if ($("qaBrowserHint")) {
      $("qaBrowserHint").textContent = `${res.filtered ?? res.count ?? 0} von ${res.count ?? 0} Treffern`;
    }
    const rows = res.samples || [];
    if (!rows.length) {
      wrap.innerHTML = `<p class="hint">Keine passenden Fragen gefunden.</p>`;
      return;
    }
    wrap.innerHTML = rows.map((r, i) => `
      <button class="qa-sample" data-index="${i}" title="Quelle: ${escapeHtml(String(r.source || "").slice(0, 300))}">
        <span class="qa-sample-q">${escapeHtml(r.question || "")}</span>
        <span class="small muted">→ ${escapeHtml(String(r.answer || "").slice(0, 140))}${String(r.answer || "").length > 140 ? "…" : ""}</span>
        <span class="qa-sample-meta">${escapeHtml(r.kind || "frage")} · ${escapeHtml(r.question_style || "clean")} · Absatz ${r.paragraph_index != null ? Number(r.paragraph_index) + 1 : "?"}</span>
      </button>`).join("");
    $$(".qa-sample", wrap).forEach((btn) => {
      btn.addEventListener("click", () => {
        const row = rows[Number(btn.dataset.index)];
        if (!row) return;
        if ($("qaQuestion")) $("qaQuestion").value = row.question;
        runAsk();
      });
    });
  } catch (err) {
    wrap.innerHTML = `<p class="hint">${escapeHtml(String(err.message || err))}</p>`;
  }
}

function deepMergeInto(dst, patch) {
  Object.entries(patch || {}).forEach(([k, v]) => {
    if (v && typeof v === "object" && !Array.isArray(v) && dst[k] && typeof dst[k] === "object" && !Array.isArray(dst[k])) {
      deepMergeInto(dst[k], v);
    } else {
      dst[k] = Array.isArray(v) ? v.slice() : v;
    }
  });
  return dst;
}

const CONFIG_PRESETS = {
  cpu_balanced: {
    model: { context_length: 160, n_layers: 4, n_heads: 4, d_model: 128, d_ff: 512, dropout: 0.15 },
    train: {
      auto_batch_size: true, batch_ram_fraction: 0.7, max_steps: 3500, qa_max_steps: 1500,
      eval_interval: 100, learning_rate: 0.003, adaptive_lr: true, patience: 5,
      epoch_sampler: true, autosave: true, autosave_interval: 50, num_threads: 2,
    },
    live: { enabled: false },
  },
  quick: {
    data: { max_chars: 50000 },
    tokenizer: { vocab_size: 1024 },
    model: { context_length: 64, n_layers: 1, n_heads: 4, d_model: 64, d_ff: 128, dropout: 0.1 },
    train: {
      auto_batch_size: false, batch_size: 16, max_steps: 300, qa_max_steps: 250,
      eval_interval: 50, learning_rate: 0.003, adaptive_lr: true, patience: 5,
      epoch_sampler: true, autosave: true, autosave_interval: 25,
    },
    live: { enabled: false },
  },
  gpu: {
    model: { context_length: 256, n_layers: 6, n_heads: 6, d_model: 192, d_ff: 768, dropout: 0.1 },
    train: {
      auto_batch_size: true, batch_size_max: 512, gpu_memory_fraction: 0.8,
      max_steps: 6000, qa_max_steps: 2500, eval_interval: 150,
      learning_rate: 0.003, adaptive_lr: true, patience: 5, epoch_sampler: true,
      autosave: true, autosave_interval: 100,
    },
    live: { enabled: false },
  },
  quality: {
    model: { context_length: 256, n_layers: 6, n_heads: 6, d_model: 192, d_ff: 768, dropout: 0.1 },
    train: {
      auto_batch_size: true, batch_size_max: 512, max_steps: 8000, qa_max_steps: 3000,
      eval_interval: 150, learning_rate: 0.0025, adaptive_lr: true, patience: 6,
      epoch_sampler: true, autosave: true, autosave_interval: 100,
    },
    live: { enabled: false },
  },
};

function applyConfigPreset() {
  const key = $("configPreset")?.value || "";
  const preset = CONFIG_PRESETS[key];
  if (!preset) return;
  let base;
  try {
    base = JSON.parse($("configEditor").value);
  } catch (err) {
    base = deepClone(S.draftConfig || S.config || {});
  }
  deepMergeInto(base, preset);
  S.draftConfig = base;
  S.configDirty = true;
  $("configEditor").value = JSON.stringify(base, null, 2);
  renderHPForm();
  const errors = validateDraft();
  showHPErrors(errors);
  toast(errors.length ? `Preset geladen (${key}) — bitte Fehler prüfen.` : `Preset geladen: ${key}. Config noch speichern/starten.`);
}

function exportConfig() {
  let cfg;
  try {
    cfg = JSON.parse($("configEditor").value);
  } catch (err) {
    cfg = S.draftConfig || S.config || {};
  }
  const blob = new Blob([JSON.stringify(cfg, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "zarathustra_config.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  toast("Config exportiert.");
}

function importConfig(ev) {
  const file = ev.target?.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const cfg = JSON.parse(String(reader.result || ""));
      S.draftConfig = cfg;
      S.configDirty = true;
      $("configEditor").value = JSON.stringify(cfg, null, 2);
      renderHPForm();
      const errors = validateDraft();
      showHPErrors(errors);
      toast(errors.length ? "Config importiert — bitte Fehler prüfen." : "Config importiert.");
    } catch (err) {
      toast(`Config-Import fehlgeschlagen: ${err.message || err}`, "error");
    } finally {
      ev.target.value = "";
    }
  };
  reader.readAsText(file);
}

async function loadNetworkInfo() {
  try {
    S.networkInfo = await api("/api/network");
  } catch (err) {
    S.networkInfo = null;
  }
  if (S.status) renderStatus(S.status);
}

function renderGpuHistoryChart() {
  const canvas = $("gpuHistoryChart");
  if (!canvas) return;
  const hist = S.gpuHistory || [];
  const series = [
    { name: "GPU-Auslastung %", color: "#5eead4", points: hist.map((h) => [h.t, h.util]) },
    { name: "Speicherbus %", color: "#60a5fa", points: hist.map((h) => [h.t, h.memBus]) },
    { name: "VRAM-Belegung %", color: "#a78bfa", points: hist.map((h) => [h.t, h.vram]) },
  ];
  drawLineChart(canvas, series, {
    xLabel: "Zeit (s)",
    yLabel: "Prozent",
    empty: "Warte auf nvidia-smi-Daten ...",
  });
}

async function refreshGpuSmi() {
  if (S.gpuSmiLoading) return;
  S.gpuSmiLoading = true;
  try {
    const res = await api("/api/gpu");
    const card = $("gpuSmiCard");
    const badge = $("gpuSmiBadge");
    const hint = $("gpuSmiHint");
    const table = $("gpuSmiTable");
    const raw = $("gpuSmiRaw");
    if (!res.available || !res.gpus?.length) {
      if (card) card.classList.add("hidden");
      return;
    }
    if (card) card.classList.remove("hidden");
    if (badge) {
      badge.textContent = res.available ? `${res.gpus.length} GPU` : "keine GPU";
      badge.className = "badge " + (res.available ? "ok" : "muted");
    }
    if (hint) {
      const ts = res.updated_at ? new Date(res.updated_at * 1000).toLocaleTimeString("de-DE") : "–";
      if (res.torch_cuda === false) {
        hint.textContent = `ACHTUNG: nvidia-smi findet GPU, aber PyTorch nutzt CUDA nicht (torch=${res.torch_version || "?"}) – Training läuft auf CPU! · ${ts}`;
        if (badge) { badge.textContent = "CPU-Build"; badge.className = "badge err"; }
      } else {
        hint.textContent = `${res.source || "nvidia-smi"} · PyTorch CUDA ✓ · aktualisiert ${ts}${res.error ? " · " + res.error : ""}`;
      }
    }
    if (table) {
      if (!res.available || !res.gpus?.length) {
        table.innerHTML = `<tbody><tr><td class="hint">Keine NVIDIA-GPU / nvidia-smi nicht verfügbar. CPU-Fallback bleibt aktiv.</td></tr></tbody>`;
      } else {
        const rows = res.gpus.map((g) => {
          const used = Number(g.memory_used_mb) || 0;
          const total = Number(g.memory_total_mb) || 0;
          const pct = total > 0 ? 100 * used / total : 0;
          const util = g.utilization_gpu != null ? `${fmtNum(g.utilization_gpu, 0)} %` : "–";
          const memutil = g.utilization_memory != null ? `${fmtNum(g.utilization_memory, 0)} %` : "–";
          const temp = g.temperature_c != null ? `${fmtNum(g.temperature_c, 0)} °C` : "–";
          const power = g.power_draw_w != null
            ? `${fmtNum(g.power_draw_w, 1)} W${g.power_limit_w != null ? " / " + fmtNum(g.power_limit_w, 0) + " W" : ""}`
            : "–";
          const fan = g.fan_percent != null ? `${fmtNum(g.fan_percent, 0)} %` : "–";
          return `<tr>
            <td class="num">${escapeHtml(String(g.index))}</td>
            <td>${escapeHtml(g.name || "GPU")}</td>
            <td class="num">${escapeHtml(util)}</td>
            <td class="num">${escapeHtml(memutil)}</td>
            <td class="num">${used.toFixed(0)} / ${total.toFixed(0)} MB (${pct.toFixed(0)} %)</td>
            <td class="num">${escapeHtml(temp)}</td>
            <td class="num">${escapeHtml(power)}</td>
            <td class="num">${escapeHtml(fan)}</td>
          </tr>`;
        }).join("");
        table.innerHTML = `
          <thead><tr><th>#</th><th>Name</th><th>GPU-Auslastung</th><th>Speicher-Auslastung</th><th>VRAM</th><th>Temp</th><th>Power</th><th>Fan</th></tr></thead>
          <tbody>${rows}</tbody>`;
      }
    }
    if (raw) raw.textContent = res.available ? (res.raw || "–") : (res.error || "nvidia-smi nicht verfügbar");
    if (res.available && res.gpus?.length) {
      const g = res.gpus[0];
      const used = Number(g.memory_used_mb) || 0;
      const total = Number(g.memory_total_mb) || 0;
      const vramPct = total > 0 ? 100 * used / total : 0;
      const now = Number(res.updated_at || Date.now() / 1000);
      if (S.gpuHistoryStart == null) S.gpuHistoryStart = now;
      const powerPct = (g.power_draw_w != null && g.power_limit_w)
        ? 100 * Number(g.power_draw_w) / Number(g.power_limit_w)
        : null;
      S.gpuHistory.push({
        t: Math.max(0, now - S.gpuHistoryStart),
        util: g.utilization_gpu != null ? Number(g.utilization_gpu) : 0,
        memBus: g.utilization_memory != null ? Number(g.utilization_memory) : 0,
        vram: vramPct,
        temp: g.temperature_c != null ? Number(g.temperature_c) : null,
        power: g.power_draw_w != null ? Number(g.power_draw_w) : null,
        powerPct,
      });
      if (S.gpuHistory.length > 180) S.gpuHistory.splice(0, S.gpuHistory.length - 180);
      S.lastGpu = {
        util: Number(g.utilization_gpu) || 0,
        memBus: Number(g.utilization_memory) || 0,
        vram: vramPct,
        temp: g.temperature_c != null ? Number(g.temperature_c) : null,
        power: g.power_draw_w != null ? Number(g.power_draw_w) : null,
      };
      if ($("tickerGpu")) {
        $("tickerGpu").textContent = `GPU ${fmtNum(S.lastGpu.util, 0)}% · VRAM ${S.lastGpu.vram.toFixed(0)}%`;
      }
      if ($("gpuSmiLive")) {
        const gauge = (pct, label, cls = "") => {
          const v = Math.max(0, Math.min(100, Number(pct) || 0));
          return `<div class="gpu-gauge ${cls}" style="--pct:${v.toFixed(1)}"><div class="gpu-gauge-inner"><b>${fmtNum(v, 0)}%</b><span>${escapeHtml(label)}</span></div></div>`;
        };
        const sub = (label, value) => `<div class="gpu-sub-stat"><div class="lbl">${escapeHtml(label)}</div><div class="val">${escapeHtml(value)}</div></div>`;
        $("gpuSmiLive").innerHTML = `
          <div class="gpu-gauge-row">
            ${gauge(g.utilization_gpu, "GPU")}
            ${gauge(g.utilization_memory, "Speicher", "blue")}
            ${gauge(vramPct, "VRAM", "violet")}
          </div>
          <div class="gpu-sub-stats">
            ${sub("Temp", g.temperature_c != null ? `${fmtNum(g.temperature_c, 0)} °C` : "–")}
            ${sub("Power", g.power_draw_w != null ? `${fmtNum(g.power_draw_w, 0)} W` : "–")}
            ${sub("VRAM", `${used.toFixed(0)} / ${total.toFixed(0)} MB`)}
          </div>`;
      }
      renderGpuHistoryChart();
    }
  } catch (err) {
    if ($("gpuSmiBadge")) $("gpuSmiBadge").textContent = "offline";
    if ($("gpuSmiHint")) $("gpuSmiHint").textContent = String(err.message || err);
  } finally {
    S.gpuSmiLoading = false;
  }
}

async function loadAutosavePrompt() {
  if (S.autosavePrompted) return;
  try {
    const res = await api("/api/autosave");
    if (!res.available || !res.latest) return;
    S.autosavePrompted = true;
    S.autosaveInfo = res.latest;
    const a = res.latest;
    if ($("autosaveExtraSteps")) {
      const atHardCap = a.step != null && a.max_steps != null && Number(a.step) >= Number(a.max_steps);
      $("autosaveExtraSteps").value = atHardCap ? 500 : 0;
    }
    const stageLabel = a.stage === "posttrain" ? "Post-Training (Fragen/Antworten)" : "Pre-Training (Text)";
    const compatible = a.compatible !== false;
    const rows = [
      ["Stage", stageLabel],
      ["Kompatibel", compatible ? "ja" : `NEIN – ${a.incompatible_reason || "Config geändert"}`],
      ["Status", a.status || (a.completed ? "finished" : "running")],
      ["Step", `${a.step ?? "?"} / ${a.max_steps ?? "?"}`],
      ["Best Val Loss", fmtNum(a.best_val_loss, 4)],
      ["Letzter Val Loss", fmtNum(a.last_val_loss, 4)],
      ["Laufzeit", a.elapsed != null ? fmtDuration(a.elapsed) : "–"],
      ["Gespeichert", a.updated_at || "–"],
      ["Datei", `${a.file || "autosave"} · ${fmtBytes(a.size || 0)}`],
    ];
    if ($("autosaveInfo")) {
      $("autosaveInfo").innerHTML = rows.map(([k, v]) =>
        `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`
      ).join("");
    }
    if ($("btnAutosaveResume")) $("btnAutosaveResume").disabled = !compatible;
    if ($("btnAutosaveLoad")) $("btnAutosaveLoad").disabled = !compatible;
    if ($("btnAutosaveDiscard")) $("btnAutosaveDiscard").textContent = compatible ? "Verwerfen" : "Alten Autosave verwerfen";
    if ($("autosaveModal")) $("autosaveModal").classList.remove("hidden");
  } catch (err) {
    // Kein Autosave oder Endpoint nicht erreichbar: einfach normal starten.
  }
}

async function handleAutosave(action) {
  const a = S.autosaveInfo;
  if (!a) {
    hideAutosaveModal();
    return;
  }
  if (action !== "discard" && a.compatible === false) {
    toast(`Autosave nicht kompatibel: ${a.incompatible_reason || "Config geändert"}`, "error");
    return;
  }
  try {
    if (action === "resume") {
      const extraSteps = Math.max(0, Number($("autosaveExtraSteps")?.value) || 0);
      const resetOptimizer = !!($("autosaveResetOptimizer")?.checked);
      const res = await api("/api/start", {
        method: "POST",
        body: JSON.stringify({
          action: "resume",
          stage: a.stage,
          extra_steps: extraSteps,
          reset_optimizer: resetOptimizer,
        }),
      });
      hideAutosaveModal();
      resetReadyViews();
      toast("Autosave wiederhergestellt — Training läuft weiter.");
      pollStatus();
    } else if (action === "load") {
      await api("/api/autosave/load", {
        method: "POST",
        body: JSON.stringify({ stage: a.stage }),
      });
      hideAutosaveModal();
      toast("Autosave-Modell geladen.");
      pollStatus();
    } else if (action === "discard") {
      await api("/api/autosave/clear", {
        method: "POST",
        body: JSON.stringify({ stage: a.stage }),
      });
      hideAutosaveModal();
      toast("Autosave verworfen.");
      pollStatus();
    }
  } catch (err) {
    toast(String(err.message || err), "error");
  }
}

async function loadQaInfo() {
  if (S.qaLoaded && (S.qaData?.count || 0) > 0) return;
  try {
    const res = await api("/api/qa?limit=12");
    S.qaData = res;
    S.qaLoaded = (res.count || 0) > 0;
    const count = res.count ?? 0;
    if ($("qaDatasetBadge")) $("qaDatasetBadge").textContent = `${count} Fragen/Antworten`;
    if ($("qaDatasetHint")) {
      const meta = res.meta || {};
      $("qaDatasetHint").textContent = meta.n_train != null
        ? `${meta.n_train} Train / ${meta.n_val} Val · max. ${meta.example_tokens_max ?? "?"} Tokens`
        : "";
    }
    if ($("homeQaValue")) $("homeQaValue").textContent = `${Number(count).toLocaleString("de-DE")} Paare`;
    const kindSel = $("qaKindSelect");
    if (kindSel && kindSel.options.length <= 1 && res.kinds) {
      Object.keys(res.kinds).sort().forEach((k) => {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = `${k} (${res.kinds[k]})`;
        kindSel.appendChild(opt);
      });
    }
    renderQaSamples();
    renderHomeSamples();
    loadQaBrowser();
  } catch (err) {
    if ($("qaDatasetBadge")) $("qaDatasetBadge").textContent = "QA nicht verfügbar";
    if ($("qaSamples")) $("qaSamples").innerHTML = `<p class="hint">${escapeHtml(String(err.message || err))}</p>`;
  }
}

function renderQaSamples() {
  const wrap = $("qaSamples");
  if (!wrap) return;
  const samples = S.qaData?.samples || [];
  if (!samples.length) {
    wrap.innerHTML = `<p class="hint">Keine Beispielfragen gefunden.</p>`;
    return;
  }
  wrap.innerHTML = samples.map((s, i) => `
    <button class="qa-sample" data-index="${i}" title="Beispielantwort: ${escapeHtml(s.answer || "")}">
      <span class="qa-sample-q">${escapeHtml(s.question || "")}</span>
      <span class="qa-sample-meta">${escapeHtml(s.kind || "Frage")}</span>
    </button>`).join("");
  $$(".qa-sample", wrap).forEach((btn) => {
    btn.addEventListener("click", () => {
      const sample = samples[Number(btn.dataset.index)];
      if (!sample) return;
      $("qaQuestion").value = sample.question;
      runAsk();
    });
  });
}

function renderHomeSamples() {
  const wrap = $("homeSamples");
  if (!wrap) return;
  const samples = (S.qaData?.samples || []).slice(0, 5);
  if (!samples.length) {
    wrap.innerHTML = `<p class="hint">Noch keine Beispielfragen geladen.</p>`;
    return;
  }
  wrap.innerHTML = samples.map((s, i) => `
    <button class="qa-sample" data-index="${i}" title="Beispielantwort: ${escapeHtml(s.answer || "")}">
      <span class="qa-sample-q">${escapeHtml(s.question || "")}</span>
      <span class="qa-sample-meta">${escapeHtml(s.kind || "Frage")}</span>
    </button>`).join("");
  $$(".qa-sample", wrap).forEach((btn) => {
    btn.addEventListener("click", () => {
      const sample = samples[Number(btn.dataset.index)];
      if (!sample) return;
      if ($("homeQuestion")) $("homeQuestion").value = sample.question;
      runHomeAsk();
    });
  });
}

function renderAskResultHtml(res, question) {
  const generated = (res.tokens || []).filter((t) => t.kind === "generated");
  const answerHtml = generated.length
    ? generated.map((t) => {
        const disp = t.display ?? t.token ?? "";
        const title = `Token ${t.token_id}${t.token_prob != null ? " · p=" + fmtNum(t.token_prob, 3) : ""}`;
        return `<span class="qa-answer-token" title="${escapeHtml(title)}">${escapeHtml(disp)}</span>`;
      }).join(`<span class="token-sep" aria-hidden="true">|</span>`)
    : `<span class="qa-answer-token">${escapeHtml(res.answer || "–")}</span>`;
  return `<div class="small muted">Frage</div><div class="mono">${escapeHtml(res.question || question)}</div>` +
    `<div class="small muted" style="margin-top:8px">Antwort <span class="token-sep-hint">· Token-Grenzen leicht mit |</span></div>` +
    `<div class="mono qa-answer-tokens">${answerHtml}</div>`;
}

async function runHomeAsk() {
  const question = ($("homeQuestion")?.value || "").trim();
  if (!question) {
    if ($("homeAnswer")) $("homeAnswer").textContent = "Bitte eine Frage eingeben.";
    return;
  }
  const btn = $("btnHomeAsk");
  const spinner = $("homeAskSpinner");
  if (btn) btn.disabled = true;
  if (spinner) spinner.classList.remove("hidden");
  if ($("homeAnswer")) $("homeAnswer").textContent = "läuft ...";
  try {
    const res = await api("/api/ask", {
      method: "POST",
      body: JSON.stringify({ question, max_tokens: 80, temperature: 0.2, seed: 42 }),
    });
    if ($("homeAnswer")) {
      $("homeAnswer").innerHTML = renderAskResultHtml(res, question);
    }
  } catch (err) {
    if ($("homeAnswer")) $("homeAnswer").textContent = String(err.message || err);
    if (err.readiness) renderReadiness(err.readiness);
    toast(`Frage fehlgeschlagen: ${err.message || err}`, "error");
  } finally {
    if (btn) btn.disabled = false;
    if (spinner) spinner.classList.add("hidden");
  }
}

async function runAsk() {
  const question = ($("qaQuestion").value || "").trim();
  if (!question) {
    $("qaAnswer").textContent = "Bitte eine Frage eingeben.";
    return;
  }
  const btn = $("btnAsk");
  const spinner = $("qaSpinner");
  btn.disabled = true;
  spinner.classList.remove("hidden");
  $("qaAnswer").textContent = "läuft ...";
  try {
    const res = await api("/api/ask", {
      method: "POST",
      body: JSON.stringify({
        question,
        max_tokens: Math.max(1, Number($("qaMax").value) || 80),
        temperature: Number($("qaTemp").value),
        seed: Number($("qaSeed").value) || 42,
      }),
    });
    $("qaAnswer").innerHTML = renderAskResultHtml(res, question);
  } catch (err) {
    $("qaAnswer").textContent = String(err.message || err);
    if (err.readiness) renderReadiness(err.readiness);
    toast(`Frage fehlgeschlagen: ${err.message || err}`, "error");
  } finally {
    btn.disabled = false;
    spinner.classList.add("hidden");
  }
}

async function runGeneration(evaluateOnly, bodyOverride = null) {
  stopPlay();
  const btn = $("btnGenerate");
  const spinner = $("genSpinner");
  btn.disabled = true;
  spinner.classList.remove("hidden");
  $("genOutput").textContent = "läuft ...";
  try {
    const body = bodyOverride || {
      prompt: $("genPrompt").value,
      max_tokens: Math.max(1, Number($("genMax").value) || 30),
      temperature: Number($("genTemp").value),
      top_k: Number($("genTopK").value) || 40,
      seed: Number($("genSeed").value) || 42,
      evaluate_only: false,
      use_training_context: $("genUseContext") ? $("genUseContext").checked : true,
    };
    S.lastGenBody = body;
    const res = await api("/api/generate", { method: "POST", body: JSON.stringify(body) });
    S.generation = res;
    S.step = res.tokens.length;
    const specKeys = Object.keys(res.tokens[0]?.specs || {});
    let autoKey = specKeyForSelection();
    if (!specKeys.includes(autoKey)) autoKey = specKeys[0] || null;
    S.selectedGen = res.tokens.length ? { i: res.tokens.length - 1, specKey: autoKey } : null;
    $("genStopBadge").textContent = res.stop_reason || "";
    renderGeneration();
    await renderGenerationCharts();
    renderGenVoronoi();
    if (S.lastTab === "generator") {
      if (S.universe) renderUniverseCharts();
      else loadUniverse();
    }
    const source = res.voronoi?.source || S.voronoiSource;
    if (!S.voronoiLayers.length || !S.voronoiLayerData || (source && S.voronoiSource !== source)) {
      await loadVoronoiLayers();
    } else {
      renderVoronoi();
    }
    if (S.lastTab === "space" && S.points) renderSpaceCharts();
  } catch (err) {
    $("genOutput").textContent = String(err.message || err);
    if (err.readiness) {
      renderReadiness(err.readiness);
      if ($("genReadiness")) {
        $("genReadiness").textContent = `${err.readiness.title || ""} ${err.readiness.actionable || ""}`.trim();
      }
    }
    toast(`Generierung fehlgeschlagen: ${err.message || err}`, "error");
  } finally {
    btn.disabled = false;
    spinner.classList.add("hidden");
  }
}

function renderGeneration() {
  if (!S.generation) return;
  const g = S.generation;
  $("genStepSlider").max = g.tokens.length;
  $("genStepSlider").value = S.step;
  $("genStepLabel").textContent = `${S.step} / ${g.tokens.length}`;
  $("genStopBadge").textContent = g.stop_reason || "";

  const out = [];
  g.tokens.slice(0, S.step).forEach((t, i) => {
    const disp = t.display ?? t.token;
    const cls = [
      "tok",
      t.kind,
      t.aggregate?.max >= 0.65 ? "unsure" : "",
      i === S.step - 1 ? "current" : "",
      disp ? "" : "empty",
    ].filter(Boolean).join(" ");
    out.push(`<span class="${cls}" data-index="${i}">${escapeHtml(disp)}</span>`);
  });
  $("genOutput").innerHTML = out.join("") || `<span class="hint">Noch keine Tokens.</span>`;
  $$("#genOutput .tok").forEach((el) => {
    el.addEventListener("click", () => selectGenToken(Number(el.dataset.index)));
  });

  const o = g.overall || {};
  $("genOverall").innerHTML = [
    ["Stop", g.stop_reason],
    ["Tokens", g.tokens.length],
    ["Score mean", g.scoring_available ? fmtNum(o.score_mean, 4) : "–"],
    ["Score max", g.scoring_available ? fmtNum(o.score_max, 4) : "–"],
    ["unsichere Tokens", g.scoring_available ? o.uncertain_tokens : "–"],
    ["Scoring", g.scoring_available
      ? (g.scoring_source === "live"
        ? `Live · Step ${g.scoring_meta?.checkpoint_step ?? "?"} · ${g.scoring_meta?.sample_tokens ?? "?"} Tokens${g.scoring_meta?.full ? " · alle" : ""}`
        : "Volle Artefakte")
      : "noch nicht verfügbar"],
    ["Prompt", g.prompt_text],
    ["Generiert", g.generated_text],
    ["Trainingskontext", g.context?.found
      ? `gefunden · Absatz ${Number(g.context.paragraph_index) + 1} · ${g.context.used_prompt_tokens ?? "?"} Prompt-Tokens`
      : (g.context?.disabled ? "aus" : "nicht gefunden · Prompt-Kontext")],
  ].map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v ?? "–"))}</div>`).join("");
  if (!g.scoring_available) {
    const note = document.createElement("div");
    note.className = "row gap";
    const text = document.createElement("p");
    text.className = "hint";
    text.textContent = "Der Text und die Next-Token-Entropie sind verfügbar; die Feature-Space-Scores fehlen noch. Sobald der Live-Build bereit ist, hier nachladen.";
    const btn = document.createElement("button");
    btn.className = "btn small";
    btn.textContent = "Feature-Space-Scores jetzt holen";
    btn.addEventListener("click", () => runGeneration(false, S.lastGenBody));
    note.appendChild(text);
    note.appendChild(btn);
    $("genOverall").appendChild(note);
  }
  const specRows = Object.entries(g.spec_summary || {}).map(([key, s]) => `
    <tr>
      <td>${escapeHtml(key)}</td>
      <td class="num">${s.n}</td>
      <td class="num">${fmtNum(s.score_mean)}</td>
      <td class="num">${fmtNum(s.score_max)}</td>
      <td class="num">${fmtPct(s.coverage_rate)}</td>
    </tr>`).join("");
  if (specRows) {
    const div = document.createElement("div");
    div.className = "table-wrap";
    div.style.marginTop = "10px";
    div.innerHTML = `
      <table class="data-table">
        <thead><tr><th>Spec</th><th>n</th><th>mean</th><th>max</th><th>Coverage</th></tr></thead>
        <tbody>${specRows}</tbody>
      </table>`;
    $("genOverall").appendChild(div);
  }

  renderGenTable();
  renderGenFormula();
  renderGenAllLayers();
  renderSentenceLikeness(g);
  if (S.lastTab === "generator" && S.universe) renderUniverseCharts();
}

function segmentTrainLikeness(seg) {
  if (!seg) return null;
  const f = seg.feature_likeness;
  const p = seg.model_likelihood_percentile;
  if (f != null && p != null) return 0.5 * f + 0.5 * p;
  if (f != null) return f;
  if (p != null) return p;
  return null;
}

function renderSentenceLikeness(g) {
  if (!$("sentenceScore")) return;
  const sent = g?.sentence || {};
  const s = { ...(g?.voronoi?.summary || {}), ...sent };
  if (!g || !g.voronoi?.summary) {
    $("sentenceScore").textContent = "–";
    $("sentenceScore").style.color = "var(--muted)";
    $("sentenceLabel").textContent = "Voronoi-Daten noch nicht verfügbar";
    $("sentenceMatch").textContent = "Starte Training / Live-Feature-Space, damit exakte Punkt-Voronoi und k-Means-Regionen berechnet werden.";
    $("sentenceHint").textContent = "";
    $("sentenceProgress").style.width = "0%";
    $("sentenceTable").innerHTML = `<tbody><tr><td class="hint">Noch keine Voronoi-Generierung.</td></tr></tbody>`;
    if ($("sentenceBreakdown")) $("sentenceBreakdown").innerHTML = `<tbody><tr><td class="hint">Noch keine Sätze.</td></tr></tbody>`;
    if ($("sentenceText")) $("sentenceText").innerHTML = `<span class="hint">Noch kein Text.</span>`;
    $("sentenceExcerpt").style.display = "none";
    return;
  }
  const score = s.train_likeness;
  if (score == null) {
    $("sentenceScore").textContent = "–";
    $("sentenceScore").style.color = "var(--muted)";
    $("sentenceProgress").style.width = "0%";
  } else {
    $("sentenceScore").textContent = fmtPct(score);
    $("sentenceScore").style.color = likenessColor(score);
    $("sentenceProgress").style.width = `${100 * score}%`;
  }
  const scopeLabel = s.train_likeness_scope === "generated" ? "Generiert" : s.train_likeness_scope === "prompt" ? "Prompt" : "Gesamt";
  $("sentenceLabel").textContent = `${s.train_likeness_label || "Cluster-Nähe"} · Bezug: ${scopeLabel}`
    + (s.risk_label ? ` · Risiko: ${s.risk_label}` : "");
  const ctx = g.context || {};
  const exactTrain = Boolean(s.exact_train_context || g.sentence?.prompt?.exact_train_context);
  $("sentenceMatch").textContent =
    (ctx.found
      ? `${exactTrain ? "Exakt im Training gefunden" : "Datensatz-Kontext gefunden"} (Absatz ${Number(ctx.paragraph_index) + 1}, ${ctx.used_prefix_tokens ?? "?"} Prefix-Tokens). `
      : (ctx.disabled ? "Trainingskontext aus. " : "Kein Trainingskontext gefunden. "))
    + "Jeder Token wird am Perzentil seiner Voronoi-Region gemessen; keine binäre 0/100-Coverage.";

  const promptText = s.prompt_text ?? g.prompt_text ?? g.prompt ?? "";
  const genText = s.generated_text ?? g.generated_text ?? "";
  if ($("sentenceText")) {
    $("sentenceText").innerHTML =
      `<div class="small muted">Prompt</div><div class="mono">${escapeHtml(promptText || "–")}</div>` +
      `<div class="small muted" style="margin-top:8px">Fortsetzung</div><div class="mono">${escapeHtml(genText || "–")}</div>`;
  }

  const totalTrain = (S.voronoiLayers || []).reduce((a, l) => a + Number(l.n_train || 0), 0);
  const layerHit = g.voronoi?.layers ? Object.values(g.voronoi.layers) : [];
  const totalHit = layerHit.reduce((a, l) => a + Number(l.n_hit || 0), 0);
  const totalRegions = layerHit.reduce((a, l) => a + Number(l.k || 0), 0);
  const ml = g.sentence?.overall;
  $("sentenceHint").textContent =
    `Voronoi-Quelle: ${g.voronoi.source === "live" ? "Live" : "Volle Daten"} · `
    + `${totalHit}/${totalRegions} Regionen getroffen · ${totalTrain.toLocaleString("de-DE")} exakte Trainingspunkte über alle Layer`
    + (ml?.perplexity != null ? ` · Modell-PPL (sekundär) ${fmtNum(ml.perplexity, 2)}` : "");
  $("sentenceExcerpt").style.display = "none";

  const rows = [
    ["Prompt", s.prompt],
    ["Generiert", s.generated],
    ["Gesamt", s.overall],
  ].map(([label, seg]) => {
    if (!seg) return "";
    const tl = seg.train_likeness;
    const layers = Object.values(seg.layers || {});
    const visited = layers.length
      ? layers.reduce((a, l) => a + Number(l.hit_fraction || 0), 0) / layers.length
      : null;
    return `<tr>
      <td>${label}</td>
      <td class="num" style="color:${tl == null ? "var(--muted)" : likenessColor(tl)}">${tl == null ? "–" : fmtPct(tl)}</td>
      <td class="num">${seg.coverage_exact == null ? "–" : fmtPct(seg.coverage_exact)}</td>
      <td class="num">${seg.coverage_coarse == null ? "–" : fmtPct(seg.coverage_coarse)}</td>
      <td class="num">${seg.gap_ratio_mean == null ? "–" : fmtNum(seg.gap_ratio_mean, 3)}</td>
      <td class="num">${seg.model_likelihood_percentile == null ? "–" : fmtPct(seg.model_likelihood_percentile)}</td>
      <td class="num">${seg.coverage_risk == null ? "–" : fmtPct(seg.coverage_risk)}</td>
      <td class="num" style="color:${seg.hallucination_risk == null ? "var(--muted)" : likenessColor(1 - seg.hallucination_risk)}">${seg.hallucination_risk == null ? "–" : fmtPct(seg.hallucination_risk)}</td>
      <td class="num">${visited == null ? "–" : fmtPct(visited)}</td>
      <td class="num">${seg.n_tokens}</td>
    </tr>`;
  }).join("");
  $("sentenceTable").innerHTML = `
    <thead><tr>
      <th>Segment</th><th>Cluster-Nähe</th><th>Coverage exakt</th><th>Coverage coarse</th>
      <th>Gap-Ratio</th><th>Modell-Perzentil</th><th>Coverage-Risiko</th><th>Halluzinationsrisiko</th>
      <th>Regionen besucht</th><th>Tokens</th>
    </tr></thead>
    <tbody>${rows}</tbody>`;

  if ($("sentenceBreakdown")) {
    const sentences = s.sentences || [];
    if (!sentences.length) {
      $("sentenceBreakdown").innerHTML = `<tbody><tr><td class="hint">Keine Sätze erkannt.</td></tr></tbody>`;
    } else {
      const srows = sentences.map((row) => {
        const vals = Object.values(row.layers || {})
          .map((l) => l.cluster_likeness)
          .filter((v) => v != null);
        const best = vals.length ? Math.max(...vals) : null;
        const worst = vals.length ? Math.min(...vals) : null;
        const regionCount = new Set(
          Object.values(row.layers || {}).flatMap((l) => l.clusters || [])
        ).size;
        const kind = row.kind === "generated" ? "generiert" : row.kind === "prompt" ? "prompt" : "gemischt";
        return `<tr title="${escapeHtml(row.text || "")}">
          <td>${escapeHtml(String(row.text || "").slice(0, 140))}${String(row.text || "").length > 140 ? "…" : ""}</td>
          <td>${kind}</td>
          <td class="num" style="color:${row.cluster_likeness == null ? "var(--muted)" : likenessColor(row.cluster_likeness)}">${row.cluster_likeness == null ? "–" : fmtPct(row.cluster_likeness)}</td>
          <td class="num">${row.n_tokens}</td>
          <td class="num">${regionCount}</td>
          <td class="num">${best == null ? "–" : fmtPct(best)}</td>
          <td class="num">${worst == null ? "–" : fmtPct(worst)}</td>
        </tr>`;
      }).join("");
      $("sentenceBreakdown").innerHTML = `
        <thead><tr><th>Satz</th><th>Typ</th><th>Cluster-Nähe</th><th>Tokens</th><th>Regionen</th><th>bester Layer</th><th>schwächster Layer</th></tr></thead>
        <tbody>${srows}</tbody>`;
    }
  }
}

async function renderGenerationCharts() {
  if (!S.generation) return;
  renderGenHeatmap();
  await renderGenScatter();
}

function renderGenHeatmap() {
  const g = S.generation;
  if (!g || !g.tokens.length) return;
  const rows = g.tokens.slice(0, S.step);
  const cols = Object.keys(g.tokens[0].specs || {});
  if (!rows.length || !cols.length) {
    const c = $("genHeatmap");
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.fillStyle = "#92a2b5";
    ctx.font = "13px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Feature-Space-Scores noch nicht verfügbar.", c.width / 2, c.height / 2);
    return;
  }
  const values = rows.map((t) => cols.map((k) => t.specs[k]?.score ?? null));
  drawHeatmap($("genHeatmap"), rows.map((t) => t.token), cols, values, {
    onClick: (row, colKey) => selectGenToken(row, colKey),
    title: "Score",
  });
}

function drawHeatmap(canvas, rowLabels, colLabels, values, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (w < 20 || h < 20) return;
  ctx.clearRect(0, 0, w, h);
  const left = 78, top = 34, right = 10, bottom = 8;
  const rows = values.length;
  const cols = colLabels.length;
  if (!rows || !cols) return;
  const cw = (w - left - right) / cols;
  const ch = (h - top - bottom) / rows;
  ctx.font = "9px ui-monospace, monospace";
  ctx.fillStyle = "#92a2b5";
  ctx.textAlign = "center";
  colLabels.forEach((c, j) => {
    ctx.save();
    ctx.translate(left + cw * (j + 0.5), top - 10);
    ctx.rotate(-0.55);
    ctx.fillText(shortSpec(c), 0, 0);
    ctx.restore();
  });
  const labelEvery = Math.max(1, Math.floor(rows / Math.max(1, Math.floor((h - top - bottom) / 11))));
  rowLabels.forEach((r, i) => {
    if (i % labelEvery !== 0) return;
    ctx.fillStyle = "#92a2b5";
    ctx.textAlign = "right";
    const txt = String(r ?? "");
    ctx.fillText(txt.length > 12 ? txt.slice(0, 12) + "…" : txt, left - 6, top + ch * (i + 0.62));
  });
  values.forEach((row, i) => {
    row.forEach((v, j) => {
      const x = left + j * cw;
      const y = top + i * ch;
      if (v == null || Number.isNaN(v)) {
        ctx.fillStyle = "rgba(255,255,255,0.035)";
      } else {
        ctx.fillStyle = scoreColor(v);
      }
      ctx.fillRect(x + 0.5, y + 0.5, Math.max(0.5, cw - 1), Math.max(0.5, ch - 1));
    });
  });
  ctx.strokeStyle = "rgba(42,54,68,0.85)";
  ctx.strokeRect(left, top, w - left - right, h - top - bottom);
  canvas._heatmap = { rows, cols, cw, ch, left, top, values };
  canvas.onmousemove = (ev) => {
    const hm = canvas._heatmap;
    if (!hm) return;
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    const j = Math.floor((mx - hm.left) / hm.cw);
    const i = Math.floor((my - hm.top) / hm.ch);
    if (i < 0 || j < 0 || i >= hm.rows || j >= hm.cols) {
      $("tooltip").classList.add("hidden");
      return;
    }
    const val = hm.values[i]?.[j];
    const tip = $("tooltip");
    tip.innerHTML = `<div><strong>${escapeHtml(rowLabels[i] ?? "")}</strong></div><div class="mono">${escapeHtml(colLabels[j])} · ${fmtNum(val)}</div>`;
    tip.style.left = `${ev.clientX + 14}px`;
    tip.style.top = `${ev.clientY + 14}px`;
    tip.classList.remove("hidden");
    canvas.style.cursor = "pointer";
  };
  canvas.onmouseleave = () => {
    $("tooltip").classList.add("hidden");
    canvas.style.cursor = "default";
  };
  canvas.onclick = (ev) => {
    const hm = canvas._heatmap;
    if (!hm || !opts.onClick) return;
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    const j = Math.floor((mx - hm.left) / hm.cw);
    const i = Math.floor((my - hm.top) / hm.ch);
    if (i < 0 || j < 0 || i >= hm.rows || j >= hm.cols) return;
    opts.onClick(i, hm.cols[j]);
  };
}

async function renderGenScatter() {
  if (!S.generation) return;
  const key = `${S.selection.space}:L${S.selection.layer}`;
  const traj = buildTrajectory();
  let context = S.genBackground;
  if (!context || context.space !== S.selection.space || context.layer !== S.selection.layer) {
    try {
      context = await api(`/api/space/points?space=${encodeURIComponent(S.selection.space)}&layer=${S.selection.layer}&mode=${encodeURIComponent(S.selection.mode)}&n_bins=${S.selection.n_bins}&sample=3000`);
      S.genBackground = context;
    } catch (err) {
      context = null;
    }
  }
  $("genScatterHint").textContent = context
    ? `${key} · ${S.generation.tokens.length} Tokens · Schritt ${S.step}`
    : `${key} · Feature-Space noch nicht bereit · Schritt ${S.step}`;
  const pca = context?.pca_explained || [];
  drawScatter($("genScatter"), {
    background: context?.background,
    points: context?.points || [],
    viz: context?.viz,
    bounds: context?.bounds,
    colorBy: "split",
    showVoronoi: true,
    showDensity: true,
    showTokens: S.voronoiShowTokens,
    trajectory: traj,
    xLabel: `PC1${pca[0] != null ? ` (${fmtPct(pca[0])})` : ""}`,
    yLabel: `PC2${pca[1] != null ? ` (${fmtPct(pca[1])})` : ""}`,
    onMetricClick: (item) => inspectIndex(item.idx),
    onTrajectoryClick: (item) => selectGenToken(item.tokenIndex, item.specKey),
  });
}

function specKeyForSelection() {
  return `${S.selection.space}:L${S.selection.layer}`;
}

function selectGenToken(i, specKey = null) {
  if (!S.generation) return;
  stopPlay();
  const t = S.generation.tokens[i];
  if (!t) return;
  const keys = Object.keys(t.specs || {});
  let key = specKey || specKeyForSelection();
  if (!key || !keys.includes(key)) key = keys[0] || null;
  S.selectedGen = { i, specKey: key };
  S.step = Math.max(S.step, i + 1);
  renderGeneration();
  renderGenHeatmap();
  renderGenScatter();
}

function renderGenTable() {
  const g = S.generation;
  if (!g) return;
  const key = S.selectedGen?.specKey || specKeyForSelection();
  const rows = g.tokens.slice(0, S.step);
  $("genTable").innerHTML = `
    <thead><tr>
      <th>#</th><th>Token</th><th>Art</th><th>max</th><th>mean</th>
      <th>Score</th><th>Cov</th><th>Cluster</th><th>p_cell</th><th>p_knn</th><th>p_glob</th><th>Range</th><th>H(next)</th>
    </tr></thead>
    <tbody>
      ${rows.map((t, i) => {
        const spec = t.specs?.[key] || Object.values(t.specs || {})[0] || {};
        const has = spec && spec.score != null;
        const sel = S.selectedGen?.i === i;
        return `<tr data-index="${i}" class="${sel ? "selected" : ""}">
          <td class="num">${i}</td>
          <td>${escapeHtml(t.display ?? t.token)}</td>
          <td>${escapeHtml(t.kind)}</td>
          <td class="num">${g.scoring_available ? fmtNum(t.aggregate?.max) : "–"}</td>
          <td class="num">${g.scoring_available ? fmtNum(t.aggregate?.mean) : "–"}</td>
          <td class="num">${has ? fmtNum(spec.score) : "–"}</td>
          <td>${has ? (spec.coverage ? "ja" : "nein") : "–"}</td>
          <td class="num">${spec.cluster_id ?? "–"}</td>
          <td class="num">${fmtNum(spec.p_cell)}</td>
          <td class="num">${fmtNum(spec.p_knn)}</td>
          <td class="num">${fmtNum(spec.p_global)}</td>
          <td class="num">${fmtNum(spec.range_fraction)}</td>
          <td class="num">${fmtNum(t.sampling?.entropy)}</td>
        </tr>`;
      }).join("")}
    </tbody>`;
  $$("#genTable tbody tr").forEach((tr) => {
    tr.addEventListener("click", () => selectGenToken(Number(tr.dataset.index), key));
  });
}

function renderGenFormula() {
  const target = $("genFormula");
  if (!S.generation) {
    target.innerHTML = `<span class="hint">Noch keine Generierung.</span>`;
    return;
  }
  const sel = S.selectedGen;
  if (!sel) {
    target.innerHTML = `<span class="hint">Klicke ein Token in der Tabelle, Heatmap oder Trajektorie.</span>`;
    return;
  }
  const t = S.generation.tokens[sel.i];
  if (!t) {
    target.innerHTML = `<span class="hint">Token nicht gefunden.</span>`;
    return;
  }
  const spec = sel.specKey ? t.specs?.[sel.specKey] : null;
  if (!spec) {
    target.innerHTML = `
      <div class="score-label">Ausgewähltes Token</div>
      <div class="token-big">${escapeHtml(t.display ?? t.token)}</div>
      <div class="hint">${t.kind} · Step ${sel.i} · Feature-Space-Scores noch nicht verfügbar.</div>
      <div class="kv" style="margin-top:10px">
        <div class="k">H(next)</div><div class="v">${fmtNum(t.sampling?.entropy)}</div>
        <div class="k">top1 prob</div><div class="v">${fmtNum(t.sampling?.top1_prob)}</div>
        <div class="k">sampled prob</div><div class="v">${fmtNum(t.sampling?.sampled_prob)}</div>
        <div class="k">actual next prob</div><div class="v">${fmtNum(t.sampling?.actual_next_prob)}</div>
      </div>`;
    if (t.sampling?.topk?.length) {
      const div = document.createElement("div");
      div.className = "table-wrap";
      div.innerHTML = `
        <table class="data-table">
          <thead><tr><th>Top-k Token</th><th>prob</th></tr></thead>
          <tbody>${t.sampling.topk.map((x) => `<tr><td>${escapeHtml(x.token)}</td><td class="num">${fmtNum(x.prob, 5)}</td></tr>`).join("")}</tbody>
        </table>`;
      target.appendChild(div);
    }
    return;
  }
  const cfg = S.generation.config || {};
  const w = cfg.weights || {};
  const terms = [];
  const den = [];
  const push = (name, value) => {
    if (value == null || Number.isNaN(value)) return;
    const ww = Number(w[name] ?? 0);
    if (ww <= 0) return;
    terms.push(`${texNum(ww, 2)}\\cdot ${texNum(value)}`);
    den.push(texNum(ww, 2));
  };
  push("coverage", spec.coverage ? 0 : 1);
  push("cell", spec.p_cell);
  push("knn", spec.p_knn);
  push("global", spec.p_global);
  push("range", spec.range_fraction);
  const tex = `S \\approx \\frac{${terms.join(" + ") || "0"}}{${den.join(" + ") || "1"}} \\approx ${texNum(spec.score)}`;

  target.innerHTML = `
    <div class="score-label">Ausgewähltes Token</div>
    <div class="token-big">${escapeHtml(t.display ?? t.token)}</div>
    <div class="hint">${t.kind} · Step ${sel.i} · ${escapeHtml(sel.specKey)} · Cluster ${spec.cluster_id} · Coverage ${spec.coverage ? "ja" : "nein"}</div>
    <div class="kv" style="margin-top:10px">
      <div class="k">Score</div><div class="v">${fmtNum(spec.score, 4)}</div>
      <div class="k">p_cell</div><div class="v">${fmtNum(spec.p_cell)}</div>
      <div class="k">p_global</div><div class="v">${fmtNum(spec.p_global)}</div>
      <div class="k">p_knn</div><div class="v">${fmtNum(spec.p_knn)}</div>
      <div class="k">range_fraction</div><div class="v">${fmtNum(spec.range_fraction)}</div>
      <div class="k">d_global</div><div class="v">${fmtNum(spec.d_global)}</div>
      <div class="k">d_knn</div><div class="v">${fmtNum(spec.d_knn)}</div>
      <div class="k">dist_cell</div><div class="v">${fmtNum(spec.dist_cell)}</div>
      <div class="k">PCA</div><div class="v">${(spec.pca || []).map((v) => fmtNum(v)).join(", ")}</div>
      <div class="k">H(next)</div><div class="v">${fmtNum(t.sampling?.entropy)}</div>
      <div class="k">top1 prob</div><div class="v">${fmtNum(t.sampling?.top1_prob)}</div>
      <div class="k">actual next prob</div><div class="v">${fmtNum(t.sampling?.actual_next_prob)}</div>
      <div class="k">sampled prob</div><div class="v">${fmtNum(t.sampling?.sampled_prob)}</div>
    </div>
  `;
  target.appendChild(mathBlock(tex));
  if (t.sampling?.topk?.length) {
    const div = document.createElement("div");
    div.className = "table-wrap";
    div.innerHTML = `
      <table class="data-table">
        <thead><tr><th>Top-k Token</th><th>prob</th></tr></thead>
        <tbody>${t.sampling.topk.map((x) => `<tr><td>${escapeHtml(x.token)}</td><td class="num">${fmtNum(x.prob, 5)}</td></tr>`).join("")}</tbody>
      </table>`;
    target.appendChild(div);
  }
}

function togglePlay() {
  if (S.playing) {
    stopPlay();
    return;
  }
  if (!S.generation) return;
  S.playing = true;
  S.step = 0;
  $("btnPlay").textContent = "Stop";
  renderGeneration();
  S.playTimer = setInterval(() => {
    S.step = Math.min(S.generation.tokens.length, S.step + 1);
    if (S.step >= S.generation.tokens.length) stopPlay();
    renderGeneration();
    renderGenHeatmap();
    renderGenScatter();
  }, 160);
}

function stopPlay() {
  S.playing = false;
  if (S.playTimer) clearInterval(S.playTimer);
  S.playTimer = null;
  $("btnPlay").textContent = "Play";
}

document.addEventListener("DOMContentLoaded", () => {
  try {
    if (localStorage.getItem("zara_sidebar") === "0") {
      document.querySelector(".app-shell")?.classList.add("sidebar-collapsed");
    }
  } catch (e) {}
  initTabs();
  initControls();
  renderMath();
  loadConfigEditor();
  loadQaInfo();
  loadRuns();
  loadNetworkInfo();
  loadAutosavePrompt();
  refreshGpuSmi();
  pollStatus();
  setInterval(pollStatus, 1200);
  setInterval(refreshGpuSmi, 2000);
});
