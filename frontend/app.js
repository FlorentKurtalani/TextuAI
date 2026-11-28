/* ==========================================================================
   TextuAI v2.0.0 — Studio Controller (Zero-dependency ES2022 SPA)
   ========================================================================== */

(function () {
  "use strict";

  const i18n = window.TextuI18n;
  const THEME_STORAGE_KEY = "textuai.theme";
  const FORMAT_STORAGE_KEY = "textuai.outputFormat";
  const UI_MODE_KEY = "textuai.uiMode";
  const PIPELINE_MODE_KEY = "textuai.pipelineMode";
  const FIGURE_MODE_KEY = "textuai.figureMode";
  const RENAME_MODE_KEY = "textuai.renameMode";
  const RENAME_TEMPLATE_KEY = "textuai.renameTemplate";
  const AUTO_COVER_KEY = "textuai.autoCover";
  const AUTO_COVER_MODE_KEY = "textuai.autoCoverMode";
  const COVER_THEME_KEY = "textuai.coverTheme";
  const GUIDE_SEEN_KEY = "textuai.guideSeen.v110";
  const MAX_INITIAL_DIFF_ROWS = 1500;
  const PROGRESS_POLL_MS = 400;

  const SUPPORTED_EXTENSIONS = new Set([
    "pdf", "epub", "mobi", "azw3", "rtf", "txt", "md", "markdown", "fdx",
    "png", "jpg", "jpeg", "heic", "heif", "tif", "tiff", "webp"
  ]);

  const GUIDE_STEPS = [
    {
      titleKey: "guide.step1.title",
      descKey: "guide.step1.desc",
      svg:
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' +
        '<rect x="4" y="3" width="16" height="18" rx="2.5" />' +
        '<path d="M8 7.5h8" stroke="#EA7600" stroke-dasharray="2 2" />' +
        '<path d="M8 11.5h8M8 14.5h6" />' +
        '<path d="M8 17.5h4" stroke="currentColor" opacity="0.45" />' +
        "</svg>"
    },
    {
      titleKey: "guide.step2.title",
      descKey: "guide.step2.desc",
      svg:
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16" />' +
        '<path d="M7.5 12h9" stroke="#EA7600" />' +
        '<circle cx="12" cy="12" r="2.2" />' +
        "</svg>"
    },
    {
      titleKey: "guide.step3.title",
      descKey: "guide.step3.desc",
      svg:
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H12v17H6.5A2.5 2.5 0 0 0 4 21V5.5Z" />' +
        '<path d="M20 5.5A2.5 2.5 0 0 0 17.5 3H12v17h5.5a2.5 2.5 0 0 1 2.5 1V5.5Z" />' +
        '<path d="M7.5 8h2M14.5 8h2" stroke="#EA7600" />' +
        "</svg>"
    }
  ];

  /* ------------------------------------------------------------------------
     Application State
     ------------------------------------------------------------------------ */
  const state = {
    theme: "dark",
    queue: [],            // [{ id, file, name, size, ext, status, result, error, customFilename, pageRange, metadataOverride }]
    selectedId: null,
    editingRenameId: null,
    outputFormat: "md",   // txt | md | pdf | epub | rtf
    uiMode: "default",    // default (Auto 5-Stage) | custom
    confidenceThreshold: 0.88,
    forceAllMlx: false,
    checkpointStatus: null,
    draftLoadedForRunId: null,
    stage3MetaLoadedForRunId: null,
    pipelineMode: "cognitive", // cognitive | fast
    figureMode: "appendix",    // appendix | inline
    cleanBookText: true,
    albanianDiacriticFix: true,
    mlxPolish: false,
    ocrEnabled: true,
    ocrEngine: "mlx",     // mlx | vision
    ocrProofread: false,
    preserveStructure: true,
    autoCoverEnabled: false,
    autoCoverMode: "missing", // missing | always
    coverTheme: "dark",       // dark | light
    renameMode: "off",        // off | kindle | custom
    renameTemplate: "{Author} - {Title}",
    viewMode: "split",    // split | after | before | audit
    metadataOpen: false,
    metadataBusy: false,
    isConverting: false,
    cancelRequested: false,
    activeRunId: null,
    activeConvertController: null,
    liveProgress: null,
    diffShowAllForKey: null,
    lastDiffContext: null,
    health: null,
    estimate: null,
    estimating: false,
    models: [],
    activeDownloads: new Map(), // modelId -> { timerId, status, progress, downloaded_mb, total_mb, error }
    modalOpen: false,
    guideOpen: false,
    guideStep: 0,
    guideDismissed: false,
    coverLightboxOpen: false,
    updateCheck: null,
    checkingUpdates: false,
    installingUpdate: false,
    updateInstallError: null,
    updateRelaunching: false
  };

  let idCounter = 1;
  let dragDepth = 0;
  let toastTimer = null;
  let copyResetTimer = null;
  let scrollSyncSource = null;
  let estimateSeq = 0;
  let estimateAbortController = null;
  let progressPollTimer = null;
  let activeConversionSession = 0;

  /* ------------------------------------------------------------------------
     DOM References
     ------------------------------------------------------------------------ */
  const dom = {
    langBtns: () => document.querySelectorAll("[data-lang-btn]"),
    themeToggleBtn: document.getElementById("themeToggleBtn"),
    quickGuideBtn: document.getElementById("quickGuideBtn"),
    mlxStatusBtn: document.getElementById("mlxStatusBtn"),
    mlxStatusDot: document.getElementById("mlxStatusDot"),
    mlxStatusLabel: document.getElementById("mlxStatusLabel"),

    emptyStage: document.getElementById("emptyStage"),
    emptyDropzone: document.getElementById("emptyDropzone"),
    emptyChooseBtn: document.getElementById("emptyChooseBtn"),

    workspace: document.getElementById("workspace"),
    queueCount: document.getElementById("queueCount"),
    queueList: document.getElementById("queueList"),
    addMoreBtn: document.getElementById("addMoreBtn"),
    clearQueueBtn: document.getElementById("clearQueueBtn"),

    formatBtns: () => document.querySelectorAll("[data-format]"),
    pageRangeRow: document.getElementById("pageRangeRow"),
    pageRangeInput: document.getElementById("pageRangeInput"),
    uiModeBtns: () => document.querySelectorAll("[data-ui-mode]"),
    defaultCascadeSummary: document.getElementById("defaultCascadeSummary"),
    customControlsWrap: document.getElementById("customControlsWrap"),
    confidenceThresholdRange: document.getElementById("confidenceThresholdRange"),
    confidenceThresholdVal: document.getElementById("confidenceThresholdVal"),
    toggleForceAllMlx: document.getElementById("toggleForceAllMlx"),
    resumeBtn: document.getElementById("resumeBtn"),
    resumeBtnLabel: document.getElementById("resumeBtnLabel"),
    cascadeStepper: document.getElementById("cascadeStepper"),
    stepperNodes: () => document.querySelectorAll("[data-stage-node]"),
    pipelineModeSeg: document.getElementById("pipelineModeSeg"),
    pipelineModeBtns: () => document.querySelectorAll("[data-pipeline-mode]"),
    cognitiveStatusPill: document.getElementById("cognitiveStatusPill"),
    cognitiveStatusDot: document.getElementById("cognitiveStatusDot"),
    cognitiveStatusText: document.getElementById("cognitiveStatusText"),
    toggleCleanBook: document.getElementById("toggleCleanBook"),
    polishSubControl: document.getElementById("polishSubControl"),
    toggleAlbanianFix: document.getElementById("toggleAlbanianFix"),
    toggleMlxPolish: document.getElementById("toggleMlxPolish"),
    toggleOcr: document.getElementById("toggleOcr"),
    ocrEngineSubControl: document.getElementById("ocrEngineSubControl"),
    ocrEngineBtns: () => document.querySelectorAll("[data-ocr-engine]"),
    toggleOcrProofread: document.getElementById("toggleOcrProofread"),
    toggleStructure: document.getElementById("toggleStructure"),
    figureModeRow: document.getElementById("figureModeRow"),
    figureModeBtns: () => document.querySelectorAll("[data-figure-mode]"),

    toggleAutoCover: document.getElementById("toggleAutoCover"),
    autoCoverSubControl: document.getElementById("autoCoverSubControl"),
    coverModeBtns: () => document.querySelectorAll("[data-cover-mode]"),
    coverThemeBtns: () => document.querySelectorAll("[data-cover-theme]"),

    renameModeBtns: () => document.querySelectorAll("[data-rename-mode]"),
    renameTemplateSubControl: document.getElementById("renameTemplateSubControl"),
    renameTemplateInput: document.getElementById("renameTemplateInput"),
    renamePresetBtns: () => document.querySelectorAll("[data-rename-preset]"),

    convertBtn: document.getElementById("convertBtn"),
    convertSpinner: document.getElementById("convertSpinner"),
    convertBtnLabel: document.getElementById("convertBtnLabel"),
    convertKbd: document.getElementById("convertKbd"),
    cancelBtn: document.getElementById("cancelBtn"),
    previewPagesBtn: document.getElementById("previewPagesBtn"),

    estimatorStrip: document.getElementById("estimatorStrip"),
    estimatorSummary: document.getElementById("estimatorSummary"),
    estimatorTime: document.getElementById("estimatorTime"),
    estimatorHwDot: document.getElementById("estimatorHwDot"),
    estimatorHwText: document.getElementById("estimatorHwText"),

    liveProgressWrap: document.getElementById("liveProgressWrap"),
    liveProgressBook: document.getElementById("liveProgressBook"),
    liveProgressFilename: document.getElementById("liveProgressFilename"),
    liveProgressMetrics: document.getElementById("liveProgressMetrics"),
    liveProgressEngine: document.getElementById("liveProgressEngine"),
    liveProgressPercent: document.getElementById("liveProgressPercent"),
    stopProgressBtn: document.getElementById("stopProgressBtn"),
    liveProgressFill: document.getElementById("liveProgressFill"),

    previewCoverBtn: document.getElementById("previewCoverBtn"),
    previewCoverImg: document.getElementById("previewCoverImg"),
    previewTitle: document.getElementById("previewTitle"),
    previewLangBadge: document.getElementById("previewLangBadge"),
    previewOcrBadge: document.getElementById("previewOcrBadge"),
    kindleReadyBadge: document.getElementById("kindleReadyBadge"),
    viewModeBtns: () => document.querySelectorAll("[data-view-mode]"),
    metadataBtn: document.getElementById("metadataBtn"),
    copyBtn: document.getElementById("copyBtn"),
    copyBtnLabel: document.getElementById("copyBtnLabel"),
    downloadBtn: document.getElementById("downloadBtn"),
    revealBtn: document.getElementById("revealBtn"),

    metadataDrawer: document.getElementById("metadataDrawer"),
    metaTitle: document.getElementById("metaTitle"),
    metaAuthor: document.getElementById("metaAuthor"),
    metaAuthorSort: document.getElementById("metaAuthorSort"),
    metaLanguage: document.getElementById("metaLanguage"),
    metaPublisher: document.getElementById("metaPublisher"),
    metaYear: document.getElementById("metaYear"),
    metaSeries: document.getElementById("metaSeries"),
    metaDescription: document.getElementById("metaDescription"),
    metaStripBtn: document.getElementById("metaStripBtn"),
    metaRegenBtn: document.getElementById("metaRegenBtn"),
    metaApplyBtn: document.getElementById("metaApplyBtn"),

    statsBar: document.getElementById("statsBar"),
    previewPending: document.getElementById("previewPending"),
    pendingRoute: document.getElementById("pendingRoute"),
    pendingPreviewPagesBtn: document.getElementById("pendingPreviewPagesBtn"),
    previewEmptyText: document.getElementById("previewEmptyText"),
    previewLoading: document.getElementById("previewLoading"),
    previewError: document.getElementById("previewError"),
    previewErrorMsg: document.getElementById("previewErrorMsg"),

    splitDiffView: document.getElementById("splitDiffView"),
    beforeStat: document.getElementById("beforeStat"),
    afterStat: document.getElementById("afterStat"),
    diffScrollLeft: document.getElementById("diffScrollLeft"),
    diffScrollRight: document.getElementById("diffScrollRight"),
    diffLinesLeft: document.getElementById("diffLinesLeft"),
    diffLinesRight: document.getElementById("diffLinesRight"),
    diffTruncateBar: document.getElementById("diffTruncateBar"),
    diffTruncateText: document.getElementById("diffTruncateText"),
    diffShowAllBtn: document.getElementById("diffShowAllBtn"),

    singleView: document.getElementById("singleView"),
    singleScroll: document.getElementById("singleScroll"),
    singleContent: document.getElementById("singleContent"),
    auditView: document.getElementById("auditView"),

    dragOverlay: document.getElementById("dragOverlay"),

    modelModal: document.getElementById("modelModal"),
    closeModalBtn: document.getElementById("closeModalBtn"),
    hardwareInfoText: document.getElementById("hardwareInfoText"),
    modelsList: document.getElementById("modelsList"),

    updateVersionBadge: document.getElementById("updateVersionBadge"),
    updateStatusText: document.getElementById("updateStatusText"),
    checkUpdatesBtn: document.getElementById("checkUpdatesBtn"),
    updateAvailableBox: document.getElementById("updateAvailableBox"),
    updateNewVersion: document.getElementById("updateNewVersion"),
    updateReleaseNotes: document.getElementById("updateReleaseNotes"),
    installUpdateBtn: document.getElementById("installUpdateBtn"),

    quickGuideModal: document.getElementById("quickGuideModal"),
    guideStepCounter: document.getElementById("guideStepCounter"),
    guideSkipTopBtn: document.getElementById("guideSkipTopBtn"),
    guideIllustration: document.getElementById("guideIllustration"),
    guideStepTitle: document.getElementById("guideStepTitle"),
    guideStepDesc: document.getElementById("guideStepDesc"),
    guideDotBtns: () => document.querySelectorAll("[data-guide-step]"),
    guideDontShowCheckbox: document.getElementById("guideDontShowCheckbox"),
    guideSkipBtn: document.getElementById("guideSkipBtn"),
    guideBackBtn: document.getElementById("guideBackBtn"),
    guideNextBtn: document.getElementById("guideNextBtn"),

    coverLightboxModal: document.getElementById("coverLightboxModal"),
    closeCoverLightboxBtn: document.getElementById("closeCoverLightboxBtn"),
    coverLightboxImg: document.getElementById("coverLightboxImg"),
    coverLightboxTitle: document.getElementById("coverLightboxTitle"),
    coverLightboxAuthor: document.getElementById("coverLightboxAuthor"),

    toast: document.getElementById("toast"),
    fileInput: document.getElementById("fileInput")
  };

  /* ------------------------------------------------------------------------
     Utility Helpers
     ------------------------------------------------------------------------ */
  function getExtension(filename) {
    const idx = filename.lastIndexOf(".");
    if (idx <= 0) return "";
    return filename.slice(idx + 1).toLowerCase();
  }

  function stripExtension(filename) {
    const idx = filename.lastIndexOf(".");
    if (idx <= 0) return filename;
    return filename.slice(0, idx);
  }

  function formatBadgeLabel(ext) {
    if (ext === "markdown") return "MD";
    if (ext === "jpeg") return "JPG";
    if (ext === "tiff") return "TIF";
    return (ext || "FILE").toUpperCase().slice(0, 4);
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatSizeMb(mb) {
    if (!Number.isFinite(mb) || mb <= 0) return "";
    if (mb >= 1000) return `~${(mb / 1024).toFixed(2)} GB`;
    return `${Math.round(mb)} MB`;
  }

  function formatDuration(ms) {
    if (!Number.isFinite(ms) || ms <= 0) return "";
    if (ms < 1000) return `${Math.round(ms)} ms`;
    return `${(ms / 1000).toFixed(1)}s`;
  }

  function formatEstimateSeconds(seconds) {
    const s = Number(seconds);
    if (!Number.isFinite(s) || s <= 0) return "< 1s";
    if (s < 1) return "< 1s";
    if (s < 10) return `${s.toFixed(1)}s`;
    if (s < 60) return `${Math.round(s)}s`;
    const mins = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    if (rem === 0) return `${mins}m`;
    return `${mins}m ${String(rem).padStart(2, "0")}s`;
  }

  function encodeModelPath(modelId) {
    return String(modelId)
      .split("/")
      .map((seg) => encodeURIComponent(seg))
      .join("/");
  }

  function showToast(message) {
    if (!message) return;
    dom.toast.textContent = message;
    dom.toast.classList.remove("is-hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      dom.toast.classList.add("is-hidden");
    }, 2400);
  }

  function getSelectedItem() {
    if (!state.selectedId) return null;
    return state.queue.find((item) => item.id === state.selectedId) || null;
  }

  function getEffectiveOcrMode() {
    if (!state.ocrEnabled) return "off";
    return state.ocrEngine === "vision" ? "vision" : "mlx";
  }

  function getCurrentVersion() {
    return (state.health && state.health.version) ? String(state.health.version) : "2.0.0";
  }

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  /* ------------------------------------------------------------------------
     Theme, Language & Persisted Preferences
     ------------------------------------------------------------------------ */
  function setTheme(theme) {
    const next = theme === "light" ? "light" : "dark";
    state.theme = next;
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch (_) {
      // Ignore storage errors
    }
  }

  function loadInitialTheme() {
    try {
      const saved = localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "light" || saved === "dark") {
        setTheme(saved);
        return;
      }
    } catch (_) {
      // Ignore storage errors
    }
    setTheme("dark");
  }

  function loadInitialPreferences() {
    try {
      const savedFmt = localStorage.getItem(FORMAT_STORAGE_KEY);
      if (["txt", "md", "pdf", "epub", "rtf"].includes(savedFmt)) {
        state.outputFormat = savedFmt;
      }
      const savedPipeline = localStorage.getItem(PIPELINE_MODE_KEY);
      if (savedPipeline === "fast" || savedPipeline === "cognitive") {
        state.pipelineMode = savedPipeline;
      }
      const savedFigureMode = localStorage.getItem(FIGURE_MODE_KEY);
      if (savedFigureMode === "appendix" || savedFigureMode === "inline") {
        state.figureMode = savedFigureMode;
      }
      const savedRenameMode = localStorage.getItem(RENAME_MODE_KEY);
      if (["off", "kindle", "custom"].includes(savedRenameMode)) {
        state.renameMode = savedRenameMode;
      }
      const savedTemplate = localStorage.getItem(RENAME_TEMPLATE_KEY);
      if (savedTemplate && savedTemplate.trim()) {
        state.renameTemplate = savedTemplate;
      }
      const savedCover = localStorage.getItem(AUTO_COVER_KEY);
      if (savedCover === "true") {
        state.autoCoverEnabled = true;
      }
      const savedCoverMode = localStorage.getItem(AUTO_COVER_MODE_KEY);
      if (savedCoverMode === "missing" || savedCoverMode === "always") {
        state.autoCoverMode = savedCoverMode;
      }
      const savedCoverTheme = localStorage.getItem(COVER_THEME_KEY);
      if (savedCoverTheme === "dark" || savedCoverTheme === "light") {
        state.coverTheme = savedCoverTheme;
      }
    } catch (_) {
      // Ignore storage errors
    }
    renderFormatPills();
    renderPipelineModeControls();
    renderFigureModeControls();
    renderRenameControls();
    renderAutoCoverControls();
  }

  function syncLangButtons() {
    const active = i18n.getLang();
    dom.langBtns().forEach((btn) => {
      const isCurrent = btn.getAttribute("data-lang-btn") === active;
      btn.classList.toggle("is-active", isCurrent);
      btn.setAttribute("aria-pressed", String(isCurrent));
    });
  }

  function applyNativeShellClass() {
    const urlNative = new URLSearchParams(window.location.search).get("native") === "1";
    const isNative = Boolean(window.TEXTUAI_NATIVE || urlNative);
    document.body.classList.toggle("is-native", isNative);
  }

  /* ------------------------------------------------------------------------
     Live Estimator & Hardware Telemetry Strip
     ------------------------------------------------------------------------ */
  function renderEstimatorStrip() {
    if (state.queue.length === 0) {
      dom.estimatorStrip.classList.add("is-hidden");
      return;
    }

    dom.estimatorStrip.classList.remove("is-hidden");

    const est = state.estimate;
    if (est && Number.isFinite(est.file_count)) {
      const filesLabel = i18n.tPlural("estimator.file", est.file_count);
      const pagesLabel = i18n.tPlural("estimator.page", est.total_pages || 0);
      dom.estimatorSummary.textContent = i18n.t("estimator.breakdown", {
        files: filesLabel,
        pages: pagesLabel,
        digital: est.digital_pages || 0,
        scanned: est.scanned_pages || 0
      });
    } else {
      dom.estimatorSummary.textContent = i18n.tPlural("estimator.file", state.queue.length);
    }

    if (state.estimating && !est) {
      dom.estimatorTime.textContent = i18n.t("estimator.estimating");
    } else if (est) {
      const mode = getEffectiveOcrMode();
      let sec = est.est_seconds_mlx;
      if (mode === "vision") {
        sec = est.est_seconds_vision;
      } else if (mode === "off") {
        sec = est.est_seconds_off;
      }
      dom.estimatorTime.textContent = i18n.t("estimator.estTime", {
        time: formatEstimateSeconds(sec)
      });
    } else {
      dom.estimatorTime.textContent = "";
    }

    const hw = (est && est.hardware) ? est.hardware : null;
    const chip = (hw && hw.chip) || (state.health && state.health.chip) || "Apple Silicon";
    const freeRam = (hw && Number.isFinite(hw.free_ram_gb))
      ? hw.free_ram_gb
      : (state.health && Number.isFinite(state.health.free_memory_gb) ? state.health.free_memory_gb : null);
    const hwStatus = (hw && hw.status)
      || (state.health && state.health.hardware_status)
      || "ready";

    const isLowMem = hwStatus === "low_memory";
    dom.estimatorHwDot.classList.toggle("is-warn", isLowMem);
    dom.estimatorHwDot.classList.toggle("is-ready", !isLowMem);

    const hwParts = [chip];
    if (freeRam !== null) {
      hwParts.push(i18n.t("estimator.ramFree", { gb: freeRam }));
    }
    hwParts.push(i18n.t(isLowMem ? "estimator.lowMemory" : "estimator.ready"));
    dom.estimatorHwText.textContent = hwParts.join(" · ");
  }

  async function requestEstimate() {
    if (estimateAbortController) {
      estimateAbortController.abort();
      estimateAbortController = null;
    }

    const seq = ++estimateSeq;

    if (state.queue.length === 0) {
      state.estimate = null;
      state.estimating = false;
      renderEstimatorStrip();
      return;
    }

    state.estimating = true;
    renderEstimatorStrip();

    const controller = new AbortController();
    estimateAbortController = controller;

    try {
      const fd = new FormData();
      for (const item of state.queue) {
        fd.append("files", item.file, item.name);
      }
      const res = await fetch("/api/estimate", {
        method: "POST",
        body: fd,
        signal: controller.signal
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (seq !== estimateSeq) return;
      state.estimate = data;
      state.estimating = false;
      renderEstimatorStrip();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (seq !== estimateSeq) return;
      state.estimating = false;
      renderEstimatorStrip();
    }
  }

  /* ------------------------------------------------------------------------
     Queue & Workspace State Rendering (Unlimited Batch Queue)
     ------------------------------------------------------------------------ */
  function enqueueFiles(fileList) {
    const incoming = Array.from(fileList || []);
    if (incoming.length === 0) return;

    let added = 0;
    let skipped = 0;
    let firstAddedId = null;

    for (const file of incoming) {
      if (!file || !file.name) continue;
      const ext = getExtension(file.name);
      if (ext && !SUPPORTED_EXTENSIONS.has(ext)) {
        skipped += 1;
        continue;
      }
      const id = `file-${idCounter++}`;
      state.queue.push({
        id,
        file,
        name: file.name,
        size: file.size || 0,
        ext,
        status: "queued",
        result: null,
        error: null,
        customFilename: "",
        pageRange: "",
        metadataOverride: null,
        isSamplePreview: false
      });
      if (!firstAddedId) firstAddedId = id;
      added += 1;
    }

    if (skipped > 0) {
      showToast(i18n.t("toast.unsupported"));
    }

    if (added > 0) {
      if (!state.selectedId || !getSelectedItem()) {
        state.selectedId = firstAddedId;
      }
      syncMetadataDrawerFromSelected();
      renderWorkspace();
      requestEstimate();
    }
  }

  function removeFile(id) {
    const idx = state.queue.findIndex((item) => item.id === id);
    if (idx === -1) return;
    if (state.editingRenameId === id) {
      state.editingRenameId = null;
    }
    state.queue.splice(idx, 1);

    if (state.selectedId === id) {
      const next = state.queue[idx] || state.queue[idx - 1] || null;
      state.selectedId = next ? next.id : null;
      syncMetadataDrawerFromSelected();
    }
    renderWorkspace();
    requestEstimate();
  }

  function clearQueue() {
    if (state.isConverting) return;
    state.queue = [];
    state.selectedId = null;
    state.editingRenameId = null;
    state.metadataOpen = false;
    syncMetadataDrawerFromSelected();
    renderWorkspace();
    requestEstimate();
  }

  function startInlineRename(id) {
    if (state.isConverting) return;
    state.editingRenameId = id;
    renderQueueList();
  }

  function commitInlineRename(id, rawValue) {
    const item = state.queue.find((q) => q.id === id);
    state.editingRenameId = null;
    if (item) {
      const cleaned = String(rawValue || "").trim();
      const origStem = stripExtension(item.name);
      item.customFilename = (cleaned && cleaned !== origStem && cleaned !== item.name) ? cleaned : "";
    }
    renderQueueList();
    renderPreview();
  }

  function cancelInlineRename() {
    state.editingRenameId = null;
    renderQueueList();
  }

  function renderWorkspace() {
    const hasFiles = state.queue.length > 0;
    dom.emptyStage.classList.toggle("is-hidden", hasFiles);
    dom.workspace.classList.toggle("is-hidden", !hasFiles);

    if (!hasFiles) {
      dom.estimatorStrip.classList.add("is-hidden");
      dom.liveProgressWrap.classList.add("is-hidden");
      renderPageRangeControl();
      renderMetadataDrawerState();
      return;
    }

    renderEstimatorStrip();
    renderLiveProgress();
    renderQueueList();
    renderPageRangeControl();
    renderConvertButton();
    renderMetadataDrawerState();
    renderPreview();
  }

  function renderQueueList() {
    dom.queueCount.textContent = String(state.queue.length);
    const frag = document.createDocumentFragment();
    let inputToFocus = null;

    for (const item of state.queue) {
      const li = document.createElement("li");
      li.className = "queue-item" + (item.id === state.selectedId ? " is-selected" : "");
      li.setAttribute("role", "option");
      li.setAttribute("aria-selected", String(item.id === state.selectedId));
      li.dataset.fileId = item.id;

      const badge = document.createElement("span");
      badge.className = "format-badge";
      badge.textContent = formatBadgeLabel(item.ext);

      const info = document.createElement("div");
      info.className = "queue-item-info";

      if (state.editingRenameId === item.id) {
        const input = document.createElement("input");
        input.type = "text";
        input.className = "queue-rename-input";
        input.value = item.customFilename || stripExtension(item.name);
        input.placeholder = i18n.t("queue.renamePlaceholder");
        input.spellcheck = false;
        input.autocomplete = "off";

        let finalized = false;
        const finish = (commit) => {
          if (finalized) return;
          finalized = true;
          if (commit) {
            commitInlineRename(item.id, input.value);
          } else {
            cancelInlineRename();
          }
        };

        input.addEventListener("click", (e) => e.stopPropagation());
        input.addEventListener("dblclick", (e) => e.stopPropagation());
        input.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            e.stopPropagation();
            finish(true);
          } else if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            finish(false);
          }
        });
        input.addEventListener("blur", () => finish(true));

        info.appendChild(input);
        inputToFocus = input;
      } else {
        const nameEl = document.createElement("span");
        nameEl.className = "queue-item-name";
        nameEl.textContent = item.name;
        nameEl.title = item.name;
        nameEl.addEventListener("dblclick", (e) => {
          e.stopPropagation();
          startInlineRename(item.id);
        });
        info.appendChild(nameEl);

        if (item.customFilename) {
          const customEl = document.createElement("span");
          customEl.className = "queue-custom-tag";
          const displayOut = item.customFilename.toLowerCase().endsWith(`.${state.outputFormat}`)
            ? item.customFilename
            : `${item.customFilename}.${state.outputFormat}`;
          customEl.textContent = `→ ${displayOut}`;
          customEl.title = displayOut;
          info.appendChild(customEl);
        }
      }

      const subEl = document.createElement("span");
      subEl.className = "queue-item-sub";

      const sizeSpan = document.createElement("span");
      sizeSpan.textContent = formatBytes(item.size);
      subEl.appendChild(sizeSpan);

      const dotSpan = document.createElement("span");
      dotSpan.textContent = "·";
      subEl.appendChild(dotSpan);

      const statusSpan = document.createElement("span");
      statusSpan.className = `queue-status-text is-${item.status}`;
      if (item.status === "done") {
        const doneLabel = item.isSamplePreview
          ? i18n.t("queue.status.previewDone")
          : i18n.t("queue.status.done");
        statusSpan.textContent = (item.result && item.result.duration_ms)
          ? `${doneLabel} · ${formatDuration(item.result.duration_ms)}`
          : doneLabel;
      } else {
        statusSpan.textContent = i18n.t(`queue.status.${item.status}`);
      }
      subEl.appendChild(statusSpan);

      info.appendChild(subEl);

      const right = document.createElement("div");
      right.className = "queue-item-right";

      if (item.status === "done" && item.result && item.result.output_path) {
        const revealRowBtn = document.createElement("button");
        revealRowBtn.type = "button";
        revealRowBtn.className = "queue-reveal-btn";
        revealRowBtn.title = i18n.t("queue.reveal");
        revealRowBtn.setAttribute("aria-label", i18n.t("queue.reveal"));
        revealRowBtn.innerHTML =
          '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z"/></svg>';
        revealRowBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          revealOutputPath(item.result.output_path);
        });
        right.appendChild(revealRowBtn);
      }

      const stateIcon = document.createElement("span");
      stateIcon.className = `queue-state-icon is-${item.status}`;
      if (item.status === "converting") {
        const sp = document.createElement("span");
        sp.className = "mini-spinner";
        stateIcon.appendChild(sp);
      } else if (item.status === "done") {
        stateIcon.innerHTML =
          '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 13l4 4L19 7"/></svg>';
      } else if (item.status === "error") {
        stateIcon.innerHTML =
          '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M12 8v5M12 16.5v.5"/></svg>';
      }
      right.appendChild(stateIcon);

      const renameBtn = document.createElement("button");
      renameBtn.type = "button";
      renameBtn.className = "queue-rename-btn";
      renameBtn.title = i18n.t("queue.rename");
      renameBtn.setAttribute("aria-label", i18n.t("queue.rename"));
      renameBtn.disabled = state.isConverting;
      renameBtn.innerHTML =
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4 12.5-12.5Z"/></svg>';
      renameBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        startInlineRename(item.id);
      });
      right.appendChild(renameBtn);

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "queue-remove-btn";
      removeBtn.title = i18n.t("queue.remove");
      removeBtn.setAttribute("aria-label", i18n.t("queue.remove"));
      removeBtn.disabled = state.isConverting;
      removeBtn.innerHTML =
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>';
      removeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        removeFile(item.id);
      });
      right.appendChild(removeBtn);

      li.appendChild(badge);
      li.appendChild(info);
      li.appendChild(right);

      li.addEventListener("click", () => {
        if (state.editingRenameId === item.id) return;
        state.selectedId = item.id;
        syncMetadataDrawerFromSelected();
        renderQueueList();
        renderPageRangeControl(true);
        renderConvertButton();
        renderMetadataDrawerState();
        renderPreview();
      });

      frag.appendChild(li);
    }

    dom.queueList.innerHTML = "";
    dom.queueList.appendChild(frag);

    if (inputToFocus) {
      requestAnimationFrame(() => {
        inputToFocus.focus();
        inputToFocus.select();
      });
    }
  }

  function renderFormatPills() {
    dom.formatBtns().forEach((btn) => {
      const active = btn.getAttribute("data-format") === state.outputFormat;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", String(active));
    });
  }

  function renderPipelineModeControls() {
    dom.pipelineModeBtns().forEach((btn) => {
      const active = btn.getAttribute("data-pipeline-mode") === state.pipelineMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", String(active));
    });
  }

  function renderFigureModeControls() {
    dom.figureModeBtns().forEach((btn) => {
      const active = btn.getAttribute("data-figure-mode") === state.figureMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", String(active));
    });
  }

  function renderToggleSubControls() {
    dom.toggleCleanBook.checked = state.cleanBookText;
    dom.polishSubControl.classList.toggle("is-hidden", !state.cleanBookText);
    dom.toggleAlbanianFix.checked = state.albanianDiacriticFix;
    dom.toggleMlxPolish.checked = state.mlxPolish;

    dom.toggleOcr.checked = state.ocrEnabled;
    dom.ocrEngineSubControl.classList.toggle("is-hidden", !state.ocrEnabled);
    dom.ocrEngineBtns().forEach((btn) => {
      const active = btn.getAttribute("data-ocr-engine") === state.ocrEngine;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", String(active));
    });
    dom.toggleOcrProofread.checked = state.ocrProofread;

    dom.toggleStructure.checked = state.preserveStructure;
    renderPageRangeControl();
    renderAutoCoverControls();
    renderRenameControls();
  }

  function renderPageRangeControl(forceSync = false) {
    const selected = getSelectedItem();
    const isPdf = Boolean(selected && selected.ext === "pdf");
    dom.pageRangeRow.classList.toggle("is-hidden", !isPdf);
    dom.pageRangeInput.disabled = state.isConverting;
    if (isPdf) {
      if (forceSync || document.activeElement !== dom.pageRangeInput) {
        dom.pageRangeInput.value = selected.pageRange || "";
      }
    } else if (forceSync || document.activeElement !== dom.pageRangeInput) {
      dom.pageRangeInput.value = "";
    }
  }

  function renderAutoCoverControls() {
    dom.toggleAutoCover.checked = state.autoCoverEnabled;
    dom.autoCoverSubControl.classList.toggle("is-hidden", !state.autoCoverEnabled);
    dom.coverModeBtns().forEach((btn) => {
      const active = btn.getAttribute("data-cover-mode") === state.autoCoverMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", String(active));
    });
    dom.coverThemeBtns().forEach((btn) => {
      const active = btn.getAttribute("data-cover-theme") === state.coverTheme;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", String(active));
    });
  }

  function renderRenameControls() {
    dom.renameModeBtns().forEach((btn) => {
      const active = btn.getAttribute("data-rename-mode") === state.renameMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", String(active));
    });
    dom.renameTemplateSubControl.classList.toggle("is-hidden", state.renameMode !== "custom");
    if (document.activeElement !== dom.renameTemplateInput) {
      dom.renameTemplateInput.value = state.renameTemplate;
    }
    dom.renamePresetBtns().forEach((btn) => {
      const preset = btn.getAttribute("data-rename-preset");
      btn.classList.toggle("is-active", preset === state.renameTemplate.trim());
    });
  }

  function renderUiModeControls() {
    const isDefault = state.uiMode === "default";
    dom.uiModeBtns().forEach((btn) => {
      const active = btn.getAttribute("data-ui-mode") === state.uiMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", String(active));
    });
    if (dom.defaultCascadeSummary) {
      dom.defaultCascadeSummary.classList.toggle("is-hidden", !isDefault);
    }
    if (dom.customControlsWrap) {
      dom.customControlsWrap.classList.toggle("is-hidden", isDefault);
    }
    if (dom.confidenceThresholdRange && dom.confidenceThresholdVal) {
      dom.confidenceThresholdRange.value = state.confidenceThreshold.toFixed(2);
      dom.confidenceThresholdVal.textContent = state.confidenceThreshold.toFixed(2);
    }
    if (dom.toggleForceAllMlx) {
      dom.toggleForceAllMlx.checked = Boolean(state.forceAllMlx);
    }
  }

  function renderResumeButton() {
    if (!dom.resumeBtn) return;
    const sel = getSelectedItem();
    const ck = state.checkpointStatus;
    const show = Boolean(
      sel &&
      sel.ext === "pdf" &&
      !state.isConverting &&
      ck &&
      ck.exists &&
      ck.highest_stage > 0 &&
      ck.highest_stage < 5
    );
    dom.resumeBtn.classList.toggle("is-hidden", !show);
    if (show && dom.resumeBtnLabel) {
      dom.resumeBtnLabel.textContent = i18n.t("controls.resumeStage", { stage: ck.next_stage || (ck.highest_stage + 1) });
    }
  }

  async function checkCheckpointForSelected() {
    const sel = getSelectedItem();
    if (!sel || sel.ext !== "pdf" || !sel.file) {
      state.checkpointStatus = null;
      renderResumeButton();
      return;
    }
    try {
      const fd = new FormData();
      fd.append("file", sel.file, sel.name);
      fd.append("page_range", sel.pageRange || "");
      fd.append("max_pages", "0");
      const res = await fetch("/api/checkpoint/status", { method: "POST", body: fd });
      if (!res.ok) return;
      const data = await res.json();
      if (getSelectedItem() && getSelectedItem().id === sel.id) {
        state.checkpointStatus = data;
        renderResumeButton();
      }
    } catch (_) {
      // Non-fatal
    }
  }

  function renderConvertButton() {
    const count = state.queue.length;
    const selected = getSelectedItem();
    const canPreviewPages = Boolean(selected && selected.ext === "pdf" && !state.isConverting);

    dom.convertBtn.disabled = state.isConverting || count === 0;
    dom.convertSpinner.classList.toggle("is-hidden", !state.isConverting);
    dom.convertKbd.classList.toggle("is-hidden", state.isConverting);
    dom.cancelBtn.classList.toggle("is-hidden", !state.isConverting);
    dom.previewPagesBtn.disabled = !canPreviewPages;
    renderPageRangeControl();
    renderMetadataDrawerState();
    renderResumeButton();

    if (state.isConverting) {
      dom.convertBtnLabel.textContent = i18n.t("controls.converting");
    } else {
      const pendingCount = state.queue.filter((item) => item.status !== "done" || item.isSamplePreview).length;
      const targetCount = pendingCount > 0 ? pendingCount : count;
      if (targetCount > 1) {
        dom.convertBtnLabel.textContent = i18n.t("controls.convertBatch", { n: targetCount });
      } else {
        dom.convertBtnLabel.textContent = i18n.t("controls.convert");
      }
    }
  }

  /* ------------------------------------------------------------------------
     Live Page-by-Page Progress Strip & 400ms Polling
     ------------------------------------------------------------------------ */
  function renderLiveProgress() {
    if (!state.isConverting || !state.liveProgress) {
      dom.liveProgressWrap.classList.add("is-hidden");
      return;
    }

    const p = state.liveProgress;
    dom.liveProgressWrap.classList.remove("is-hidden");

    // 5-Stage Cascade Stepper
    const isCascade = Boolean(p.cascade_mode || state.uiMode === "default");
    const activeStage = Number(p.stage_index) || (isCascade ? 1 : 0);
    if (dom.cascadeStepper) {
      dom.cascadeStepper.classList.toggle("is-hidden", !isCascade);
      if (isCascade) {
        dom.stepperNodes().forEach((node) => {
          const idx = Number(node.getAttribute("data-stage-node")) || 0;
          node.classList.toggle("is-done", idx > 0 && idx < activeStage);
          node.classList.toggle("is-active", idx === activeStage);
        });
      }
    }

    const bookLabel = i18n.t("progress.book", {
      index: p.book_index || 1,
      total: p.total_books || 1
    });
    dom.liveProgressBook.textContent = `${bookLabel} (`;
    dom.liveProgressFilename.textContent = p.filename || "";
    dom.liveProgressFilename.title = p.filename || "";

    const metricParts = [];
    const curPage = Number(p.current_page) || 0;
    const totPages = Number(p.total_pages) || 0;

    if (p.status === "cancelling") {
      metricParts.push(i18n.t("progress.cancelling"));
    } else if (isCascade && p.stage_detail) {
      const detail = String(p.stage_detail);
      const batch = detail.match(/^Stage 4 · Patch batch (\d+)\/(\d+) \((\d+) words fixed\)$/);
      metricParts.push(batch ? i18n.t("cascade.patchBatch", {
        current: batch[1], total: batch[2], fixed: batch[3],
      }) : detail);
      const eta = Number(p.eta_seconds) || 0;
      if (eta > 0) {
        metricParts.push(i18n.t("progress.eta", { time: formatEstimateSeconds(eta) }));
      }
    } else if (totPages > 0) {
      metricParts.push(i18n.t("progress.page", { current: curPage, total: totPages }));
      if (p.stage === "cleaning") {
        metricParts.push(i18n.t("progress.cleaning"));
      } else if (p.stage === "exporting") {
        metricParts.push(i18n.t("progress.exporting"));
      } else {
        const avg = Number(p.avg_sec_per_page) || 0;
        const eta = Number(p.eta_seconds) || 0;
        if (avg > 0) {
          metricParts.push(i18n.t("progress.avgPerPage", { sec: avg.toFixed(1) }));
        }
        if (eta > 0) {
          metricParts.push(i18n.t("progress.eta", { time: formatEstimateSeconds(eta) }));
        }
      }
    } else {
      metricParts.push(i18n.t("progress.starting"));
    }

    dom.liveProgressMetrics.textContent = `) · ${metricParts.join(" · ")}`;

    const engineName = String(p.active_engine || "digital").toUpperCase();
    dom.liveProgressEngine.textContent = engineName;

    const pct = Math.max(0, Math.min(100, Math.round(Number(p.percent) || 0)));
    dom.liveProgressPercent.textContent = `${pct}%`;
    dom.liveProgressFill.style.width = `${Math.max(2, pct)}%`;
  }

  function stopProgressPolling() {
    if (progressPollTimer !== null) {
      clearInterval(progressPollTimer);
      progressPollTimer = null;
    }
  }

  function startProgressPolling(runId) {
    stopProgressPolling();

    const pollOnce = async () => {
      if (!state.isConverting || state.activeRunId !== runId || state.cancelRequested) {
        return;
      }
      try {
        const res = await fetch(`/api/progress/${encodeURIComponent(runId)}`);
        if (!res.ok) return;
        const snap = await res.json();
        if (!state.isConverting || state.activeRunId !== runId || state.cancelRequested) {
          return;
        }
        const prev = state.liveProgress || {};
        if (snap && snap.status && snap.status !== "pending") {
          state.liveProgress = {
            ...prev,
            ...snap,
            filename: snap.filename || prev.filename || "",
            book_index: snap.book_index || prev.book_index || 1,
            total_books: snap.total_books || prev.total_books || 1
          };
          renderLiveProgress();

          // Instant Draft Visibility: display Stage 1 draft immediately in viewer
          if (snap.draft_ready && state.draftLoadedForRunId !== runId) {
            state.draftLoadedForRunId = runId;
            fetch(`/api/progress/${encodeURIComponent(runId)}/draft`)
              .then((r) => (r.ok ? r.json() : null))
              .then((draftData) => {
                if (draftData && draftData.draft_text && state.isConverting && state.activeRunId === runId) {
                  dom.singleContent.textContent = draftData.draft_text;
                  dom.singleContent.classList.remove("is-mono");
                  dom.singleScroll.scrollTop = 0;
                  showPreviewStage("single");
                }
              })
              .catch(() => {});
          }

          // Auto-populate Metadata drawer live as soon as Stage 3 completes
          if (snap.stage3_metadata && state.stage3MetaLoadedForRunId !== runId) {
            state.stage3MetaLoadedForRunId = runId;
            populateMetadataInputs(snap.stage3_metadata);
          }
        }
      } catch (_) {
        // Transient polling error; retry on next 400ms tick
      }
    };

    progressPollTimer = setInterval(pollOnce, PROGRESS_POLL_MS);
    pollOnce();
  }

  /* ------------------------------------------------------------------------
     Preview Rendering, Cover Thumbnail Lightbox & Line-Level Diff
     ------------------------------------------------------------------------ */
  function renderViewModeButtons() {
    dom.viewModeBtns().forEach((btn) => {
      const active = btn.getAttribute("data-view-mode") === state.viewMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
  }

  async function ensureFallbackCoverPreview(item) {
    if (!item || !item.result || item.result.cover_preview_data_url || item.result._coverPreviewRequested) {
      return;
    }
    item.result._coverPreviewRequested = true;
    const meta = item.result.metadata || {};
    const title = item.result.detected_title || meta.title || stripExtension(item.name);
    const author = item.result.detected_author || meta.author || "";

    try {
      const res = await fetch("/api/cover-preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          author,
          theme: state.coverTheme
        })
      });
      if (!res.ok) return;
      const data = await res.json();
      if (data && data.thumbnail_data_url) {
        item.result.cover_preview_data_url = data.thumbnail_data_url;
        if (state.selectedId === item.id) {
          dom.previewCoverImg.src = data.thumbnail_data_url;
          dom.previewCoverBtn.classList.remove("is-hidden");
        }
      }
    } catch (_) {
      // Non-fatal preview fallback
    }
  }

  function openCoverLightbox() {
    const item = getSelectedItem();
    if (!item || !item.result || !item.result.cover_preview_data_url) return;
    const meta = item.result.metadata || {};
    dom.coverLightboxImg.src = item.result.cover_preview_data_url;
    dom.coverLightboxTitle.textContent = item.result.detected_title || meta.title || item.result.output_filename || item.name;
    dom.coverLightboxAuthor.textContent = item.result.detected_author || meta.author || "";
    state.coverLightboxOpen = true;
    dom.coverLightboxModal.classList.remove("is-hidden");
  }

  function closeCoverLightbox() {
    state.coverLightboxOpen = false;
    dom.coverLightboxModal.classList.add("is-hidden");
  }

  /* ------------------------------------------------------------------------
     Collapsible Book Metadata Drawer (Strip / AI Regenerate / Apply)
     ------------------------------------------------------------------------ */
  function normalizeMetaLanguage(lang) {
    const raw = String(lang || "").trim().toLowerCase();
    if (!raw) return "";
    if (raw === "bilingual" || raw === "sq+en" || raw === "en+sq") return "bilingual";
    if (raw === "sq" || raw.startsWith("sq-") || raw.startsWith("sq_") || raw === "albanian") return "sq";
    if (raw === "en" || raw.startsWith("en-") || raw.startsWith("en_") || raw === "english") return "en";
    return "";
  }

  function clearMetadataInputs() {
    dom.metaTitle.value = "";
    dom.metaAuthor.value = "";
    dom.metaAuthorSort.value = "";
    dom.metaLanguage.value = "";
    dom.metaPublisher.value = "";
    dom.metaYear.value = "";
    dom.metaSeries.value = "";
    dom.metaDescription.value = "";
  }

  function populateMetadataInputs(meta) {
    if (!meta || typeof meta !== "object") {
      clearMetadataInputs();
      return;
    }
    dom.metaTitle.value = meta.title ? String(meta.title) : "";
    dom.metaAuthor.value = meta.author ? String(meta.author) : "";
    dom.metaAuthorSort.value = meta.author_sort ? String(meta.author_sort) : "";
    dom.metaLanguage.value = normalizeMetaLanguage(meta.language);
    dom.metaPublisher.value = meta.publisher ? String(meta.publisher) : "";
    dom.metaYear.value = meta.year ? String(meta.year) : "";
    dom.metaSeries.value = meta.series ? String(meta.series) : "";
    dom.metaDescription.value = meta.description ? String(meta.description) : "";
  }

  function readMetadataInputs() {
    return {
      title: dom.metaTitle.value.trim(),
      author: dom.metaAuthor.value.trim(),
      author_sort: dom.metaAuthorSort.value.trim(),
      language: dom.metaLanguage.value.trim(),
      publisher: dom.metaPublisher.value.trim(),
      year: dom.metaYear.value.trim(),
      series: dom.metaSeries.value.trim(),
      description: dom.metaDescription.value.trim()
    };
  }

  function syncMetadataDrawerFromSelected() {
    const item = getSelectedItem();
    if (!item) {
      state.metadataOpen = false;
      clearMetadataInputs();
      renderMetadataDrawerState();
      return;
    }
    if (item.metadataOverride && item.metadataOverride.strip_all) {
      clearMetadataInputs();
      return;
    }
    const source = item.metadataOverride || (item.result && item.result.metadata) || null;
    if (source) {
      populateMetadataInputs(source);
    } else {
      clearMetadataInputs();
    }
  }

  function renderMetadataDrawerState() {
    const item = getSelectedItem();
    const hasItem = Boolean(item);
    if (!hasItem) {
      state.metadataOpen = false;
    }
    const isOpen = state.metadataOpen && hasItem;
    dom.metadataBtn.disabled = !hasItem || state.isConverting;
    dom.metadataBtn.classList.toggle("is-active", isOpen);
    dom.metadataBtn.setAttribute("aria-expanded", String(isOpen));
    dom.metadataDrawer.classList.toggle("is-hidden", !isOpen);

    const disableActions = !hasItem || state.metadataBusy || state.isConverting;
    dom.metaStripBtn.disabled = disableActions;
    dom.metaRegenBtn.disabled = disableActions;
    dom.metaApplyBtn.disabled = disableActions;
  }

  function toggleMetadataDrawer() {
    const item = getSelectedItem();
    if (!item || state.isConverting) return;
    state.metadataOpen = !state.metadataOpen;
    if (state.metadataOpen) {
      syncMetadataDrawerFromSelected();
    }
    renderMetadataDrawerState();
  }

  function mergeMetadataApplyResponse(item, data, action) {
    if (!item || !item.result || !data || typeof data !== "object") return;
    const prev = item.result;
    const nextMeta = data.metadata && typeof data.metadata === "object"
      ? data.metadata
      : (action === "strip" ? {} : (prev.metadata || {}));
    const nextFilename = data.smart_filename || data.output_filename || prev.output_filename;
    const nextCover = Object.prototype.hasOwnProperty.call(data, "cover_preview_data_url")
      ? data.cover_preview_data_url
      : (action === "strip" ? null : prev.cover_preview_data_url);
    const nextValidation = Object.prototype.hasOwnProperty.call(data, "epub_validation")
      ? data.epub_validation
      : prev.epub_validation;

    item.result = {
      ...prev,
      ...data,
      metadata: nextMeta,
      output_filename: nextFilename,
      smart_filename: data.smart_filename || nextFilename,
      output_path: data.output_path || prev.output_path,
      detected_title: Object.prototype.hasOwnProperty.call(data, "detected_title")
        ? data.detected_title
        : (Object.prototype.hasOwnProperty.call(nextMeta, "title") ? nextMeta.title : prev.detected_title),
      detected_author: Object.prototype.hasOwnProperty.call(data, "detected_author")
        ? data.detected_author
        : (Object.prototype.hasOwnProperty.call(nextMeta, "author") ? nextMeta.author : prev.detected_author),
      cover_preview_data_url: nextCover,
      _coverPreviewRequested: action === "strip" ? true : prev._coverPreviewRequested,
      epub_validation: nextValidation
    };
  }

  async function handleMetadataStrip() {
    const item = getSelectedItem();
    if (!item || state.metadataBusy || state.isConverting) return;

    if (item.result && item.result.job_id) {
      state.metadataBusy = true;
      renderMetadataDrawerState();
      try {
        const res = await fetch("/api/metadata/apply", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            job_id: item.result.job_id,
            action: "strip"
          })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || data.error || `HTTP ${res.status}`);
        }
        mergeMetadataApplyResponse(item, data, "strip");
        item.metadataOverride = null;
        clearMetadataInputs();
        renderQueueList();
        renderPreview();
        showToast(i18n.t("toast.metaStripped"));
      } catch (err) {
        showToast(err instanceof Error && err.message ? err.message : i18n.t("toast.metaFailed"));
      } finally {
        state.metadataBusy = false;
        renderMetadataDrawerState();
      }
      return;
    }

    clearMetadataInputs();
    item.metadataOverride = { strip_all: true };
    showToast(i18n.t("toast.metaStrippedPending"));
  }

  async function handleMetadataRegenerate() {
    const item = getSelectedItem();
    if (!item || state.metadataBusy || state.isConverting) return;

    state.metadataBusy = true;
    renderMetadataDrawerState();
    try {
      if (item.result && item.result.job_id) {
        const res = await fetch("/api/metadata/apply", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            job_id: item.result.job_id,
            action: "regenerate"
          })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || data.error || `HTTP ${res.status}`);
        }
        mergeMetadataApplyResponse(item, data, "regenerate");
        item.metadataOverride = null;
        populateMetadataInputs(item.result.metadata || data.metadata || data);
        renderQueueList();
        renderPreview();
        showToast(i18n.t("toast.metaRegenerated"));
      } else {
        const fd = new FormData();
        fd.append("file", item.file, item.name);
        fd.append("use_mlx", String(getEffectiveOcrMode() === "mlx"));
        const res = await fetch("/api/metadata/extract", {
          method: "POST",
          body: fd
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || data.error || `HTTP ${res.status}`);
        }
        const extracted = data.metadata && typeof data.metadata === "object" ? data.metadata : data;
        populateMetadataInputs(extracted);
        item.metadataOverride = readMetadataInputs();
        showToast(i18n.t("toast.metaRegenerated"));
      }
    } catch (err) {
      showToast(err instanceof Error && err.message ? err.message : i18n.t("toast.metaFailed"));
    } finally {
      state.metadataBusy = false;
      renderMetadataDrawerState();
    }
  }

  async function handleMetadataApply() {
    const item = getSelectedItem();
    if (!item || state.metadataBusy || state.isConverting) return;

    const metaPayload = readMetadataInputs();

    if (item.result && item.result.job_id) {
      state.metadataBusy = true;
      renderMetadataDrawerState();
      try {
        const res = await fetch("/api/metadata/apply", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            job_id: item.result.job_id,
            action: "apply",
            metadata: metaPayload,
            regenerate_cover: true
          })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || data.error || `HTTP ${res.status}`);
        }
        mergeMetadataApplyResponse(item, data, "apply");
        item.metadataOverride = null;
        populateMetadataInputs(item.result.metadata || metaPayload);
        renderQueueList();
        renderPreview();
        showToast(i18n.t("toast.metaApplied"));
      } catch (err) {
        showToast(err instanceof Error && err.message ? err.message : i18n.t("toast.metaFailed"));
      } finally {
        state.metadataBusy = false;
        renderMetadataDrawerState();
      }
      return;
    }

    item.metadataOverride = metaPayload;
    showToast(i18n.t("toast.metaSaved"));
  }

  /* ------------------------------------------------------------------------
     Kindle-Ready Validator Badge
     ------------------------------------------------------------------------ */
  function renderKindleReadyBadge(item) {
    const res = item && item.status === "done" ? item.result : null;
    const val = res && res.output_format === "epub" && res.epub_validation && typeof res.epub_validation === "object"
      ? res.epub_validation
      : null;

    if (!val || typeof val.kindle_ready !== "boolean") {
      dom.kindleReadyBadge.classList.add("is-hidden");
      dom.kindleReadyBadge.classList.remove("is-valid", "is-warn");
      dom.kindleReadyBadge.removeAttribute("title");
      return;
    }

    dom.kindleReadyBadge.classList.remove("is-hidden", "is-valid", "is-warn");

    if (val.kindle_ready === true) {
      dom.kindleReadyBadge.classList.add("is-valid");
      dom.kindleReadyBadge.textContent = i18n.t("preview.kindleReady");

      let checksList = [];
      if (Array.isArray(val.checks_passed) && val.checks_passed.length > 0) {
        checksList = val.checks_passed;
      } else if (Array.isArray(val.checks) && val.checks.length > 0) {
        checksList = val.checks;
      } else if (val.checks && typeof val.checks === "object") {
        checksList = Object.keys(val.checks).filter((k) => Boolean(val.checks[k]));
      }

      dom.kindleReadyBadge.title = checksList.length > 0
        ? i18n.t("preview.kindleChecksPrefix", { checks: checksList.join(" · ") })
        : i18n.t("preview.kindleChecksDefault");
    } else {
      dom.kindleReadyBadge.classList.add("is-warn");
      dom.kindleReadyBadge.textContent = i18n.t("preview.kindleWarn");

      const errs = Array.isArray(val.errors) && val.errors.length > 0
        ? val.errors
        : (Array.isArray(val.warnings) && val.warnings.length > 0 ? val.warnings : []);
      dom.kindleReadyBadge.title = errs.length > 0
        ? i18n.t("preview.kindleErrorsPrefix", { errors: errs.join(" · ") })
        : i18n.t("preview.kindleWarn");
    }
  }

  function renderPreview() {
    const item = getSelectedItem();
    renderViewModeButtons();

    if (!item) {
      dom.previewCoverBtn.classList.add("is-hidden");
      dom.previewTitle.textContent = "—";
      dom.previewLangBadge.classList.add("is-hidden");
      dom.previewOcrBadge.classList.add("is-hidden");
      renderKindleReadyBadge(null);
      dom.statsBar.classList.add("is-hidden");
      dom.pendingPreviewPagesBtn.classList.add("is-hidden");
      setPreviewActionsEnabled(false, false);
      renderMetadataDrawerState();
      showPreviewStage("pending");
      return;
    }

    const displayTitle = (item.result && item.result.output_filename)
      ? item.result.output_filename
      : (item.customFilename
        ? (item.customFilename.toLowerCase().endsWith(`.${state.outputFormat}`)
          ? item.customFilename
          : `${item.customFilename}.${state.outputFormat}`)
        : item.name);

    dom.previewTitle.textContent = displayTitle;
    dom.previewTitle.title = displayTitle;

    // Cover Thumbnail in Preview Header
    if (item.status === "done" && item.result && item.result.cover_preview_data_url) {
      dom.previewCoverImg.src = item.result.cover_preview_data_url;
      dom.previewCoverBtn.classList.remove("is-hidden");
    } else if (
      item.status === "done" &&
      item.result &&
      state.autoCoverEnabled &&
      (item.result.output_format === "epub" || item.result.output_format === "pdf")
    ) {
      dom.previewCoverBtn.classList.add("is-hidden");
      ensureFallbackCoverPreview(item);
    } else {
      dom.previewCoverBtn.classList.add("is-hidden");
    }

    const meta = item.result && item.result.metadata ? item.result.metadata : null;
    if (meta && meta.language) {
      const langKey = `preview.lang.${meta.language}`;
      const translated = i18n.t(langKey);
      dom.previewLangBadge.textContent = translated === langKey ? meta.language.toUpperCase() : translated;
      dom.previewLangBadge.classList.remove("is-hidden");
    } else {
      dom.previewLangBadge.classList.add("is-hidden");
    }

    if (meta && meta.ocr_engine_used && meta.ocr_engine_used !== "none") {
      dom.previewOcrBadge.textContent = meta.ocr_engine_used.toUpperCase();
      dom.previewOcrBadge.classList.remove("is-hidden");
    } else {
      dom.previewOcrBadge.classList.add("is-hidden");
    }

    renderKindleReadyBadge(item);
    renderMetadataDrawerState();

    if (item.status === "converting") {
      dom.statsBar.classList.add("is-hidden");
      setPreviewActionsEnabled(false, false);
      showPreviewStage("loading");
      return;
    }

    if (item.status === "error") {
      dom.statsBar.classList.add("is-hidden");
      setPreviewActionsEnabled(false, false);
      dom.previewErrorMsg.textContent = item.error || i18n.t("preview.errorTitle");
      showPreviewStage("error");
      return;
    }

    if (item.status !== "done" || !item.result) {
      dom.statsBar.classList.add("is-hidden");
      setPreviewActionsEnabled(false, false);
      const targetHint = item.customFilename
        ? `${item.customFilename}.${state.outputFormat}`
        : `.${state.outputFormat}`;
      dom.pendingRoute.textContent = `${item.name}  →  ${targetHint}`;
      const showPendingPreview = item.ext === "pdf" && !state.isConverting;
      dom.pendingPreviewPagesBtn.classList.toggle("is-hidden", !showPendingPreview);
      showPreviewStage("pending");
      return;
    }

    // Completed item
    const res = item.result;
    setPreviewActionsEnabled(true, Boolean(res.output_path));
    renderStatsBar(res.stats);

    const rawBefore = typeof res.before_text === "string" ? res.before_text : "";
    const afterText = typeof res.after_text === "string" ? res.after_text : "";
    const beforeText = rawBefore.trim().length > 0 ? rawBefore : afterText;

    if (state.viewMode === "audit") {
      dom.diffTruncateBar.classList.add("is-hidden");
      renderAiAudit(res);
      showPreviewStage("audit");
      return;
    }

    if (afterText.trim().length === 0 && beforeText.trim().length === 0) {
      dom.diffTruncateBar.classList.add("is-hidden");
      showPreviewStage("empty-text");
      return;
    }

    const jobKey = res.job_id || item.id;

    if (state.viewMode === "split") {
      const showAll = state.diffShowAllForKey === jobKey;
      renderSplitDiff(beforeText, afterText, showAll, jobKey);
      showPreviewStage("split");
    } else if (state.viewMode === "after") {
      dom.singleContent.textContent = afterText.trim().length > 0 ? afterText : beforeText;
      dom.singleContent.classList.toggle("is-mono", state.outputFormat === "md");
      dom.singleScroll.scrollTop = 0;
      showPreviewStage("single");
    } else {
      dom.singleContent.textContent = beforeText;
      dom.singleContent.classList.add("is-mono");
      dom.singleScroll.scrollTop = 0;
      showPreviewStage("single");
    }
  }

  function setPreviewActionsEnabled(hasOutput, hasPath) {
    dom.copyBtn.disabled = !hasOutput;
    dom.downloadBtn.disabled = !hasOutput;
    dom.revealBtn.disabled = !(hasOutput && hasPath);
  }

  function showPreviewStage(which) {
    dom.previewPending.classList.toggle("is-hidden", which !== "pending");
    dom.previewEmptyText.classList.toggle("is-hidden", which !== "empty-text");
    dom.previewLoading.classList.toggle("is-hidden", which !== "loading");
    dom.previewError.classList.toggle("is-hidden", which !== "error");
    dom.splitDiffView.classList.toggle("is-hidden", which !== "split");
    dom.singleView.classList.toggle("is-hidden", which !== "single");
    dom.auditView.classList.toggle("is-hidden", which !== "audit");
  }

  /* ------------------------------------------------------------------------
     v2.0.0 Cognitive AI Audit Report Renderer (Safe DOM Construction)
     ------------------------------------------------------------------------ */
  function extractEvidenceEntry(evidenceMap, keys) {
    if (!evidenceMap || typeof evidenceMap !== "object") return null;
    for (const key of keys) {
      const entry = evidenceMap[key];
      if (entry != null) return entry;
    }
    return null;
  }

  function formatEvidencePage(entry) {
    if (entry == null) return { pageLabel: "", quote: "" };
    if (typeof entry === "number" && Number.isFinite(entry) && entry > 0) {
      return { pageLabel: i18n.t("audit.pageBadge", { n: entry }), quote: "" };
    }
    if (typeof entry === "string") {
      const trimmed = entry.trim();
      if (!trimmed) return { pageLabel: "", quote: "" };
      const numMatch = trimmed.match(/^\d+$/);
      if (numMatch) {
        return { pageLabel: i18n.t("audit.pageBadge", { n: Number(trimmed) }), quote: "" };
      }
      return { pageLabel: trimmed, quote: "" };
    }
    if (typeof entry === "object") {
      const rawPage = entry.page ?? entry.source_page ?? entry.page_num ?? entry.p;
      const pageLabel = (rawPage != null && String(rawPage).trim() !== "")
        ? (Number.isFinite(Number(rawPage))
          ? i18n.t("audit.pageBadge", { n: Number(rawPage) })
          : String(rawPage).trim())
        : "";
      const quote = String(entry.quote || entry.snippet || entry.text || entry.evidence || "").trim();
      return { pageLabel, quote };
    }
    return { pageLabel: "", quote: "" };
  }

  function createAuditCard(titleText, badgeText, badgeClass, subtitleText) {
    const card = document.createElement("section");
    card.className = "audit-card";

    const header = document.createElement("div");
    header.className = "audit-card-header";

    const heading = document.createElement("div");
    heading.className = "audit-card-heading";

    const titleEl = document.createElement("h3");
    titleEl.className = "audit-card-title";
    titleEl.textContent = titleText;
    heading.appendChild(titleEl);

    if (subtitleText) {
      const subEl = document.createElement("p");
      subEl.className = "audit-card-subtitle";
      subEl.textContent = subtitleText;
      heading.appendChild(subEl);
    }

    header.appendChild(heading);

    if (badgeText) {
      const badge = document.createElement("span");
      badge.className = "audit-pill" + (badgeClass ? ` ${badgeClass}` : "");
      badge.textContent = badgeText;
      header.appendChild(badge);
    }

    const body = document.createElement("div");
    body.className = "audit-card-body";

    card.appendChild(header);
    card.appendChild(body);
    return { card, body };
  }

  function renderAiAudit(result) {
    dom.auditView.innerHTML = "";
    dom.auditView.scrollTop = 0;

    if (!result || typeof result !== "object") {
      const emptyWrap = document.createElement("div");
      emptyWrap.className = "audit-stack";
      const p = document.createElement("p");
      p.className = "audit-empty";
      p.textContent = i18n.t("audit.noAuditData");
      emptyWrap.appendChild(p);
      dom.auditView.appendChild(emptyWrap);
      return;
    }

    const audit = (result.ai_audit && typeof result.ai_audit === "object") ? result.ai_audit : {};
    const colophon = (result.colophon && typeof result.colophon === "object") ? result.colophon : {};
    const meta = (result.metadata && typeof result.metadata === "object") ? result.metadata : {};
    const stats = (result.stats && typeof result.stats === "object") ? result.stats : {};

    const colophonFields = (audit.colophon_fields && typeof audit.colophon_fields === "object")
      ? audit.colophon_fields
      : {};
    const colophonEvidence = (audit.colophon_evidence && typeof audit.colophon_evidence === "object")
      ? audit.colophon_evidence
      : ((colophon.evidence && typeof colophon.evidence === "object") ? colophon.evidence : {});

    const stack = document.createElement("div");
    stack.className = "audit-stack";

    // ----------------------------------------------------------------------
    // 0. 4-Step Cognitive Pipeline Checklist (v2.0.2)
    // ----------------------------------------------------------------------
    const rawSteps = Array.isArray(audit.pipeline_steps) ? audit.pipeline_steps : [];
    const compEngineLabel = String(audit.comprehension_engine || "heuristics").trim();
    const pipelineSteps = rawSteps.length > 0 ? rawSteps : [
      {
        id: "layer0",
        name: "Layer 0: Book Comprehension",
        status: "done",
        engine: compEngineLabel,
        detail: compEngineLabel
      },
      {
        id: "layer1",
        name: "Layer 1: Vision Base",
        status: "done",
        engine: Number(audit.pages_vision || stats.ocr_pages || 0) > 0 ? "vision" : "digital",
        detail: `${Number(audit.pages_vision || stats.ocr_pages || 0)} Vision p`
      },
      {
        id: "layer2",
        name: "Layer 2: Selective MLX Crops",
        status: "done",
        engine: Number(audit.crops_mlx_reread || 0) > 0 ? "mlx" : "skipped",
        detail: Number(audit.crops_mlx_reread || 0) > 0
          ? `${Number(audit.crops_mlx_reread)} crops / ${Number(audit.pages_mlx_reread || 0)} p`
          : "0 crops needed"
      },
      {
        id: "layer3",
        name: "Layer 3: EditVeto + Sequence Audit",
        status: "done",
        engine: String(audit.llm_engine || "deterministic"),
        detail: `${Array.isArray(audit.accepted_edits) ? audit.accepted_edits.length : 0} accepted · ${Array.isArray(audit.vetoed_edits) ? audit.vetoed_edits.length : 0} vetoed`
      }
    ];

    const doneSteps = pipelineSteps.filter((s) => s && s.status !== "pending" && s.status !== "failed").length;
    const card0 = createAuditCard(
      i18n.t("audit.pipelineTitle"),
      i18n.t("audit.pipelineStepsDone", { done: doneSteps, total: pipelineSteps.length }),
      "is-ok"
    );
    const stepList = document.createElement("div");
    stepList.className = "audit-pipeline-list";
    for (const step of pipelineSteps) {
      if (!step || typeof step !== "object") continue;
      const row = document.createElement("div");
      row.className = "audit-pipeline-step";

      const left = document.createElement("div");
      left.className = "audit-pipeline-left";

      const check = document.createElement("span");
      check.className = "audit-pipeline-check";
      check.textContent = "✓";

      const nameEl = document.createElement("span");
      nameEl.className = "audit-pipeline-name";
      nameEl.textContent = String(step.name || step.id || "");

      left.appendChild(check);
      left.appendChild(nameEl);

      const detailEl = document.createElement("span");
      detailEl.className = "audit-pipeline-detail";
      detailEl.textContent = String(step.detail || step.engine || "");

      row.appendChild(left);
      row.appendChild(detailEl);
      stepList.appendChild(row);
    }
    card0.body.appendChild(stepList);
    stack.appendChild(card0.card);

    // ----------------------------------------------------------------------
    // 1. Book Profile & Colophon Card
    // ----------------------------------------------------------------------
    const profileFields = [
      {
        labelKey: "audit.field.title",
        value: colophonFields.title || colophon.title || meta.title || "",
        evKeys: ["title"]
      },
      {
        labelKey: "audit.field.subtitle",
        value: colophonFields.subtitle || colophon.subtitle || meta.subtitle || "",
        evKeys: ["subtitle"]
      },
      {
        labelKey: "audit.field.author",
        value: colophonFields.author || colophon.author || meta.author || "",
        evKeys: ["author"]
      },
      {
        labelKey: "audit.field.translator",
        value: colophonFields.translator || colophon.translator || meta.translator || "",
        evKeys: ["translator"]
      },
      {
        labelKey: "audit.field.editor",
        value: colophonFields.editor || colophon.editor || meta.editor || "",
        evKeys: ["editor"]
      },
      {
        labelKey: "audit.field.lektor",
        value: colophonFields.proofreader_lektor || colophonFields.lektor || colophonFields.proofreader || colophon.proofreader_lektor || meta.proofreader || "",
        evKeys: ["proofreader_lektor", "lektor", "proofreader"]
      },
      {
        labelKey: "audit.field.publisher",
        value: colophonFields.publisher || colophon.publisher || meta.publisher || "",
        evKeys: ["publisher"]
      },
      {
        labelKey: "audit.field.year",
        value: colophonFields.year || colophon.year || meta.year || "",
        evKeys: ["year"]
      },
      {
        labelKey: "audit.field.series",
        value: colophonFields.series || colophon.series || meta.series || "",
        evKeys: ["series"]
      }
    ];

    const colophonBadge = compEngineLabel
      ? compEngineLabel
      : (colophon.genre ? String(colophon.genre) : (meta.language ? String(meta.language).toUpperCase() : ""));
    const card1 = createAuditCard(i18n.t("audit.colophonTitle"), colophonBadge, "");

    const hasAnyColophon = profileFields.some((f) => String(f.value || "").trim().length > 0);
    if (!hasAnyColophon) {
      const emptyP = document.createElement("p");
      emptyP.className = "audit-empty";
      emptyP.textContent = i18n.t("audit.colophonEmpty");
      card1.body.appendChild(emptyP);
    } else {
      const grid = document.createElement("div");
      grid.className = "audit-colophon-grid";
      for (const field of profileFields) {
        const itemEl = document.createElement("div");
        itemEl.className = "audit-colophon-item";

        const top = document.createElement("div");
        top.className = "audit-colophon-top";

        const keyEl = document.createElement("span");
        keyEl.className = "audit-colophon-key";
        keyEl.textContent = i18n.t(field.labelKey);
        top.appendChild(keyEl);

        const evRaw = extractEvidenceEntry(colophonEvidence, field.evKeys);
        const { pageLabel, quote } = formatEvidencePage(evRaw);
        if (pageLabel) {
          const cite = document.createElement("span");
          cite.className = "audit-page-cite";
          cite.textContent = pageLabel;
          if (quote) cite.title = quote;
          top.appendChild(cite);
        }

        const valStr = String(field.value || "").trim();
        const valEl = document.createElement("span");
        valEl.className = "audit-colophon-val" + (valStr ? "" : " is-muted");
        valEl.textContent = valStr || "—";
        if (quote) valEl.title = quote;

        itemEl.appendChild(top);
        itemEl.appendChild(valEl);
        grid.appendChild(itemEl);
      }
      card1.body.appendChild(grid);

      const descText = String(colophonFields.description || colophon.description || meta.description || "").trim();
      if (descText) {
        const descBox = document.createElement("div");
        descBox.className = "audit-description-box";
        const descKey = document.createElement("span");
        descKey.className = "audit-colophon-key";
        descKey.textContent = i18n.t("audit.field.description");
        const descP = document.createElement("p");
        descP.className = "audit-description-text";
        descP.textContent = descText;
        descBox.appendChild(descKey);
        descBox.appendChild(descP);
        card1.body.appendChild(descBox);
      }
    }
    stack.appendChild(card1.card);

    // ----------------------------------------------------------------------
    // 2. 90/9/1 Escalation Summary Strip
    // ----------------------------------------------------------------------
    const activeMode = String(audit.mode || result.pipeline_mode || state.pipelineMode || "fast").toLowerCase();
    const isCognitive = activeMode === "cognitive";
    const modeDisplay = isCognitive ? i18n.t("controls.modeCognitive") : i18n.t("controls.modeFast");
    const rawLlm = String(audit.llm_engine || "").trim();
    const llmDisplay = (!rawLlm || rawLlm === "none") ? i18n.t("audit.llmDeterministic") : rawLlm;
    const visionPages = Number.isFinite(Number(audit.pages_vision))
      ? Number(audit.pages_vision)
      : (Number(stats.ocr_pages) || 0);
    const mlxPages = Number(audit.pages_mlx_reread) || 0;
    const mlxCrops = Number(audit.crops_mlx_reread) || 0;
    const mlxDisplay = (mlxPages > 0 || mlxCrops > 0)
      ? i18n.t("audit.mlxPagesCrops", { pages: mlxPages, crops: mlxCrops })
      : "0";
    const llmRepaired = Number(audit.sentences_llm_repaired) || 0;
    const glossaryCount = Number(audit.protected_glossary_count) || 0;

    const card2 = createAuditCard(
      i18n.t("audit.escalationTitle"),
      modeDisplay,
      isCognitive ? "is-accent" : ""
    );

    const metricsGrid = document.createElement("div");
    metricsGrid.className = "audit-metrics-grid";

    const escalationMetrics = [
      { label: i18n.t("audit.metric.pipeline"), value: modeDisplay, cls: isCognitive ? "is-accent" : "" },
      { label: i18n.t("audit.metric.llm"), value: llmDisplay, cls: rawLlm && rawLlm !== "none" ? "is-ok" : "" },
      { label: i18n.t("audit.metric.visionPages"), value: String(visionPages), cls: "" },
      { label: i18n.t("audit.metric.mlxRereads"), value: mlxDisplay, cls: "" },
      { label: i18n.t("audit.metric.llmRepaired"), value: String(llmRepaired), cls: llmRepaired > 0 ? "is-ok" : "" },
      { label: i18n.t("audit.metric.glossary"), value: String(glossaryCount), cls: "" }
    ];

    for (const metric of escalationMetrics) {
      const tile = document.createElement("div");
      tile.className = "audit-metric-tile";

      const lbl = document.createElement("span");
      lbl.className = "audit-metric-label";
      lbl.textContent = metric.label;

      const val = document.createElement("span");
      val.className = "audit-metric-value" + (metric.cls ? ` ${metric.cls}` : "");
      val.textContent = metric.value;
      val.title = metric.value;

      tile.appendChild(lbl);
      tile.appendChild(val);
      metricsGrid.appendChild(tile);
    }

    card2.body.appendChild(metricsGrid);
    stack.appendChild(card2.card);

    // ----------------------------------------------------------------------
    // 3. Accepted OCR Corrections List
    // ----------------------------------------------------------------------
    const acceptedEdits = Array.isArray(audit.accepted_edits) ? audit.accepted_edits : [];
    const card3 = createAuditCard(
      i18n.t("audit.acceptedTitle"),
      String(acceptedEdits.length),
      acceptedEdits.length > 0 ? "is-ok" : ""
    );

    if (acceptedEdits.length === 0) {
      const emptyP = document.createElement("p");
      emptyP.className = "audit-empty";
      emptyP.textContent = i18n.t("audit.acceptedEmpty");
      card3.body.appendChild(emptyP);
    } else {
      const list = document.createElement("div");
      list.className = "audit-edit-list";
      for (const edit of acceptedEdits) {
        if (!edit || typeof edit !== "object") continue;
        const beforeStr = String(edit.before ?? edit.original ?? edit.from ?? "").trim();
        const afterStr = String(edit.after ?? edit.replacement ?? edit.corrected ?? edit.to ?? "").trim();
        if (!beforeStr && !afterStr) continue;

        const row = document.createElement("div");
        row.className = "audit-edit-row";

        const pair = document.createElement("div");
        pair.className = "audit-edit-pair";

        const beforeTok = document.createElement("span");
        beforeTok.className = "audit-token is-before";
        beforeTok.textContent = beforeStr;

        const arrow = document.createElement("span");
        arrow.className = "audit-arrow";
        arrow.textContent = "→";

        const afterTok = document.createElement("span");
        afterTok.className = "audit-token is-after";
        afterTok.textContent = afterStr;

        pair.appendChild(beforeTok);
        pair.appendChild(arrow);
        pair.appendChild(afterTok);
        row.appendChild(pair);

        const metaWrap = document.createElement("div");
        metaWrap.className = "audit-edit-meta";

        const pageVal = edit.page ?? edit.page_num;
        if (pageVal != null && String(pageVal).trim() !== "") {
          const pBadge = document.createElement("span");
          pBadge.className = "audit-page-cite";
          pBadge.textContent = Number.isFinite(Number(pageVal))
            ? i18n.t("audit.pageBadge", { n: Number(pageVal) })
            : String(pageVal);
          metaWrap.appendChild(pBadge);
        }

        const ruleStr = String(edit.rule || edit.source || edit.engine || edit.reason || "").trim();
        if (ruleStr) {
          const rTag = document.createElement("span");
          rTag.className = "audit-rule-tag";
          rTag.textContent = ruleStr;
          metaWrap.appendChild(rTag);
        }

        if (metaWrap.childNodes.length > 0) {
          row.appendChild(metaWrap);
        }
        list.appendChild(row);
      }
      card3.body.appendChild(list);
    }
    stack.appendChild(card3.card);

    // ----------------------------------------------------------------------
    // 4. EditVeto Blocked Rewrites Card
    // ----------------------------------------------------------------------
    const vetoedEdits = Array.isArray(audit.vetoed_edits) ? audit.vetoed_edits : [];
    const vetoBadgeText = vetoedEdits.length > 0
      ? i18n.t("audit.vetoBlockedCount", { n: vetoedEdits.length })
      : i18n.t("audit.vetoZeroBadge");
    const vetoBadgeClass = vetoedEdits.length > 0 ? "is-warn" : "is-ok";

    const card4 = createAuditCard(
      i18n.t("audit.vetoTitle"),
      vetoBadgeText,
      vetoBadgeClass,
      i18n.t("audit.vetoSubtitle")
    );

    if (vetoedEdits.length === 0) {
      const emptyP = document.createElement("p");
      emptyP.className = "audit-empty";
      emptyP.textContent = i18n.t("audit.vetoEmpty");
      card4.body.appendChild(emptyP);
    } else {
      const list = document.createElement("div");
      list.className = "audit-edit-list";

      for (const veto of vetoedEdits) {
        if (!veto || typeof veto !== "object") continue;
        const origStr = String(veto.before ?? veto.original ?? veto.preserved ?? "").trim();
        const attemptStr = String(veto.attempted ?? veto.after ?? veto.proposed ?? veto.candidate ?? "").trim();
        const reasonStr = String(veto.reason ?? veto.veto_reason ?? veto.rule ?? "").trim();
        const pageVal = veto.page ?? veto.page_num;

        const row = document.createElement("div");
        row.className = "audit-veto-row";

        const compare = document.createElement("div");
        compare.className = "audit-veto-compare";

        if (origStr) {
          const origLbl = document.createElement("span");
          origLbl.className = "audit-veto-tag-label";
          origLbl.textContent = i18n.t("audit.vetoPreserved");
          compare.appendChild(origLbl);

          const origTok = document.createElement("span");
          origTok.className = "audit-token is-preserved";
          origTok.textContent = origStr;
          compare.appendChild(origTok);
        }

        if (attemptStr) {
          const attLbl = document.createElement("span");
          attLbl.className = "audit-veto-tag-label";
          attLbl.textContent = i18n.t("audit.vetoAttempted");
          compare.appendChild(attLbl);

          const attTok = document.createElement("span");
          attTok.className = "audit-token is-blocked";
          attTok.textContent = attemptStr;
          compare.appendChild(attTok);
        }

        row.appendChild(compare);

        if (reasonStr || (pageVal != null && String(pageVal).trim() !== "")) {
          const footer = document.createElement("div");
          footer.className = "audit-veto-footer";

          if (reasonStr) {
            const rEl = document.createElement("span");
            rEl.className = "audit-veto-reason";
            rEl.textContent = reasonStr;
            footer.appendChild(rEl);
          }

          if (pageVal != null && String(pageVal).trim() !== "") {
            const pBadge = document.createElement("span");
            pBadge.className = "audit-page-cite";
            pBadge.textContent = Number.isFinite(Number(pageVal))
              ? i18n.t("audit.pageBadge", { n: Number(pageVal) })
              : String(pageVal);
            footer.appendChild(pBadge);
          }

          row.appendChild(footer);
        }

        list.appendChild(row);
      }

      card4.body.appendChild(list);
    }
    stack.appendChild(card4.card);

    // ----------------------------------------------------------------------
    // 5. Structure, TOC & Figures Audit Card
    // ----------------------------------------------------------------------
    const tocVerified = Number(audit.toc_links_verified) || 0;
    const tocTotal = Number(audit.toc_links_total) || 0;
    const figuresLinked = Number(audit.figures_linked) || 0;
    const tablesStructured = Number(audit.tables_structured) || 0;
    const tablesRasterized = Number(audit.tables_rasterized) || 0;
    const effectiveFigureMode = String(result.figure_mode || state.figureMode || "appendix").toLowerCase();
    const figModeText = effectiveFigureMode === "inline"
      ? i18n.t("controls.figuresInline")
      : i18n.t("controls.figuresAppendix");

    const tocStatusClass = tocTotal > 0
      ? (tocVerified === tocTotal ? "is-ok" : "is-warn")
      : "";
    const card5 = createAuditCard(
      i18n.t("audit.structureTitle"),
      `${tocVerified} / ${tocTotal} TOC`,
      tocStatusClass
    );

    const structGrid = document.createElement("div");
    structGrid.className = "audit-structure-strip";

    const structMetrics = [
      {
        label: i18n.t("audit.tocLinksVerified"),
        value: `${tocVerified} / ${tocTotal}`,
        cls: tocTotal > 0 && tocVerified === tocTotal ? "is-ok" : ""
      },
      {
        label: i18n.t("audit.figuresLinked"),
        value: `${figuresLinked} · ${figModeText}`,
        cls: figuresLinked > 0 ? "is-ok" : ""
      },
      {
        label: i18n.t("audit.tablesStructured"),
        value: String(tablesStructured),
        cls: ""
      },
      {
        label: i18n.t("audit.tablesRasterized"),
        value: String(tablesRasterized),
        cls: ""
      }
    ];

    for (const metric of structMetrics) {
      const tile = document.createElement("div");
      tile.className = "audit-metric-tile";

      const lbl = document.createElement("span");
      lbl.className = "audit-metric-label";
      lbl.textContent = metric.label;

      const val = document.createElement("span");
      val.className = "audit-metric-value" + (metric.cls ? ` ${metric.cls}` : "");
      val.textContent = metric.value;

      tile.appendChild(lbl);
      tile.appendChild(val);
      structGrid.appendChild(tile);
    }
    card5.body.appendChild(structGrid);

    // Recovered Headings sub-section
    const recoveredHeadings = Array.isArray(audit.recovered_headings) ? audit.recovered_headings : [];
    const headingsSub = document.createElement("div");
    headingsSub.className = "audit-subblock";

    const headingsLbl = document.createElement("span");
    headingsLbl.className = "audit-subblock-label";
    headingsLbl.textContent = `${i18n.t("audit.recoveredHeadings")} (${recoveredHeadings.length})`;
    headingsSub.appendChild(headingsLbl);

    if (recoveredHeadings.length === 0) {
      const emptyH = document.createElement("p");
      emptyH.className = "audit-empty";
      emptyH.textContent = i18n.t("audit.recoveredHeadingsEmpty");
      headingsSub.appendChild(emptyH);
    } else {
      const hList = document.createElement("div");
      hList.className = "audit-headings-list";

      for (const h of recoveredHeadings) {
        const chip = document.createElement("span");
        chip.className = "audit-heading-chip";

        if (typeof h === "string") {
          const txt = document.createElement("span");
          txt.textContent = h;
          chip.appendChild(txt);
        } else if (h && typeof h === "object") {
          const lvl = Number(h.level) || 0;
          if (lvl > 0) {
            const lvlSpan = document.createElement("span");
            lvlSpan.className = "audit-heading-lvl";
            lvlSpan.textContent = `H${lvl}`;
            chip.appendChild(lvlSpan);
          }

          const titleTxt = document.createElement("span");
          titleTxt.textContent = String(h.text || h.title || "").trim();
          chip.appendChild(titleTxt);

          const hPage = h.page ?? h.page_num;
          if (hPage != null && String(hPage).trim() !== "") {
            const pSpan = document.createElement("span");
            pSpan.className = "audit-page-cite";
            pSpan.textContent = Number.isFinite(Number(hPage))
              ? i18n.t("audit.pageBadge", { n: Number(hPage) })
              : String(hPage);
            chip.appendChild(pSpan);
          }
        }

        if (chip.childNodes.length > 0) {
          hList.appendChild(chip);
        }
      }
      headingsSub.appendChild(hList);
    }
    card5.body.appendChild(headingsSub);

    // Advisory Notes sub-section (if present)
    const advisoryNotes = [];
    if (Array.isArray(audit.advisory_notes)) {
      for (const n of audit.advisory_notes) {
        const s = typeof n === "string" ? n.trim() : (n && typeof n === "object" ? String(n.text || n.note || n.message || "").trim() : "");
        if (s) advisoryNotes.push(s);
      }
    }
    if (Array.isArray(colophon.special_notes)) {
      for (const n of colophon.special_notes) {
        const s = typeof n === "string" ? n.trim() : (n && typeof n === "object" ? String(n.text || n.note || n.message || "").trim() : "");
        if (s && !advisoryNotes.includes(s)) advisoryNotes.push(s);
      }
    }

    if (advisoryNotes.length > 0) {
      const notesSub = document.createElement("div");
      notesSub.className = "audit-subblock";

      const notesLbl = document.createElement("span");
      notesLbl.className = "audit-subblock-label";
      notesLbl.textContent = i18n.t("audit.advisoryNotes");
      notesSub.appendChild(notesLbl);

      const ul = document.createElement("ul");
      ul.className = "audit-notes-list";
      for (const note of advisoryNotes) {
        const li = document.createElement("li");
        li.className = "audit-note-item";
        li.textContent = note;
        ul.appendChild(li);
      }
      notesSub.appendChild(ul);
      card5.body.appendChild(notesSub);
    }

    stack.appendChild(card5.card);
    dom.auditView.appendChild(stack);
  }

  function renderStatsBar(stats) {
    if (!stats || typeof stats !== "object") {
      dom.statsBar.classList.add("is-hidden");
      dom.statsBar.innerHTML = "";
      return;
    }

    const chips = [];
    const addCounter = (value, baseKey, positive, warn) => {
      const n = Number(value) || 0;
      if (n > 0) {
        chips.push({ text: i18n.tPlural(baseKey, n), positive: Boolean(positive), warn: Boolean(warn) });
      }
    };

    addCounter(stats.headers_removed, "stats.headers", true, false);
    addCounter(stats.footers_removed, "stats.footers", true, false);
    addCounter(stats.page_numbers_removed, "stats.pageNumbers", true, false);
    addCounter(stats.hyphens_joined, "stats.hyphens", true, false);
    addCounter(stats.headings_detected, "stats.headings", false, false);
    addCounter(stats.footnotes_isolated, "stats.footnotes", true, false);
    addCounter(stats.cross_page_joins, "stats.crossPage", true, false);
    addCounter(stats.diacritics_fixed, "stats.diacritics", true, false);
    addCounter(stats.duplicate_lines_removed, "stats.duplicateLines", true, false);
    addCounter(stats.ocr_proofread_fixes, "stats.ocrProofread", true, false);
    addCounter(stats.paragraphs_repaired, "stats.paragraphs", false, false);
    addCounter(stats.ocr_pages, "stats.ocrPages", false, false);
    addCounter(stats.ocr_embedded_images, "stats.ocrImages", false, false);
    addCounter(stats.ocr_fallback_pages, "stats.ocrFallback", false, true);
    if (stats.mlx_polished) {
      chips.push({ text: i18n.t("stats.mlxPolished"), positive: true, warn: false });
    }

    if (chips.length === 0) {
      dom.statsBar.classList.add("is-hidden");
      dom.statsBar.innerHTML = "";
      return;
    }

    const frag = document.createDocumentFragment();
    for (const chip of chips) {
      const el = document.createElement("span");
      el.className = "stat-chip" + (chip.warn ? " is-warn" : (chip.positive ? " is-positive" : ""));
      el.textContent = chip.text;
      frag.appendChild(el);
    }

    dom.statsBar.innerHTML = "";
    dom.statsBar.appendChild(frag);
    dom.statsBar.classList.remove("is-hidden");
  }

  /**
   * Compute aligned side-by-side line diff.
   * Uses exact LCS when manageable, and fast windowed alignment for huge books.
   */
  function computeLineDiff(beforeLines, afterLines) {
    const m = beforeLines.length;
    const n = afterLines.length;
    const rows = [];

    if (m === 0 && n === 0) return rows;

    if (m * n <= 850000) {
      const dp = new Uint32Array((m + 1) * (n + 1));
      const stride = n + 1;

      for (let i = m - 1; i >= 0; i--) {
        const bi = beforeLines[i];
        const rowOff = i * stride;
        const nextRowOff = (i + 1) * stride;
        for (let j = n - 1; j >= 0; j--) {
          if (bi === afterLines[j]) {
            dp[rowOff + j] = dp[nextRowOff + j + 1] + 1;
          } else {
            const down = dp[nextRowOff + j];
            const right = dp[rowOff + j + 1];
            dp[rowOff + j] = down >= right ? down : right;
          }
        }
      }

      let i = 0;
      let j = 0;
      while (i < m && j < n) {
        if (beforeLines[i] === afterLines[j]) {
          rows.push({ left: beforeLines[i], right: afterLines[j], lNum: i + 1, rNum: j + 1, type: "eq" });
          i++;
          j++;
        } else if (dp[(i + 1) * stride + j] >= dp[i * stride + j + 1]) {
          rows.push({ left: beforeLines[i], right: null, lNum: i + 1, rNum: null, type: "del" });
          i++;
        } else {
          rows.push({ left: null, right: afterLines[j], lNum: null, rNum: j + 1, type: "add" });
          j++;
        }
      }
      while (i < m) {
        rows.push({ left: beforeLines[i], right: null, lNum: i + 1, rNum: null, type: "del" });
        i++;
      }
      while (j < n) {
        rows.push({ left: null, right: afterLines[j], lNum: null, rNum: j + 1, type: "add" });
        j++;
      }
    } else {
      let i = 0;
      let j = 0;
      const LOOKAHEAD = 16;
      while (i < m || j < n) {
        if (i < m && j < n && beforeLines[i] === afterLines[j]) {
          rows.push({ left: beforeLines[i], right: afterLines[j], lNum: i + 1, rNum: j + 1, type: "eq" });
          i++;
          j++;
          continue;
        }
        let matched = false;
        for (let d = 1; d <= LOOKAHEAD; d++) {
          if (i + d < m && j < n && beforeLines[i + d] === afterLines[j]) {
            for (let k = 0; k < d; k++) {
              rows.push({ left: beforeLines[i], right: null, lNum: i + 1, rNum: null, type: "del" });
              i++;
            }
            matched = true;
            break;
          }
          if (j + d < n && i < m && beforeLines[i] === afterLines[j + d]) {
            for (let k = 0; k < d; k++) {
              rows.push({ left: null, right: afterLines[j], lNum: null, rNum: j + 1, type: "add" });
              j++;
            }
            matched = true;
            break;
          }
        }
        if (!matched) {
          if (i < m && j < n) {
            rows.push({ left: beforeLines[i], right: afterLines[j], lNum: i + 1, rNum: j + 1, type: "mod" });
            i++;
            j++;
          } else if (i < m) {
            rows.push({ left: beforeLines[i], right: null, lNum: i + 1, rNum: null, type: "del" });
            i++;
          } else {
            rows.push({ left: null, right: afterLines[j], lNum: null, rNum: j + 1, type: "add" });
            j++;
          }
        }
      }
    }

    const paired = [];
    for (let k = 0; k < rows.length; k++) {
      const cur = rows[k];
      if (cur.type === "del" && k + 1 < rows.length && rows[k + 1].type === "add") {
        paired.push({
          left: cur.left,
          right: rows[k + 1].right,
          lNum: cur.lNum,
          rNum: rows[k + 1].rNum,
          type: "mod"
        });
        k++;
      } else {
        paired.push(cur);
      }
    }
    return paired;
  }

  function createDiffLineEl(num, text, cls) {
    const row = document.createElement("div");
    row.className = "diff-line" + (cls ? ` ${cls}` : "");

    const numEl = document.createElement("span");
    numEl.className = "diff-line-num";
    numEl.textContent = num !== null ? String(num) : "";

    const txtEl = document.createElement("span");
    txtEl.className = "diff-line-text";
    txtEl.textContent = text !== null ? (text.length > 0 ? text : " ") : " ";

    row.appendChild(numEl);
    row.appendChild(txtEl);
    return row;
  }

  function renderSplitDiff(beforeText, afterText, showAll = false, jobKey = null) {
    const beforeLines = beforeText ? beforeText.split("\n") : [];
    const afterLines = afterText ? afterText.split("\n") : [];

    dom.beforeStat.textContent = i18n.t("preview.lines", { n: beforeLines.length });
    dom.afterStat.textContent = i18n.t("preview.lines", { n: afterLines.length });

    const diffRows = computeLineDiff(beforeLines, afterLines);
    const totalRows = diffRows.length;
    const isTruncated = !showAll && totalRows > MAX_INITIAL_DIFF_ROWS;
    const visibleRows = isTruncated ? diffRows.slice(0, MAX_INITIAL_DIFF_ROWS) : diffRows;

    const leftFrag = document.createDocumentFragment();
    const rightFrag = document.createDocumentFragment();

    for (const row of visibleRows) {
      if (row.type === "eq") {
        leftFrag.appendChild(createDiffLineEl(row.lNum, row.left, ""));
        rightFrag.appendChild(createDiffLineEl(row.rNum, row.right, ""));
      } else if (row.type === "del") {
        leftFrag.appendChild(createDiffLineEl(row.lNum, row.left, "is-del"));
        rightFrag.appendChild(createDiffLineEl(null, null, "is-pad"));
      } else if (row.type === "add") {
        leftFrag.appendChild(createDiffLineEl(null, null, "is-pad"));
        rightFrag.appendChild(createDiffLineEl(row.rNum, row.right, "is-add"));
      } else {
        leftFrag.appendChild(createDiffLineEl(row.lNum, row.left, "is-del"));
        rightFrag.appendChild(createDiffLineEl(row.rNum, row.right, "is-add"));
      }
    }

    dom.diffLinesLeft.innerHTML = "";
    dom.diffLinesRight.innerHTML = "";
    dom.diffLinesLeft.appendChild(leftFrag);
    dom.diffLinesRight.appendChild(rightFrag);
    dom.diffScrollLeft.scrollTop = 0;
    dom.diffScrollRight.scrollTop = 0;

    if (isTruncated) {
      state.lastDiffContext = { beforeText, afterText, jobKey };
      dom.diffTruncateText.textContent = i18n.t("preview.diffTruncated", {
        shown: MAX_INITIAL_DIFF_ROWS.toLocaleString(),
        total: totalRows.toLocaleString()
      });
      dom.diffTruncateBar.classList.remove("is-hidden");
    } else {
      state.lastDiffContext = null;
      dom.diffTruncateBar.classList.add("is-hidden");
    }
  }

  function setupSynchronizedScroll() {
    const sync = (source, target, name) => {
      if (scrollSyncSource && scrollSyncSource !== name) return;
      scrollSyncSource = name;

      const maxSrc = source.scrollHeight - source.clientHeight;
      const maxDst = target.scrollHeight - target.clientHeight;
      if (maxSrc > 0 && maxDst > 0) {
        const ratio = source.scrollTop / maxSrc;
        target.scrollTop = ratio * maxDst;
      } else {
        target.scrollTop = source.scrollTop;
      }
      target.scrollLeft = source.scrollLeft;

      requestAnimationFrame(() => {
        if (scrollSyncSource === name) {
          scrollSyncSource = null;
        }
      });
    };

    dom.diffScrollLeft.addEventListener("scroll", () => sync(dom.diffScrollLeft, dom.diffScrollRight, "left"), { passive: true });
    dom.diffScrollRight.addEventListener("scroll", () => sync(dom.diffScrollRight, dom.diffScrollLeft, "right"), { passive: true });
  }

  /* ------------------------------------------------------------------------
     REST API — Per-Book Incremental Conversion & Instant Cancel (/api/convert)
     ------------------------------------------------------------------------ */
  function appendConversionOptions(formData) {
    formData.append("output_format", state.outputFormat);
    formData.append("ui_mode", state.uiMode);
    formData.append("confidence_threshold", String(state.confidenceThreshold));
    formData.append("force_all_mlx", String(Boolean(state.forceAllMlx)));
    formData.append("resume", "true");
    formData.append("pipeline_mode", state.pipelineMode);
    formData.append("figure_mode", state.figureMode);
    formData.append("clean_book_text", String(state.cleanBookText));
    formData.append("albanian_diacritic_fix", String(state.cleanBookText && state.albanianDiacriticFix));
    formData.append("ocr_mode", getEffectiveOcrMode());
    formData.append("ocr_proofread", String(state.ocrEnabled && state.ocrProofread));
    formData.append("preserve_structure", String(state.preserveStructure));
    formData.append("mlx_polish", String(state.cleanBookText && state.mlxPolish));
    formData.append("rename_mode", state.renameMode);
    formData.append("rename_template", state.renameTemplate || "{Author} - {Title}");
    formData.append("auto_cover", state.autoCoverEnabled ? state.autoCoverMode : "off");
    formData.append("cover_theme", state.coverTheme);
  }

  function requestCancelConversion() {
    if (!state.isConverting) return;

    const runId = state.activeRunId;
    const controller = state.activeConvertController;

    state.cancelRequested = true;
    activeConversionSession += 1;
    stopProgressPolling();

    if (runId) {
      fetch(`/api/cancel/${encodeURIComponent(runId)}`, { method: "POST" }).catch(() => {});
    }
    if (controller) {
      try {
        controller.abort();
      } catch (_) {
        // Ignore abort errors
      }
    }

    for (const item of state.queue) {
      if (item.status === "converting") {
        item.status = "queued";
        item.error = null;
      }
    }

    state.isConverting = false;
    state.activeRunId = null;
    state.activeConvertController = null;
    state.liveProgress = null;

    const savedCount = state.queue.filter((item) => item.status === "done").length;
    if (savedCount > 0) {
      showToast(i18n.tPlural("toast.stoppedSaved", savedCount));
    } else {
      showToast(i18n.t("toast.stoppedNone"));
    }

    renderLiveProgress();
    renderQueueList();
    renderConvertButton();
    renderPreview();
    checkCheckpointForSelected();
  }

  async function runConversion({ maxPages = 0, onlySelected = false } = {}) {
    if (state.isConverting || state.queue.length === 0) return;

    let targets = [];
    if (onlySelected) {
      const sel = getSelectedItem();
      if (sel) targets = [sel];
    } else {
      const pending = state.queue.filter((item) => item.status !== "done" || item.isSamplePreview);
      targets = pending.length > 0 ? pending : state.queue.slice();
    }

    if (targets.length === 0) return;

    const sessionId = ++activeConversionSession;
    state.editingRenameId = null;
    state.cancelRequested = false;
    state.isConverting = true;

    // Reset only the chosen targets that are about to run back to "queued" (never mark all as fake "converting")
    const reConvertingAll = !onlySelected && targets.length === state.queue.length && targets.every((item) => item.status === "done");
    for (const item of targets) {
      if (reConvertingAll || item.status === "error") {
        item.status = "queued";
        item.error = null;
      }
    }

    renderQueueList();
    renderConvertButton();

    let completedInRun = 0;

    try {
      for (let idx = 0; idx < targets.length; idx++) {
        if (state.cancelRequested || sessionId !== activeConversionSession) break;

        const item = targets[idx];
        const runId = `run_${Date.now()}_${idx}_${Math.random().toString(36).slice(2, 7)}`;
        const controller = new AbortController();

        state.activeRunId = runId;
        state.activeConvertController = controller;
        item.status = "converting";
        item.error = null;

        const ocrMode = getEffectiveOcrMode();
        state.liveProgress = {
          run_id: runId,
          filename: item.name,
          book_index: idx + 1,
          total_books: targets.length,
          current_page: 0,
          total_pages: 0,
          percent: 2,
          stage: "starting",
          status: "running",
          active_engine: ocrMode === "off" ? "digital" : ocrMode,
          avg_sec_per_page: 0,
          eta_seconds: 0
        };

        renderLiveProgress();
        renderQueueList();
        renderConvertButton();
        if (state.selectedId === item.id) {
          renderPreview();
        }

        startProgressPolling(runId);

        try {
          const fd = new FormData();
          fd.append("file", item.file, item.name);
          appendConversionOptions(fd);
          fd.append("custom_filename", item.customFilename || "");
          fd.append("page_range", (item.pageRange || "").trim());
          fd.append("metadata_override_json", item.metadataOverride ? JSON.stringify(item.metadataOverride) : "");
          fd.append("run_id", runId);
          fd.append("book_index", String(idx + 1));
          fd.append("total_books", String(targets.length));
          fd.append("max_pages", String(maxPages || 0));

          const res = await fetch("/api/convert", {
            method: "POST",
            body: fd,
            signal: controller.signal
          });

          if (state.cancelRequested || sessionId !== activeConversionSession || res.status === 499) {
            item.status = "queued";
            item.error = null;
            break;
          }

          const payload = await res.json().catch(() => ({}));
          if (!res.ok) {
            throw new Error(payload.detail || payload.error || `HTTP ${res.status}`);
          }

          // Instant incremental save & immediate preview for this book
          item.status = "done";
          item.result = payload;
          item.error = null;
          item.metadataOverride = null;
          item.isSamplePreview = maxPages > 0;
          completedInRun += 1;

          const currentSel = getSelectedItem();
          if (state.selectedId === item.id || !currentSel || !currentSel.result) {
            state.selectedId = item.id;
            syncMetadataDrawerFromSelected();
          }

          renderQueueList();
          renderPreview();
        } catch (err) {
          if (state.cancelRequested || sessionId !== activeConversionSession || (err && err.name === "AbortError")) {
            item.status = "queued";
            item.error = null;
            break;
          }
          item.status = "error";
          item.error = err instanceof Error ? err.message : String(err);
          renderQueueList();
          if (state.selectedId === item.id) {
            renderPreview();
          }
        } finally {
          if (sessionId === activeConversionSession) {
            stopProgressPolling();
          }
        }
      }
    } finally {
      if (sessionId === activeConversionSession) {
        stopProgressPolling();
        state.isConverting = false;
        state.activeRunId = null;
        state.activeConvertController = null;
        state.liveProgress = null;

        renderLiveProgress();
        renderQueueList();
        renderConvertButton();
        renderPreview();

        if (!state.cancelRequested && completedInRun > 0) {
          if (maxPages > 0) {
            showToast(i18n.t("toast.previewReady"));
          } else if (targets.length > 1) {
            showToast(i18n.t("toast.batchDone", { n: completedInRun }));
          }
        }
      }
    }
  }

  /* ------------------------------------------------------------------------
     Preview Actions: Copy, Download (⌘S), Reveal in Finder
     ------------------------------------------------------------------------ */
  async function copyActiveOutput() {
    const item = getSelectedItem();
    if (!item || !item.result) return;
    const text = item.result.after_text || "";

    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      dom.copyBtnLabel.textContent = i18n.t("preview.copied");
      showToast(i18n.t("toast.copied"));
      clearTimeout(copyResetTimer);
      copyResetTimer = setTimeout(() => {
        dom.copyBtnLabel.textContent = i18n.t("preview.copy");
      }, 1500);
    } catch (_) {
      // Clipboard blocked
    }
  }

  function downloadActiveOutput() {
    const item = getSelectedItem();
    if (!item || !item.result || !item.result.job_id) return;

    const url = `/api/download/${encodeURIComponent(item.result.job_id)}`;
    const link = document.createElement("a");
    link.href = url;
    link.download = item.result.output_filename || `output.${state.outputFormat}`;
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }

  async function revealOutputPath(outputPath) {
    if (!outputPath) return;
    try {
      const res = await fetch("/api/reveal", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: outputPath })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      showToast(i18n.t("toast.revealed"));
    } catch (_) {
      showToast(i18n.t("toast.revealFailed"));
    }
  }

  async function revealActiveOutput() {
    const item = getSelectedItem();
    if (!item || !item.result || !item.result.output_path) return;
    await revealOutputPath(item.result.output_path);
  }

  /* ------------------------------------------------------------------------
     Health Check, Model Manager & Zero-Account Updates
     ------------------------------------------------------------------------ */
  function renderMlxStatusPill() {
    let activeDl = null;
    for (const dl of state.activeDownloads.values()) {
      if (dl.status === "downloading" || dl.status === "starting") {
        activeDl = dl;
        break;
      }
    }

    dom.mlxStatusDot.classList.remove("is-ready", "is-downloading", "is-muted");

    if (activeDl) {
      const pct = Math.max(0, Math.min(100, Math.round((activeDl.progress || 0) * 100)));
      dom.mlxStatusDot.classList.add("is-downloading");
      dom.mlxStatusLabel.textContent = i18n.t("status.downloading", { pct });
      return;
    }

    if (!state.health) {
      dom.mlxStatusDot.classList.add("is-muted");
      dom.mlxStatusLabel.textContent = i18n.t("status.offline");
      return;
    }

    if (state.health.mlx_available && state.health.model_downloaded) {
      dom.mlxStatusDot.classList.add("is-ready");
      dom.mlxStatusLabel.textContent = i18n.t("status.mlxReady");
    } else {
      dom.mlxStatusDot.classList.add("is-muted");
      dom.mlxStatusLabel.textContent = i18n.t("status.visionOnly");
    }
  }

  function formatShortOllamaModel(rawModel) {
    const clean = String(rawModel || "").trim();
    if (!clean) return "gemma4";
    return clean.replace(/:latest$/i, "");
  }

  function renderCognitiveStatusPill() {
    if (!dom.cognitiveStatusPill || !dom.cognitiveStatusDot || !dom.cognitiveStatusText) return;
    dom.cognitiveStatusDot.classList.remove("is-ready", "is-downloading", "is-muted");

    const h = state.health;
    if (!h) {
      dom.cognitiveStatusDot.classList.add("is-muted");
      const text = i18n.t("status.cognitiveChecking");
      dom.cognitiveStatusText.textContent = text;
      dom.cognitiveStatusPill.title = text;
      return;
    }

    if (h.ollama_available) {
      const model = formatShortOllamaModel(h.ollama_model);
      const label = i18n.t("status.cognitiveOllamaReady", { model });
      dom.cognitiveStatusDot.classList.add("is-ready");
      dom.cognitiveStatusText.textContent = label;
      dom.cognitiveStatusPill.title = label;
    } else if (h.mlx_available && h.model_downloaded) {
      const label = i18n.t("status.cognitiveMlxReady");
      dom.cognitiveStatusDot.classList.add("is-ready");
      dom.cognitiveStatusText.textContent = label;
      dom.cognitiveStatusPill.title = label;
    } else if (h.mlx_available || h.vision_available !== false) {
      const label = i18n.t("status.cognitiveVisionReady");
      dom.cognitiveStatusDot.classList.add("is-ready");
      dom.cognitiveStatusText.textContent = label;
      dom.cognitiveStatusPill.title = label;
    } else {
      const label = i18n.t("status.cognitiveOffline");
      dom.cognitiveStatusDot.classList.add("is-muted");
      dom.cognitiveStatusText.textContent = label;
      dom.cognitiveStatusPill.title = label;
    }
  }

  function renderHardwareBar() {
    const h = state.health;
    dom.updateVersionBadge.textContent = `v${getCurrentVersion()}`;
    if (!h) {
      dom.hardwareInfoText.textContent = `Apple Silicon · ${i18n.t("models.visionReady")}`;
      return;
    }
    const parts = [];
    if (h.chip) parts.push(h.chip);
    if (h.memory_gb) parts.push(i18n.t("models.unifiedMemory", { gb: h.memory_gb }));
    if (h.vision_available !== false) {
      parts.push(i18n.t("models.visionReady"));
    } else {
      parts.push(i18n.t("models.mlxUnavailable"));
    }
    dom.hardwareInfoText.textContent = parts.join(" · ");
  }

  async function fetchHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.health = await res.json();
    } catch (_) {
      // Keep last known health or null
    }
    renderMlxStatusPill();
    renderCognitiveStatusPill();
    renderHardwareBar();
    renderUpdateSection();
    if (state.queue.length > 0) {
      renderEstimatorStrip();
    }
  }

  function getLocalizedModelDescription(model) {
    const idLower = String(model.id || "").toLowerCase();
    if (idLower.includes("glm") && idLower.includes("4bit")) return i18n.t("models.desc.glm4");
    if (idLower.includes("glm") && idLower.includes("8bit")) return i18n.t("models.desc.glm8");
    if (idLower.includes("paddle")) return i18n.t("models.desc.paddle");
    return model.description || "";
  }

  function renderModelsList() {
    if (!state.models || state.models.length === 0) {
      dom.modelsList.innerHTML = `<div class="models-loading">${i18n.t("models.empty")}</div>`;
      return;
    }

    const frag = document.createDocumentFragment();
    for (const model of state.models) {
      const dl = state.activeDownloads.get(model.id);
      const isDownloading = Boolean(
        model.downloading || (dl && (dl.status === "downloading" || dl.status === "starting"))
      );
      const isDownloaded = Boolean(model.downloaded || (dl && dl.status === "completed"));
      const isActive = Boolean(model.is_active);
      const progress = dl && typeof dl.progress === "number"
        ? dl.progress
        : (typeof model.progress === "number" ? model.progress : 0);

      const card = document.createElement("div");
      card.className = "model-card" + (isActive ? " is-active" : "");

      const top = document.createElement("div");
      top.className = "model-card-top";

      const meta = document.createElement("div");
      meta.className = "model-meta";

      const nameRow = document.createElement("div");
      nameRow.className = "model-name-row";

      const nameSpan = document.createElement("span");
      nameSpan.className = "model-name";
      nameSpan.textContent = model.name || model.id;
      nameRow.appendChild(nameSpan);

      const sizeText = formatSizeMb(model.size_mb);
      if (sizeText) {
        const sizeTag = document.createElement("span");
        sizeTag.className = "model-tag";
        sizeTag.textContent = sizeText;
        nameRow.appendChild(sizeTag);
      }

      if (model.license) {
        const licTag = document.createElement("span");
        licTag.className = "model-tag";
        licTag.textContent = model.license;
        nameRow.appendChild(licTag);
      }

      if (isActive && isDownloaded) {
        const actTag = document.createElement("span");
        actTag.className = "model-tag is-active-tag";
        actTag.textContent = i18n.t("models.active");
        nameRow.appendChild(actTag);
      }

      meta.appendChild(nameRow);

      const desc = getLocalizedModelDescription(model);
      if (desc) {
        const descP = document.createElement("p");
        descP.className = "model-desc";
        descP.textContent = desc;
        meta.appendChild(descP);
      }

      top.appendChild(meta);

      const btn = document.createElement("button");
      btn.type = "button";
      if (isDownloading) {
        btn.className = "model-action-btn is-secondary";
        btn.disabled = true;
        const sp = document.createElement("span");
        sp.className = "mini-spinner";
        btn.appendChild(sp);
        const lbl = document.createElement("span");
        lbl.textContent = `${Math.round(progress * 100)}%`;
        btn.appendChild(lbl);
      } else if (isDownloaded && isActive) {
        btn.className = "model-action-btn is-selected";
        btn.disabled = true;
        btn.textContent = i18n.t("models.active");
      } else if (isDownloaded) {
        btn.className = "model-action-btn is-secondary";
        btn.textContent = i18n.t("models.useModel");
        btn.addEventListener("click", () => selectModel(model.id));
      } else {
        btn.className = "model-action-btn is-primary";
        btn.textContent = (dl && dl.status === "error") ? i18n.t("models.retry") : i18n.t("models.download");
        btn.addEventListener("click", () => startModelDownload(model.id, model.size_mb));
      }

      top.appendChild(btn);
      card.appendChild(top);

      if (isDownloading) {
        const progWrap = document.createElement("div");
        progWrap.className = "model-progress";

        const track = document.createElement("div");
        track.className = "progress-track";
        const fill = document.createElement("div");
        fill.className = "progress-fill";
        const pct = Math.max(2, Math.min(100, Math.round(progress * 100)));
        fill.style.width = `${pct}%`;
        track.appendChild(fill);

        const progMeta = document.createElement("div");
        progMeta.className = "progress-meta";

        const dlMb = dl && Number.isFinite(dl.downloaded_mb) ? Math.round(dl.downloaded_mb) : 0;
        const totMb = dl && Number.isFinite(dl.total_mb) && dl.total_mb > 0
          ? Math.round(dl.total_mb)
          : Math.round(model.size_mb || 0);

        const mbSpan = document.createElement("span");
        mbSpan.textContent = totMb > 0 ? `${dlMb} / ${totMb} MB` : `${dlMb} MB`;

        const pctSpan = document.createElement("span");
        pctSpan.textContent = `${Math.round(progress * 100)}%`;

        progMeta.appendChild(mbSpan);
        progMeta.appendChild(pctSpan);

        progWrap.appendChild(track);
        progWrap.appendChild(progMeta);
        card.appendChild(progWrap);
      } else if (dl && dl.error) {
        const errDiv = document.createElement("div");
        errDiv.className = "model-error-text";
        errDiv.textContent = dl.error;
        card.appendChild(errDiv);
      }

      frag.appendChild(card);
    }

    dom.modelsList.innerHTML = "";
    dom.modelsList.appendChild(frag);
  }

  async function fetchModels() {
    try {
      const res = await fetch("/api/models");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.models = Array.isArray(data) ? data : (Array.isArray(data.models) ? data.models : []);

      for (const m of state.models) {
        if (m.downloading && !state.activeDownloads.has(m.id)) {
          beginDownloadPolling(m.id, m.size_mb || 0);
        }
      }

      renderModelsList();
      renderMlxStatusPill();
    } catch (_) {
      dom.modelsList.innerHTML = `<div class="models-loading">${i18n.t("models.errorLoad")}</div>`;
    }
  }

  async function startModelDownload(modelId, sizeMb) {
    try {
      state.activeDownloads.set(modelId, {
        timerId: null,
        status: "starting",
        progress: 0,
        downloaded_mb: 0,
        total_mb: sizeMb || 0,
        error: null
      });
      renderModelsList();
      renderMlxStatusPill();

      const res = await fetch("/api/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId })
      });
      if (!res.ok) {
        const payload = await res.json().catch(() => ({}));
        throw new Error(payload.detail || payload.error || `HTTP ${res.status}`);
      }
      beginDownloadPolling(modelId, sizeMb || 0);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      state.activeDownloads.set(modelId, {
        timerId: null,
        status: "error",
        progress: 0,
        downloaded_mb: 0,
        total_mb: sizeMb || 0,
        error: msg
      });
      showToast(i18n.t("toast.modelError"));
      renderModelsList();
      renderMlxStatusPill();
    }
  }

  function beginDownloadPolling(modelId, fallbackTotalMb) {
    const existing = state.activeDownloads.get(modelId);
    if (existing && existing.timerId) {
      clearInterval(existing.timerId);
    }

    const entry = existing || {
      timerId: null,
      status: "downloading",
      progress: 0,
      downloaded_mb: 0,
      total_mb: fallbackTotalMb,
      error: null
    };
    entry.status = "downloading";
    state.activeDownloads.set(modelId, entry);

    const pollOnce = async () => {
      try {
        const res = await fetch(`/api/models/status/${encodeModelPath(modelId)}`);
        if (!res.ok) return;
        const data = await res.json();

        const rawProg = Number(data.progress || 0);
        entry.progress = rawProg > 1 ? rawProg / 100 : rawProg;
        entry.downloaded_mb = Number(data.downloaded_mb || 0);
        entry.total_mb = Number(data.total_mb || fallbackTotalMb || 0);
        entry.status = data.status || "downloading";
        entry.error = data.error || null;

        if (entry.status === "completed" || entry.status === "ready" || entry.status === "downloaded") {
          clearInterval(entry.timerId);
          entry.timerId = null;
          entry.status = "completed";
          entry.progress = 1;
          state.activeDownloads.delete(modelId);
          showToast(i18n.t("toast.modelDownloaded"));
          await Promise.all([fetchHealth(), fetchModels()]);
          return;
        }

        if (entry.status === "error" || entry.status === "failed") {
          clearInterval(entry.timerId);
          entry.timerId = null;
          entry.status = "error";
          showToast(i18n.t("toast.modelError"));
          renderMlxStatusPill();
          if (state.modalOpen) renderModelsList();
          return;
        }

        renderMlxStatusPill();
        if (state.modalOpen) renderModelsList();
      } catch (_) {
        // Transient network hiccup; retry on next 500ms tick
      }
    };

    entry.timerId = setInterval(pollOnce, 500);
    pollOnce();
  }

  async function selectModel(modelId) {
    try {
      const res = await fetch("/api/models/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId })
      });
      if (!res.ok) {
        const payload = await res.json().catch(() => ({}));
        throw new Error(payload.detail || payload.error || `HTTP ${res.status}`);
      }
      showToast(i18n.t("toast.modelSelected"));
      await Promise.all([fetchHealth(), fetchModels()]);
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err));
    }
  }

  /* ------------------------------------------------------------------------
     Zero-Account Updates UI
     ------------------------------------------------------------------------ */
  function renderUpdateSection() {
    dom.updateVersionBadge.textContent = `v${getCurrentVersion()}`;
    dom.checkUpdatesBtn.disabled = state.checkingUpdates || state.installingUpdate;
    dom.checkUpdatesBtn.textContent = state.checkingUpdates
      ? i18n.t("updates.checking")
      : i18n.t("updates.checkBtn");

    dom.updateStatusText.classList.remove("is-ok", "is-accent", "is-err");

    if (state.updateRelaunching) {
      dom.updateStatusText.textContent = i18n.t("updates.relaunching");
      dom.updateStatusText.classList.add("is-ok");
      dom.updateAvailableBox.classList.add("is-hidden");
      return;
    }

    if (state.updateInstallError) {
      dom.updateStatusText.textContent = `${i18n.t("updates.installFailed")}: ${state.updateInstallError}`;
      dom.updateStatusText.classList.add("is-err");
    } else if (state.checkingUpdates) {
      dom.updateStatusText.textContent = i18n.t("updates.checking");
    } else if (!state.updateCheck) {
      dom.updateStatusText.textContent = "";
    } else if (state.updateCheck.status === "up_to_date") {
      const ver = state.updateCheck.current_version || getCurrentVersion();
      dom.updateStatusText.textContent = i18n.t("updates.upToDate", { version: ver });
      dom.updateStatusText.classList.add("is-ok");
    } else if (state.updateCheck.status === "update_available") {
      const latest = state.updateCheck.latest_version || "";
      dom.updateStatusText.textContent = i18n.t("updates.available", { version: latest });
      dom.updateStatusText.classList.add("is-accent");
    } else {
      dom.updateStatusText.textContent = i18n.t("updates.offline");
    }

    if (state.updateCheck && state.updateCheck.status === "update_available" && !state.updateRelaunching) {
      dom.updateAvailableBox.classList.remove("is-hidden");
      dom.updateNewVersion.textContent = `TextuAI v${state.updateCheck.latest_version}`;
      dom.updateReleaseNotes.textContent = state.updateCheck.notes || "";
      dom.installUpdateBtn.disabled = state.installingUpdate;
      dom.installUpdateBtn.textContent = state.installingUpdate
        ? i18n.t("updates.installing")
        : i18n.t("updates.downloadInstall");
    } else {
      dom.updateAvailableBox.classList.add("is-hidden");
    }
  }

  async function checkForUpdates() {
    if (state.checkingUpdates) return;
    state.checkingUpdates = true;
    state.updateInstallError = null;
    state.updateRelaunching = false;
    renderUpdateSection();

    try {
      const res = await fetch("/api/updates/check");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.updateCheck = await res.json();
    } catch (_) {
      state.updateCheck = {
        status: "offline",
        current_version: getCurrentVersion()
      };
    } finally {
      state.checkingUpdates = false;
      renderUpdateSection();
    }
  }

  async function installAvailableUpdate() {
    if (state.installingUpdate || !state.updateCheck || state.updateCheck.status !== "update_available") {
      return;
    }
    state.installingUpdate = true;
    state.updateInstallError = null;
    renderUpdateSection();

    try {
      const res = await fetch("/api/updates/install", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          download_url: state.updateCheck.download_url || "",
          sha256: state.updateCheck.sha256 || "",
          relaunch: true
        })
      });
      const payload = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(payload.detail || payload.error || `HTTP ${res.status}`);
      }
      state.updateRelaunching = true;
      showToast(i18n.t("updates.relaunching"));
    } catch (err) {
      state.updateInstallError = err instanceof Error ? err.message : String(err);
      showToast(i18n.t("updates.installFailed"));
    } finally {
      state.installingUpdate = false;
      renderUpdateSection();
    }
  }

  function openModelModal() {
    state.modalOpen = true;
    dom.modelModal.classList.remove("is-hidden");
    dom.modelsList.innerHTML = `<div class="models-loading">${i18n.t("models.loading")}</div>`;
    renderUpdateSection();
    fetchHealth();
    fetchModels();
  }

  function closeModelModal() {
    state.modalOpen = false;
    dom.modelModal.classList.add("is-hidden");
  }

  /* ------------------------------------------------------------------------
     Non-Intrusive 3-Step Quick Guide + Backend Prefs Persistence
     ------------------------------------------------------------------------ */
  function isGuideSeenLocally() {
    try {
      return Boolean(localStorage.getItem(GUIDE_SEEN_KEY));
    } catch (_) {
      return false;
    }
  }

  function persistGuideDismissed(dismissed) {
    const flag = Boolean(dismissed);
    state.guideDismissed = flag;
    try {
      if (flag) {
        localStorage.setItem(GUIDE_SEEN_KEY, "1");
      } else {
        localStorage.removeItem(GUIDE_SEEN_KEY);
      }
    } catch (_) {
      // Ignore storage errors
    }

    fetch("/api/prefs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ quick_guide_dismissed: flag })
    }).catch(() => {});
  }

  function renderQuickGuide() {
    const step = Math.max(0, Math.min(GUIDE_STEPS.length - 1, state.guideStep));
    const info = GUIDE_STEPS[step];

    dom.guideStepCounter.textContent = `${step + 1} / ${GUIDE_STEPS.length}`;
    dom.guideIllustration.innerHTML = info.svg;
    dom.guideStepTitle.textContent = i18n.t(info.titleKey);
    dom.guideStepDesc.textContent = i18n.t(info.descKey);

    dom.guideDotBtns().forEach((dot) => {
      const idx = Number(dot.getAttribute("data-guide-step"));
      dot.classList.toggle("is-active", idx === step);
    });

    dom.guideBackBtn.disabled = step === 0;
    dom.guideBackBtn.classList.toggle("is-hidden", step === 0);
    dom.guideNextBtn.textContent = (step === GUIDE_STEPS.length - 1)
      ? i18n.t("guide.done")
      : i18n.t("guide.next");
  }

  function openQuickGuide(startStep, { isAutoLaunch = false } = {}) {
    state.guideStep = Number.isInteger(startStep) ? startStep : 0;
    state.guideOpen = true;
    if (dom.guideDontShowCheckbox) {
      dom.guideDontShowCheckbox.checked = isAutoLaunch
        ? true
        : Boolean(state.guideDismissed || isGuideSeenLocally());
    }
    renderQuickGuide();
    dom.quickGuideModal.classList.remove("is-hidden");
  }

  function closeQuickGuide({ forceDismiss = false } = {}) {
    state.guideOpen = false;
    dom.quickGuideModal.classList.add("is-hidden");
    const shouldDismiss = Boolean(
      forceDismiss || (dom.guideDontShowCheckbox && dom.guideDontShowCheckbox.checked)
    );
    persistGuideDismissed(shouldDismiss);
  }

  async function maybeShowFirstLaunchGuide() {
    if (window.__TEXTUAI_SKIP_GUIDE) return;
    if (isGuideSeenLocally()) {
      state.guideDismissed = true;
      return;
    }

    try {
      const res = await fetch("/api/prefs");
      if (res.ok) {
        const prefs = await res.json();
        if (prefs && prefs.quick_guide_dismissed === true) {
          state.guideDismissed = true;
          try {
            localStorage.setItem(GUIDE_SEEN_KEY, "1");
          } catch (_) {
            // Ignore storage errors
          }
          return;
        }
      }
    } catch (_) {
      // Backend prefs unavailable; fall back to localStorage check
    }

    if (!isGuideSeenLocally() && !state.guideDismissed) {
      openQuickGuide(0, { isAutoLaunch: true });
    }
  }

  /* ------------------------------------------------------------------------
     Full-Window Drag & Drop
     ------------------------------------------------------------------------ */
  function setupDragAndDrop() {
    const hasFiles = (e) => {
      if (!e.dataTransfer) return false;
      const types = Array.from(e.dataTransfer.types || []);
      return types.includes("Files");
    };

    window.addEventListener("dragenter", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth += 1;
      dom.dragOverlay.classList.remove("is-hidden");
      dom.emptyDropzone.classList.add("is-dragover");
    });

    window.addEventListener("dragover", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
    });

    window.addEventListener("dragleave", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) {
        dom.dragOverlay.classList.add("is-hidden");
        dom.emptyDropzone.classList.remove("is-dragover");
      }
    });

    window.addEventListener("drop", (e) => {
      e.preventDefault();
      dragDepth = 0;
      dom.dragOverlay.classList.add("is-hidden");
      dom.emptyDropzone.classList.remove("is-dragover");
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        enqueueFiles(e.dataTransfer.files);
      }
    });
  }

  /* ------------------------------------------------------------------------
     Native WKWebView Bridge (window.TextuAI)
     ------------------------------------------------------------------------ */
  function triggerOpenDialog() {
    dom.fileInput.value = "";
    dom.fileInput.click();
  }

  function base64ToUint8Array(base64) {
    const clean = base64.includes(",") ? base64.split(",").pop() : base64;
    const binary = atob(clean);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  }

  async function addFilesFromPaths(items) {
    if (!Array.isArray(items) || items.length === 0) return;
    const files = [];

    for (const entry of items) {
      if (entry instanceof File) {
        files.push(entry);
      } else if (entry && typeof entry === "object" && entry.name && (entry.base64 || entry.data)) {
        try {
          const bytes = base64ToUint8Array(entry.base64 || entry.data);
          files.push(new File([bytes], entry.name, { type: entry.mimeType || entry.type || "application/octet-stream" }));
        } catch (_) {
          // Ignore malformed payload
        }
      } else if (typeof entry === "string" && entry.trim()) {
        try {
          const res = await fetch("/api/read-local", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: entry })
          });
          if (res.ok) {
            const blob = await res.blob();
            const name = entry.split("/").pop() || "document";
            files.push(new File([blob], name, { type: blob.type || "application/octet-stream" }));
          }
        } catch (_) {
          // Ignore if endpoint is not enabled
        }
      }
    }

    if (files.length > 0) {
      enqueueFiles(files);
    }
  }

  function setNativeMode(enabled) {
    window.TEXTUAI_NATIVE = Boolean(enabled);
    document.body.classList.toggle("is-native", Boolean(enabled));
  }

  window.TextuAI = {
    addFilesFromPaths,
    triggerOpenDialog,
    setNativeMode,
    openModelManager: openModelModal,
    openQuickGuide: () => openQuickGuide(0),
    checkForUpdates: () => {
      openModelModal();
      checkForUpdates();
    }
  };

  /* ------------------------------------------------------------------------
     Keyboard Shortcuts (⌘O, ⌘Enter, ⌘S, Escape)
     ------------------------------------------------------------------------ */
  function setupKeyboardShortcuts() {
    window.addEventListener("keydown", (e) => {
      const mod = e.metaKey || e.ctrlKey;

      if (e.key === "Escape") {
        if (state.coverLightboxOpen) {
          e.preventDefault();
          closeCoverLightbox();
          return;
        }
        if (state.guideOpen) {
          e.preventDefault();
          closeQuickGuide();
          return;
        }
        if (state.modalOpen) {
          e.preventDefault();
          closeModelModal();
          return;
        }
        if (state.metadataOpen) {
          e.preventDefault();
          state.metadataOpen = false;
          renderMetadataDrawerState();
          return;
        }
      }

      if (mod && e.key.toLowerCase() === "o") {
        e.preventDefault();
        triggerOpenDialog();
        return;
      }

      if (mod && e.key === "Enter") {
        if (
          state.queue.length > 0 &&
          !state.isConverting &&
          !state.modalOpen &&
          !state.guideOpen &&
          !state.coverLightboxOpen
        ) {
          e.preventDefault();
          runConversion();
        }
        return;
      }

      if (mod && e.key.toLowerCase() === "s") {
        const item = getSelectedItem();
        if (item && item.status === "done" && item.result && item.result.job_id) {
          e.preventDefault();
          downloadActiveOutput();
        }
      }
    });
  }

  /* ------------------------------------------------------------------------
     Event Wiring & Boot
     ------------------------------------------------------------------------ */
  function bindEvents() {
    // Language switch
    dom.langBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const lang = btn.getAttribute("data-lang-btn");
        if (lang) i18n.setLang(lang);
      });
    });

    i18n.onChange(() => {
      syncLangButtons();
      renderMlxStatusPill();
      renderCognitiveStatusPill();
      renderHardwareBar();
      renderUpdateSection();
      if (state.queue.length > 0) {
        renderEstimatorStrip();
        renderLiveProgress();
        renderQueueList();
        renderConvertButton();
        renderPreview();
      }
      if (state.modalOpen) {
        renderModelsList();
      }
      if (state.guideOpen) {
        renderQuickGuide();
      }
    });

    // Theme toggle
    dom.themeToggleBtn.addEventListener("click", () => {
      setTheme(state.theme === "dark" ? "light" : "dark");
    });

    // Quick Guide (?) button & modal controls
    dom.quickGuideBtn.addEventListener("click", () => openQuickGuide(0));
    dom.guideSkipTopBtn.addEventListener("click", () => closeQuickGuide({ forceDismiss: true }));
    dom.guideSkipBtn.addEventListener("click", () => closeQuickGuide({ forceDismiss: true }));
    dom.guideBackBtn.addEventListener("click", () => {
      if (state.guideStep > 0) {
        state.guideStep -= 1;
        renderQuickGuide();
      }
    });
    dom.guideNextBtn.addEventListener("click", () => {
      if (state.guideStep < GUIDE_STEPS.length - 1) {
        state.guideStep += 1;
        renderQuickGuide();
      } else {
        closeQuickGuide();
      }
    });
    dom.guideDotBtns().forEach((dot) => {
      dot.addEventListener("click", () => {
        const idx = Number(dot.getAttribute("data-guide-step"));
        if (Number.isInteger(idx)) {
          state.guideStep = idx;
          renderQuickGuide();
        }
      });
    });
    dom.quickGuideModal.addEventListener("click", (e) => {
      if (e.target === dom.quickGuideModal) closeQuickGuide();
    });

    // MLX Status -> Model Manager modal + Updates
    dom.mlxStatusBtn.addEventListener("click", openModelModal);
    dom.closeModalBtn.addEventListener("click", closeModelModal);
    dom.modelModal.addEventListener("click", (e) => {
      if (e.target === dom.modelModal) closeModelModal();
    });
    dom.checkUpdatesBtn.addEventListener("click", checkForUpdates);
    dom.installUpdateBtn.addEventListener("click", installAvailableUpdate);

    // Cover Lightbox modal
    dom.previewCoverBtn.addEventListener("click", openCoverLightbox);
    dom.closeCoverLightboxBtn.addEventListener("click", closeCoverLightbox);
    dom.coverLightboxModal.addEventListener("click", (e) => {
      if (e.target === dom.coverLightboxModal) closeCoverLightbox();
    });

    // Empty stage dropzone click & Choose Files
    dom.emptyChooseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      triggerOpenDialog();
    });
    dom.emptyDropzone.addEventListener("click", triggerOpenDialog);
    dom.emptyDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        triggerOpenDialog();
      }
    });

    // Hidden file input
    dom.fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        enqueueFiles(e.target.files);
      }
    });

    // Queue actions
    dom.addMoreBtn.addEventListener("click", triggerOpenDialog);
    dom.clearQueueBtn.addEventListener("click", clearQueue);

    // Output Format pills
    dom.formatBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const fmt = btn.getAttribute("data-format");
        if (!fmt) return;
        state.outputFormat = fmt;
        try {
          localStorage.setItem(FORMAT_STORAGE_KEY, fmt);
        } catch (_) {
          // Ignore
        }
        renderFormatPills();
        renderQueueList();
        renderPreview();
      });
    });

    // Pipeline Mode selector (Fast Vision vs Cognitive AI 99.9%)
    dom.pipelineModeBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-pipeline-mode");
        if (mode === "fast" || mode === "cognitive") {
          state.pipelineMode = mode;
          try {
            localStorage.setItem(PIPELINE_MODE_KEY, mode);
          } catch (_) {
            // Ignore
          }
          renderPipelineModeControls();
        }
      });
    });

    // Figure Mode toggle (B&W Appendix vs Inline B&W)
    dom.figureModeBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-figure-mode");
        if (mode === "appendix" || mode === "inline") {
          state.figureMode = mode;
          try {
            localStorage.setItem(FIGURE_MODE_KEY, mode);
          } catch (_) {
            // Ignore
          }
          renderFigureModeControls();
        }
      });
    });

    // PDF Page Range Trimmer (per queue item)
    dom.pageRangeInput.addEventListener("input", () => {
      const selected = getSelectedItem();
      if (selected && selected.ext === "pdf") {
        selected.pageRange = dom.pageRangeInput.value;
      }
    });

    // Core Toggles + Sub-controls
    dom.toggleCleanBook.addEventListener("change", () => {
      state.cleanBookText = dom.toggleCleanBook.checked;
      renderToggleSubControls();
    });

    dom.toggleAlbanianFix.addEventListener("change", () => {
      state.albanianDiacriticFix = dom.toggleAlbanianFix.checked;
    });

    dom.toggleMlxPolish.addEventListener("change", () => {
      state.mlxPolish = dom.toggleMlxPolish.checked;
    });

    dom.toggleOcr.addEventListener("change", () => {
      state.ocrEnabled = dom.toggleOcr.checked;
      renderToggleSubControls();
      renderEstimatorStrip();
    });

    dom.ocrEngineBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const eng = btn.getAttribute("data-ocr-engine");
        if (eng === "mlx" || eng === "vision") {
          state.ocrEngine = eng;
          renderToggleSubControls();
          renderEstimatorStrip();
        }
      });
    });

    dom.toggleOcrProofread.addEventListener("change", () => {
      state.ocrProofread = dom.toggleOcrProofread.checked;
    });

    dom.toggleStructure.addEventListener("change", () => {
      state.preserveStructure = dom.toggleStructure.checked;
    });

    // Auto Cover controls
    dom.toggleAutoCover.addEventListener("change", () => {
      state.autoCoverEnabled = dom.toggleAutoCover.checked;
      try {
        localStorage.setItem(AUTO_COVER_KEY, String(state.autoCoverEnabled));
      } catch (_) {
        // Ignore
      }
      renderAutoCoverControls();
    });

    dom.coverModeBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-cover-mode");
        if (mode === "missing" || mode === "always") {
          state.autoCoverMode = mode;
          try {
            localStorage.setItem(AUTO_COVER_MODE_KEY, mode);
          } catch (_) {
            // Ignore
          }
          renderAutoCoverControls();
        }
      });
    });

    dom.coverThemeBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const theme = btn.getAttribute("data-cover-theme");
        if (theme === "dark" || theme === "light") {
          state.coverTheme = theme;
          try {
            localStorage.setItem(COVER_THEME_KEY, theme);
          } catch (_) {
            // Ignore
          }
          renderAutoCoverControls();
        }
      });
    });

    // Smart Rename controls
    dom.renameModeBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-rename-mode");
        if (mode === "off" || mode === "kindle" || mode === "custom") {
          state.renameMode = mode;
          try {
            localStorage.setItem(RENAME_MODE_KEY, mode);
          } catch (_) {
            // Ignore
          }
          renderRenameControls();
        }
      });
    });

    dom.renameTemplateInput.addEventListener("input", () => {
      state.renameTemplate = dom.renameTemplateInput.value;
      try {
        localStorage.setItem(RENAME_TEMPLATE_KEY, state.renameTemplate);
      } catch (_) {
        // Ignore
      }
      dom.renamePresetBtns().forEach((btn) => {
        const preset = btn.getAttribute("data-rename-preset");
        btn.classList.toggle("is-active", preset === state.renameTemplate.trim());
      });
    });

    dom.renamePresetBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.getAttribute("data-rename-preset");
        if (!preset) return;
        state.renameTemplate = preset;
        dom.renameTemplateInput.value = preset;
        try {
          localStorage.setItem(RENAME_TEMPLATE_KEY, preset);
        } catch (_) {
          // Ignore
        }
        renderRenameControls();
      });
    });

    // Default | Custom Mode Switch & Threshold/ForceAll controls (v2.1.0)
    dom.uiModeBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-ui-mode");
        if (mode === "default" || mode === "custom") {
          state.uiMode = mode;
          try {
            localStorage.setItem(UI_MODE_KEY, mode);
          } catch (_) {
            // Ignore
          }
          renderUiModeControls();
        }
      });
    });

    if (dom.confidenceThresholdRange) {
      dom.confidenceThresholdRange.addEventListener("input", () => {
        const val = parseFloat(dom.confidenceThresholdRange.value);
        if (Number.isFinite(val)) {
          state.confidenceThreshold = val;
          if (dom.confidenceThresholdVal) {
            dom.confidenceThresholdVal.textContent = val.toFixed(2);
          }
        }
      });
    }

    if (dom.toggleForceAllMlx) {
      dom.toggleForceAllMlx.addEventListener("change", () => {
        state.forceAllMlx = dom.toggleForceAllMlx.checked;
      });
    }

    if (dom.resumeBtn) {
      dom.resumeBtn.addEventListener("click", () => runConversion({ maxPages: 0, onlySelected: true }));
    }

    // Convert, Stop, and Fast Preview 1-3 buttons
    dom.convertBtn.addEventListener("click", () => runConversion());
    dom.cancelBtn.addEventListener("click", requestCancelConversion);
    dom.stopProgressBtn.addEventListener("click", requestCancelConversion);
    dom.previewPagesBtn.addEventListener("click", () => runConversion({ maxPages: 3, onlySelected: true }));
    dom.pendingPreviewPagesBtn.addEventListener("click", () => runConversion({ maxPages: 3, onlySelected: true }));

    // Split diff "Show all" expansion button
    dom.diffShowAllBtn.addEventListener("click", () => {
      if (!state.lastDiffContext) return;
      const { beforeText, afterText, jobKey } = state.lastDiffContext;
      state.diffShowAllForKey = jobKey;
      renderSplitDiff(beforeText, afterText, true, jobKey);
    });

    // Preview view mode toggle
    dom.viewModeBtns().forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-view-mode");
        if (mode === "split" || mode === "after" || mode === "before" || mode === "audit") {
          state.viewMode = mode;
          renderPreview();
        }
      });
    });

    // Native macOS WKWebView draggable topbar & double-click zoom (v2.0.2)
    const topbarEl = document.querySelector(".topbar");
    if (topbarEl) {
      const interactiveSelector = "button, a, input, select, textarea, label, [role=\"button\"], .seg-pill";
      topbarEl.addEventListener("mousedown", (evt) => {
        if (evt.button !== 0) return;
        if (evt.target && evt.target.closest && evt.target.closest(interactiveSelector)) return;
        if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.windowDrag) {
          evt.preventDefault();
          window.webkit.messageHandlers.windowDrag.postMessage("drag");
        }
      });
      topbarEl.addEventListener("dblclick", (evt) => {
        if (evt.target && evt.target.closest && evt.target.closest(interactiveSelector)) return;
        if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.windowZoom) {
          evt.preventDefault();
          window.webkit.messageHandlers.windowZoom.postMessage("zoom");
        }
      });
    }

    // Preview action buttons & Book Metadata Drawer
    dom.metadataBtn.addEventListener("click", toggleMetadataDrawer);
    dom.metaStripBtn.addEventListener("click", handleMetadataStrip);
    dom.metaRegenBtn.addEventListener("click", handleMetadataRegenerate);
    dom.metaApplyBtn.addEventListener("click", handleMetadataApply);
    dom.copyBtn.addEventListener("click", copyActiveOutput);
    dom.downloadBtn.addEventListener("click", downloadActiveOutput);
    dom.revealBtn.addEventListener("click", revealActiveOutput);
  }

  function init() {
    applyNativeShellClass();
    loadInitialTheme();
    loadInitialPreferences();
    i18n.applyDomTranslations(document);
    syncLangButtons();
    renderUiModeControls();
    renderToggleSubControls();
    renderCognitiveStatusPill();
    renderUpdateSection();
    bindEvents();
    setupDragAndDrop();
    setupSynchronizedScroll();
    setupKeyboardShortcuts();
    fetchHealth();
    maybeShowFirstLaunchGuide();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
