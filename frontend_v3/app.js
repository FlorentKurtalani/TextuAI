/* TextuAI v3.0 Core Studio Controller (Zero-dependency ES2022 SPA) */
(function () {
  "use strict";

  const I18N = {
    en: {
      "topbar.modules": "Modules",
      "empty.title": "Drop documents, scans, or ebooks",
      "empty.subtitle": "Fast local conversion with Apple Vision OCR and deterministic book cleaning.",
      "empty.choose": "Choose Files",
      "queue.files": "Files",
      "queue.add": "+ Add",
      "queue.clear": "Clear",
      "controls.format": "Output Format",
      "controls.pages": "Pages (PDF)",
      "controls.clean": "Clean Book Text",
      "controls.cleanHint": "Headers, page numbers, hyphens & ë/ç",
      "controls.ocr": "Apple Vision OCR",
      "controls.ocrHint": "Auto-orient scans & images (~0.2s/p)",
      "controls.convert": "Convert",
      "controls.converting": "Converting…",
      "controls.stop": "Stop",
      "controls.preview": "Preview 1–3",
      "preview.split": "Split Diff",
      "preview.after": "After",
      "preview.before": "Before",
      "preview.copy": "Copy",
      "preview.copied": "Copied",
      "preview.download": "Download",
      "preview.reveal": "Finder",
      "preview.pending": "Press Convert or ⌘↵ to process",
      "modules.title": "Modules & Extensions",
      "modules.sub": "Isolated add-ons that never slow down or destabilize Core.",
      "modules.phase": "Phase {p} Plugin",
      "modules.apiKey": "API Key (stored locally)",
      "modules.model": "Model",
    },
    sq: {
      "topbar.modules": "Modulet",
      "empty.title": "Lësho dokumente, skanime ose e-libra",
      "empty.subtitle": "Konvertim i shpejtë lokal me Apple Vision OCR dhe pastrim deterministik librash.",
      "empty.choose": "Zgjidh Skedarë",
      "queue.files": "Skedarët",
      "queue.add": "+ Shto",
      "queue.clear": "Pastro",
      "controls.format": "Formati i Daljes",
      "controls.pages": "Faqet (PDF)",
      "controls.clean": "Pastro Tekstin",
      "controls.cleanHint": "Titujt, numrat e faqeve, vizat & ë/ç",
      "controls.ocr": "Apple Vision OCR",
      "controls.ocrHint": "Auto-orientim skanimesh & imazhesh (~0.2s/f)",
      "controls.convert": "Konverto",
      "controls.converting": "Duke konvertuar…",
      "controls.stop": "Ndalo",
      "controls.preview": "Parapamje 1–3",
      "preview.split": "Krahasim",
      "preview.after": "Pas",
      "preview.before": "Para",
      "preview.copy": "Kopjo",
      "preview.copied": "U kopjua",
      "preview.download": "Shkarko",
      "preview.reveal": "Finder",
      "preview.pending": "Shtyp Konverto ose ⌘↵ për të përpunuar",
      "modules.title": "Modulet & Shtesat",
      "modules.sub": "Shtesa të izoluara që nuk ngadalësojnë dhe nuk prishin kurrë Core-in.",
      "modules.phase": "Plugin Faza {p}",
      "modules.apiKey": "Çelësi API (ruhet lokalisht)",
      "modules.model": "Modeli",
    },
  };

  const state = {
    lang: "en",
    theme: "dark",
    format: "md",
    view: "split",
    queue: [],
    selectedId: null,
    converting: false,
    runId: null,
    controller: null,
    pollTimer: null,
    modules: [],
    enabledPlugins: new Set(),
    pluginConfigs: {},
  };

  let seq = 1;
  const $ = (id) => document.getElementById(id);
  const t = (k, vars = {}) => {
    let s = (I18N[state.lang] && I18N[state.lang][k]) || I18N.en[k] || k;
    for (const [vk, vv] of Object.entries(vars)) s = s.replace(`{${vk}}`, String(vv));
    return s;
  };

  function applyI18n() {
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.getAttribute("data-i18n"));
    });
    document.querySelectorAll("[data-lang]").forEach((b) => {
      b.classList.toggle("is-active", b.getAttribute("data-lang") === state.lang);
    });
    renderModules();
  }

  function getSelected() {
    return state.queue.find((q) => q.id === state.selectedId) || null;
  }

  function addFiles(fileList) {
    for (const f of Array.from(fileList || [])) {
      const ext = (f.name.split(".").pop() || "").toLowerCase();
      const item = { id: seq++, file: f, name: f.name, ext, status: "queued", result: null };
      state.queue.push(item);
      if (!state.selectedId) state.selectedId = item.id;
    }
    renderAll();
  }

  function renderQueue() {
    const hasFiles = state.queue.length > 0;
    $("emptyStage").classList.toggle("is-hidden", hasFiles);
    $("workspace").classList.toggle("is-hidden", !hasFiles);
    $("queueCount").textContent = String(state.queue.length);

    const list = $("queueList");
    list.innerHTML = "";
    for (const item of state.queue) {
      const li = document.createElement("li");
      li.className = "queue-item" + (item.id === state.selectedId ? " is-selected" : "");
      li.onclick = () => { state.selectedId = item.id; renderAll(); };
      const name = document.createElement("span");
      name.className = "q-name";
      name.textContent = item.name;
      const st = document.createElement("span");
      st.className = "q-status" + (item.status === "done" ? " is-done" : "");
      st.textContent = item.status === "done" ? "✓" : item.status.toUpperCase();
      li.append(name, st);
      list.appendChild(li);
    }

    const sel = getSelected();
    const isPdf = Boolean(sel && sel.ext === "pdf");
    $("pageRangeGroup").classList.toggle("is-hidden", !isPdf);
    $("previewBtn").classList.toggle("is-hidden", !isPdf);
    $("convertBtn").disabled = state.converting || !hasFiles;
    $("previewBtn").disabled = state.converting || !isPdf;
    $("stopBtn").classList.toggle("is-hidden", !state.converting);
    $("convertLabel").textContent = t(state.converting ? "controls.converting" : "controls.convert");
  }

  function renderPreview() {
    const sel = getSelected();
    $("previewTitle").textContent = sel ? sel.name : "—";
    const res = sel && sel.result;
    $("copyBtn").disabled = !res;
    $("downloadBtn").disabled = !res;
    $("revealBtn").disabled = !res;

    if (!res) {
      $("previewLang").classList.add("is-hidden");
      $("statsStrip").classList.add("is-hidden");
      $("previewPending").classList.remove("is-hidden");
      $("splitView").classList.add("is-hidden");
      $("singlePane").classList.add("is-hidden");
      return;
    }

    const lang = String((res.metadata && res.metadata.language) || "en").toUpperCase();
    $("previewLang").textContent = lang;
    $("previewLang").classList.remove("is-hidden");

    const st = res.stats || {};
    const pr = res.plugin_results || {};
    const pills = [
      `${res.duration_ms} ms`,
      st.ocr_pages ? `${st.ocr_pages} Vision p` : null,
      st.rotated_pages_fixed ? `${st.rotated_pages_fixed} rotated fixed` : null,
      st.headers_removed ? `${st.headers_removed} headers` : null,
      st.page_numbers_removed ? `${st.page_numbers_removed} page #` : null,
      st.hyphens_rejoined ? `${st.hyphens_rejoined} hyphens` : null,
      st.diacritics_fixed ? `${st.diacritics_fixed} ë/ç` : null,
      pr.kdp_validator ? (pr.kdp_validator.valid ? "Kindle-Ready ✓" : "EPUB Check ⚠") : null,
      pr.auto_cover ? "Cover ✓" : null,
      pr.smart_rename && pr.smart_rename.suggested_stem ? `→ ${res.output_filename}` : null,
      pr.mlx_ocr && Array.isArray(pr.mlx_ocr.flagged_pages) && pr.mlx_ocr.flagged_pages.length ? `MLX: ${pr.mlx_ocr.flagged_pages.length} flagged` : null,
      pr.ollama_ai && pr.ollama_ai.blocks_repaired ? `Ollama: ${pr.ollama_ai.blocks_repaired} fixed` : null,
      pr.openai_gpt && pr.openai_gpt.blocks_repaired ? `GPT: ${pr.openai_gpt.blocks_repaired} fixed` : null,
      pr.anthropic_claude && pr.anthropic_claude.blocks_repaired ? `Claude: ${pr.anthropic_claude.blocks_repaired} fixed` : null,
      pr.google_gemini && pr.google_gemini.blocks_repaired ? `Gemini: ${pr.google_gemini.blocks_repaired} fixed` : null,
    ].filter(Boolean);
    $("statsStrip").textContent = pills.join("  ·  ");
    $("statsStrip").classList.toggle("is-hidden", pills.length === 0);

    $("previewPending").classList.add("is-hidden");
    if (state.view === "split") {
      $("beforePane").textContent = res.before_text || "";
      $("afterPane").textContent = res.after_text || "";
      $("splitView").classList.remove("is-hidden");
      $("singlePane").classList.add("is-hidden");
    } else {
      $("singlePane").textContent = state.view === "after" ? (res.after_text || "") : (res.before_text || "");
      $("splitView").classList.add("is-hidden");
      $("singlePane").classList.remove("is-hidden");
    }
  }

  function savePluginConfigs() {
    try { localStorage.setItem("textuai.v3.pluginConfigs", JSON.stringify(state.pluginConfigs)); } catch (_) {}
  }

  function renderModules() {
    const list = $("modulesList");
    if (!list) return;
    list.innerHTML = "";
    for (const m of state.modules) {
      const card = document.createElement("div");
      card.className = "module-card";
      const top = document.createElement("div");
      top.className = "module-top";
      const nm = document.createElement("span");
      nm.className = "module-name";
      nm.textContent = m.name;
      const isEnabled = state.enabledPlugins.has(m.id);
      if (m.installed) {
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = isEnabled;
        chk.style.accentColor = "var(--accent)";
        chk.onchange = () => {
          if (chk.checked) state.enabledPlugins.add(m.id);
          else state.enabledPlugins.delete(m.id);
          try { localStorage.setItem("textuai.v3.plugins", JSON.stringify(Array.from(state.enabledPlugins))); } catch (_) {}
          renderModules();
        };
        top.append(nm, chk);
      } else {
        const tag = document.createElement("span");
        tag.className = "module-tag";
        tag.textContent = t("modules.phase", { p: m.phase || 3 });
        top.append(nm, tag);
      }
      const desc = document.createElement("p");
      desc.className = "module-desc";
      desc.textContent = state.lang === "sq" ? (m.desc_sq || m.desc_en) : m.desc_en;
      card.append(top, desc);

      const showCfg = isEnabled && (m.requires_api_key || m.id === "ollama_ai");
      if (showCfg) {
        const cfg = state.pluginConfigs[m.id] || {};
        const wrap = document.createElement("div");
        wrap.className = "module-cfg";
        if (m.requires_api_key) {
          const row = document.createElement("div");
          row.className = "module-cfg-row";
          const lbl = document.createElement("label");
          lbl.className = "module-cfg-label";
          lbl.textContent = t("modules.apiKey");
          const inp = document.createElement("input");
          inp.type = "password";
          inp.className = "module-cfg-input";
          inp.placeholder = m.key_placeholder || "API key";
          inp.value = cfg.api_key || "";
          inp.autocomplete = "off";
          inp.oninput = () => {
            state.pluginConfigs[m.id] = { ...(state.pluginConfigs[m.id] || {}), api_key: inp.value.trim() };
            savePluginConfigs();
          };
          row.append(lbl, inp);
          wrap.append(row);
        }
        const mRow = document.createElement("div");
        mRow.className = "module-cfg-row";
        const mLbl = document.createElement("label");
        mLbl.className = "module-cfg-label";
        mLbl.textContent = t("modules.model");
        const mInp = document.createElement("input");
        mInp.type = "text";
        mInp.className = "module-cfg-input";
        mInp.placeholder = m.model_placeholder || m.default_model || "";
        mInp.value = cfg.model || "";
        mInp.oninput = () => {
          state.pluginConfigs[m.id] = { ...(state.pluginConfigs[m.id] || {}), model: mInp.value.trim() };
          savePluginConfigs();
        };
        mRow.append(mLbl, mInp);
        wrap.append(mRow);
        card.append(wrap);
      }
      list.appendChild(card);
    }
  }

  function renderAll() {
    renderQueue();
    renderPreview();
  }

  function stopPolling() {
    if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
  }

  async function runConvert(maxPages = 0) {
    if (state.converting || state.queue.length === 0) return;
    const targets = maxPages > 0 ? [getSelected()].filter(Boolean) : state.queue.slice();
    if (!targets.length) return;

    state.converting = true;
    renderQueue();
    $("progressWrap").classList.remove("is-hidden");

    for (const item of targets) {
      if (!state.converting) break;
      item.status = "working";
      state.selectedId = item.id;
      renderQueue();

      const rid = `${Date.now().toString(36)}_${item.id}`;
      state.runId = rid;
      state.controller = new AbortController();

      stopPolling();
      state.pollTimer = setInterval(async () => {
        try {
          const r = await fetch(`/api/progress/${encodeURIComponent(rid)}`);
          if (!r.ok) return;
          const p = await r.json();
          const pct = Math.round(Number(p.percent) || 0);
          $("progressText").textContent = `${item.name} · ${p.current_page || 0}/${p.total_pages || "?"}`;
          $("progressPct").textContent = `${pct}%`;
          $("progressFill").style.width = `${Math.max(4, pct)}%`;
        } catch (_) {}
      }, 300);

      const fd = new FormData();
      fd.append("file", item.file, item.name);
      fd.append("output_format", state.format);
      fd.append("clean_book_text", String($("toggleClean").checked));
      fd.append("albanian_fix", String($("toggleClean").checked));
      fd.append("ocr_enabled", String($("toggleOcr").checked));
      fd.append("preserve_structure", "true");
      fd.append("page_range", $("pageRangeInput").value.trim());
      fd.append("max_pages", String(maxPages));
      fd.append("run_id", rid);
      fd.append("enabled_plugins", JSON.stringify(Array.from(state.enabledPlugins)));
      const activeCfgs = {};
      for (const pid of state.enabledPlugins) {
        if (state.pluginConfigs[pid]) activeCfgs[pid] = state.pluginConfigs[pid];
      }
      fd.append("plugin_configs", JSON.stringify(activeCfgs));

      try {
        const res = await fetch("/api/convert", { method: "POST", body: fd, signal: state.controller.signal });
        if (!res.ok) throw new Error(await res.text());
        item.result = await res.json();
        item.status = "done";
      } catch (err) {
        item.status = err.name === "AbortError" ? "queued" : "error";
      } finally {
        stopPolling();
      }
      renderAll();
    }

    state.converting = false;
    state.runId = null;
    state.controller = null;
    $("progressWrap").classList.add("is-hidden");
    renderAll();
  }

  function bindEvents() {
    if (window.webkit && window.webkit.messageHandlers) document.body.classList.add("is-native");
    const topbar = $("topbar");
    const interactive = "button, a, input, select, .seg-pill";
    topbar.addEventListener("mousedown", (e) => {
      if (e.button === 0 && !e.target.closest(interactive) && window.webkit?.messageHandlers?.windowDrag) {
        e.preventDefault();
        window.webkit.messageHandlers.windowDrag.postMessage("drag");
      }
    });
    topbar.addEventListener("dblclick", (e) => {
      if (!e.target.closest(interactive) && window.webkit?.messageHandlers?.windowZoom) {
        e.preventDefault();
        window.webkit.messageHandlers.windowZoom.postMessage("zoom");
      }
    });

    document.querySelectorAll("[data-lang]").forEach((b) => {
      b.onclick = () => { state.lang = b.getAttribute("data-lang"); applyI18n(); };
    });
    $("themeBtn").onclick = () => {
      state.theme = state.theme === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", state.theme);
    };

    const toggleDrawer = (open) => {
      $("modulesBackdrop").classList.toggle("is-hidden", !open);
      $("modulesDrawer").classList.toggle("is-hidden", !open);
    };
    $("modulesBtn").onclick = () => toggleDrawer(true);
    $("closeModulesBtn").onclick = () => toggleDrawer(false);
    $("modulesBackdrop").onclick = () => toggleDrawer(false);

    const openPicker = () => $("fileInput").click();
    $("chooseBtn").onclick = openPicker;
    $("addMoreBtn").onclick = openPicker;
    $("clearBtn").onclick = () => { state.queue = []; state.selectedId = null; renderAll(); };
    $("fileInput").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };

    const dz = $("emptyDropzone");
    ["dragenter", "dragover"].forEach((ev) => {
      document.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("is-drag"); });
    });
    ["dragleave", "drop"].forEach((ev) => {
      document.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("is-drag"); });
    });
    document.addEventListener("drop", (e) => { if (e.dataTransfer?.files?.length) addFiles(e.dataTransfer.files); });

    document.querySelectorAll("[data-fmt]").forEach((b) => {
      b.onclick = () => {
        state.format = b.getAttribute("data-fmt");
        document.querySelectorAll("[data-fmt]").forEach((x) => x.classList.toggle("is-active", x === b));
      };
    });
    document.querySelectorAll("[data-view]").forEach((b) => {
      b.onclick = () => {
        state.view = b.getAttribute("data-view");
        document.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("is-active", x === b));
        renderPreview();
      };
    });

    $("convertBtn").onclick = () => runConvert(0);
    $("previewBtn").onclick = () => runConvert(3);
    $("stopBtn").onclick = () => {
      state.converting = false;
      stopPolling();
      if (state.runId) fetch(`/api/cancel/${encodeURIComponent(state.runId)}`, { method: "POST" }).catch(() => {});
      if (state.controller) state.controller.abort();
      $("progressWrap").classList.add("is-hidden");
      renderAll();
    };

    $("copyBtn").onclick = async () => {
      const sel = getSelected();
      if (!sel?.result) return;
      await navigator.clipboard.writeText(sel.result.after_text || "");
      $("copyBtn").textContent = t("preview.copied");
      setTimeout(() => { $("copyBtn").textContent = t("preview.copy"); }, 1200);
    };
    $("downloadBtn").onclick = () => {
      const sel = getSelected();
      if (sel?.result?.job_id) window.location.href = `/api/download/${encodeURIComponent(sel.result.job_id)}`;
    };
    $("revealBtn").onclick = () => {
      const sel = getSelected();
      if (sel?.result?.job_id) fetch(`/api/reveal/${encodeURIComponent(sel.result.job_id)}`, { method: "POST" }).catch(() => {});
    };

    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "o") { e.preventDefault(); openPicker(); }
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") { e.preventDefault(); runConvert(0); }
    });
  }

  async function init() {
    try {
      const saved = JSON.parse(localStorage.getItem("textuai.v3.plugins") || "[]");
      if (Array.isArray(saved)) saved.forEach((id) => state.enabledPlugins.add(String(id)));
      const savedCfgs = JSON.parse(localStorage.getItem("textuai.v3.pluginConfigs") || "{}");
      if (savedCfgs && typeof savedCfgs === "object") state.pluginConfigs = savedCfgs;
    } catch (_) {}
    bindEvents();
    applyI18n();
    try {
      const r = await fetch("/api/health");
      if (r.ok) {
        const d = await r.json();
        state.modules = Array.isArray(d.modules) ? d.modules : [];
        renderModules();
      }
    } catch (_) {}
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
