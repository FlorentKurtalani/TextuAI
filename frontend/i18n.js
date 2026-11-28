/* ==========================================================================
   TextuAI — Instant Bilingual i18n (English & Natural Albanian ë/ç)
   ========================================================================== */

(function () {
  "use strict";

  const STORAGE_KEY = "textuai.lang";

  const DICTIONARY = {
    en: {
      "theme.toggle": "Switch between Dark and Light mode",
      "status.mlxReady": "MLX Ready",
      "status.visionOnly": "Vision Only",
      "status.downloading": "Downloading {pct}%",
      "status.offline": "Connecting…",
      "status.cognitiveChecking": "Checking…",
      "status.cognitiveOllamaReady": "Ollama {model} · Ready",
      "status.cognitiveMlxReady": "MLX + Vision · Ready",
      "status.cognitiveVisionReady": "Vision + Rules · Ready",
      "status.cognitiveOffline": "Local Engine · Offline",

      "empty.title": "Drop documents, scans, or ebooks",
      "empty.subtitle": "Remove headers, page numbers, and fixed margins. Convert locally on Apple Silicon.",
      "empty.chooseFiles": "Choose Files",

      "drag.overlay": "Drop files to add to queue",

      "queue.title": "Files",
      "queue.add": "Add",
      "queue.addTooltip": "Add files (⌘O)",
      "queue.clear": "Clear",
      "queue.remove": "Remove file",
      "queue.rename": "Rename output file",
      "queue.renamePlaceholder": "Custom output name…",
      "queue.reveal": "Reveal in Finder",
      "queue.status.queued": "Queued",
      "queue.status.converting": "Converting…",
      "queue.status.done": "Done",
      "queue.status.previewDone": "Preview 1–3",
      "queue.status.error": "Error",

      "estimator.file.one": "{n} file",
      "estimator.file.other": "{n} files",
      "estimator.page.one": "{n} page",
      "estimator.page.other": "{n} pages",
      "estimator.breakdown": "{files} · {pages} ({digital} digital, {scanned} scanned)",
      "estimator.estTime": "Est. ~{time}",
      "estimator.estimating": "Estimating…",
      "estimator.ramFree": "{gb} GB RAM free",
      "estimator.ready": "Ready",
      "estimator.lowMemory": "Low Memory",

      "controls.outputFormat": "Output Format",
      "controls.pipelineMode": "Engine Mode",
      "controls.modeFast": "Fast (Vision)",
      "controls.modeCognitive": "Cognitive AI (99.9%)",
      "controls.figures": "Figures",
      "controls.figuresAppendix": "B&W Appendix",
      "controls.figuresInline": "Inline B&W",
      "controls.figureModeTooltip": "Place extracted figures & diagrams in a clean B&W Appendix with links, or inline in the text",
      "controls.pages": "Pages",
      "controls.pagesPlaceholder": "e.g. 5–312",
      "controls.pagesTooltip": "Optional PDF page range (e.g. 5-312 or 1-3, 10-20). Leave blank for all pages.",
      "controls.cleanBook": "Clean Book Text",
      "controls.cleanBookHint": "Headers, page numbers, margins & footnotes",
      "controls.albanianFix": "Albanian Diacritic Fix",
      "controls.albanianFixTooltip": "Restore missing Albanian ë and ç diacritics safely using high-confidence word lists",
      "controls.pass2Polish": "Pass 2 Polish (MLX)",
      "controls.aiOcr": "AI OCR (MLX)",
      "controls.aiOcrHint": "Scans, images & hybrid PDFs",
      "controls.deepAi": "Deep AI (MLX)",
      "controls.instantVision": "Instant (Vision)",
      "controls.ocrProofread": "OCR Proofread",
      "controls.ocrProofreadTooltip": "Fixes obvious OCR letter confusions while strictly preserving original wording",
      "controls.preserveStructure": "Preserve Structure",
      "controls.preserveStructureHint": "Headings, screenplay cues & lists",
      "controls.autoCover": "Auto Cover",
      "controls.autoCoverHint": "EPUB & PDF",
      "controls.coverMissing": "Missing",
      "controls.coverAlways": "Always",
      "controls.coverObsidian": "Obsidian",
      "controls.coverPorcelain": "Porcelain",
      "controls.smartRename": "Smart Rename",
      "controls.renameOff": "Original",
      "controls.renameKindle": "Kindle",
      "controls.renameCustom": "Custom",
      "controls.convert": "Convert",
      "controls.convertBatch": "Convert ({n} files)",
      "controls.converting": "Converting…",
      "controls.stop": "Stop",
      "controls.stopTooltip": "Stop active conversion",
      "controls.previewPages": "Preview 1–3",
      "controls.previewPagesTooltip": "Convert pages 1–3 of selected PDF for a quick check",

      "progress.book": "Book {index} / {total}",
      "progress.page": "Page {current} / {total}",
      "progress.starting": "Starting…",
      "progress.cleaning": "Cleaning…",
      "progress.exporting": "Exporting…",
      "progress.avgPerPage": "Avg {sec}s/p",
      "progress.eta": "ETA {time}",
      "progress.cancelling": "Stopping…",

      "preview.splitDiff": "Split Diff",
      "preview.after": "After",
      "preview.before": "Before",
      "preview.aiAudit": "AI Audit",
      "preview.copy": "Copy",
      "preview.copied": "Copied",
      "preview.copyTooltip": "Copy converted text",
      "preview.download": "Download",
      "preview.downloadTooltip": "Download output (⌘S)",
      "preview.reveal": "Reveal in Finder",
      "preview.revealTooltip": "Show converted file in Finder",
      "preview.coverTooltip": "Click to preview cover",
      "preview.pendingPrompt": "Press Convert or ⌘↵ to process",
      "preview.processing": "Processing document…",
      "preview.errorTitle": "Conversion failed",
      "preview.noTextDetected": "No text detected in document",
      "preview.diffTruncated": "Showing first {shown} of {total} lines",
      "preview.showAll": "Show all",
      "preview.lines": "{n} lines",
      "preview.lang.sq": "SQ",
      "preview.lang.en": "EN",
      "preview.lang.bilingual": "SQ + EN",
      "preview.kindleReady": "Kindle-Ready ✓",
      "preview.kindleWarn": "EPUB Check ⚠",
      "preview.kindleChecksDefault": "Verified: mimetype · XHTML · TOC · footnotes · KDP CSS",
      "preview.kindleChecksPrefix": "Verified: {checks}",
      "preview.kindleErrorsPrefix": "Validation issues: {errors}",

      "audit.pipelineTitle": "4-Step Cognitive Pipeline",
      "audit.pipelineStepsDone": "{done}/{total} steps ✓",
      "audit.colophonTitle": "Book Profile & Colophon",
      "audit.field.title": "Title",
      "audit.field.subtitle": "Subtitle",
      "audit.field.author": "Author",
      "audit.field.translator": "Translator",
      "audit.field.editor": "Editor",
      "audit.field.lektor": "Lektor",
      "audit.field.publisher": "Publisher",
      "audit.field.year": "Year",
      "audit.field.series": "Series",
      "audit.field.description": "Description",
      "audit.pageBadge": "p. {n}",
      "audit.colophonEmpty": "No colophon fields detected on opening pages.",
      "audit.escalationTitle": "90/9/1 Escalation Summary",
      "audit.metric.pipeline": "Pipeline Mode",
      "audit.metric.llm": "Active LLM",
      "audit.metric.visionPages": "Vision Pages",
      "audit.metric.mlxRereads": "MLX Re-reads",
      "audit.metric.llmRepaired": "LLM Repaired",
      "audit.metric.glossary": "Protected Glossary",
      "audit.mlxPagesCrops": "{pages}p · {crops} crops",
      "audit.llmDeterministic": "deterministic",
      "audit.acceptedTitle": "Accepted OCR Corrections",
      "audit.acceptedEmpty": "No OCR corrections were needed for this document.",
      "audit.vetoTitle": "EditVeto — Blocked Rewrites",
      "audit.vetoSubtitle": "Guarantees zero hallucination while strictly preserving dialect, proper nouns, and author wording.",
      "audit.vetoBlockedCount": "{n} blocked",
      "audit.vetoZeroBadge": "0 blocked · Verified",
      "audit.vetoPreserved": "Preserved",
      "audit.vetoAttempted": "Blocked",
      "audit.vetoEmpty": "No unauthorized rewrites were attempted — original dialect and phrasing remain 100% intact.",
      "audit.structureTitle": "Structure, TOC & Figures",
      "audit.tocLinksVerified": "TOC links verified",
      "audit.figuresLinked": "Figures linked",
      "audit.tablesStructured": "Tables structured",
      "audit.tablesRasterized": "Tables rasterized",
      "audit.recoveredHeadings": "Recovered Headings",
      "audit.recoveredHeadingsEmpty": "No additional headings recovered.",
      "audit.advisoryNotes": "Advisory Notes",
      "audit.noAuditData": "Run conversion to inspect the Cognitive AI audit trail.",

      "metadata.btn": "Metadata",
      "metadata.btnTooltip": "Edit, strip, or regenerate book metadata",
      "metadata.title": "Title",
      "metadata.titlePlaceholder": "Book title",
      "metadata.author": "Author",
      "metadata.authorPlaceholder": "Author name",
      "metadata.authorSort": "Author Sort (file-as)",
      "metadata.authorSortPlaceholder": "Last, First",
      "metadata.language": "Language",
      "metadata.langAuto": "Auto",
      "metadata.langSq": "Albanian (sq)",
      "metadata.langEn": "English (en)",
      "metadata.langBilingual": "Bilingual (sq+en)",
      "metadata.publisher": "Publisher",
      "metadata.publisherPlaceholder": "Publisher name",
      "metadata.year": "Year",
      "metadata.yearPlaceholder": "YYYY",
      "metadata.series": "Series",
      "metadata.seriesPlaceholder": "Series name",
      "metadata.description": "Description",
      "metadata.descriptionPlaceholder": "Short book summary…",
      "metadata.stripAll": "Strip All",
      "metadata.aiRegenerate": "AI Regenerate",
      "metadata.applySave": "Apply / Save",
      "metadata.working": "Working…",

      "stats.headers.one": "Removed {n} running header",
      "stats.headers.other": "Removed {n} running headers",
      "stats.footers.one": "{n} footer",
      "stats.footers.other": "{n} footers",
      "stats.pageNumbers.one": "{n} page number",
      "stats.pageNumbers.other": "{n} page numbers",
      "stats.hyphens.one": "{n} hyphen split",
      "stats.hyphens.other": "{n} hyphen splits",
      "stats.paragraphs.one": "{n} paragraph repaired",
      "stats.paragraphs.other": "{n} paragraphs repaired",
      "stats.headings.one": "{n} heading",
      "stats.headings.other": "{n} headings",
      "stats.footnotes.one": "{n} footnote isolated",
      "stats.footnotes.other": "{n} footnotes isolated",
      "stats.crossPage.one": "{n} cross-page join",
      "stats.crossPage.other": "{n} cross-page joins",
      "stats.diacritics.one": "{n} diacritic fixed",
      "stats.diacritics.other": "{n} diacritics fixed",
      "stats.duplicateLines.one": "{n} duplicate line removed",
      "stats.duplicateLines.other": "{n} duplicate lines removed",
      "stats.ocrProofread.one": "{n} OCR proofread fix",
      "stats.ocrProofread.other": "{n} OCR proofread fixes",
      "stats.ocrPages.one": "{n} OCR page",
      "stats.ocrPages.other": "{n} OCR pages",
      "stats.ocrImages.one": "{n} embedded image",
      "stats.ocrImages.other": "{n} embedded images",
      "stats.ocrFallback.one": "{n} page fell back to Vision",
      "stats.ocrFallback.other": "{n} pages fell back to Vision",
      "stats.mlxPolished": "Pass 2 Polished",

      "models.title": "Local AI Models (MLX)",
      "models.subtitle": "On-device vision-language OCR for scanned documents & PDFs",
      "models.loading": "Loading local models…",
      "models.empty": "No MLX models configured.",
      "models.errorLoad": "Could not reach local backend.",
      "models.download": "Download",
      "models.downloading": "Downloading…",
      "models.useModel": "Use Model",
      "models.active": "Active",
      "models.retry": "Retry",
      "models.unifiedMemory": "{gb} GB Unified Memory",
      "models.visionReady": "Apple Vision Ready",
      "models.mlxUnavailable": "Vision Fallback Mode",
      "models.footnote": "100% local on Apple Silicon. Models are stored privately on your Mac.",
      "models.desc.glm4": "Fast 0.9B vision-language OCR tuned for books, multi-column layouts, and Albanian/English diacritics.",
      "models.desc.glm8": "Higher-precision 8-bit quantization for dense typography, footnotes, and archival scans.",
      "models.desc.paddle": "Alternative 0.9B document OCR engine optimized for complex tables and mixed script pages.",

      "updates.title": "Updates",
      "updates.checkBtn": "Check for Updates",
      "updates.checking": "Checking…",
      "updates.upToDate": "Up to date (v{version})",
      "updates.available": "v{version} available",
      "updates.downloadInstall": "Download & Update",
      "updates.installing": "Installing…",
      "updates.relaunching": "Updated — relaunching…",
      "updates.offline": "Unable to reach update server",
      "updates.installFailed": "Update failed",

      "guide.openTooltip": "Quick Guide",
      "guide.title": "Quick Guide",
      "guide.skip": "Skip",
      "guide.back": "Back",
      "guide.next": "Next",
      "guide.done": "Done",
      "guide.dontShowAgain": "Don't show this again",
      "guide.step1.title": "Drop & Clean",
      "guide.step1.desc": "Strip running headers, page numbers, fixed PDF margins, and isolate pop-up footnotes automatically.",
      "guide.step2.title": "Instant Vision vs. Deep AI MLX",
      "guide.step2.desc": "Use Apple Vision for sub-second scans, or Deep AI (MLX) for degraded archival pages and complex Albanian/English prose.",
      "guide.step3.title": "Kindle-Ready Books",
      "guide.step3.desc": "Enable Smart Rename (Author - Title), minimalist Braun covers, hierarchical H1–H3 Table of Contents, and clickable pop-up footnotes.",

      "toast.copied": "Copied to clipboard",
      "toast.revealed": "Revealed in Finder",
      "toast.revealFailed": "Could not open Finder",
      "toast.modelSelected": "Active MLX model updated",
      "toast.modelDownloaded": "Model ready for local OCR",
      "toast.modelError": "Model download failed",
      "toast.batchDone": "Converted {n} files",
      "toast.unsupported": "Some files were skipped (unsupported format)",
      "toast.stoppedNone": "Conversion stopped",
      "toast.stoppedSaved.one": "Conversion stopped — {n} completed book saved",
      "toast.stoppedSaved.other": "Conversion stopped — {n} completed books saved",
      "toast.previewReady": "Preview ready (pages 1–3)",
      "toast.metaStripped": "Metadata stripped",
      "toast.metaStrippedPending": "Metadata will be stripped on conversion",
      "toast.metaRegenerated": "Metadata regenerated",
      "toast.metaApplied": "Metadata applied & file updated",
      "toast.metaSaved": "Metadata saved for conversion",
      "toast.metaFailed": "Metadata update failed"
    },

    sq: {
      "theme.toggle": "Ndrysho midis pamjes së Errët dhe të Çelët",
      "status.mlxReady": "MLX Gati",
      "status.visionOnly": "Vetëm Vision",
      "status.downloading": "Duke shkarkuar {pct}%",
      "status.offline": "Duke u lidhur…",
      "status.cognitiveChecking": "Duke kontrolluar…",
      "status.cognitiveOllamaReady": "Ollama {model} · Gati",
      "status.cognitiveMlxReady": "MLX + Vision · Gati",
      "status.cognitiveVisionReady": "Vision + Rregulla · Gati",
      "status.cognitiveOffline": "Motori Lokal · Jashtë linje",

      "empty.title": "Lësho dokumente, skanime ose e-libra",
      "empty.subtitle": "Hiq titujt e faqeve, numrat dhe margjinat fikse. Konverto lokalisht në Apple Silicon.",
      "empty.chooseFiles": "Zgjidh Skedarë",

      "drag.overlay": "Lësho skedarët për t'i shtuar në radhë",

      "queue.title": "Skedarët",
      "queue.add": "Shto",
      "queue.addTooltip": "Shto skedarë (⌘O)",
      "queue.clear": "Pastro",
      "queue.remove": "Hiq skedarin",
      "queue.rename": "Riemërto skedarin e daljes",
      "queue.renamePlaceholder": "Emër i personalizuar…",
      "queue.reveal": "Shfaq në Finder",
      "queue.status.queued": "Në radhë",
      "queue.status.converting": "Duke konvertuar…",
      "queue.status.done": "Gati",
      "queue.status.previewDone": "Parapamje 1–3",
      "queue.status.error": "Gabim",

      "estimator.file.one": "{n} skedar",
      "estimator.file.other": "{n} skedarë",
      "estimator.page.one": "{n} faqe",
      "estimator.page.other": "{n} faqe",
      "estimator.breakdown": "{files} · {pages} ({digital} digjitale, {scanned} të skanuara)",
      "estimator.estTime": "Koha ~{time}",
      "estimator.estimating": "Duke llogaritur…",
      "estimator.ramFree": "{gb} GB RAM e lirë",
      "estimator.ready": "Gati",
      "estimator.lowMemory": "Memorie e ulët",

      "controls.outputFormat": "Formati i Daljes",
      "controls.pipelineMode": "Modaliteti i Motorit",
      "controls.modeFast": "I Shpejtë (Vision)",
      "controls.modeCognitive": "AI Kognitiv (99.9%)",
      "controls.figures": "Ilustrimet",
      "controls.figuresAppendix": "Shtojcë B&W",
      "controls.figuresInline": "Në tekst B&W",
      "controls.figureModeTooltip": "Vendos ilustrimet dhe diagramet e nxjerra në një Shtojcë B&W me lidhje, ose drejtpërdrejt në tekst",
      "controls.pages": "Faqet",
      "controls.pagesPlaceholder": "p.sh. 5–312",
      "controls.pagesTooltip": "Diapazon opsional i faqeve PDF (p.sh. 5-312 ose 1-3, 10-20). Lëre bosh për të gjitha faqet.",
      "controls.cleanBook": "Pastro Tekstin e Librit",
      "controls.cleanBookHint": "Titujt, numrat, margjinat dhe fusnotat",
      "controls.albanianFix": "Rregullim Diakritikësh SQ",
      "controls.albanianFixTooltip": "Rikthen saktë shkronjat shqipe ë dhe ç me fjalor të sigurisë së lartë",
      "controls.pass2Polish": "Lëmim Pass 2 (MLX)",
      "controls.aiOcr": "AI OCR (MLX)",
      "controls.aiOcrHint": "Skanime, imazhe dhe PDF hibride",
      "controls.deepAi": "AI i Thellë (MLX)",
      "controls.instantVision": "I Menjëhershëm (Vision)",
      "controls.ocrProofread": "Korrigjim OCR",
      "controls.ocrProofreadTooltip": "Rregullon gabimet e dukshme të shkronjave nga OCR duke ruajtur saktë formulimin origjinal",
      "controls.preserveStructure": "Ruaj Strukturën",
      "controls.preserveStructureHint": "Titujt, skenarët dhe listat",
      "controls.autoCover": "Kopertinë Minimale",
      "controls.autoCoverHint": "EPUB & PDF",
      "controls.coverMissing": "Kur mungon",
      "controls.coverAlways": "Gjithmonë",
      "controls.coverObsidian": "Obsidian",
      "controls.coverPorcelain": "Porcelan",
      "controls.smartRename": "Riemërtim i Zgjuar",
      "controls.renameOff": "Origjinal",
      "controls.renameKindle": "Kindle",
      "controls.renameCustom": "Personalizuar",
      "controls.convert": "Konverto",
      "controls.convertBatch": "Konverto ({n} skedarë)",
      "controls.converting": "Duke konvertuar…",
      "controls.stop": "Ndalo",
      "controls.stopTooltip": "Ndalo konvertimin aktiv",
      "controls.previewPages": "Parapamje 1–3",
      "controls.previewPagesTooltip": "Konverto faqet 1–3 të PDF-së së zgjedhur për kontroll të shpejtë",

      "progress.book": "Libri {index} / {total}",
      "progress.page": "Faqja {current} / {total}",
      "progress.starting": "Duke filluar…",
      "progress.cleaning": "Duke pastruar…",
      "progress.exporting": "Duke eksportuar…",
      "progress.avgPerPage": "Mes. {sec}s/f",
      "progress.eta": "Mbeten {time}",
      "progress.cancelling": "Duke ndalur…",

      "preview.splitDiff": "Krahasim",
      "preview.after": "Pas",
      "preview.before": "Para",
      "preview.aiAudit": "Auditim AI",
      "preview.copy": "Kopjo",
      "preview.copied": "U kopjua",
      "preview.copyTooltip": "Kopjo tekstin e konvertuar",
      "preview.download": "Shkarko",
      "preview.downloadTooltip": "Shkarko skedarin (⌘S)",
      "preview.reveal": "Shfaq në Finder",
      "preview.revealTooltip": "Hap skedarin e konvertuar në Finder",
      "preview.coverTooltip": "Kliko për të parë kopertinën",
      "preview.pendingPrompt": "Shtyp Konverto ose ⌘↵ për të përpunuar",
      "preview.processing": "Duke përpunuar dokumentin…",
      "preview.errorTitle": "Konvertimi dështoi",
      "preview.noTextDetected": "Nuk u zbulua tekst në dokument",
      "preview.diffTruncated": "Po shfaqen {shown} rreshtat e parë nga {total}",
      "preview.showAll": "Shfaq të gjitha",
      "preview.lines": "{n} rreshta",
      "preview.lang.sq": "SQ",
      "preview.lang.en": "EN",
      "preview.lang.bilingual": "SQ + EN",
      "preview.kindleReady": "Gati për Kindle ✓",
      "preview.kindleWarn": "Kontroll EPUB ⚠",
      "preview.kindleChecksDefault": "Verifikuar: mimetype · XHTML · TOC · fusnotat · KDP CSS",
      "preview.kindleChecksPrefix": "Verifikuar: {checks}",
      "preview.kindleErrorsPrefix": "Probleme validimi: {errors}",

      "audit.pipelineTitle": "Zinxhiri Kognitiv me 4 Hapa",
      "audit.pipelineStepsDone": "{done}/{total} hapa ✓",
      "audit.colophonTitle": "Profili i Librit & Kolofoni",
      "audit.field.title": "Titulli",
      "audit.field.subtitle": "Nëntitulli",
      "audit.field.author": "Autori",
      "audit.field.translator": "Përkthyesi",
      "audit.field.editor": "Redaktori",
      "audit.field.lektor": "Lektori",
      "audit.field.publisher": "Botuesi",
      "audit.field.year": "Viti",
      "audit.field.series": "Kolana / Seria",
      "audit.field.description": "Përshkrimi",
      "audit.pageBadge": "f. {n}",
      "audit.colophonEmpty": "Nuk u zbuluan fusha kolofoni në faqet hyrëse.",
      "audit.escalationTitle": "Përmbledhja e Shkallëzimit 90/9/1",
      "audit.metric.pipeline": "Modaliteti",
      "audit.metric.llm": "LLM Aktiv",
      "audit.metric.visionPages": "Faqe Vision",
      "audit.metric.mlxRereads": "Rilexim MLX",
      "audit.metric.llmRepaired": "Riparuara LLM",
      "audit.metric.glossary": "Fjalor i Mbrojtur",
      "audit.mlxPagesCrops": "{pages}f · {crops} prerje",
      "audit.llmDeterministic": "deterministik",
      "audit.acceptedTitle": "Korrigjime të Pranuara OCR",
      "audit.acceptedEmpty": "Nuk u nevojitën korrigjime OCR për këtë dokument.",
      "audit.vetoTitle": "EditVeto — Rishkrime të Bllokuara",
      "audit.vetoSubtitle": "Garanton zero halucinacione duke ruajtur rreptësisht dialektin, emrat e përveçëm dhe formulimin e autorit.",
      "audit.vetoBlockedCount": "{n} të bllokuara",
      "audit.vetoZeroBadge": "0 të bllokuara · Verifikuar",
      "audit.vetoPreserved": "Ruajtur",
      "audit.vetoAttempted": "Bllokuar",
      "audit.vetoEmpty": "Nuk u tentua asnjë rishkrim i paautorizuar — dialekti dhe formulimi origjinal mbeten 100% të paprekura.",
      "audit.structureTitle": "Struktura, Përmbajtja & Ilustrimet",
      "audit.tocLinksVerified": "Lidhje TOC të verifikuara",
      "audit.figuresLinked": "Ilustrime të lidhura",
      "audit.tablesStructured": "Tabela të strukturuara",
      "audit.tablesRasterized": "Tabela të rasterizuara",
      "audit.recoveredHeadings": "Tituj të Rikuperuar",
      "audit.recoveredHeadingsEmpty": "Nuk u rikuperuan tituj shtesë.",
      "audit.advisoryNotes": "Shënime Këshilluese",
      "audit.noAuditData": "Nis konvertimin për të inspektuar raportin e auditimit AI.",

      "metadata.btn": "Metadatat",
      "metadata.btnTooltip": "Ndrysho, pastro ose rigjenero metadatat e librit",
      "metadata.title": "Titulli",
      "metadata.titlePlaceholder": "Titulli i librit",
      "metadata.author": "Autori",
      "metadata.authorPlaceholder": "Emri i autorit",
      "metadata.authorSort": "Renditja e Autorit",
      "metadata.authorSortPlaceholder": "Mbiemri, Emri",
      "metadata.language": "Gjuha",
      "metadata.langAuto": "Automatik",
      "metadata.langSq": "Shqip (sq)",
      "metadata.langEn": "Anglisht (en)",
      "metadata.langBilingual": "Dygjuhësh (sq+en)",
      "metadata.publisher": "Botuesi",
      "metadata.publisherPlaceholder": "Shtëpia botuese",
      "metadata.year": "Viti",
      "metadata.yearPlaceholder": "VVVV",
      "metadata.series": "Seria",
      "metadata.seriesPlaceholder": "Emri i serisë",
      "metadata.description": "Përshkrimi",
      "metadata.descriptionPlaceholder": "Përshkrim i shkurtër i librit…",
      "metadata.stripAll": "Pastro të Gjitha",
      "metadata.aiRegenerate": "Rigjenero me AI",
      "metadata.applySave": "Apliko / Ruaj",
      "metadata.working": "Duke punuar…",

      "stats.headers.one": "U hoq {n} titull faqeje",
      "stats.headers.other": "U hoqën {n} tituj faqesh",
      "stats.footers.one": "{n} fundfaqe",
      "stats.footers.other": "{n} fundfaqe",
      "stats.pageNumbers.one": "{n} numër faqeje",
      "stats.pageNumbers.other": "{n} numra faqesh",
      "stats.hyphens.one": "{n} ndarje me vizë",
      "stats.hyphens.other": "{n} ndarje me vizë",
      "stats.paragraphs.one": "{n} paragraf i rregulluar",
      "stats.paragraphs.other": "{n} paragrafë të rregulluar",
      "stats.headings.one": "{n} titull",
      "stats.headings.other": "{n} tituj",
      "stats.footnotes.one": "{n} fusnotë e izoluar",
      "stats.footnotes.other": "{n} fusnota të izoluara",
      "stats.crossPage.one": "{n} bashkim mes faqesh",
      "stats.crossPage.other": "{n} bashkime mes faqesh",
      "stats.diacritics.one": "{n} diakritik i rregulluar",
      "stats.diacritics.other": "{n} diakritikë të rregulluar",
      "stats.duplicateLines.one": "{n} rresht i dyfishtë i hequr",
      "stats.duplicateLines.other": "{n} rreshta të dyfishtë të hequr",
      "stats.ocrProofread.one": "{n} korrigjim OCR",
      "stats.ocrProofread.other": "{n} korrigjime OCR",
      "stats.ocrPages.one": "{n} faqe me OCR",
      "stats.ocrPages.other": "{n} faqe me OCR",
      "stats.ocrImages.one": "{n} imazh i integruar",
      "stats.ocrImages.other": "{n} imazhe të integruara",
      "stats.ocrFallback.one": "{n} faqe kaloi te Vision",
      "stats.ocrFallback.other": "{n} faqe kaluan te Vision",
      "stats.mlxPolished": "Lëmuar me Pass 2",

      "models.title": "Modelet Lokale AI (MLX)",
      "models.subtitle": "OCR lokal me vizion për dokumente të skanuara dhe PDF",
      "models.loading": "Duke ngarkuar modelet lokale…",
      "models.empty": "Nuk u gjet asnjë model MLX.",
      "models.errorLoad": "Nuk mund të lidhet me serverin lokal.",
      "models.download": "Shkarko",
      "models.downloading": "Duke shkarkuar…",
      "models.useModel": "Përdor Modelin",
      "models.active": "Aktiv",
      "models.retry": "Provo sërish",
      "models.unifiedMemory": "{gb} GB Memorie e Unifikuar",
      "models.visionReady": "Apple Vision Gati",
      "models.mlxUnavailable": "Modaliteti Vision",
      "models.footnote": "100% lokal në Apple Silicon. Modelet ruhen privatisht në Mac-un tënd.",
      "models.desc.glm4": "Model i shpejtë 0.9B OCR për libra, faqe me kolona dhe ruan saktë shkronjat ë/ç.",
      "models.desc.glm8": "Saktësi më e lartë 8-bit për tipografi të dendur, shënime dhe skanime arkivore.",
      "models.desc.paddle": "Motor alternativ 0.9B OCR i optimizuar për tabela komplekse dhe dokumente të përziera.",

      "updates.title": "Përditësime",
      "updates.checkBtn": "Kontrollo për Përditësime",
      "updates.checking": "Duke kontrolluar…",
      "updates.upToDate": "I përditësuar (v{version})",
      "updates.available": "v{version} i disponueshëm",
      "updates.downloadInstall": "Shkarko & Përditëso",
      "updates.installing": "Duke instaluar…",
      "updates.relaunching": "U përditësua — duke u rihapur…",
      "updates.offline": "Nuk mund të lidhet me serverin e përditësimeve",
      "updates.installFailed": "Përditësimi dështoi",

      "guide.openTooltip": "Udhëzues i Shpejtë",
      "guide.title": "Udhëzues i Shpejtë",
      "guide.skip": "Anashkalo",
      "guide.back": "Prapa",
      "guide.next": "Vazhdo",
      "guide.done": "Fillo",
      "guide.dontShowAgain": "Mos e shfaq më",
      "guide.step1.title": "Lësho & Pastro",
      "guide.step1.desc": "Hiq automatikisht titujt përsëritës, numrat e faqeve, margjinat fikse PDF dhe izolo fusnotat interaktive.",
      "guide.step2.title": "Vision i Menjëhershëm vs. AI i Thellë MLX",
      "guide.step2.desc": "Përdor Apple Vision për skanime nën një sekondë, ose AI të Thellë (MLX) për faqe arkivore të degraduara dhe prozë komplekse shqip/anglisht.",
      "guide.step3.title": "Libra Gati për Kindle",
      "guide.step3.desc": "Aktivizo Riemërtimin e Zgjuar (Autori - Titulli), kopertina minimale Braun, Përmbajtje hierarkike H1–H3 dhe fusnota të klikueshme.",

      "toast.copied": "U kopjua në kujtesë",
      "toast.revealed": "U hap në Finder",
      "toast.revealFailed": "Nuk mund të hapet Finder",
      "toast.modelSelected": "Modeli aktiv MLX u ndryshua",
      "toast.modelDownloaded": "Modeli është gati për OCR lokal",
      "toast.modelError": "Shkarkimi i modelit dështoi",
      "toast.batchDone": "U konvertuan {n} skedarë",
      "toast.unsupported": "Disa skedarë u anashkaluan (format i pambështetur)",
      "toast.stoppedNone": "Konvertimi u ndal",
      "toast.stoppedSaved.one": "Konvertimi u ndal — u ruajt {n} libër i përfunduar",
      "toast.stoppedSaved.other": "Konvertimi u ndal — u ruajtën {n} libra të përfunduar",
      "toast.previewReady": "Parapamja gati (faqet 1–3)",
      "toast.metaStripped": "Metadatat u pastruan",
      "toast.metaStrippedPending": "Metadatat do të pastrohen gjatë konvertimit",
      "toast.metaRegenerated": "Metadatat u rigjeneruan",
      "toast.metaApplied": "Metadatat u aplikuan dhe skedari u përditësua",
      "toast.metaSaved": "Metadatat u ruajtën për konvertim",
      "toast.metaFailed": "Përditësimi i metadatave dështoi"
    }
  };

  let currentLang = "en";
  const listeners = new Set();

  function loadInitialLang() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved === "sq" || saved === "en") {
        return saved;
      }
    } catch (_) {
      // Ignore storage access errors in private contexts
    }
    const nav = (navigator.language || "en").toLowerCase();
    return nav.startsWith("sq") ? "sq" : "en";
  }

  function t(key, vars) {
    const table = DICTIONARY[currentLang] || DICTIONARY.en;
    let template = Object.prototype.hasOwnProperty.call(table, key)
      ? table[key]
      : (DICTIONARY.en[key] || key);
    if (vars && typeof vars === "object") {
      Object.keys(vars).forEach((k) => {
        template = template.replaceAll(`{${k}}`, String(vars[k]));
      });
    }
    return template;
  }

  function tPlural(baseKey, count) {
    const key = count === 1 ? `${baseKey}.one` : `${baseKey}.other`;
    return t(key, { n: count });
  }

  function applyDomTranslations(root) {
    const scope = root || document;
    scope.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key) {
        el.textContent = t(key);
      }
    });
    scope.querySelectorAll("[data-i18n-title]").forEach((el) => {
      const key = el.getAttribute("data-i18n-title");
      if (key) {
        el.setAttribute("title", t(key));
      }
    });
    scope.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const key = el.getAttribute("data-i18n-placeholder");
      if (key) {
        el.setAttribute("placeholder", t(key));
      }
    });
    document.documentElement.lang = currentLang;
  }

  function setLang(lang) {
    const next = lang === "sq" ? "sq" : "en";
    currentLang = next;
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch (_) {
      // Ignore storage errors
    }
    applyDomTranslations(document);
    listeners.forEach((fn) => {
      try {
        fn(next);
      } catch (_) {
        // Isolate subscriber errors
      }
    });
  }

  function getLang() {
    return currentLang;
  }

  function onChange(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  currentLang = loadInitialLang();

  window.TextuI18n = {
    t,
    tPlural,
    setLang,
    getLang,
    applyDomTranslations,
    onChange
  };
})();
