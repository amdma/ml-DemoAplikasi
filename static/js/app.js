/* ML Playground - frontend (vanilla JS). Semua angka berasal dari API; tidak ada data dummy. */
(() => {
  "use strict";

  const CFG = window.APP_CONFIG;
  const state = {
    datasets: [],
    activeId: null,
    previews: {},
    results: {},       // "dataset:algorithm" -> hasil training
    comparisons: {},   // dataset -> perbandingan terakhir (null jika belum ada)
    settings: {},      // pengaturan training per dataset
    algo: {},          // dataset -> algoritma terpilih
  };

  const $ = (selector) => document.querySelector(selector);

  function el(tag, props = {}, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key.startsWith("aria-") && typeof value === "boolean") {
        node.setAttribute(key, String(value));
        continue;
      }
      if (value === false || value == null) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const kid of kids.flat()) {
      if (kid == null || kid === false) continue;
      node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return node;
  }

  // Seperti replaceChildren, tetapi mengabaikan null/false agar tidak tampil sebagai teks "null".
  function setChildren(node, ...kids) {
    node.replaceChildren(...kids.flat().filter((kid) => kid != null && kid !== false));
  }

  const fmt = (value, digits = 4) =>
    value == null ? "—" : Number(value).toLocaleString("en-US", { maximumFractionDigits: digits });
  const withUnit = (text, unit) => (unit ? `${text} ${unit}` : text);

  const active = () => state.datasets.find((d) => d.id === state.activeId);
  const selectedAlgo = (ds) => ds.algorithms.find((a) => a.id === state.algo[ds.id]) || ds.algorithms[0] || null;
  const resultKey = (ds, algo) => `${ds.id}:${algo.id}`;
  const currentResult = (ds) => { const a = selectedAlgo(ds); return a ? state.results[resultKey(ds, a)] : null; };
  const statusOf = (ds, algo) => (algo && ds.models[algo.id]) || { state: "pending", label: "Pending" };
  const hasContinuousFeatures = (ds) => ds.features.some((f) => !f.integer);
  const canCompare = (ds) => ds.task === "classification" &&
    ["gaussian_nb", "categorical_nb"].every((id) => ds.algorithms.some((a) => a.id === id));

  async function api(path, options) {
    let response;
    try {
      response = await fetch(path, options);
    } catch {
      throw new Error("Cannot reach the server. Check that `python app.py` is still running.");
    }
    let body = null;
    try { body = await response.json(); } catch { /* respons bukan JSON */ }
    if (!response.ok) throw new Error((body && body.message) || `Request failed (${response.status}).`);
    return body;
  }

  const postJSON = (path, payload) =>
    api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });

  function notice(kind, ...kids) {
    return el("div", { class: `notice ${kind}`, role: kind === "error" ? "alert" : "status" }, ...kids);
  }

  function table(headers, rows, textColumns = new Set(), bestCells = new Set()) {
    const cell = (tag, value, i, extra = "") =>
      el(tag, { class: [textColumns.has(i) ? "text" : "", extra].join(" ").trim() }, value == null ? "—" : value);
    return el("table", {},
      el("thead", {}, el("tr", {}, headers.map((h, i) => cell("th", h, i)))),
      el("tbody", {}, rows.map((r, ri) => el("tr", {}, r.map((v, i) => cell("td", v, i, bestCells.has(`${ri}:${i}`) ? "best" : ""))))));
  }

  /* ---------- Navigasi ---------- */
  function renderNav() {
    const tabs = $("#tabs");
    tabs.replaceChildren();
    for (const ds of state.datasets) {
      const isActive = ds.id === state.activeId;
      tabs.append(el("button", { class: "tab", type: "button", role: "tab", "aria-selected": isActive, onclick: () => select(ds.id), text: ds.name }));
    }
  }

  function renderAll() {
    renderNav();
    renderHeader();
    renderOverview();
    renderModel();
    renderResults();
    renderCharts();
    renderCompare();
    renderPredict();
  }

  async function select(id) {
    state.activeId = id;
    history.replaceState(null, "", `#${id}`);
    renderAll();
    await Promise.all([loadPreview(id), loadServerResult(id), loadServerComparison(id)]);
  }

  /* ---------- Header & overview ---------- */
  function renderHeader() {
    const ds = active();
    $("#ds-name").textContent = ds.name;
    $("#ds-desc").textContent = ds.description;
    const badge = $("#ds-task");
    badge.textContent = { regression: "Regression", classification: "Classification", clustering: "Clustering" }[ds.task];
    badge.className = `badge ${ds.task}`;
  }

  function renderOverview() {
    const ds = active();
    const algo = selectedAlgo(ds);
    const card = (k, v, small) => el("div", { class: "card" }, el("div", { class: "k", text: k }), el("div", { class: `v${small ? " small" : ""}`, text: v }));
    setChildren($("#overview"),
      card("Rows", ds.rows == null ? "—" : fmt(ds.rows, 0)),
      card("Features", ds.feature_count == null ? "—" : fmt(ds.feature_count, 0)),
      card("Selected model", algo ? algo.name : "Not selected yet", true),
      card("Model status", statusOf(ds, algo).label, true));
  }

  /* ---------- Data panel ---------- */
  async function loadPreview(id) {
    const body = $("#data-body");
    const ds = state.datasets.find((d) => d.id === id);
    if (ds.load_error) {
      setChildren(body, notice("error", ds.load_error));
      return;
    }
    if (!state.previews[id]) {
      setChildren(body, el("p", { class: "muted", text: "Loading data…" }));
      try {
        state.previews[id] = await api(`/api/datasets/${id}/preview`);
      } catch (error) {
        if (state.activeId === id) setChildren(body, notice("error", error.message));
        return;
      }
    }
    if (state.activeId === id) renderData(ds, state.previews[id]);
  }

  function renderData(ds, preview) {
    const byRole = (role) => preview.columns.filter((c) => c.role === role);
    const chips = (cols, cls) => el("div", { class: "chips" }, cols.map((c) => el("span", { class: `chip ${cls}`, text: withUnit(c.label, c.unit ? `(${c.unit})` : "") })));
    const roles = el("div", {},
      byRole("target").length ? el("div", { class: "role-row" }, el("span", { text: "Target" }), chips(byRole("target"), "target")) : null,
      el("div", { class: "role-row" }, el("span", { text: "Features" }), chips(byRole("feature"), "feature")),
      byRole("identifier").length ? el("div", { class: "role-row" }, el("span", { text: "Not used" }), chips(byRole("identifier"), "identifier")) : null);

    const missing = preview.total_missing === 0
      ? notice("ok", "No missing values in any column.")
      : notice("warn", `${fmt(preview.total_missing, 0)} missing values found.`,
          el("ul", {}, preview.columns.filter((c) => c.missing).map((c) => el("li", { text: `${c.label}: ${c.missing}` }))));

    const columnsTable = table(
      ["Column", "Type", "Role", "Missing"],
      preview.columns.map((c) => [withUnit(c.label, c.unit ? `(${c.unit})` : ""), c.dtype, c.role, fmt(c.missing, 0)]),
      new Set([0, 1, 2]));

    const sampleTable = table(
      preview.columns.map((c) => c.label),
      preview.sample_rows.map((row) => preview.columns.map((c) => (typeof row[c.key] === "number" ? fmt(row[c.key], 3) : row[c.key]))),
      new Set(preview.columns.map((c, i) => (c.dtype === "object" ? i : -1))));

    const statKeys = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"];
    const statCols = preview.columns.filter((c) => preview.statistics[c.key]);
    const statsTable = table(
      ["Column", ...statKeys],
      statCols.map((c) => [c.label, ...statKeys.map((k) => fmt(preview.statistics[c.key][k], 3))]),
      new Set([0]));

    const categorical = Object.entries(preview.categorical).map(([key, counts]) => {
      const col = preview.columns.find((c) => c.key === key);
      return el("div", { class: "role-row" }, el("span", { text: col ? col.label : key }),
        el("div", { class: "chips" }, Object.entries(counts).map(([name, n]) => el("span", { class: "chip", text: `${name}: ${fmt(n, 0)}` }))));
    });

    setChildren($("#data-body"),
      el("p", { class: "muted", text: `${fmt(preview.row_count, 0)} rows × ${preview.column_count} columns, read from ${ds.file}.` }),
      el("h3", { text: ds.target ? "Target and features" : "Features" }), roles,
      el("h3", { text: "Missing values" }), missing,
      el("h3", { text: "Columns" }), el("div", { class: "table-wrap" }, columnsTable),
      el("h3", { text: `First ${preview.sample_rows.length} rows` }), el("div", { class: "table-wrap" }, sampleTable),
      el("h3", { text: "Descriptive statistics" }), el("div", { class: "table-wrap" }, statsTable),
      categorical.length ? el("h3", { text: "Class counts" }) : null, categorical);
  }

  /* ---------- Model panel ---------- */
  function settingsFor(id) {
    if (!state.settings[id]) {
      state.settings[id] = {
        trainPct: Math.round(CFG.default_train_size * 100),
        randomState: CFG.default_random_state,
        k: CFG.default_knn_neighbors,
        weights: CFG.knn_weights[0],
        nBins: CFG.default_nb_bins,
        eps: CFG.default_eps,
        svmC: CFG.default_svm_c,
        kernel: "rbf",
        gamma: "scale",
        minSamples: CFG.default_min_samples,
      };
    }
    return state.settings[id];
  }

  function chooseAlgo(ds, algo) {
    state.algo[ds.id] = algo.id;
    renderOverview(); renderModel(); renderResults(); renderCharts(); renderPredict();
    loadServerResult(ds.id);
  }

  function renderModel() {
    const ds = active();
    const body = $("#model-body");
    const algo = selectedAlgo(ds);
    if (!algo) {
      setChildren(body, notice("warn", ds.pending_message));
      return;
    }
    const s = settingsFor(ds.id);
    if (ds.task === "clustering") {
      const input = (id, key, label, attrs, hint) => el("div", { class: "field" }, el("label", { for: id, text: label }),
        el("input", { type: "number", id, value: s[key], ...attrs, oninput: (e) => { s[key] = e.target.value; } }),
        el("span", { class: "hint", text: hint }));
      setChildren(body,
        el("p", { class: "muted", style: "margin-bottom:14px", text: `${algo.name} groups customers by RFM values (log transformed, then standardized).` }),
        input("eps", "eps", "eps", { min: 0.01, max: CFG.max_eps, step: 0.05 }, "Neighborhood radius. Read the elbow of the k-distance plot."),
        input("min-samples", "minSamples", "min_samples", { min: 2, max: CFG.max_min_samples, step: 1 }, "Points needed, including itself, to form a core point."),
        el("button", { class: "btn", type: "button", id: "train-btn", onclick: train, text: "Train model" }),
        el("div", { id: "train-status", class: "status" }));
      return;
    }
    const minPct = Math.round(CFG.min_train_size * 100);
    const maxPct = Math.round(CFG.max_train_size * 100);
    const readout = el("strong", { text: `${s.trainPct}:${100 - s.trainPct}` });

    const picker = ds.algorithms.length > 1
      ? el("div", { class: "field" }, el("label", { id: "algo-label", text: "Algorithm" }),
          el("div", { class: "seg", role: "group", "aria-labelledby": "algo-label" },
            ds.algorithms.map((a) => el("button", { type: "button", "aria-pressed": a.id === algo.id, onclick: () => chooseAlgo(ds, a), text: a.name }))))
      : null;

    const slider = el("input", { type: "range", id: "split", min: minPct, max: maxPct, step: 1, value: s.trainPct,
      oninput: (e) => { s.trainPct = Number(e.target.value); readout.textContent = `${s.trainPct}:${100 - s.trainPct}`; } });
    const randomInput = el("input", { type: "number", id: "random-state", min: 0, step: 1, value: s.randomState,
      oninput: (e) => { s.randomState = e.target.value; } });

    const extra = [];
    if (algo.id === "svm") {
      const select = (key, label, options) => {
        const node = el("select", { id: `svm-${key}`, onchange: (e) => { s[key] = e.target.value; } },
          options.map((o) => el("option", { value: o, text: o })));
        node.value = s[key];
        return el("div", { class: "field" }, el("label", { for: `svm-${key}`, text: label }), node);
      };
      extra.push(el("div", { class: "field" }, el("label", { for: "svm-c", text: "C" }),
        el("input", { type: "number", id: "svm-c", min: CFG.min_svm_c, max: CFG.max_svm_c, step: "any", value: s.svmC, oninput: (e) => { s.svmC = e.target.value; } }),
        el("span", { class: "hint", text: "Higher C fits the training data more tightly." })),
        select("kernel", "Kernel", CFG.svm_kernels), select("gamma", "Gamma (not used by linear)", CFG.svm_gammas));
    }
    if (algo.id === "knn") {
      extra.push(el("div", { class: "field-row" },
        el("div", { class: "field" }, el("label", { for: "knn-k", text: "Neighbors (k)" }),
          el("input", { type: "number", id: "knn-k", min: 1, max: CFG.max_knn_neighbors, step: 1, value: s.k, oninput: (e) => { s.k = e.target.value; } })),
        el("div", { class: "field" }, el("label", { for: "knn-weights", text: "Weights" }),
          el("select", { id: "knn-weights", onchange: (e) => { s.weights = e.target.value; } },
            CFG.knn_weights.map((w) => el("option", { value: w, selected: w === s.weights, text: w }))))));
      extra.push(el("p", { class: "hint muted", style: "margin:-6px 0 14px", text: "Features are standardized (fit on training rows only) before distances are computed." }));
    }
    if (algo.id === "categorical_nb" && hasContinuousFeatures(ds)) {
      extra.push(el("div", { class: "field" }, el("label", { for: "nb-bins", text: "Bins per feature" }),
        el("input", { type: "number", id: "nb-bins", min: CFG.min_nb_bins, max: CFG.max_nb_bins, step: 1, value: s.nBins, oninput: (e) => { s.nBins = e.target.value; } }),
        el("span", { class: "hint", text: "Continuous features are cut into equal-width bins (learned from training rows only)." })));
    }
    if (algo.id === "categorical_nb" && !hasContinuousFeatures(ds)) {
      extra.push(el("p", { class: "hint muted", style: "margin:0 0 14px", text: "Features are already whole-number categories, so they are used as they are." }));
    }
    if (algo.id === "gaussian_nb" && !hasContinuousFeatures(ds)) {
      extra.push(el("p", { class: "hint muted", style: "margin:0 0 14px", text: "Treats the whole-number features as continuous values." }));
    }

    setChildren(body,
      el("p", { class: "muted", text: `${algo.name} predicting ${ds.target_label.toLowerCase()}${ds.target_unit ? ` (${ds.target_unit})` : ""}.` }),
      el("div", { style: "margin-top:14px" }, picker),
      el("div", { class: "field" },
        el("label", { for: "split", text: "Train : test split" }), slider,
        el("div", { class: "split-readout" }, readout, el("span", { class: "hint", text: `${minPct}:${100 - minPct} to ${maxPct}:${100 - maxPct}${ds.task === "classification" ? ", stratified by class" : ""}` }))),
      el("div", { class: "field" }, el("label", { for: "random-state", text: "Random state" }), randomInput,
        el("span", { class: "hint", text: "Same value and split give the same result." })),
      extra,
      el("button", { class: "btn", type: "button", id: "train-btn", onclick: train, text: "Train model" }),
      el("div", { id: "train-status", class: "status" }));
  }

  // Validasi sisi klien; server tetap memvalidasi ulang.
  function readSettings(ds, algo) {
    const s = settingsFor(ds.id);
    const whole = (value, min, max, name) => {
      const n = Number(value);
      if (value === "" || !Number.isInteger(n) || n < min || n > max) throw new Error(`${name} must be a whole number from ${min} to ${max}.`);
      return n;
    };
    if (ds.task === "clustering") {
      const eps = Number(s.eps);
      if (!(eps > 0 && eps <= CFG.max_eps)) throw new Error(`eps must be greater than 0 and at most ${CFG.max_eps}.`);
      return { dataset: ds.id, algorithm: algo.id, params: { eps, min_samples: whole(s.minSamples, 2, CFG.max_min_samples, "min_samples") } };
    }
    const payload = {
      dataset: ds.id,
      algorithm: algo.id,
      train_size: s.trainPct / 100,
      random_state: whole(s.randomState, 0, 4294967295, "Random state"),
      params: {},
    };
    if (algo.id === "svm") {
      const c = Number(s.svmC);
      if (!(c >= CFG.min_svm_c && c <= CFG.max_svm_c)) throw new Error(`C must be between ${CFG.min_svm_c} and ${CFG.max_svm_c}.`);
      Object.assign(payload.params, { C: c, kernel: s.kernel, gamma: s.gamma });
    }
    if (algo.id === "knn") { payload.params.n_neighbors = whole(s.k, 1, CFG.max_knn_neighbors, "Neighbors (k)"); payload.params.weights = s.weights; }
    if (algo.id === "categorical_nb" && hasContinuousFeatures(ds)) payload.params.n_bins = whole(s.nBins, CFG.min_nb_bins, CFG.max_nb_bins, "Bins per feature");
    return payload;
  }

  function storeResult(ds, result) {
    const algo = ds.algorithms.find((a) => a.id === result.algorithm_id);
    state.results[resultKey(ds, algo)] = result;
    ds.models[algo.id] = result.model;
  }

  async function train() {
    const ds = active();
    const algo = selectedAlgo(ds);
    const status = $("#train-status");
    const button = $("#train-btn");
    let payload;
    try { payload = readSettings(ds, algo); } catch (error) { setChildren(status, notice("error", error.message)); return; }
    button.disabled = true;
    setChildren(button, el("span", { class: "spinner" }), "Training…");
    setChildren(status);
    try {
      const result = await postJSON("/api/train", payload);
      storeResult(ds, result);
      if (state.activeId === ds.id) {
        renderNav(); renderOverview(); renderResults(); renderCharts(); renderPredict();
        setChildren(status, notice("ok", result.task === "clustering" ? `Clustered ${fmt(result.train_rows, 0)} customers.` : `Trained on ${fmt(result.train_rows, 0)} rows, tested on ${fmt(result.test_rows, 0)}.`));
      }
    } catch (error) {
      setChildren(status, notice("error", error.message));
    } finally {
      button.disabled = false;
      button.textContent = "Train model";
    }
  }

  async function loadServerResult(id) {
    const ds = state.datasets.find((d) => d.id === id);
    const algo = selectedAlgo(ds);
    if (!algo || state.results[resultKey(ds, algo)] || statusOf(ds, algo).state !== "trained") return;
    try {
      const { result } = await api(`/api/datasets/${id}/results?algorithm=${algo.id}`);
      if (result) state.results[resultKey(ds, algo)] = result;
    } catch { return; }
    if (state.activeId === id) { renderResults(); renderCharts(); }
  }

  /* ---------- Evaluation ---------- */
  function paramsText(params) {
    const parts = Object.entries(params || {}).map(([k, v]) => `${{ n_neighbors: "k", weights: "weights", n_bins: "bins" }[k] || k} = ${v}`);
    return parts.length ? ` Settings: ${parts.join(", ")}.` : "";
  }

  function runInfo(r) {
    const pct = Math.round(r.train_size * 100);
    return `${r.algorithm}: ${fmt(r.train_rows, 0)} training rows, ${fmt(r.test_rows, 0)} test rows (${pct}:${100 - pct}), random state ${r.random_state}.${paramsText(r.params)} Metrics are computed on the held-out test rows.` +
      (r.rows_dropped_missing ? ` ${r.rows_dropped_missing} rows with missing values were removed.` : "");
  }

  function renderResults() {
    const ds = active();
    const body = $("#results-body");
    const algo = selectedAlgo(ds);
    if (!algo) {
      setChildren(body, el("div", { class: "empty", text: "No evaluation yet. Evaluation appears here once a model is available for this dataset." }));
      return;
    }
    const r = currentResult(ds);
    if (!r) {
      setChildren(body, el("div", { class: "empty", text: `No results yet for ${algo.name}. ${ds.task === "clustering" ? "Set eps and min_samples" : "Choose a split"} and press Train model.` }));
      return;
    }
    const metric = (n, l, d) => el("div", { class: "metric" }, el("div", { class: "n", text: fmt(n, 4) }), el("div", { class: "l", text: l }), el("div", { class: "d", text: d }));

    if (r.task === "clustering") {
      const m = r.metrics;
      const rows = r.summary.map((c) => [c.name, fmt(c.size, 0), ...c.medians.map((v) => fmt(v, 2))]);
      setChildren(body,
        el("div", { class: "metrics" },
          metric(m.clusters, "Clusters", "excluding noise"),
          metric(m.noise, "Noise", "customers in no cluster"),
          metric(m.silhouette, "Silhouette", m.silhouette == null ? "needs at least 2 clusters" : "computed without noise")),
        el("p", { class: "run-info", text: `${r.algorithm}: ${fmt(r.train_rows, 0)} customers, eps = ${r.params.eps}, min_samples = ${r.params.min_samples}.` }),
        el("h3", { text: "Median per cluster" }),
        el("div", { class: "table-wrap" }, table(["Cluster", "Customers", ...r.feature_labels], rows, new Set([0]))));
      return;
    }
    if (r.task === "classification") {
      const m = r.metrics;
      const rows = r.per_class.map((c) => [c.name, fmt(c.precision, 4), fmt(c.recall, 4), fmt(c.f1, 4), fmt(c.support, 0)]);
      setChildren(body,
        el("div", { class: "metrics" },
          metric(m.accuracy, "Accuracy", "share of correct predictions"),
          metric(m.precision, "Precision", "macro average over classes"),
          metric(m.recall, "Recall", "macro average over classes"),
          metric(m.f1, "F1 score", "macro average over classes")),
        el("p", { class: "run-info", text: runInfo(r) }),
        el("h3", { text: "Per class (test rows)" }),
        el("div", { class: "table-wrap" }, table(["Class", "Precision", "Recall", "F1", "Support"], rows, new Set([0]))));
      return;
    }

    const unit = r.target.unit;
    const coefRows = r.coefficients.map((c) => [c.label, c.unit || "—", fmt(c.value, 4)]);
    coefRows.push(["Intercept", unit, fmt(r.intercept, 4)]);
    setChildren(body,
      el("div", { class: "metrics" },
        metric(r.metrics.mae, "MAE", `mean absolute error, ${unit}`),
        metric(r.metrics.mse, "MSE", `mean squared error, ${unit}²`),
        metric(r.metrics.rmse, "RMSE", `root mean squared error, ${unit}`),
        metric(r.metrics.r2, "R²", "variance explained")),
      el("p", { class: "run-info", text: runInfo(r) }),
      el("h3", { text: "Coefficients (per unit of each input)" }),
      el("div", { class: "table-wrap" }, table(["Input", "Unit", "Coefficient"], coefRows, new Set([0, 1]))));
  }

  /* ---------- Charts ---------- */
  function renderCharts() {
    const ds = active();
    const body = $("#charts-body");
    const r = currentResult(ds);
    if (!r) {
      setChildren(body, el("div", { class: "empty", text: ds.algorithms.length ? "Charts are drawn from the trained model. Train the model to see them." : "No charts yet for this dataset." }));
      return;
    }
    const chart = (key, alt, caption) => el("figure", { class: "chart" }, el("img", { src: r.images[key], alt }), el("figcaption", { text: caption }));
    if (r.task === "clustering") {
      setChildren(body, el("div", { class: "chart-grid" },
        chart("k_distance", "Sorted distance to the k-th nearest neighbor with the eps line", "A good eps sits near the elbow of the curve."),
        chart("clusters", "Scatter of customers colored by cluster", "Recency against Monetary, log scale. Crosses are noise."),
        chart("cluster_sizes", "Number of customers in each cluster", "How customers are split between clusters and noise.")));
      return;
    }
    if (r.task === "classification") {
      setChildren(body, el("div", { class: "chart-grid" },
        chart("confusion_matrix", "Confusion matrix of actual versus predicted classes on the test set", "Rows are the actual class and columns the predicted class. Numbers off the diagonal are mistakes."),
        chart("per_class_metrics", "Precision, recall and F1 for each class", "A class with low bars is one the model handles poorly, even if accuracy looks high."),
        chart("class_distribution", "Number of rows per class in the full dataset", "How many rows each class has. A very small class is hard for any model to learn.")));
      return;
    }
    setChildren(body, el("div", { class: "chart-grid" },
      chart("actual_vs_predicted", "Scatter of actual versus predicted values on the test set", "Points near the dashed line are accurate predictions."),
      chart("residuals", "Residuals plotted against predicted values", "Residuals should scatter evenly around zero without a clear shape."),
      chart("target_distribution", "Histogram of the target values", `How ${r.target.label.toLowerCase()} is spread across the full dataset.`),
      chart("correlation", "Correlation heatmap of inputs and target", "Pearson correlation across the full dataset (descriptive only).")));
  }

  /* ---------- Perbandingan Naive Bayes ---------- */
  async function loadServerComparison(id) {
    const ds = state.datasets.find((d) => d.id === id);
    if (!canCompare(ds) || id in state.comparisons) return;
    try {
      state.comparisons[id] = (await api(`/api/datasets/${id}/comparison`)).comparison;
    } catch { return; }
    if (state.activeId === id) renderCompare();
  }

  function renderCompare() {
    const ds = active();
    const panel = $("#panel-compare");
    panel.hidden = !canCompare(ds);
    if (panel.hidden) return;
    const cmp = state.comparisons[ds.id];
    const intro = el("p", { class: "muted", text: "Trains Gaussian and Categorical Naive Bayes on exactly the same split and compares them on the same test rows. It uses the split and random state from the Model panel." });
    const action = el("div", { class: "cmp-actions" },
      el("button", { class: "btn", type: "button", id: "compare-btn", onclick: runCompare, text: "Train both and compare" }),
      el("div", { id: "compare-status", class: "status", style: "margin:0" }));
    if (!cmp) {
      setChildren($("#compare-body"), intro, action, el("div", { class: "empty", text: "No comparison yet. Press Train both and compare." }));
      return;
    }
    const labels = { accuracy: "Accuracy", precision: "Precision (macro)", recall: "Recall (macro)", f1: "F1 (macro)" };
    const best = new Set();
    const rows = Object.keys(labels).map((metric, ri) => {
      cmp.algorithms.forEach((a, ai) => { if (cmp.best[metric].includes(a.id)) best.add(`${ri}:${ai + 1}`); });
      return [labels[metric], ...cmp.algorithms.map((a) => fmt(a.metrics[metric], 4))];
    });
    const zeroByClass = {};
    cmp.algorithms.forEach((a) => a.per_class.forEach((c) => {
      if (c.f1 === 0 && c.support > 0) (zeroByClass[c.name] = zeroByClass[c.name] || []).push(a.name);
    }));
    const zeroNotes = Object.entries(zeroByClass).map(([cls, names]) => `class ${cls} (${names.join(" and ")})`);
    const pct = Math.round(cmp.train_size * 100);
    const binInfo = cmp.algorithms.map((a) => a.params.n_bins ? `${a.name} uses ${a.params.n_bins} bins per feature.` : "").filter(Boolean).join(" ");
    setChildren($("#compare-body"), intro, action,
      el("div", { class: "table-wrap" }, table(["Metric", ...cmp.algorithms.map((a) => a.name)], rows, new Set([0]), best)),
      el("p", { class: "run-info", text: `Same split for both: ${fmt(cmp.train_rows, 0)} training rows, ${fmt(cmp.test_rows, 0)} test rows (${pct}:${100 - pct}), random state ${cmp.random_state}. Highlighted values are the highest in each row. ${binInfo}`.trim() }),
      zeroNotes.length ? el("div", { style: "margin-top:12px" }, notice("warn", `F1 is 0 for ${zeroNotes.join("; ")}: none of its test rows was predicted correctly, which overall accuracy hides.`)) : null,
      el("div", { class: "chart-grid", style: "margin-top:16px" },
        el("figure", { class: "chart" }, el("img", { src: cmp.images.metrics_comparison, alt: "Grouped bars comparing accuracy, precision, recall and F1 of the two Naive Bayes models" }), el("figcaption", { text: "Overall metrics on the same test rows." })),
        el("figure", { class: "chart" }, el("img", { src: cmp.images.per_class_f1, alt: "Grouped bars comparing F1 score per class for the two Naive Bayes models" }), el("figcaption", { text: "F1 per class shows where the two models differ." }))));
  }

  async function runCompare() {
    const ds = active();
    const status = $("#compare-status");
    const button = $("#compare-btn");
    let payload;
    try {
      payload = readSettings(ds, ds.algorithms.find((a) => a.id === "categorical_nb"));
    } catch (error) { setChildren(status, notice("error", error.message)); return; }
    delete payload.algorithm;
    payload.algorithms = ["gaussian_nb", "categorical_nb"];
    button.disabled = true;
    setChildren(button, el("span", { class: "spinner" }), "Comparing…");
    setChildren(status);
    try {
      const out = await postJSON("/api/compare", payload);
      out.results.forEach((r) => storeResult(ds, r));
      state.comparisons[ds.id] = out;
      if (state.activeId === ds.id) { renderNav(); renderOverview(); renderResults(); renderCharts(); renderCompare(); renderPredict(); }
    } catch (error) {
      setChildren(status, notice("error", error.message));
    } finally {
      button.disabled = false;
      button.textContent = "Train both and compare";
    }
  }

  /* ---------- Prediction ---------- */
  function renderPredict() {
    const ds = active();
    const body = $("#predict-body");
    const algo = selectedAlgo(ds);
    if (!algo) {
      setChildren(body, notice("warn", "Prediction is not available yet. " + ds.pending_message));
      return;
    }
    const trained = statusOf(ds, algo).state === "trained";
    const fields = ds.features.map((f) => {
      const bounded = ds.strict_range;
      const hint = f.integer && bounded ? `Whole number from ${fmt(f.min, 0)} to ${fmt(f.max, 0)}` : `Dataset range ${fmt(f.min, f.max < 10 ? 4 : 2)} to ${fmt(f.max, f.max < 10 ? 4 : 2)}`;
      const number = el("input", { type: "number", id: `in-${f.key}`, name: f.key, min: bounded ? f.min : (ds.non_negative_inputs ? 0 : false), max: bounded ? f.max : false, step: f.integer ? 1 : "any", value: f.integer ? f.median : Number(f.median.toPrecision(6)), required: true });
      const slider = el("input", { type: "range", min: f.min, max: f.max, step: f.integer ? 1 : "any", value: f.median, "aria-label": `${f.label} slider` });
      slider.addEventListener("input", () => { number.value = f.integer ? slider.value : Number(Number(slider.value).toPrecision(6)); });
      number.addEventListener("input", () => { if (number.value !== "") slider.value = number.value; });
      return el("div", { class: "field" },
        el("label", { for: `in-${f.key}`, text: withUnit(f.label, f.unit ? `(${f.unit})` : "") }),
        slider,
        number,
        el("span", { class: "hint", text: hint }));
    });
    setChildren(body,
      trained ? null : notice("warn", `The ${algo.name} model is not trained yet. Train it first, then run a prediction.`),
      el("form", { id: "predict-form", novalidate: true, onsubmit: (e) => { e.preventDefault(); predict(); }, style: trained ? "" : "margin-top:14px" },
        el("p", { class: "muted", style: "margin-bottom:14px", text: ds.task === "clustering" ? "Approximation: DBSCAN cannot predict new data, so a customer joins the cluster of the nearest core point if it is within eps. Otherwise it is noise." : `Uses the ${algo.name} model.` }),
        el("div", { class: "predict-grid" }, fields),
        el("button", { class: "btn", type: "submit", id: "predict-btn", text: "Predict" })),
      el("div", { id: "predict-out", class: "status" }));
  }

  function showPrediction(r) {
    const warnings = r.warnings.length
      ? el("div", { style: "margin-top:14px" }, notice("warn", "Check this result", el("ul", {}, r.warnings.map((w) => el("li", { text: w })))))
      : null;
    if (r.task === "clustering") {
      return [
        el("div", { class: "result" }, el("span", { class: "big word", text: r.prediction_name }),
          el("span", { class: "unit", text: r.distance == null ? "no core points in this model" : `nearest core point at distance ${fmt(r.distance, 3)} (eps ${r.eps})` })),
        warnings,
      ];
    }
    if (r.task === "classification") {
      const top = Math.max(...r.probabilities.map((p) => p.probability));
      return [
        el("div", { class: "result" }, el("span", { class: "big word", text: r.prediction_name }), el("span", { class: "unit", text: `predicted ${r.target_label.toLowerCase()}` })),
        r.probabilities.length === 0 ? null : el("div", { class: "prob-list", "aria-label": "Probability of each class" }, r.probabilities.map((p) =>
          el("div", { class: `prob-row${p.probability === top ? " top" : ""}` },
            el("span", { text: p.name }),
            el("span", { class: "bar" }, el("span", { style: `width:${(p.probability * 100).toFixed(1)}%` })),
            el("span", { class: "pct", text: `${(p.probability * 100).toFixed(1)}%` })))),
        warnings,
      ];
    }
    return [
      el("div", { class: "result" }, el("span", { class: "big", text: fmt(r.prediction, 2) }), el("span", { class: "unit", text: `${r.unit} ${r.target_label.toLowerCase()}` })),
      warnings,
    ];
  }

  async function predict() {
    const ds = active();
    const algo = selectedAlgo(ds);
    const out = $("#predict-out");
    const values = {};
    for (const f of ds.features) {
      const raw = $(`#in-${f.key}`).value.trim();
      if (raw === "" || !Number.isFinite(Number(raw))) {
        setChildren(out, notice("error", `${f.label} must be a number.`));
        return;
      }
      values[f.key] = Number(raw);
    }
    const button = $("#predict-btn");
    button.disabled = true;
    setChildren(out, el("span", { class: "muted" }, el("span", { class: "spinner" }), "Predicting…"));
    try {
      const r = await postJSON("/api/predict", { dataset: ds.id, algorithm: algo.id, values });
      setChildren(out, showPrediction(r));
    } catch (error) {
      setChildren(out, notice("error", error.message));
    } finally {
      button.disabled = false;
    }
  }

  /* ---------- Start ---------- */
  async function init() {
    try {
      state.datasets = (await api("/api/datasets")).datasets;
      if (!state.datasets.length) throw new Error("No datasets found.");
      $("#loading").hidden = true;
      $("#content").hidden = false;
      const wanted = location.hash.slice(1);
      await select(state.datasets.some((d) => d.id === wanted) ? wanted : state.datasets[0].id);
    } catch (error) {
      $("#loading").hidden = true;
      $("#content").hidden = true;
      const fatal = $("#fatal");
      fatal.hidden = false;
      fatal.textContent = error.message;
      return;
    }
    window.addEventListener("hashchange", () => {
      const id = location.hash.slice(1);
      if (id !== state.activeId && state.datasets.some((d) => d.id === id)) select(id);
    });
  }

  init();
})();
