/* InterpretCognates v3 — MacBook-Compare Multi-Model Interactive Dashboard */

const STATE = {
  manifest: null,
  modelsBySlug: {},
  numCols: 3,
  selectedSlugs: [],
  layerMode: "peak",   // "peak" | "final"
  regime: "ctx",       // "ctx" | "bare"
  lwMetric: "csm_centered_ratio",
  catNorm: "raw",      // "raw" | "z"
  phyloView: "mds",    // "mds" | "dendro"
  colexNorm: "delta",  // "delta" | "raw"
  colorView: "raw",    // "raw" | "centered" | "centroids"
  colorDepthPct: 100,
  colorTimer: null,
  cache: new Map(),    // key: `${slug}|${path}` -> parsed JSON
};

const FAMILY_COLORS = {
  "IE: Romance": "#6366f1",
  "IE: Germanic": "#4f46e5",
  "IE: Slavic": "#4338ca",
  "IE: Indo-Iranian": "#7c3aed",
  "IE: Hellenic": "#3730a3",
  "IE: Baltic": "#a5b4fc",
  "IE: Celtic": "#818cf8",
  "IE: Armenian": "#5b21b6",
  "IE: Albanian": "#8b5cf6",
  "Sino-Tibetan": "#e53e3e",
  "Japonic & Koreanic": "#dd6b20",
  "Afro-Asiatic": "#d69e2e",
  "Dravidian": "#38a169",
  "Turkic": "#319795",
  "Austroasiatic": "#2b6cb0",
  "Tai-Kadai": "#3182ce",
  "Austronesian": "#805ad5",
  "Niger-Congo": "#b7791f",
  "Nilo-Saharan": "#8d6e63",
  "Uralic": "#c53030",
  "Kartvelian": "#e91e63",
  "Mongolic": "#ff9800",
  "Language Isolate": "#607d8b",
  "Indigenous Americas": "#558b2f",
  "Creole": "#00acc1",
  "Unknown": "#718096",
};

const COLOR_HEX = {
  white: "#e2e8f0",
  black: "#111827",
  red: "#dc2626",
  green: "#16a34a",
  yellow: "#eab308",
  blue: "#2563eb",
  brown: "#92400e",
  purple: "#9333ea",
  pink: "#ec4899",
  orange: "#f97316",
  grey: "#6b7280",
};

const CATEGORIES = ["Body", "Nature", "Animals", "People", "Actions", "Properties", "Pronouns", "Other"];

const SWADESH_CAT_MAP = {
  blood:"Body", bone:"Body", breast:"Body", ear:"Body", eye:"Body", flesh:"Body", foot:"Body",
  hair:"Body", hand:"Body", head:"Body", heart:"Body", horn:"Body", knee:"Body", liver:"Body",
  mouth:"Body", neck:"Body", nose:"Body", skin:"Body", tongue:"Body", tooth:"Body", belly:"Body",
  claw:"Body", feather:"Body", tail:"Body",
  cloud:"Nature", cold:"Nature", earth:"Nature", fire:"Nature", hot:"Nature", moon:"Nature",
  mountain:"Nature", night:"Nature", rain:"Nature", sand:"Nature", star:"Nature", stone:"Nature",
  sun:"Nature", water:"Nature", tree:"Nature", smoke:"Nature", ash:"Nature", leaf:"Nature",
  root:"Nature", seed:"Nature",
  bird:"Animals", dog:"Animals", egg:"Animals", fish:"Animals", fly:"Animals", louse:"Animals",
  man:"People", woman:"People", person:"People", name:"People",
  bite:"Actions", burn:"Actions", come:"Actions", die:"Actions", drink:"Actions", eat:"Actions",
  give:"Actions", hear:"Actions", kill:"Actions", know:"Actions", lie:"Actions", say:"Actions",
  see:"Actions", sit:"Actions", sleep:"Actions", stand:"Actions", swim:"Actions", walk:"Actions",
  big:"Properties", dry:"Properties", full:"Properties", good:"Properties", green:"Properties",
  long:"Properties", new:"Properties", red:"Properties", round:"Properties", small:"Properties",
  white:"Properties", black:"Properties", yellow:"Properties",
  I:"Pronouns", you:"Pronouns", he:"Pronouns", we:"Pronouns", who:"Pronouns", what:"Pronouns",
  this:"Pronouns", that:"Pronouns", not:"Pronouns", all:"Pronouns", many:"Pronouns",
  one:"Other", two:"Other", bark:"Other", grease:"Other", path:"Other",
};

const CAT_COLORS = {
  Body: "#e11d48",
  Nature: "#0284c7",
  Animals: "#d97706",
  People: "#7c3aed",
  Actions: "#059669",
  Properties: "#db2777",
  Pronouns: "#475569",
  Other: "#65a30d",
};

const PLOTLY_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
const PLOTLY_3D_CFG = { ...PLOTLY_CFG, scrollZoom: false };

const BASE_LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: '-apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif', size: 12, color: "#1d1d1f" },
  margin: { l: 52, r: 22, t: 24, b: 44 },
};

// ── Data Loading & Helpers ──────────────────────────────────────────────────

async function fetchModelJSON(slug, relPath) {
  const m = STATE.modelsBySlug[slug];
  if (!m) return null;
  let actualPath = relPath;
  // If final layer == peak layer, reuse peak/ folder cleanly
  if (relPath.startsWith("final/") && m.final_same_as_peak) {
    actualPath = "peak/" + relPath.slice("final/".length);
  }
  const key = `${slug}|${actualPath}`;
  if (STATE.cache.has(key)) return STATE.cache.get(key);
  const url = `${m.base_path}/${actualPath}`;
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed loading ${url}: ${resp.status}`);
  const data = await resp.json();
  STATE.cache.set(key, data);
  return data;
}

function activeLayerFolder() {
  return STATE.layerMode === "final" ? "final" : "peak";
}

function getScorecard(modelInfo) {
  return modelInfo.scorecard[STATE.layerMode] || modelInfo.scorecard.peak;
}

function activeModels() {
  return STATE.selectedSlugs.slice(0, STATE.numCols).map((s) => STATE.modelsBySlug[s]).filter(Boolean);
}

function fmtNum(v, decimals = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toFixed(decimals);
}

function fmtP(p) {
  if (p === null || p === undefined || Number.isNaN(p)) return "—";
  if (p < 0.001) return p.toExponential(1);
  return p.toFixed(3);
}

function spearman(xs, ys) {
  const n = xs.length;
  if (n < 3) return 0;
  const rank = (arr) => {
    const idx = arr.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
    const r = new Array(n);
    let i = 0;
    while (i < n) {
      let j = i;
      while (j + 1 < n && idx[j + 1][0] === idx[i][0]) j++;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) r[idx[k][1]] = avg;
      i = j + 1;
    }
    return r;
  };
  const rx = rank(xs);
  const ry = rank(ys);
  const mx = rx.reduce((a, b) => a + b, 0) / n;
  const my = ry.reduce((a, b) => a + b, 0) / n;
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    num += (rx[i] - mx) * (ry[i] - my);
    dx += (rx[i] - mx) ** 2;
    dy += (ry[i] - my) ** 2;
  }
  return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : 0;
}

// ── UI Rendering: Sticky Selectors & Hero Cards ─────────────────────────────

function renderSelectors() {
  const grid = document.getElementById("selector-grid");
  const allModels = STATE.manifest.models;
  const cols = Math.min(STATE.numCols, Math.max(allModels.length, 1));
  grid.className = `selector-grid cols-${cols}`;
  grid.innerHTML = "";

  for (let i = 0; i < cols; i++) {
    const slug = STATE.selectedSlugs[i] || allModels[i % allModels.length].slug;
    const m = STATE.modelsBySlug[slug];
    const sc = getScorecard(m);
    const card = document.createElement("div");
    card.className = "model-selector-card";
    card.innerHTML = `
      <span class="model-dot" style="background:${m.color}"></span>
      <div class="model-select-wrap">
        <span class="model-slot-tag">Model ${i + 1} &middot; ${m.architecture_label}</span>
        <select class="model-select" data-slot="${i}">
          ${allModels.map((opt) => `<option value="${opt.slug}" ${opt.slug === slug ? "selected" : ""}>${opt.display_name}</option>`).join("")}
        </select>
      </div>
      <span class="model-layer-badge">L${sc.layer_index}/${m.num_layers - 1} (${Math.round(sc.layer_depth_pct)}%)</span>
    `;
    grid.appendChild(card);
  }

  grid.querySelectorAll("select.model-select").forEach((sel) => {
    sel.addEventListener("change", (e) => {
      const slot = Number(e.target.dataset.slot);
      STATE.selectedSlugs[slot] = e.target.value;
      renderAll();
    });
  });
}

function renderHeroCards() {
  const models = activeModels();
  const cols = models.length;
  const container = document.getElementById("model-hero-cards");
  container.className = `model-hero-cards cols-${cols}`;
  container.innerHTML = models
    .map((m) => {
      const sc = getScorecard(m);
      return `
        <div class="model-hero-card" style="--model-color:${m.color}">
          <span class="arch-pill">${m.architecture_label}</span>
          <h2>${m.display_name}</h2>
          <div class="model-org">${m.organization} &middot; ${m.year} &middot; <code>${m.model_id}</code></div>
          <p class="model-desc">${m.description}</p>
          <div class="spec-mini-grid">
            <div class="spec-mini-item"><span class="k">Params</span><span class="v">${m.params_label}</span></div>
            <div class="spec-mini-item"><span class="k">Blocks &times; Dim</span><span class="v">${m.num_layers} &times; ${m.hidden_size}</span></div>
            <div class="spec-mini-item"><span class="k">Active Layer</span><span class="v">L${sc.layer_index} (${Math.round(sc.layer_depth_pct)}%)</span></div>
            <div class="spec-mini-item"><span class="k">Lang Prefix</span><span class="v">${m.uses_lang_prefix ? "Yes (src_lang)" : "None"}</span></div>
            <div class="spec-mini-item"><span class="k">Pooling</span><span class="v">${m.pooling === "last" ? "Last Token" : "Span Mean"}</span></div>
            <div class="spec-mini-item"><span class="k">Fertility</span><span class="v">${fmtNum(m.mean_subword_fertility, 2)} tok/w</span></div>
          </div>
        </div>
      `;
    })
    .join("");
}

// ── MacBook-Compare Spec & Scorecard Matrix ─────────────────────────────────

const SCORECARD_GROUPS = [
  {
    title: "Study 1 — Additive Language-Shift & Conceptual Manifold",
    badge: "135 langs × 101 concepts",
    rows: [
      {
        label: "Centered CSM (Carrier)",
        hint: "Between / within concept cosine distance after subtracting language centroid",
        get: (sc) => sc.csm_ctx_centered,
        fmt: (v, sc) => `${fmtNum(v, 2)}`,
        sub: (sc) => `Raw ${fmtNum(sc.csm_ctx_raw, 2)} → ${fmtNum(sc.csm_ctx_gain, 2)}× gain`,
        higherBetter: true,
      },
      {
        label: "Centered CSM (Bare Word)",
        hint: "Decontextualized bare words (content tokens only, no carrier frame)",
        get: (sc) => sc.csm_bare_centered,
        fmt: (v) => `${fmtNum(v, 2)}`,
        sub: (sc) => `Raw ${fmtNum(sc.csm_bare_raw, 2)} → ${fmtNum(sc.csm_bare_gain, 2)}× | X-script ${fmtNum(sc.csm_cross_script_bare_centered, 2)}`,
        higherBetter: true,
      },
      {
        label: "Concept Variance Share (SS%)",
        hint: "Two-way ANOVA Concept sum-of-squares share (Carrier / Bare)",
        get: (sc) => (STATE.regime === "bare" ? sc.ss_concept_bare_pct : sc.ss_concept_ctx_pct),
        fmt: (v) => `${fmtNum(v, 1)}%`,
        sub: (sc) => `Lang shift: ${fmtNum(STATE.regime === "bare" ? sc.ss_lang_bare_pct : sc.ss_lang_ctx_pct, 1)}%`,
        higherBetter: true,
      },
      {
        label: "Dimensionality Ratio (PR_c / PR_ℓ)",
        hint: "Conceptual manifold PR divided by low-dim language-shift PR",
        get: (sc) => {
          const pc = STATE.regime === "bare" ? sc.pr_concept_bare : sc.pr_concept_ctx;
          const pl = STATE.regime === "bare" ? sc.pr_lang_bare : sc.pr_lang_ctx;
          return pl > 0 ? pc / pl : 0;
        },
        fmt: (v) => `${fmtNum(v, 1)}×`,
        sub: (sc) => `PR_c = ${fmtNum(STATE.regime === "bare" ? sc.pr_concept_bare : sc.pr_concept_ctx, 1)} vs. PR_ℓ = ${fmtNum(STATE.regime === "bare" ? sc.pr_lang_bare : sc.pr_lang_ctx, 1)}`,
        higherBetter: true,
      },
    ],
  },
  {
    title: "Studies 2 & 3 — Semantic Hierarchy, Confounds & Zipfian Tokenization",
    badge: "ABTT k=3 + 92 Latin langs",
    rows: [
      {
        label: "Semantic Category η²",
        hint: "Variance in cross-lingual convergence explained by the 8 Swadesh domains",
        get: (sc) => sc.category_eta_pct,
        fmt: (v) => `${fmtNum(v, 1)}%`,
        sub: (sc) => `ANOVA p = ${fmtP(sc.category_anova_p)} | Carrier↔Bare ρ = ${fmtNum(sc.carrier_vs_bare_rho, 2)}`,
        higherBetter: true,
      },
      {
        label: "Orthographic Confound (R²)",
        hint: "Lower is better: how much convergence is merely shared Latin spelling",
        get: (sc) => sc.ortho_r2 * 100,
        fmt: (v) => `${fmtNum(v, 1)}%`,
        sub: (sc) => `Phonetic R² = ${fmtNum(sc.phonetic_r2 * 100, 1)}% | Fertility R² = ${fmtNum(sc.fertility_r2 * 100, 1)}%`,
        higherBetter: false,
      },
      {
        label: "Swadesh Noun Advantage (d)",
        hint: "52 Swadesh concrete nouns vs. 60 controlled non-Swadesh nouns (ABTT)",
        get: (sc) => sc.pos_noun_swadesh_d,
        fmt: (v) => `d = ${fmtNum(v, 2)}`,
        sub: (sc) => `Fertility ANCOVA t = ${fmtNum(sc.fertility_ancova_t, 2)} (p = ${fmtP(sc.fertility_ancova_p)})`,
        higherBetter: true,
      },
    ],
  },
  {
    title: "Study 4 — Historical Phylogeny (ASJP v20) & RHM Resource Tiers",
    badge: "95 ASJP langs · block-perm",
    rows: [
      {
        label: "Within-Subfamily Phylogeny (LDND ρ)",
        hint: "Correlation with Jäger (2018) ASJP LDND phonetic distance within subfamilies",
        get: (sc) => sc.asjp_within_subfamily_ldnd_rho,
        fmt: (v) => `ρ = ${fmtNum(v, 2)}`,
        sub: (sc) => `NLD ρ = ${fmtNum(sc.asjp_within_subfamily_rho, 2)} (block p = ${fmtP(sc.asjp_within_subfamily_block_p)})`,
        higherBetter: true,
      },
      {
        label: "Cross-Script Subfamily Phylogeny",
        hint: "Genealogical signal across strictly disjoint scripts (e.g. Cyrillic vs. Latin)",
        get: (sc) => sc.asjp_cross_script_subfamily_rho,
        fmt: (v) => `ρ = ${fmtNum(v, 2)}`,
        sub: (sc) => `Bare-word subfamily ρ = ${fmtNum(sc.asjp_bare_subfamily_rho, 2)}`,
        higherBetter: true,
      },
      {
        label: "RHM Resource Asymmetry",
        hint: "High-resource (n=40) vs. lower-resource (n=95) mean cosine distance",
        get: (sc) => sc.rhm_low_res_dist - sc.rhm_high_res_dist,
        fmt: (v) => `Δ = ${v >= 0 ? "+" : ""}${fmtNum(v, 3)}`,
        sub: (sc) => `High ${fmtNum(sc.rhm_high_res_dist, 3)} vs. Low ${fmtNum(sc.rhm_low_res_dist, 3)} (p = ${fmtP(sc.rhm_resource_p)})`,
        higherBetter: null,
      },
    ],
  },
  {
    title: "Studies 5 & 6 — CLICS³ Colexification, Berlin & Kay Colors & Relational Offsets",
    badge: "5,050 pairs · 11 colors · 22 offsets",
    rows: [
      {
        label: "CLICS³ Colexification (Cohen's d)",
        hint: "Frequently colexified (≥3 families) vs. never-colexified concept pairs",
        get: (sc) => sc.colex_cohen_d,
        fmt: (v) => `d = ${fmtNum(v, 2)}`,
        sub: (sc) => `String-distinct d = ${fmtNum(sc.colex_string_distinct_d, 2)} | Within-cat ρ = ${fmtNum(sc.colex_within_cat_rho, 2)}`,
        higherBetter: true,
      },
      {
        label: "Berlin & Kay Color Hierarchy (|ρ|)",
        hint: "PC1 recovery of the 1969 evolutionary color sequence (10 canonical terms)",
        get: (sc) => (STATE.regime === "bare" ? sc.color_bk_rho_bare : sc.color_bk_rho_ctx),
        fmt: (v) => `|ρ| = ${fmtNum(v, 2)}`,
        sub: (sc) => `p = ${fmtP(STATE.regime === "bare" ? sc.color_bk_p_bare : sc.color_bk_p_ctx)} | PC1 var = ${fmtNum(sc.color_pc1_var_pct, 1)}%`,
        higherBetter: true,
      },
      {
        label: "Perturbation Coupling cos(ε_a, ε_b)",
        hint: "Doubly-centered semantic pair co-rotation vs. negative controls (~0)",
        get: (sc) => (STATE.regime === "bare" ? sc.offset_bare_coupling_sem : sc.offset_coupling_sem),
        fmt: (v) => `+${fmtNum(v, 2)}`,
        sub: (sc) => `Control ${fmtNum(sc.offset_coupling_ctrl, 2)} | p = ${fmtP(STATE.regime === "bare" ? sc.offset_bare_coupling_p : sc.offset_coupling_p)}`,
        higherBetter: true,
      },
    ],
  },
];

function renderScorecardTable() {
  const models = activeModels();
  const cols = models.length;
  const scs = models.map(getScorecard);
  const el = document.getElementById("compare-scorecard-table");

  let html = "";
  for (const group of SCORECARD_GROUPS) {
    html += `
      <div class="compare-group-header">
        <span>${group.title}</span>
        <span style="font-weight:500;color:var(--ink-muted);font-size:12px">${group.badge}</span>
      </div>
    `;
    for (const row of group.rows) {
      const vals = scs.map((sc) => row.get(sc));
      let bestIdx = -1;
      if (row.higherBetter === true) {
        bestIdx = vals.reduce((bi, v, i) => (v > vals[bi] ? i : bi), 0);
      } else if (row.higherBetter === false) {
        bestIdx = vals.reduce((bi, v, i) => (v < vals[bi] ? i : bi), 0);
      }

      html += `<div class="compare-row cols-${cols}">`;
      html += `
        <div class="compare-metric-label">
          <span class="title">${row.label}</span>
          <span class="hint">${row.hint}</span>
        </div>
      `;
      vals.forEach((v, i) => {
        const isBest = i === bestIdx && cols > 1;
        let deltaHtml = "";
        if (i > 0 && Number.isFinite(v) && Number.isFinite(vals[0])) {
          const diff = v - vals[0];
          const sign = diff >= 0 ? "+" : "";
          const good = row.higherBetter === null ? "" : (row.higherBetter ? (diff >= 0 ? "pos" : "neg") : (diff <= 0 ? "pos" : "neg"));
          deltaHtml = `<span class="delta-chip ${good}">${sign}${Math.abs(diff) >= 10 ? diff.toFixed(1) : diff.toFixed(2)} vs M1</span>`;
        }
        html += `
          <div class="compare-cell ${isBest ? "is-best" : ""}">
            <span class="compare-val">${row.fmt(v, scs[i])}</span>
            ${isBest ? `<span class="best-chip">Best</span>` : ""}
            ${deltaHtml}
            <span class="sub-val">${row.sub(scs[i])}</span>
          </div>
        `;
      });
      html += `</div>`;
    }
  }
  el.innerHTML = html;
}

function renderAllModelsRadar() {
  const allModels = STATE.manifest.models;
  const axes = [
    { name: "CSM (Centered)", get: (sc) => Math.min(sc.csm_ctx_centered / 3.0, 1.0) },
    { name: "Concept SS%", get: (sc) => Math.min(sc.ss_concept_ctx_pct / 75.0, 1.0) },
    { name: "Ortho Purity (1-R²)", get: (sc) => Math.max(0, 1.0 - sc.ortho_r2 * 3.0) },
    { name: "ASJP LDND ρ", get: (sc) => Math.max(0, sc.asjp_within_subfamily_ldnd_rho) },
    { name: "CLICS³ (d/1.6)", get: (sc) => Math.min(Math.max(0, sc.colex_cohen_d) / 1.6, 1.0) },
    { name: "Berlin & Kay |ρ|", get: (sc) => Math.max(0, sc.color_bk_rho_ctx) },
    { name: "Perturb. Coupling", get: (sc) => Math.min(Math.max(0, sc.offset_coupling_sem) / 0.25, 1.0) },
  ];
  const theta = [...axes.map((a) => a.name), axes[0].name];

  const traces = allModels.map((m) => {
    const sc = getScorecard(m);
    const r = axes.map((a) => Number(a.get(sc).toFixed(3)));
    r.push(r[0]);
    const isSel = STATE.selectedSlugs.slice(0, STATE.numCols).includes(m.slug);
    return {
      type: "scatterpolar",
      r,
      theta,
      fill: "toself",
      name: `${m.short_name} (L${sc.layer_index})`,
      line: { color: m.color, width: isSel ? 3 : 1.5, dash: isSel ? "solid" : "dot" },
      opacity: isSel ? 0.85 : 0.35,
    };
  });

  Plotly.newPlot(
    "plot-all-models-radar",
    traces,
    {
      ...BASE_LAYOUT,
      margin: { l: 40, r: 40, t: 24, b: 24 },
      polar: { radialaxis: { visible: true, range: [0, 1], tickfont: { size: 10 } } },
      legend: { orientation: "h", y: -0.15, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );
}

// ── Study 1 Plots ───────────────────────────────────────────────────────────

async function renderStudy1() {
  const models = activeModels();
  const folder = activeLayerFolder();

  // 1A: Layerwise normalized depth overlay
  const lwList = await Promise.all(models.map((m) => fetchModelJSON(m.slug, "layerwise_metrics.json")));
  const metric = STATE.lwMetric;
  const traces1a = [];
  models.forEach((m, idx) => {
    const lw = lwList[idx];
    if (!lw) return;
    const xs = lw.layers.map((l) => l.depth * 100);
    const ys = lw.layers.map((l) => {
      if (metric === "pos_pronouns") return l.category_convergence?.Pronouns ?? null;
      if (metric === "pos_body") return l.category_convergence?.Body ?? null;
      return l[metric] ?? null;
    });
    const hover = lw.layers.map((l, i) => `${m.short_name}<br>Layer ${l.layer}/${lw.num_layers - 1} (${Math.round(l.depth * 100)}%)<br>Value: ${fmtNum(ys[i], 3)}`);
    traces1a.push({
      x: xs,
      y: ys,
      text: hover,
      hoverinfo: "text",
      mode: "lines+markers",
      name: `${m.short_name} (${lw.num_layers}L)`,
      line: { color: m.color, width: 3 },
      marker: { size: 6, color: m.color },
    });
    // Peak CSM marker diamond
    const peakL = m.peak_layer;
    const peakRow = lw.layers.find((l) => l.layer === peakL);
    if (peakRow) {
      const py = metric === "pos_pronouns"
        ? peakRow.category_convergence?.Pronouns
        : metric === "pos_body"
          ? peakRow.category_convergence?.Body
          : peakRow[metric];
      traces1a.push({
        x: [peakRow.depth * 100],
        y: [py],
        mode: "markers",
        showlegend: false,
        hoverinfo: "text",
        text: [`${m.short_name} Peak CSM Layer (L${peakL}, ${Math.round(peakRow.depth * 100)}%)`],
        marker: { symbol: "diamond", size: 13, color: m.color, line: { color: "#ffffff", width: 2 } },
      });
    }
  });

  const yLabelMap = {
    csm_centered_ratio: "Centered CSM Ratio (Carrier)",
    bare_csm_centered_ratio: "Centered CSM Ratio (Bare Word)",
    csm_raw_ratio: "Raw CSM Ratio (Carrier)",
    convergence_mean: "Mean Cross-Lingual Cosine Similarity",
    ss_concept_pct: "Concept Variance Share (%)",
    ss_lang_pct: "Language-Shift Variance Share (%)",
    pr_concept: "Concept Manifold Participation Ratio",
    pr_lang: "Language-Shift Participation Ratio",
    pos_pronouns: "Pronoun Convergence (Mean Cosine)",
    pos_body: "Body-Part Convergence (Mean Cosine)",
  };
  Plotly.newPlot(
    "plot-layerwise-overlay",
    traces1a,
    {
      ...BASE_LAYOUT,
      xaxis: { title: "Normalized Transformer Depth (%)", range: [-3, 103], ticksuffix: "%", gridcolor: "#f0f0f4" },
      yaxis: { title: yLabelMap[metric] || metric, gridcolor: "#f0f0f4" },
      legend: { orientation: "h", y: 1.12, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );

  // 1B: Variance Partitioning (stacked) + Participation Ratio (grouped)
  const csmList = await Promise.all(models.map((m) => fetchModelJSON(m.slug, `${folder}/conceptual_store.json`)));
  const names = models.map((m) => m.short_name);
  const vdList = csmList.map((c) => (STATE.regime === "bare" ? c.bare_word.variance_decomposition : c.variance_decomposition));

  Plotly.newPlot(
    "plot-ss-partition",
    [
      { x: names, y: vdList.map((v) => v.ss_concept_pct), name: "Concept (μ_c)", type: "bar", marker: { color: "#2563eb" } },
      { x: names, y: vdList.map((v) => v.ss_lang_pct), name: "Language Shift (ℓ)", type: "bar", marker: { color: "#f59e0b" } },
      { x: names, y: vdList.map((v) => v.ss_resid_pct), name: "Interaction Residual (ε)", type: "bar", marker: { color: "#cbd5e1" } },
    ],
    {
      ...BASE_LAYOUT,
      barmode: "stack",
      yaxis: { title: "Variance Share (%)", range: [0, 102], gridcolor: "#f0f0f4" },
      legend: { orientation: "h", y: 1.15, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );

  Plotly.newPlot(
    "plot-pr-compare",
    [
      { x: names, y: vdList.map((v) => v.pr_concept), name: "Conceptual Manifold (PR_c)", type: "bar", marker: { color: "#059669" } },
      { x: names, y: vdList.map((v) => v.pr_lang), name: "Language Shift (PR_ℓ)", type: "bar", marker: { color: "#ef4444" } },
    ],
    {
      ...BASE_LAYOUT,
      barmode: "group",
      yaxis: { title: "Effective Dimensions (PR)", gridcolor: "#f0f0f4" },
      legend: { orientation: "h", y: 1.15, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );

  // 1C: Side-by-side 3D "water" manifold
  const waterList = await Promise.all(models.map((m) => fetchModelJSON(m.slug, `${folder}/sample_concept.json`)));
  const waterGrid = document.getElementById("grid-water-3d");
  waterGrid.className = `side-by-side cols-${models.length}`;
  waterGrid.innerHTML = models
    .map(
      (m, i) => `
      <div class="model-pane">
        <div class="model-pane-header">
          <span class="model-pane-title"><span class="model-dot" style="background:${m.color}"></span>${m.short_name}</span>
          <span class="model-pane-stat">L${getScorecard(m).layer_index} &middot; 30 langs</span>
        </div>
        <div id="plot-water-${i}" class="plot-box short"></div>
      </div>`
    )
    .join("");

  models.forEach((m, i) => {
    const w = waterList[i];
    if (!w) return;
    const pts = w.embedding_points || [];
    const transMap = Object.fromEntries((w.translations || []).map((t) => [t.lang, t.word]));
    const byFam = {};
    pts.forEach((p) => {
      const fam = p.family || "Unknown";
      (byFam[fam] = byFam[fam] || []).push(p);
    });
    const traces = Object.entries(byFam).map(([fam, list]) => ({
      type: "scatter3d",
      mode: "markers+text",
      name: fam,
      x: list.map((p) => p.x),
      y: list.map((p) => p.y),
      z: list.map((p) => p.z),
      text: list.map((p) => p.label.split("_")[0]),
      hovertext: list.map((p) => `${p.label} (${fam})<br>"${transMap[p.label] || ""}"`),
      hoverinfo: "text",
      textfont: { size: 9 },
      marker: { size: 5.5, color: FAMILY_COLORS[fam] || "#64748b", opacity: 0.9 },
    }));
    Plotly.newPlot(
      `plot-water-${i}`,
      traces,
      {
        paper_bgcolor: "rgba(0,0,0,0)",
        margin: { l: 8, r: 8, t: 8, b: 8 },
        showlegend: false,
        scene: {
          camera: { eye: { x: 1.65, y: 1.65, z: 1.35 } },
          xaxis: { title: { text: "PC1", font: { size: 10 } }, showticklabels: false },
          yaxis: { title: { text: "PC2", font: { size: 10 } }, showticklabels: false },
          zaxis: { title: { text: "PC3", font: { size: 10 } }, showticklabels: false },
        },
      },
      PLOTLY_3D_CFG
    );
  });
}

// ── Study 2 Plots ───────────────────────────────────────────────────────────

async function renderStudy2() {
  const models = activeModels();
  const folder = activeLayerFolder();
  const [convList, isoList] = await Promise.all([
    Promise.all(models.map((m) => fetchModelJSON(m.slug, `${folder}/swadesh_convergence.json`))),
    Promise.all(models.map((m) => fetchModelJSON(m.slug, `${folder}/isotropy_sensitivity.json`))),
  ]);

  // 2A: Category convergence grouped bar
  const catTraces = models.map((m, i) => {
    const ca = convList[i]?.category_anova?.per_category || {};
    let vals = CATEGORIES.map((c) => ca[c]?.mean ?? 0);
    if (STATE.catNorm === "z") {
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const sd = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length) || 1;
      vals = vals.map((v) => (v - mean) / sd);
    }
    return {
      x: CATEGORIES,
      y: vals,
      name: `${m.short_name} (η²=${fmtNum(convList[i]?.category_anova?.eta_pct, 1)}%)`,
      type: "bar",
      marker: { color: m.color },
    };
  });

  Plotly.newPlot(
    "plot-category-compare",
    catTraces,
    {
      ...BASE_LAYOUT,
      barmode: "group",
      yaxis: { title: STATE.catNorm === "z" ? "Z-Scored Convergence" : "Mean Cosine (ABTT k=3)", gridcolor: "#f0f0f4" },
      legend: { orientation: "h", y: 1.15, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );

  // 2B: Head-to-Head Concept Scatter (Model 1 vs Model 2)
  if (models.length >= 2 && convList[0] && convList[1]) {
    const m1 = models[0], m2 = models[1];
    const r1 = Object.fromEntries(convList[0].convergence_ranking_corrected.map((r) => [r.concept, r.mean_similarity]));
    const r2 = Object.fromEntries(convList[1].convergence_ranking_corrected.map((r) => [r.concept, r.mean_similarity]));
    const common = Object.keys(r1).filter((c) => c in r2);
    const rho = spearman(common.map((c) => r1[c]), common.map((c) => r2[c]));
    document.getElementById("concept-scatter-sub").textContent =
      `101 Swadesh concepts (${m1.short_name} vs. ${m2.short_name}) — Inter-model Spearman ρ = ${fmtNum(rho, 3)}`;

    const byCat = {};
    common.forEach((c) => {
      const cat = SWADESH_CAT_MAP[c] || "Other";
      (byCat[cat] = byCat[cat] || []).push(c);
    });
    const traces = Object.entries(byCat).map(([cat, list]) => ({
      type: "scatter",
      mode: "markers",
      name: cat,
      x: list.map((c) => r1[c]),
      y: list.map((c) => r2[c]),
      text: list.map((c) => `${c} (${cat})<br>${m1.short_name}: ${fmtNum(r1[c], 3)}<br>${m2.short_name}: ${fmtNum(r2[c], 3)}`),
      hoverinfo: "text",
      marker: { size: 8, color: CAT_COLORS[cat] || "#64748b", opacity: 0.85 },
    }));
    Plotly.newPlot(
      "plot-concept-head2head",
      traces,
      {
        ...BASE_LAYOUT,
        xaxis: { title: `${m1.short_name} Convergence (ABTT k=3)`, gridcolor: "#f0f0f4" },
        yaxis: { title: `${m2.short_name} Convergence (ABTT k=3)`, gridcolor: "#f0f0f4" },
        legend: { orientation: "h", y: 1.15, x: 0.5, xanchor: "center", font: { size: 10.5 } },
      },
      PLOTLY_CFG
    );
  }

  // 2C: ABTT sensitivity sweep
  const isoTraces = models.map((m, i) => {
    const res = isoList[i]?.results || [];
    return {
      x: res.map((r) => `k=${r.k}`),
      y: res.map((r) => r.mean_convergence),
      text: res.map((r) => `${m.short_name}<br>k=${r.k}<br>Mean conv: ${fmtNum(r.mean_convergence, 3)}<br>ρ vs k=3: ${fmtNum(r.spearman_vs_k3, 3)}`),
      hoverinfo: "text",
      mode: "lines+markers",
      name: m.short_name,
      line: { color: m.color, width: 3 },
      marker: { size: 8, color: m.color },
    };
  });
  Plotly.newPlot(
    "plot-abtt-compare",
    isoTraces,
    {
      ...BASE_LAYOUT,
      xaxis: { title: "Removed Top Principal Components (ABTT k)", gridcolor: "#f0f0f4" },
      yaxis: { title: "Mean Swadesh Convergence", gridcolor: "#f0f0f4" },
      legend: { orientation: "h", y: 1.12, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );
}

// ── Study 3 Plots ───────────────────────────────────────────────────────────

async function renderStudy3() {
  const models = activeModels();
  const folder = activeLayerFolder();
  const [convList, ctrlList] = await Promise.all([
    Promise.all(models.map((m) => fetchModelJSON(m.slug, `${folder}/swadesh_convergence.json`))),
    Promise.all(models.map((m) => fetchModelJSON(m.slug, `${folder}/improved_swadesh_comparison.json`))),
  ]);

  // 3A: Variance explained bar comparison
  const predictors = ["Semantic Category (η²)", "Orthography (R²)", "Phonetics (R²)", "Subword Fertility (R²)", "Word Length (R²)"];
  const traces3a = models.map((m, i) => {
    const sd = convList[i]?.surface_decomposition || {};
    const eta = convList[i]?.category_anova?.eta_pct ?? 0;
    return {
      x: predictors,
      y: [
        eta,
        (sd.orthographic?.r2 ?? 0) * 100,
        (sd.phonetic?.r2 ?? 0) * 100,
        (sd.fertility?.r2 ?? 0) * 100,
        (sd.word_length?.r2 ?? 0) * 100,
      ],
      name: m.short_name,
      type: "bar",
      marker: { color: m.color },
    };
  });
  Plotly.newPlot(
    "plot-confound-r2",
    traces3a,
    {
      ...BASE_LAYOUT,
      barmode: "group",
      yaxis: { title: "Variance Explained (%)", gridcolor: "#f0f0f4" },
      legend: { orientation: "h", y: 1.14, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );

  // 3B: Side-by-side POS-matched Swadesh vs Controlled Non-Swadesh boxplots
  const grid = document.getElementById("grid-swadesh-ctrl");
  grid.className = `side-by-side cols-${models.length}`;
  grid.innerHTML = models
    .map((m, i) => {
      const pn = ctrlList[i]?.pos_matched_nouns?.corrected || {};
      const fa = ctrlList[i]?.fertility_ancova || {};
      return `
        <div class="model-pane">
          <div class="model-pane-header">
            <span class="model-pane-title"><span class="model-dot" style="background:${m.color}"></span>${m.short_name}</span>
            <span class="model-pane-stat">d=${fmtNum(pn.cohen_d, 2)} &middot; ANCOVA t=${fmtNum(fa.fertility_t, 2)}</span>
          </div>
          <div id="plot-ctrl-${i}" class="plot-box short"></div>
          <div class="caption-note">
            Mean fertility: Swadesh <b>${fmtNum(fa.swadesh_noun_mean_fertility, 2)}</b> vs. Non-Swadesh <b>${fmtNum(fa.non_swadesh_noun_mean_fertility, 2)}</b> tok/w &middot;
            Fertility p = <code>${fmtP(fa.fertility_p)}</code> &middot; Swadesh|Fert p = <code>${fmtP(fa.swadesh_given_fertility_p)}</code>
          </div>
        </div>
      `;
    })
    .join("");

  models.forEach((m, i) => {
    const pn = ctrlList[i]?.pos_matched_nouns?.corrected;
    if (!pn) return;
    Plotly.newPlot(
      `plot-ctrl-${i}`,
      [
        { y: pn.swadesh_sims, name: "Swadesh Nouns (52)", type: "box", boxpoints: "all", jitter: 0.35, pointpos: 0, marker: { color: m.color, size: 4, opacity: 0.65 }, line: { color: m.color } },
        { y: pn.non_swadesh_sims, name: "Controlled Nouns (60)", type: "box", boxpoints: "all", jitter: 0.35, pointpos: 0, marker: { color: "#94a3b8", size: 4, opacity: 0.65 }, line: { color: "#64748b" } },
      ],
      {
        ...BASE_LAYOUT,
        margin: { l: 46, r: 14, t: 16, b: 36 },
        showlegend: false,
        yaxis: { title: "Convergence (ABTT k=3)", gridcolor: "#f0f0f4" },
      },
      PLOTLY_CFG
    );
  });
}

// ── Study 4 Plots ───────────────────────────────────────────────────────────

async function renderStudy4() {
  const models = activeModels();
  const folder = activeLayerFolder();
  const phyloList = await Promise.all(models.map((m) => fetchModelJSON(m.slug, `${folder}/phylogenetic.json`)));

  // 4A: Side-by-side ASJP scatter
  const asjpGrid = document.getElementById("grid-asjp-scatter");
  asjpGrid.className = `side-by-side cols-${models.length}`;
  asjpGrid.innerHTML = models
    .map((m, i) => {
      const sc = getScorecard(m);
      return `
        <div class="model-pane">
          <div class="model-pane-header">
            <span class="model-pane-title"><span class="model-dot" style="background:${m.color}"></span>${m.short_name}</span>
            <span class="model-pane-stat">LDND ρ=${fmtNum(sc.asjp_within_subfamily_ldnd_rho, 2)} &middot; X-scr ρ=${fmtNum(sc.asjp_cross_script_subfamily_rho, 2)}</span>
          </div>
          <div id="plot-asjp-${i}" class="plot-box short"></div>
        </div>
      `;
    })
    .join("");

  models.forEach((m, idx) => {
    const p = phyloList[idx];
    const mantel = STATE.regime === "bare" ? p?.mantel_test_bare_word : p?.mantel_test;
    const asjpMat = p?.mantel_test?.asjp_distance_matrix;
    const embMat = mantel?.embedding_distance_subset;
    const langs = mantel?.languages || [];
    if (!asjpMat || !embMat) return;

    const famMap = {};
    (p.mds?.coordinates || []).forEach((c) => { famMap[c.lang] = c.family; });

    const wsX = [], wsY = [], ieX = [], ieY = [], bfX = [], bfY = [];
    for (let i = 0; i < langs.length; i++) {
      for (let j = i + 1; j < langs.length; j++) {
        const fa = famMap[langs[i]] || "Unknown";
        const fb = famMap[langs[j]] || "Unknown";
        const ax = asjpMat[i][j], ey = embMat[i][j];
        if (fa === fb && fa !== "Unknown") {
          wsX.push(ax); wsY.push(ey);
        } else if (fa.startsWith("IE:") && fb.startsWith("IE:")) {
          ieX.push(ax); ieY.push(ey);
        } else {
          // Downsample dense background slightly for silky 60fps interaction
          if ((i * 31 + j) % 3 === 0) { bfX.push(ax); bfY.push(ey); }
        }
      }
    }

    Plotly.newPlot(
      `plot-asjp-${idx}`,
      [
        { x: bfX, y: bfY, mode: "markers", name: "Between-Family", marker: { size: 3.5, color: "#cbd5e1", opacity: 0.45 } },
        { x: ieX, y: ieY, mode: "markers", name: "Cross-Branch IE", marker: { size: 4.5, color: "#f59e0b", opacity: 0.65 } },
        { x: wsX, y: wsY, mode: "markers", name: "Same Subfamily", marker: { size: 5.5, color: m.color, opacity: 0.9 } },
      ],
      {
        ...BASE_LAYOUT,
        margin: { l: 48, r: 12, t: 10, b: 42 },
        xaxis: { title: "ASJP Phonetic Distance (NLD)", gridcolor: "#f0f0f4" },
        yaxis: { title: "Embedding Cosine Distance", gridcolor: "#f0f0f4" },
        legend: { orientation: "h", y: 1.15, x: 0.5, xanchor: "center", font: { size: 10 } },
      },
      PLOTLY_CFG
    );
  });

  // 4B: Side-by-side 2D MDS or Dendrogram
  const mapGrid = document.getElementById("grid-phylo-map");
  mapGrid.className = `side-by-side cols-${models.length}`;
  mapGrid.innerHTML = models
    .map(
      (m, i) => `
      <div class="model-pane">
        <div class="model-pane-header">
          <span class="model-pane-title"><span class="model-dot" style="background:${m.color}"></span>${m.short_name}</span>
          <span class="model-pane-stat">${STATE.phyloView === "mds" ? "135-lang 2D MDS" : "UPGMA Dendrogram"}</span>
        </div>
        <div id="plot-phylo-${i}" class="plot-box short"></div>
      </div>`
    )
    .join("");

  models.forEach((m, idx) => {
    const p = phyloList[idx];
    if (!p) return;
    if (STATE.phyloView === "mds") {
      const coords = p.mds?.coordinates || [];
      const byFam = {};
      coords.forEach((c) => { (byFam[c.family] = byFam[c.family] || []).push(c); });
      const traces = Object.entries(byFam).map(([fam, list]) => ({
        type: "scatter",
        mode: "markers",
        name: fam,
        x: list.map((c) => c.dim0),
        y: list.map((c) => c.dim1),
        text: list.map((c) => `${c.lang} (${fam})`),
        hoverinfo: "text",
        marker: { size: 6.5, color: FAMILY_COLORS[fam] || "#64748b", opacity: 0.88 },
      }));
      Plotly.newPlot(
        `plot-phylo-${idx}`,
        traces,
        {
          ...BASE_LAYOUT,
          margin: { l: 34, r: 12, t: 10, b: 30 },
          showlegend: false,
          xaxis: { title: "MDS 1", gridcolor: "#f0f0f4" },
          yaxis: { title: "MDS 2", gridcolor: "#f0f0f4" },
        },
        PLOTLY_CFG
      );
    } else {
      const segs = p.dendrogram?.tree_segments || [];
      const leaves = p.dendrogram?.leaf_positions || [];
      const lx = [], ly = [];
      segs.forEach((s) => { lx.push(s.x0, s.x1, null); ly.push(s.y0, s.y1, null); });
      Plotly.newPlot(
        `plot-phylo-${idx}`,
        [
          { x: lx, y: ly, mode: "lines", line: { color: "#94a3b8", width: 1 }, hoverinfo: "none", showlegend: false },
          {
            x: leaves.map((l) => l.x),
            y: leaves.map((l) => l.y),
            mode: "markers",
            text: leaves.map((l) => `${l.lang} (${l.family})`),
            hoverinfo: "text",
            marker: { size: 5.5, color: leaves.map((l) => FAMILY_COLORS[l.family] || "#64748b") },
            showlegend: false,
          },
        ],
        {
          ...BASE_LAYOUT,
          margin: { l: 42, r: 10, t: 10, b: 28 },
          xaxis: { showticklabels: false, title: "135 Languages (colored by family)" },
          yaxis: { title: "Cosine Distance", gridcolor: "#f0f0f4" },
        },
        PLOTLY_CFG
      );
    }
  });
}

// ── Study 5 Plots ───────────────────────────────────────────────────────────

async function renderStudy5() {
  const models = activeModels();
  const folder = activeLayerFolder();
  const colexList = await Promise.all(models.map((m) => fetchModelJSON(m.slug, `${folder}/colexification.json`)));

  // 5A: Frequency tiers curve
  const tierKeys = ["zero_fam", "one_fam", "ge3_fam", "ge5_fam", "ge10_fam"];
  const tierLabels = ["0 fam (Never)", "1 fam (Homophony)", "≥3 fam (CLICS³)", "≥5 fam", "≥10 fam (Universal)"];

  const traces5a = models.map((m, i) => {
    const t = colexList[i]?.tiers || {};
    const base = t.zero_fam?.mean ?? 0;
    const ys = tierKeys.map((k) => {
      const val = t[k]?.mean ?? 0;
      return STATE.colexNorm === "delta" ? val - base : val;
    });
    return {
      x: tierLabels,
      y: ys,
      mode: "lines+markers",
      name: `${m.short_name} (d=${fmtNum(colexList[i]?.cohen_d, 2)})`,
      line: { color: m.color, width: 3 },
      marker: { size: 8, color: m.color },
    };
  });

  Plotly.newPlot(
    "plot-colex-tiers",
    traces5a,
    {
      ...BASE_LAYOUT,
      yaxis: { title: STATE.colexNorm === "delta" ? "Δ Cosine Similarity vs. 0-Fam Baseline" : "Mean Within-Language Cosine Similarity", gridcolor: "#f0f0f4" },
      legend: { orientation: "h", y: 1.15, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );

  // 5B: Control Robustness (Cohen's d across 7 controls)
  const ctrlLabels = ["All Pairs", "String-Distinct", "Cognate-Excl.", "Within-Cat", "Same-POS", "Bare String-Dist.", "Centroid (Ctx)"];
  const traces5b = models.map((m, i) => {
    const c = colexList[i];
    const ctrls = c?.controls || {};
    return {
      x: ctrlLabels,
      y: [
        c?.cohen_d ?? 0,
        ctrls.string_distinct?.cohen_d ?? 0,
        ctrls.cognate_excluded?.cohen_d ?? 0,
        ctrls.within_category?.cohen_d ?? 0,
        ctrls.same_pos?.cohen_d ?? 0,
        ctrls.bare_string_distinct?.cohen_d ?? 0,
        ctrls.centroid_ctx?.cohen_d ?? 0,
      ],
      name: m.short_name,
      type: "bar",
      marker: { color: m.color },
    };
  });

  Plotly.newPlot(
    "plot-colex-controls",
    traces5b,
    {
      ...BASE_LAYOUT,
      barmode: "group",
      yaxis: { title: "Effect Size (Cohen's d)", gridcolor: "#f0f0f4" },
      legend: { orientation: "h", y: 1.15, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );
}

// ── Study 6 Plots ───────────────────────────────────────────────────────────

async function renderColorLayersSync() {
  const models = activeModels();
  const colorLayersList = await Promise.all(models.map((m) => fetchModelJSON(m.slug, "color_circle_layers.json")));
  const targetDepth = STATE.colorDepthPct / 100.0;
  document.getElementById("color-depth-readout").textContent = `Depth ${STATE.colorDepthPct}%`;

  const grid = document.getElementById("grid-color-3d");
  if (grid.children.length !== models.length || grid.dataset.slugs !== models.map((m) => m.slug).join(",")) {
    grid.className = `side-by-side cols-${models.length}`;
    grid.dataset.slugs = models.map((m) => m.slug).join(",");
    grid.innerHTML = models
      .map(
        (m, i) => `
        <div class="model-pane">
          <div class="model-pane-header">
            <span class="model-pane-title"><span class="model-dot" style="background:${m.color}"></span>${m.short_name}</span>
            <span class="model-pane-stat" id="color-stat-${i}">—</span>
          </div>
          <div id="plot-color-${i}" class="plot-box short"></div>
        </div>`
      )
      .join("");
  }

  models.forEach((m, i) => {
    const cl = colorLayersList[i];
    if (!cl) return;
    const sampled = cl.sampled_layers || Object.keys(cl.layers).map(Number).sort((a, b) => a - b);
    // Find nearest sampled layer to targetDepth
    let bestL = sampled[0];
    let bestDiff = Infinity;
    for (const l of sampled) {
      const d = l / Math.max(cl.num_layers - 1, 1);
      if (Math.abs(d - targetDepth) < bestDiff) {
        bestDiff = Math.abs(d - targetDepth);
        bestL = l;
      }
    }
    const layerData = cl.layers[String(bestL)];
    if (!layerData) return;

    const bk = layerData.berlin_kay_stats || {};
    const cents = layerData.centroids || [];
    const perLang = layerData.per_language || [];

    // Compute per-language centering in 3D space (e_{c,l} - l_hat) so users can peel off language shifts live
    const byLang = {};
    perLang.forEach((p) => {
      const b = (byLang[p.l] = byLang[p.l] || { sx: 0, sy: 0, sz: 0, n: 0 });
      b.sx += p.x; b.sy += p.y; b.sz += p.z; b.n += 1;
    });
    const perLangCentered = perLang.map((p) => {
      const b = byLang[p.l];
      return { ...p, x: p.x - b.sx / b.n, y: p.y - b.sy / b.n, z: p.z - b.sz / b.n };
    });

    // Live Cluster SNR (prefer precomputed exact SNR, fallback to client calculation)
    const snrVal = STATE.colorView === "centered"
      ? layerData.cluster_snr_centered
      : layerData.cluster_snr_raw;
    const snrTag = snrVal !== undefined && snrVal !== null ? ` · SNR=${fmtNum(snrVal, 2)}` : "";

    const statEl = document.getElementById(`color-stat-${i}`);
    if (statEl) {
      statEl.textContent = `L${bestL}/${cl.num_layers - 1} · B&K |ρ|=${fmtNum(bk.spearman_rho_canonical, 2)}${snrTag}`;
    }

    const traces = [];
    if (STATE.colorView !== "centroids") {
      const cloud = STATE.colorView === "centered" ? perLangCentered : perLang;
      traces.push({
        type: "scatter3d",
        mode: "markers",
        name: "Languages",
        x: cloud.map((p) => p.x),
        y: cloud.map((p) => p.y),
        z: cloud.map((p) => p.z),
        text: cloud.map((p) => `${p.c} (${p.l})`),
        hoverinfo: "text",
        marker: {
          size: 2.6,
          color: cloud.map((p) => COLOR_HEX[p.c] || "#64748b"),
          opacity: STATE.colorView === "centered" ? 0.48 : 0.35,
        },
        showlegend: false,
      });
    }

    // In Centroids Only mode, connect the chromatic hue ring (red->orange->yellow->green->blue->purple->pink->red)
    if (STATE.colorView === "centroids") {
      const byName = Object.fromEntries(cents.map((c) => [c.label, c]));
      const hueRing = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "red"]
        .map((k) => byName[k])
        .filter(Boolean);
      if (hueRing.length >= 4) {
        traces.push({
          type: "scatter3d",
          mode: "lines",
          x: hueRing.map((c) => c.x),
          y: hueRing.map((c) => c.y),
          z: hueRing.map((c) => c.z),
          line: { color: "#cbd5e1", width: 2.5, dash: "dot" },
          hoverinfo: "none",
          showlegend: false,
        });
      }
    }

    traces.push({
      type: "scatter3d",
      mode: "markers+text",
      name: "Centroids",
      x: cents.map((c) => c.x),
      y: cents.map((c) => c.y),
      z: cents.map((c) => c.z),
      text: cents.map((c) => c.label),
      textposition: "top center",
      textfont: { size: STATE.colorView === "centroids" ? 12 : 10.5, color: "#1d1d1f" },
      marker: {
        size: STATE.colorView === "centroids" ? 11 : 8.5,
        color: cents.map((c) => COLOR_HEX[c.label] || "#64748b"),
        line: { color: "#1d1d1f", width: 1.5 },
      },
      showlegend: false,
    });

    Plotly.react(
      `plot-color-${i}`,
      traces,
      {
        paper_bgcolor: "rgba(0,0,0,0)",
        margin: { l: 8, r: 8, t: 8, b: 8 },
        scene: {
          camera: { eye: { x: 1.65, y: 1.65, z: 1.35 } },
          xaxis: { title: { text: "PC1", font: { size: 10 } }, showticklabels: false },
          yaxis: { title: { text: "PC2", font: { size: 10 } }, showticklabels: false },
          zaxis: { title: { text: "PC3", font: { size: 10 } }, showticklabels: false },
        },
      },
      PLOTLY_3D_CFG
    );
  });
}

async function renderStudy6() {
  await renderColorLayersSync();

  const models = activeModels();
  const folder = activeLayerFolder();
  const offsetList = await Promise.all(models.map((m) => fetchModelJSON(m.slug, `${folder}/offset_invariance.json`)));

  // 6B Top: Side-by-side Offset Consistency vs Centroid Norm
  const grid = document.getElementById("grid-offset-scatter");
  grid.className = `side-by-side cols-${models.length}`;
  grid.innerHTML = models
    .map((m, i) => {
      const s = STATE.regime === "bare" ? offsetList[i]?.bare_summary : offsetList[i]?.summary;
      return `
        <div class="model-pane">
          <div class="model-pane-header">
            <span class="model-pane-title"><span class="model-dot" style="background:${m.color}"></span>${m.short_name}</span>
            <span class="model-pane-stat">Resid d=${fmtNum(s?.linear_resid_d, 2)} &middot; p=${fmtP(s?.linear_resid_p)}</span>
          </div>
          <div id="plot-offset-${i}" class="plot-box short"></div>
        </div>
      `;
    })
    .join("");

  models.forEach((m, i) => {
    const o = offsetList[i];
    if (!o) return;
    const pairs = STATE.regime === "bare" ? o.bare_word_pairs : o.pairs;
    const sem = pairs.filter((p) => !p.is_control);
    const ctrl = pairs.filter((p) => p.is_control);

    Plotly.newPlot(
      `plot-offset-${i}`,
      [
        {
          x: sem.map((p) => p.centroid_offset_norm),
          y: sem.map((p) => p.mean_consistency),
          text: sem.map((p) => `${p.concept_a}→${p.concept_b}<br>Cons: ${fmtNum(p.mean_consistency, 3)}<br>Coupling: ${fmtNum(p.perturbation_coupling, 3)}`),
          hoverinfo: "text",
          mode: "markers",
          name: "Semantic Pairs (15)",
          marker: { size: 9, color: m.color, opacity: 0.9 },
        },
        {
          x: ctrl.map((p) => p.centroid_offset_norm),
          y: ctrl.map((p) => p.mean_consistency),
          text: ctrl.map((p) => `${p.concept_a}→${p.concept_b} (Control)<br>Cons: ${fmtNum(p.mean_consistency, 3)}<br>Coupling: ${fmtNum(p.perturbation_coupling, 3)}`),
          hoverinfo: "text",
          mode: "markers",
          name: "Negative Controls (7)",
          marker: { size: 9, symbol: "x", color: "#64748b", line: { width: 2 } },
        },
      ],
      {
        ...BASE_LAYOUT,
        margin: { l: 48, r: 12, t: 12, b: 42 },
        xaxis: { title: "Centroid Separation Norm D", gridcolor: "#f0f0f4" },
        yaxis: { title: "Offset Consistency S(a, b)", gridcolor: "#f0f0f4" },
        legend: { orientation: "h", y: 1.15, x: 0.5, xanchor: "center", font: { size: 10.5 } },
      },
      PLOTLY_CFG
    );
  });

  // 6B Bottom: Doubly-Centered Perturbation Coupling Grouped Bar
  const names = models.map((m) => m.short_name);
  const summaries = offsetList.map((o) => (STATE.regime === "bare" ? o?.bare_summary : o?.summary) || {});
  Plotly.newPlot(
    "plot-coupling-compare",
    [
      { x: names, y: summaries.map((s) => s.coupling_sem_mean ?? 0), name: "Semantic Pairs (15)", type: "bar", marker: { color: "#2563eb" } },
      { x: names, y: summaries.map((s) => s.coupling_ctrl_mean ?? 0), name: "Negative Controls (7)", type: "bar", marker: { color: "#94a3b8" } },
    ],
    {
      ...BASE_LAYOUT,
      barmode: "group",
      yaxis: { title: "Mean Perturbation Coupling cos(ε_a, ε_b)", zeroline: true, zerolinecolor: "#1d1d1f", gridcolor: "#f0f0f4" },
      legend: { orientation: "h", y: 1.14, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CFG
  );
}

// ── Master Render & Event Wiring ────────────────────────────────────────────

async function renderAll() {
  renderSelectors();
  renderHeroCards();
  renderScorecardTable();
  renderAllModelsRadar();
  await Promise.all([
    renderStudy1(),
    renderStudy2(),
    renderStudy3(),
    renderStudy4(),
    renderStudy5(),
    renderStudy6(),
  ]);
}

function wireControls() {
  document.querySelectorAll("#cols-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.numCols = Number(btn.dataset.cols);
      document.querySelectorAll("#cols-toggle button").forEach((b) => b.classList.toggle("active", b === btn));
      renderAll();
    });
  });

  document.querySelectorAll("#layer-mode-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.layerMode = btn.dataset.layer;
      document.querySelectorAll("#layer-mode-toggle button").forEach((b) => b.classList.toggle("active", b === btn));
      renderAll();
    });
  });

  document.querySelectorAll("#regime-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.regime = btn.dataset.regime;
      document.querySelectorAll("#regime-toggle button").forEach((b) => b.classList.toggle("active", b === btn));
      renderAll();
    });
  });

  document.getElementById("lw-metric-select").addEventListener("change", (e) => {
    STATE.lwMetric = e.target.value;
    renderStudy1();
  });

  document.querySelectorAll("#cat-norm-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.catNorm = btn.dataset.norm;
      document.querySelectorAll("#cat-norm-toggle button").forEach((b) => b.classList.toggle("active", b === btn));
      renderStudy2();
    });
  });

  document.querySelectorAll("#phylo-view-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.phyloView = btn.dataset.view;
      document.querySelectorAll("#phylo-view-toggle button").forEach((b) => b.classList.toggle("active", b === btn));
      renderStudy4();
    });
  });

  document.querySelectorAll("#colex-norm-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.colexNorm = btn.dataset.norm;
      document.querySelectorAll("#colex-norm-toggle button").forEach((b) => b.classList.toggle("active", b === btn));
      renderStudy5();
    });
  });

  document.querySelectorAll("#color-view-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.colorView = btn.dataset.view;
      document.querySelectorAll("#color-view-toggle button").forEach((b) => b.classList.toggle("active", b === btn));
      renderColorLayersSync();
    });
  });

  const slider = document.getElementById("color-depth-slider");
  slider.addEventListener("input", () => {
    STATE.colorDepthPct = Number(slider.value);
    renderColorLayersSync();
  });

  const playBtn = document.getElementById("color-play-btn");
  playBtn.addEventListener("click", () => {
    if (STATE.colorTimer) {
      clearInterval(STATE.colorTimer);
      STATE.colorTimer = null;
      playBtn.textContent = "▶ Animate Depth";
      playBtn.classList.remove("active");
    } else {
      playBtn.textContent = "❚❚ Pause";
      playBtn.classList.add("active");
      STATE.colorTimer = setInterval(() => {
        STATE.colorDepthPct = (STATE.colorDepthPct + 10) % 110;
        slider.value = STATE.colorDepthPct;
        renderColorLayersSync();
      }, 650);
    }
  });
}

async function init() {
  try {
    const resp = await fetch("data/models_manifest.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    STATE.manifest = await resp.json();
    STATE.manifest.models.forEach((m) => {
      STATE.modelsBySlug[m.slug] = m;
    });

    const nModels = STATE.manifest.models.length;
    document.getElementById("manifest-count-badge").textContent = `${nModels} Model${nModels === 1 ? "" : "s"} Ready`;
    STATE.numCols = nModels >= 3 ? 3 : Math.min(2, nModels);
    document.querySelectorAll("#cols-toggle button").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.cols) === STATE.numCols);
      if (Number(b.dataset.cols) > nModels) b.disabled = true;
    });

    STATE.selectedSlugs = STATE.manifest.default_compare.slice();
    while (STATE.selectedSlugs.length < 3 && nModels > 0) {
      STATE.selectedSlugs.push(STATE.manifest.models[STATE.selectedSlugs.length % nModels].slug);
    }

    wireControls();
    await renderAll();
  } catch (err) {
    console.error(err);
    document.getElementById("model-hero-cards").innerHTML =
      `<div class="loading-banner">Error loading <code>data/models_manifest.json</code>: ${err.message}</div>`;
  }
}

document.addEventListener("DOMContentLoaded", init);
