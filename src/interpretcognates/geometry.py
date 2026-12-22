"""Vectorized geometric and statistical analyses for InterpretCognates (Studies 1–6).

Every statistic and control in the study is computed deterministically from model
hidden states and external linguistic datasets — zero hardcoded values.
"""

from __future__ import annotations

import re
import unicodedata
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp_stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.manifold import MDS

from .corpora import (
    BERLIN_KAY_STAGES,
    CONCEPT_TO_CATEGORY,
    Corpus,
    DEFAULT_OFFSET_PAIRS,
    HIGH_RESOURCE_LANGUAGES,
    LANGUAGE_FAMILY_MAP,
    NON_SWADESH_SEMI_ABSTRACT_8,
    SEMANTIC_OFFSET_CONTROL_PAIRS,
    SWADESH_CATEGORIES,
    SWADESH_CONCRETE_NOUNS,
    SWADESH_POS,
    classify_language_pair_tier,
    compute_asjp_matrices,
    language_script,
    load_clics_frequencies,
    normalized_edit_distance,
)


# ---------------------------------------------------------------------------
# Basic vector helpers
# ---------------------------------------------------------------------------

def l2_normalize(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.clip(norms, eps, None)


def cohen_d(a: Sequence[float], b: Sequence[float]) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    n1, n2 = len(aa), len(bb)
    if n1 < 2 or n2 < 2:
        return 0.0
    v1 = float(np.var(aa, ddof=1))
    v2 = float(np.var(bb, ddof=1))
    pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    return float((np.mean(aa) - np.mean(bb)) / pooled) if pooled > 1e-12 else 0.0


def abtt_correct(vectors: np.ndarray | Sequence[np.ndarray], k: int = 3) -> np.ndarray:
    """All-but-the-Top (Mu & Viswanath 2018) isotropy correction: remove mean + top-k PCs."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr.astype(np.float32)
    centered = arr - arr.mean(axis=0, keepdims=True)
    if k <= 0:
        return centered.astype(np.float32)
    k_eff = min(k, centered.shape[0] - 1, centered.shape[1])
    if k_eff <= 0:
        return centered.astype(np.float32)
    pca = PCA(n_components=k_eff, svd_solver="full")
    pca.fit(centered)
    comps = pca.components_  # (k_eff, D)
    proj = (centered @ comps.T) @ comps
    return (centered - proj).astype(np.float32)


def sentence_similarity_matrix(vectors: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    normed = l2_normalize(np.asarray(vectors, dtype=np.float64))
    return np.clip(normed @ normed.T, -1.0, 1.0)


def flag_embedding_outliers(array: np.ndarray, iqr_factor: float = 3.0) -> np.ndarray:
    norms = np.linalg.norm(array, axis=1)
    q1, q3 = np.percentile(norms, [25, 75])
    iqr = q3 - q1
    return (norms >= max(q1 - iqr_factor * iqr, 1e-6)) & (norms <= q3 + iqr_factor * iqr)


def project_embeddings(vectors: np.ndarray | Sequence[np.ndarray], labels: Sequence[str]) -> List[Dict[str, Any]]:
    arr = np.asarray(vectors, dtype=np.float64)
    n = arr.shape[0]
    if n < 2:
        return [{"label": labels[0], "x": 0.0, "y": 0.0, "z": 0.0}] if n == 1 else []
    n_comp = min(3, n, arr.shape[1])
    inliers = flag_embedding_outliers(arr)
    if int(inliers.sum()) >= max(n_comp + 1, 4):
        pca = PCA(n_components=n_comp).fit(arr[inliers])
        proj = pca.transform(arr)
    else:
        proj = PCA(n_components=n_comp).fit_transform(arr)
    return [
        {
            "label": labels[i],
            "x": float(proj[i, 0]),
            "y": float(proj[i, 1]) if n_comp >= 2 else 0.0,
            "z": float(proj[i, 2]) if n_comp >= 3 else 0.0,
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Study 1a: Two-Way Additive Decomposition, Participation Ratio, & CSM
# ---------------------------------------------------------------------------

def embeddings_dict_to_tensor(
    concept_embeddings: Dict[str, Dict[str, np.ndarray]],
    concepts: Sequence[str],
    languages: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert {concept: {lang: vec}} to (E[C, L, D], present[C, L])."""
    dim = None
    for c in concepts:
        for l in languages:
            v = concept_embeddings.get(c, {}).get(l)
            if v is not None:
                dim = len(v)
                break
        if dim is not None:
            break
    if dim is None:
        raise ValueError("No embeddings found in concept_embeddings.")

    C, L = len(concepts), len(languages)
    E = np.zeros((C, L, dim), dtype=np.float64)
    present = np.zeros((C, L), dtype=bool)
    for ci, c in enumerate(concepts):
        lmap = concept_embeddings.get(c, {})
        for li, l in enumerate(languages):
            v = lmap.get(l)
            if v is not None:
                E[ci, li] = v
                present[ci, li] = True
    return E, present


def compute_participation_ratio(matrix: np.ndarray) -> Dict[str, float]:
    """Compute eigenvalue Participation Ratio PR = (sum lambda)^2 / sum(lambda^2) and top-10% share.

    matrix: (N_samples, D) — rows are centered vectors (e.g., language shifts or concept centroids).
    """
    X = np.asarray(matrix, dtype=np.float64)
    if X.shape[0] < 2:
        return {"pr": 0.0, "top10_var_pct": 0.0, "n_samples": int(X.shape[0])}
    Xc = X - X.mean(axis=0, keepdims=True)
    # Gram trick when N < D for speed & exact eigenvalues
    s = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
    eigvals = s ** 2
    eigvals = eigvals[eigvals > 1e-12]
    if eigvals.size == 0:
        return {"pr": 0.0, "top10_var_pct": 0.0, "n_samples": int(X.shape[0])}
    total = float(np.sum(eigvals))
    pr = float((total ** 2) / np.sum(eigvals ** 2))
    top10 = float(100.0 * np.sum(eigvals[:10]) / total)
    return {"pr": pr, "top10_var_pct": top10, "n_samples": int(X.shape[0])}


def compute_two_way_decomposition(
    E: np.ndarray,
    present: np.ndarray,
) -> Dict[str, Any]:
    """Two-way Concept × Language additive sum-of-squares partition and Participation Ratios.

    e_{c,l} = e_bar + mu_c + ell_l + eps_{c,l}
    Works cleanly even with minor missingness by using masked marginal means.
    """
    C, L, D = E.shape
    mask = present[:, :, None]
    n_obs = int(present.sum())
    if n_obs < 4:
        return {
            "ss_concept_pct": 0.0, "ss_lang_pct": 0.0, "ss_resid_pct": 100.0,
            "pr_lang": 0.0, "pr_concept": 0.0, "pr_lang_top10_pct": 0.0, "pr_concept_top10_pct": 0.0,
        }

    grand = E[present].mean(axis=0)  # (D,)
    E_centered = np.where(mask, E - grand[None, None, :], 0.0)

    c_counts = present.sum(axis=1)  # (C,)
    l_counts = present.sum(axis=0)  # (L,)
    mu_c = np.zeros((C, D), dtype=np.float64)
    valid_c = c_counts > 0
    mu_c[valid_c] = E_centered[valid_c].sum(axis=1) / c_counts[valid_c, None]

    ell_l = np.zeros((L, D), dtype=np.float64)
    valid_l = l_counts > 0
    ell_l[valid_l] = E_centered[:, valid_l, :].sum(axis=0) / l_counts[valid_l, None]

    # Residual eps_{c,l} = (e_{c,l} - grand) - mu_c - ell_l
    resid = np.where(mask, E_centered - mu_c[:, None, :] - ell_l[None, :, :], 0.0)

    ss_total = float(np.sum(E_centered ** 2))
    # Weighted sums of squares across observed cells
    ss_concept = float(np.sum(c_counts[:, None] * (mu_c ** 2)))
    ss_lang = float(np.sum(l_counts[:, None] * (ell_l ** 2)))
    ss_resid = float(np.sum(resid ** 2))

    # For balanced or nearly-balanced grids, normalize to ss_concept + ss_lang + ss_resid
    denom = ss_concept + ss_lang + ss_resid
    if denom <= 1e-12:
        denom = max(ss_total, 1e-12)

    pr_lang_info = compute_participation_ratio(ell_l[valid_l])
    pr_concept_info = compute_participation_ratio(mu_c[valid_c])

    return {
        "ss_concept_pct": float(100.0 * ss_concept / denom),
        "ss_lang_pct": float(100.0 * ss_lang / denom),
        "ss_resid_pct": float(100.0 * ss_resid / denom),
        "ss_total": ss_total,
        "pr_lang": pr_lang_info["pr"],
        "pr_lang_top10_pct": pr_lang_info["top10_var_pct"],
        "pr_concept": pr_concept_info["pr"],
        "pr_concept_top10_pct": pr_concept_info["top10_var_pct"],
    }


def _csm_from_tensor(
    E: np.ndarray,
    present: np.ndarray,
    *,
    disjoint_script_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized CSM between/within cosine distance ratio.

    Returns (ratio, mean_within, mean_between, per_concept_within_means, per_concept_counts, centroids_unit).
    """
    C, L, _D = E.shape
    per_c_within_sum = []
    per_c_within_cnt = []
    centroids = []
    for ci in range(C):
        idx = np.where(present[ci])[0]
        if idx.size < 2:
            continue
        V = E[ci, idx, :]
        Vn = l2_normalize(V)
        sim = np.clip(Vn @ Vn.T, -1.0, 1.0)
        dist = 1.0 - sim
        if disjoint_script_mask is not None:
            sub_mask = disjoint_script_mask[np.ix_(idx, idx)]
            iu_mask = np.triu(sub_mask, k=1)
            vals = dist[iu_mask]
        else:
            iu = np.triu_indices(idx.size, k=1)
            vals = dist[iu]
        if vals.size == 0:
            continue
        per_c_within_sum.append(float(vals.sum()))
        per_c_within_cnt.append(int(vals.size))
        centroids.append(V.mean(axis=0))

    if len(centroids) < 2:
        return 0.0, 0.0, 0.0, np.zeros(0), np.zeros(0), np.zeros((0, 1))

    w_sum = np.array(per_c_within_sum, dtype=np.float64)
    w_cnt = np.array(per_c_within_cnt, dtype=np.float64)
    mean_within = float(w_sum.sum() / max(w_cnt.sum(), 1.0))

    cent_arr = l2_normalize(np.array(centroids, dtype=np.float64))
    cent_sim = np.clip(cent_arr @ cent_arr.T, -1.0, 1.0)
    m = cent_arr.shape[0]
    iu = np.triu_indices(m, k=1)
    mean_between = float((1.0 - cent_sim[iu]).mean())
    ratio = float(mean_between / mean_within) if mean_within > 1e-12 else 0.0
    return ratio, mean_within, mean_between, w_sum, w_cnt, cent_arr


def _bootstrap_csm_ci(
    w_sum: np.ndarray,
    w_cnt: np.ndarray,
    cent_unit: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Fast vectorized concept-level non-self bootstrap 95% CI matching v2 exact semantics."""
    m = len(cent_unit)
    if m < 2:
        return (0.0, 0.0)
    between_mat = 1.0 - np.clip(cent_unit @ cent_unit.T, -1.0, 1.0)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_bootstrap, dtype=np.float64)
    iu_r, iu_c = np.triu_indices(m, k=1)
    for b in range(n_bootstrap):
        idx = rng.integers(0, m, size=m)
        mw = float(w_sum[idx].sum() / max(w_cnt[idx].sum(), 1.0))
        a = idx[iu_r]
        c = idx[iu_c]
        diff_mask = a != c
        if np.any(diff_mask):
            mb = float(between_mat[a[diff_mask], c[diff_mask]].mean())
        else:
            mb = 0.0
        boots[b] = mb / mw if mw > 1e-12 else 0.0
    return (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def compute_csm(
    concept_embeddings: Dict[str, Dict[str, np.ndarray]],
    languages: Sequence[str],
    *,
    n_bootstrap: int = 1000,
    n_perm_null: int = 10,
) -> Dict[str, Any]:
    """Full Study 1a suite: CSM raw, language-centered, global-centered, cross-script, permutation null, SS%, PR."""
    concepts = list(concept_embeddings.keys())
    E, present = embeddings_dict_to_tensor(concept_embeddings, concepts, languages)
    C, L, D = E.shape

    # Disjoint script mask over languages
    scripts = [language_script(l) for l in languages]
    disjoint_mask = np.array(
        [[scripts[i] != scripts[j] for j in range(L)] for i in range(L)],
        dtype=bool,
    )

    # Raw CSM
    raw_ratio, raw_w, raw_b, w_sum_r, w_cnt_r, cent_r = _csm_from_tensor(E, present)
    raw_ci = _bootstrap_csm_ci(w_sum_r, w_cnt_r, cent_r, n_bootstrap=n_bootstrap, seed=42)

    # Per-language mean-centered CSM
    l_counts = present.sum(axis=0)
    lang_means = np.zeros((L, D), dtype=np.float64)
    valid_l = l_counts > 0
    lang_means[valid_l] = np.where(present[:, :, None], E, 0.0)[:, valid_l, :].sum(axis=0) / l_counts[valid_l, None]
    E_lang_cen = np.where(present[:, :, None], E - lang_means[None, :, :], 0.0)

    cen_ratio, cen_w, cen_b, w_sum_c, w_cnt_c, cent_c = _csm_from_tensor(E_lang_cen, present)
    cen_ci = _bootstrap_csm_ci(w_sum_c, w_cnt_c, cent_c, n_bootstrap=n_bootstrap, seed=43)

    # Global mean-centered CSM (control)
    grand = E[present].mean(axis=0)
    E_glob_cen = np.where(present[:, :, None], E - grand[None, None, :], 0.0)
    glob_ratio, _, _, _, _, _ = _csm_from_tensor(E_glob_cen, present)

    # Cross-script CSM (disjoint scripts only)
    xs_raw, _, _, _, _, _ = _csm_from_tensor(E, present, disjoint_script_mask=disjoint_mask)
    xs_cen, _, _, _, _, _ = _csm_from_tensor(E_lang_cen, present, disjoint_script_mask=disjoint_mask)

    # Concept-permutation null (independently permute concept labels within each language)
    rng = np.random.default_rng(1234)
    perm_ratios = []
    for _ in range(n_perm_null):
        E_perm = np.zeros_like(E_lang_cen)
        P_perm = np.zeros_like(present)
        for li in range(L):
            perm = rng.permutation(C)
            E_perm[:, li, :] = E_lang_cen[perm, li, :]
            P_perm[:, li] = present[perm, li]
        pr_val, _, _, _, _, _ = _csm_from_tensor(E_perm, P_perm)
        perm_ratios.append(pr_val)
    perm_null = float(np.mean(perm_ratios)) if perm_ratios else 1.0

    # Two-way SS decomposition & Participation Ratio
    decomp = compute_two_way_decomposition(E, present)

    return {
        "raw_ratio": float(raw_ratio),
        "centered_ratio": float(cen_ratio),
        "improvement_factor": float(cen_ratio / raw_ratio) if raw_ratio > 1e-12 else 0.0,
        "raw_mean_within": float(raw_w),
        "raw_mean_between": float(raw_b),
        "centered_mean_within": float(cen_w),
        "centered_mean_between": float(cen_b),
        "raw_ci_95": list(raw_ci),
        "centered_ci_95": list(cen_ci),
        "global_centered_ratio": float(glob_ratio),
        "permutation_null_ratio": float(perm_null),
        "cross_script_raw_ratio": float(xs_raw),
        "cross_script_centered_ratio": float(xs_cen),
        "cross_script_improvement_factor": float(xs_cen / xs_raw) if xs_raw > 1e-12 else 0.0,
        "variance_decomposition": decomp,
        "num_concepts": int(C),
        "num_languages": int(L),
    }


# ---------------------------------------------------------------------------
# Study 2: Convergence Ranking, Isotropy Sensitivity, Category ANOVA
# ---------------------------------------------------------------------------

def compute_convergence_ranking(
    concept_embeddings: Dict[str, Dict[str, np.ndarray]],
    languages: Sequence[str],
) -> List[Dict[str, Any]]:
    """Vectorized per-concept mean pairwise cosine similarity across all languages."""
    rows = []
    for concept, lang_vecs in concept_embeddings.items():
        vecs = [lang_vecs[l] for l in languages if l in lang_vecs]
        if len(vecs) < 2:
            continue
        Vn = l2_normalize(np.asarray(vecs, dtype=np.float64))
        sim = np.clip(Vn @ Vn.T, -1.0, 1.0)
        iu = np.triu_indices(len(vecs), k=1)
        upper = sim[iu]
        rows.append({
            "concept": concept,
            "mean_similarity": float(upper.mean()),
            "std": float(upper.std()),
            "n_languages": len(vecs),
        })
    rows.sort(key=lambda r: -r["mean_similarity"])
    return rows


def compute_isotropy_sensitivity(
    raw_vectors: np.ndarray,
    keys: Sequence[Tuple[str, str]],
    languages: Sequence[str],
    k_values: Sequence[int] = (0, 1, 3, 5, 10),
    reference_k: int = 3,
) -> Dict[str, Any]:
    rankings: Dict[int, List[Dict[str, Any]]] = {}
    for k in k_values:
        vecs = raw_vectors if k == 0 else abtt_correct(raw_vectors, k=k)
        emb: Dict[str, Dict[str, np.ndarray]] = {}
        for (c, l), v in zip(keys, vecs):
            emb.setdefault(c, {})[l] = v
        rankings[k] = compute_convergence_ranking(emb, languages)

    ref_map = {r["concept"]: r["mean_similarity"] for r in rankings[reference_k]}
    results = []
    for k in k_values:
        cur_map = {r["concept"]: r["mean_similarity"] for r in rankings[k]}
        common = sorted(set(ref_map) & set(cur_map))
        rv = np.array([ref_map[c] for c in common])
        kv = np.array([cur_map[c] for c in common])
        rho, p = sp_stats.spearmanr(rv, kv)
        results.append({
            "k": int(k),
            "rankings": rankings[k],
            "spearman_vs_k3": float(rho),
            "spearman_p": float(p),
            "mean_convergence": float(kv.mean()),
        })

    pairwise = {}
    for i, ki in enumerate(k_values):
        mi = {r["concept"]: r["mean_similarity"] for r in rankings[ki]}
        for kj in k_values[i + 1 :]:
            mj = {r["concept"]: r["mean_similarity"] for r in rankings[kj]}
            common = sorted(set(mi) & set(mj))
            rho, _ = sp_stats.spearmanr([mi[c] for c in common], [mj[c] for c in common])
            pairwise[f"k{ki}_k{kj}"] = float(rho)

    return {
        "method": "isotropy_sensitivity_analysis",
        "k_values": list(k_values),
        "reference_k": int(reference_k),
        "results": results,
        "pairwise_correlations": pairwise,
    }


def compute_category_anova(
    ranking: Sequence[Dict[str, Any]],
    fertility_by_concept: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """One-way ANOVA, Kruskal-Wallis, eta^2, and fertility-partialed category F-test."""
    sim_map = {r["concept"]: float(r["mean_similarity"]) for r in ranking}
    per_category = {}
    groups = []
    cat_labels = []
    ys = []
    ferts = []
    for cat, members in SWADESH_CATEGORIES.items():
        vals = [sim_map[c] for c in members if c in sim_map]
        if vals:
            groups.append(vals)
            per_category[cat] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n": len(vals),
            }
            for c in members:
                if c in sim_map:
                    cat_labels.append(cat)
                    ys.append(sim_map[c])
                    if fertility_by_concept is not None and c in fertility_by_concept:
                        ferts.append(fertility_by_concept[c])

    out: Dict[str, Any] = {"per_category": per_category}
    if len(groups) >= 2:
        f_stat, f_p = sp_stats.f_oneway(*groups)
        kw_h, kw_p = sp_stats.kruskal(*groups)
        all_v = np.concatenate(groups)
        gm = float(all_v.mean())
        ss_b = sum(len(g) * (float(np.mean(g)) - gm) ** 2 for g in groups)
        ss_t = float(np.sum((all_v - gm) ** 2))
        eta_sq = ss_b / ss_t if ss_t > 1e-12 else 0.0
        out.update({
            "anova_f": float(f_stat),
            "anova_p": float(f_p),
            "eta_sq": float(eta_sq),
            "eta_pct": float(100.0 * eta_sq),
            "kruskal_h": float(kw_h),
            "kruskal_p": float(kw_p),
        })

    # Partial category ANOVA controlling for mean subword fertility
    if fertility_by_concept is not None and len(ferts) == len(ys) and len(ys) > len(groups) + 2:
        y_arr = np.asarray(ys, dtype=np.float64)
        f_arr = np.asarray(ferts, dtype=np.float64)
        # Reduced model: intercept + fertility
        X_red = np.column_stack([np.ones(len(y_arr)), f_arr])
        beta_red, *_ = np.linalg.lstsq(X_red, y_arr, rcond=None)
        rss_red = float(np.sum((y_arr - X_red @ beta_red) ** 2))
        # Full model: intercept + fertility + category dummies
        uniq_cats = sorted(set(cat_labels))
        dummies = np.zeros((len(y_arr), len(uniq_cats) - 1), dtype=np.float64)
        for i, cat in enumerate(cat_labels):
            idx = uniq_cats.index(cat)
            if idx > 0:
                dummies[i, idx - 1] = 1.0
        X_full = np.column_stack([X_red, dummies])
        beta_full, *_ = np.linalg.lstsq(X_full, y_arr, rcond=None)
        rss_full = float(np.sum((y_arr - X_full @ beta_full) ** 2))
        df1 = len(uniq_cats) - 1
        df2 = len(y_arr) - X_full.shape[1]
        if df2 > 0 and rss_full > 1e-12:
            f_part = ((rss_red - rss_full) / df1) / (rss_full / df2)
            p_part = float(sp_stats.f.sf(f_part, df1, df2))
            out["partial_fertility_anova_f"] = float(f_part)
            out["partial_fertility_anova_p"] = p_part
    return out


# ---------------------------------------------------------------------------
# Study 3: Surface-Form Regressions & Swadesh vs. Non-Swadesh + Fertility ANCOVA
# ---------------------------------------------------------------------------

def _phonetic_normalize(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.translate(str.maketrans("bdgvzqcyw", "pptfskkiu"))
    s = s.replace("h", "")
    return re.sub(r"(.)\1+", r"\1", s)


def compute_surface_form_decomposition(
    corpus: Corpus,
    ranking: Sequence[Dict[str, Any]],
    fertility_by_concept: Dict[str, float],
) -> Dict[str, Any]:
    """Regress convergence on orthographic sim, phonetic sim, subword fertility, and char length."""
    cor_by_c = {r["concept"]: float(r["mean_similarity"]) for r in ranking}
    latin_langs = [l for l in corpus.languages if l.endswith("_Latn")]

    conv_s, ortho_s, phon_s, fert_s, len_s = [], [], [], [], []
    for concept, trans in corpus.concepts.items():
        if concept not in cor_by_c:
            continue
        forms = [trans[l].strip() for l in latin_langs if l in trans and trans[l]]
        if len(forms) < 5:
            continue
        o_vals, p_vals = [], []
        forms_low = [f.lower() for f in forms]
        forms_ph = [_phonetic_normalize(f) for f in forms]
        for i in range(len(forms)):
            for j in range(i + 1, len(forms)):
                o_vals.append(1.0 - normalized_edit_distance(forms_low[i], forms_low[j]))
                p_vals.append(1.0 - normalized_edit_distance(forms_ph[i], forms_ph[j]))
        all_forms = [trans[l].strip() for l in corpus.languages if l in trans and trans[l]]
        conv_s.append(cor_by_c[concept])
        ortho_s.append(float(np.mean(o_vals)))
        phon_s.append(float(np.mean(p_vals)))
        fert_s.append(float(fertility_by_concept.get(concept, 1.0)))
        len_s.append(float(np.mean([len(w) for w in all_forms])) if all_forms else 0.0)

    def _linreg(x, y):
        if len(x) < 5 or np.std(x) < 1e-12:
            return {"r2": 0.0, "slope": 0.0, "p_value": 1.0, "r": 0.0}
        slope, _int, r, p, _se = sp_stats.linregress(x, y)
        return {"r2": float(r ** 2), "slope": float(slope), "p_value": float(p), "r": float(r)}

    return {
        "n_latin_languages": len(latin_langs),
        "n_concepts": len(conv_s),
        "orthographic": _linreg(ortho_s, conv_s),
        "phonetic": _linreg(phon_s, conv_s),
        "fertility": _linreg(fert_s, conv_s),
        "word_length": _linreg(len_s, conv_s),
    }


def _orthographic_similarity_summary(
    corpus: Corpus, languages: Sequence[str], concept_subset: Optional[set[str]] = None
) -> Dict[str, Any]:
    latin_langs = [l for l in languages if l.endswith("_Latn")]
    scores = []
    for concept, trans in corpus.concepts.items():
        if concept_subset is not None and concept not in concept_subset:
            continue
        forms = [trans[l].lower().strip() for l in latin_langs if l in trans and trans[l]]
        if len(forms) < 4:
            continue
        sims = [
            1.0 - normalized_edit_distance(forms[i], forms[j])
            for i in range(len(forms)) for j in range(i + 1, len(forms))
        ]
        if sims:
            scores.append(float(np.mean(sims)))
    return {
        "mean": float(np.mean(scores)) if scores else 0.0,
        "std": float(np.std(scores)) if scores else 0.0,
        "n_concepts": len(scores),
        "n_latin_languages": len(latin_langs),
    }


def _two_group_mw(sw_emb, nsw_emb, languages) -> Dict[str, Any]:
    sw_r = compute_convergence_ranking(sw_emb, languages)
    nsw_r = compute_convergence_ranking(nsw_emb, languages)
    sw_s = [r["mean_similarity"] for r in sw_r]
    nsw_s = [r["mean_similarity"] for r in nsw_r]
    u, p = sp_stats.mannwhitneyu(sw_s, nsw_s, alternative="greater")
    return {
        "swadesh_mean": float(np.mean(sw_s)),
        "swadesh_std": float(np.std(sw_s)),
        "non_swadesh_mean": float(np.mean(nsw_s)),
        "non_swadesh_std": float(np.std(nsw_s)),
        "U_statistic": float(u),
        "p_value": float(p),
        "cohen_d": cohen_d(sw_s, nsw_s),
        "swadesh_sims": [float(x) for x in sw_s],
        "non_swadesh_sims": [float(x) for x in nsw_s],
    }


def compute_swadesh_comparison(
    swadesh: Corpus,
    non_swadesh: Corpus,
    sw_emb_raw: Dict[str, Dict[str, np.ndarray]],
    nsw_emb_raw: Dict[str, Dict[str, np.ndarray]],
    sw_fert: Dict[str, float],
    nsw_fert: Dict[str, float],
    languages: Sequence[str],
    abtt_k: int = 3,
) -> Dict[str, Any]:
    """Full Study 3b comparison: raw, ABTT-corrected, POS-matched nouns, strict 52-vs-52 nouns, & fertility ANCOVA."""
    # Joint ABTT across combined Swadesh + Non-Swadesh items on the shared languages
    sw_keys, sw_vecs = [], []
    for c, lmap in sw_emb_raw.items():
        for l in languages:
            if l in lmap:
                sw_keys.append((c, l))
                sw_vecs.append(lmap[l])
    nsw_keys, nsw_vecs = [], []
    for c, lmap in nsw_emb_raw.items():
        for l in languages:
            if l in lmap:
                nsw_keys.append((c, l))
                nsw_vecs.append(lmap[l])

    combined = np.vstack([np.asarray(sw_vecs, dtype=np.float32), np.asarray(nsw_vecs, dtype=np.float32)])
    corr_all = abtt_correct(combined, k=abtt_k)
    sw_emb_corr: Dict[str, Dict[str, np.ndarray]] = {}
    for (c, l), v in zip(sw_keys, corr_all[: len(sw_vecs)]):
        sw_emb_corr.setdefault(c, {})[l] = v
    nsw_emb_corr: Dict[str, Dict[str, np.ndarray]] = {}
    for (c, l), v in zip(nsw_keys, corr_all[len(sw_vecs) :]):
        nsw_emb_corr.setdefault(c, {})[l] = v

    sw_rank = compute_convergence_ranking(sw_emb_raw, languages)
    nsw_rank = compute_convergence_ranking(nsw_emb_raw, languages)
    comp_raw = _two_group_mw(sw_emb_raw, nsw_emb_raw, languages)
    comp_corr = _two_group_mw(sw_emb_corr, nsw_emb_corr, languages)

    # POS-matched concrete nouns (52 Swadesh vs all 60 non-Swadesh)
    sw_nouns_raw = {c: v for c, v in sw_emb_raw.items() if c in SWADESH_CONCRETE_NOUNS}
    sw_nouns_corr = {c: v for c, v in sw_emb_corr.items() if c in SWADESH_CONCRETE_NOUNS}
    pos_raw = _two_group_mw(sw_nouns_raw, nsw_emb_raw, languages)
    pos_corr = _two_group_mw(sw_nouns_corr, nsw_emb_corr, languages)

    # Strict tangible concrete nouns (52 vs 52 excluding 8 semi-abstract nouns)
    nsw_strict_raw = {c: v for c, v in nsw_emb_raw.items() if c not in NON_SWADESH_SEMI_ABSTRACT_8}
    nsw_strict_corr = {c: v for c, v in nsw_emb_corr.items() if c not in NON_SWADESH_SEMI_ABSTRACT_8}
    strict_raw = _two_group_mw(sw_nouns_raw, nsw_strict_raw, languages)
    strict_corr = _two_group_mw(sw_nouns_corr, nsw_strict_corr, languages)

    # Zipfian subword fertility ANCOVA on POS-matched nouns (ABTT-corrected convergence ~ is_swadesh + mean_fertility)
    sw_noun_rank = {r["concept"]: r["mean_similarity"] for r in compute_convergence_ranking(sw_nouns_corr, languages)}
    nsw_noun_rank = {r["concept"]: r["mean_similarity"] for r in compute_convergence_ranking(nsw_emb_corr, languages)}

    y_anc, is_sw_anc, fert_anc = [], [], []
    sw_lens, nsw_lens, sw_f_list, nsw_f_list = [], [], [], []
    for c, score in sw_noun_rank.items():
        y_anc.append(score)
        is_sw_anc.append(1.0)
        f_val = float(sw_fert.get(c, 1.0))
        fert_anc.append(f_val)
        sw_f_list.append(f_val)
        words = [swadesh.concepts[c][l] for l in languages if l in swadesh.concepts.get(c, {})]
        if words:
            sw_lens.append(float(np.mean([len(w) for w in words])))
    for c, score in nsw_noun_rank.items():
        y_anc.append(score)
        is_sw_anc.append(0.0)
        f_val = float(nsw_fert.get(c, 1.0))
        fert_anc.append(f_val)
        nsw_f_list.append(f_val)
        words = [non_swadesh.concepts[c][l] for l in languages if l in non_swadesh.concepts.get(c, {})]
        if words:
            nsw_lens.append(float(np.mean([len(w) for w in words])))

    y_vec = np.asarray(y_anc, dtype=np.float64)
    X_anc = np.column_stack([np.ones(len(y_vec)), np.asarray(is_sw_anc), np.asarray(fert_anc)])
    beta, *_ = np.linalg.lstsq(X_anc, y_vec, rcond=None)
    resid = y_vec - X_anc @ beta
    df = max(len(y_vec) - X_anc.shape[1], 1)
    s2 = float(np.sum(resid ** 2)) / df
    cov = s2 * np.linalg.pinv(X_anc.T @ X_anc)
    se = np.sqrt(np.clip(np.diag(cov), 1e-16, None))
    t_vals = beta / se
    p_vals = 2.0 * sp_stats.t.sf(np.abs(t_vals), df=df)
    _, len_p = sp_stats.mannwhitneyu(sw_lens, nsw_lens, alternative="two-sided") if (sw_lens and nsw_lens) else (0.0, 1.0)

    fertility_ancova = {
        "swadesh_noun_mean_fertility": float(np.mean(sw_f_list)) if sw_f_list else 0.0,
        "non_swadesh_noun_mean_fertility": float(np.mean(nsw_f_list)) if nsw_f_list else 0.0,
        "swadesh_noun_mean_length": float(np.mean(sw_lens)) if sw_lens else 0.0,
        "non_swadesh_noun_mean_length": float(np.mean(nsw_lens)) if nsw_lens else 0.0,
        "length_diff_p": float(len_p),
        "fertility_beta": float(beta[2]),
        "fertility_t": float(t_vals[2]),
        "fertility_p": float(p_vals[2]),
        "swadesh_given_fertility_beta": float(beta[1]),
        "swadesh_given_fertility_t": float(t_vals[1]),
        "swadesh_given_fertility_p": float(p_vals[1]),
    }

    return {
        "swadesh": {
            "num_concepts": len(sw_emb_raw),
            "num_languages": len(languages),
            "description": "Swadesh-101 core vocabulary convergence scores.",
            "convergence_ranking": sw_rank,
        },
        "non_swadesh": {
            "num_concepts": len(nsw_emb_raw),
            "num_languages": len(languages),
            "description": f"{non_swadesh.name} comparison set.",
            "convergence_ranking": nsw_rank,
        },
        "comparison": comp_raw,
        "comparison_corrected": comp_corr,
        "pos_matched_nouns": {
            "swadesh_count": len(sw_nouns_raw),
            "non_swadesh_count": len(nsw_emb_raw),
            "raw": pos_raw,
            "corrected": pos_corr,
        },
        "strict_concrete_nouns": {
            "swadesh_count": len(sw_nouns_raw),
            "non_swadesh_count": len(nsw_strict_raw),
            "raw": strict_raw,
            "corrected": strict_corr,
        },
        "fertility_ancova": fertility_ancova,
        "orthographic_similarity": {
            "swadesh_all": _orthographic_similarity_summary(swadesh, languages),
            "swadesh_concrete_nouns": _orthographic_similarity_summary(swadesh, languages, SWADESH_CONCRETE_NOUNS),
            "non_swadesh": _orthographic_similarity_summary(non_swadesh, languages),
        },
    }


# ---------------------------------------------------------------------------
# Study 4: Phylogenetic Structure, ASJP NLD & LDND, Block-Perm Mantel, RHM
# ---------------------------------------------------------------------------

def compute_language_distance_matrix(
    concept_embeddings: Dict[str, Dict[str, np.ndarray]],
    languages: Sequence[str],
) -> np.ndarray:
    """Mean pairwise cosine distance across Swadesh concepts for every language pair."""
    n = len(languages)
    lang_idx = {l: i for i, l in enumerate(languages)}
    dist_sum = np.zeros((n, n), dtype=np.float64)
    count = np.zeros((n, n), dtype=np.float64)

    for _concept, lmap in concept_embeddings.items():
        avail = [l for l in languages if l in lmap]
        if len(avail) < 2:
            continue
        Vn = l2_normalize(np.asarray([lmap[l] for l in avail], dtype=np.float64))
        dmat = 1.0 - np.clip(Vn @ Vn.T, -1.0, 1.0)
        idxs = np.array([lang_idx[l] for l in avail], dtype=np.int64)
        dist_sum[np.ix_(idxs, idxs)] += dmat
        count[np.ix_(idxs, idxs)] += 1.0

    np.fill_diagonal(dist_sum, 0.0)
    return dist_sum / np.clip(count, 1.0, None)


def mantel_test(
    dist_a: np.ndarray, dist_b: np.ndarray, permutations: int = 999, seed: int = 42
) -> Dict[str, Any]:
    n = dist_a.shape[0]
    iu = np.triu_indices(n, k=1)
    a_flat = dist_a[iu]
    b_flat = dist_b[iu]
    a_ranks = sp_stats.rankdata(a_flat)
    a_ranks = a_ranks - a_ranks.mean()
    a_norm = float(np.linalg.norm(a_ranks))

    b_ranks = sp_stats.rankdata(b_flat)
    b_ranks = b_ranks - b_ranks.mean()
    rho_obs = float(np.dot(a_ranks, b_ranks) / max(a_norm * float(np.linalg.norm(b_ranks)), 1e-12))

    rng = np.random.default_rng(seed)
    count_ge = 0
    for _ in range(permutations):
        perm = rng.permutation(n)
        bp = dist_b[np.ix_(perm, perm)][iu]
        br = sp_stats.rankdata(bp)
        br -= br.mean()
        r = float(np.dot(a_ranks, br) / max(a_norm * float(np.linalg.norm(br)), 1e-12))
        if r >= rho_obs:
            count_ge += 1
    p_val = (count_ge + 1) / (permutations + 1)
    return {"rho": rho_obs, "p_value": float(p_val), "permutations": int(permutations)}


def _stratified_asjp_controls(
    emb_sub: np.ndarray,
    nld_mat: np.ndarray,
    ldnd_mat: np.ndarray,
    asjp_langs: Sequence[str],
    block_permutations: int = 1999,
) -> Dict[str, Any]:
    """Stratified NLD/LDND correlations, within-subfamily block-permutation p, cross-script & partial rho."""
    n = len(asjp_langs)
    fams = [LANGUAGE_FAMILY_MAP.get(l, "Unknown") for l in asjp_langs]
    scripts = [language_script(l) for l in asjp_langs]

    tiers: Dict[str, List[Tuple[int, int]]] = {
        "same-subfamily": [],
        "cross-branch-IE": [],
        "between-family": [],
    }
    for i in range(n):
        for j in range(i + 1, n):
            t = classify_language_pair_tier(fams[i], fams[j])
            tiers[t].append((i, j))

    def _pair_spearman(pairs, mat_x, mat_y):
        if len(pairs) < 5:
            return {"rho": 0.0, "p_value": 1.0, "n_pairs": len(pairs)}
        xs = np.array([mat_x[i, j] for i, j in pairs])
        ys = np.array([mat_y[i, j] for i, j in pairs])
        r, p = sp_stats.spearmanr(xs, ys)
        return {"rho": float(r), "p_value": float(p), "n_pairs": len(pairs)}

    ws_pairs = tiers["same-subfamily"]
    ws_nld = _pair_spearman(ws_pairs, nld_mat, emb_sub)
    ws_ldnd = _pair_spearman(ws_pairs, ldnd_mat, emb_sub)
    ie_nld = _pair_spearman(tiers["cross-branch-IE"], nld_mat, emb_sub)
    bf_nld = _pair_spearman(tiers["between-family"], nld_mat, emb_sub)

    # Cross-script within-subfamily pairs
    xs_pairs = [(i, j) for (i, j) in ws_pairs if scripts[i] != scripts[j]]
    ws_xscript = _pair_spearman(xs_pairs, nld_mat, emb_sub)

    # Partial Spearman within-subfamily controlling for shared script indicator
    partial_rho = 0.0
    if len(ws_pairs) >= 6:
        r_emb = sp_stats.rankdata([emb_sub[i, j] for i, j in ws_pairs])
        r_asjp = sp_stats.rankdata([nld_mat[i, j] for i, j in ws_pairs])
        same_sc = np.array([1.0 if scripts[i] == scripts[j] else 0.0 for i, j in ws_pairs])
        if np.std(same_sc) > 1e-8:
            X_sc = np.column_stack([np.ones(len(same_sc)), same_sc])
            res_e = r_emb - X_sc @ np.linalg.lstsq(X_sc, r_emb, rcond=None)[0]
            res_a = r_asjp - X_sc @ np.linalg.lstsq(X_sc, r_asjp, rcond=None)[0]
            partial_rho = float(np.corrcoef(res_e, res_a)[0, 1])
        else:
            partial_rho = ws_nld["rho"]

    # Within-subfamily block-permutation Mantel test
    block_p = 1.0
    if len(ws_pairs) >= 5:
        fam_indices: Dict[str, List[int]] = {}
        for idx, fam in enumerate(fams):
            fam_indices.setdefault(fam, []).append(idx)
        ws_i = np.array([p[0] for p in ws_pairs], dtype=np.int64)
        ws_j = np.array([p[1] for p in ws_pairs], dtype=np.int64)
        e_ranks = sp_stats.rankdata(emb_sub[ws_i, ws_j])
        e_ranks -= e_ranks.mean()
        e_norm = float(np.linalg.norm(e_ranks))
        obs_rho = ws_nld["rho"]
        rng = np.random.default_rng(77)
        ge = 0
        for _ in range(block_permutations):
            perm = np.arange(n)
            for idxs in fam_indices.values():
                if len(idxs) > 1:
                    perm[idxs] = rng.permutation(idxs)
            ap = nld_mat[perm[ws_i], perm[ws_j]]
            ar = sp_stats.rankdata(ap)
            ar -= ar.mean()
            r = float(np.dot(e_ranks, ar) / max(e_norm * float(np.linalg.norm(ar)), 1e-12))
            if r >= obs_rho:
                ge += 1
        block_p = float((ge + 1) / (block_permutations + 1))

    # Global LDND correlation
    iu = np.triu_indices(n, k=1)
    ldnd_global_r, ldnd_global_p = sp_stats.spearmanr(ldnd_mat[iu], emb_sub[iu])

    tot_pairs = len(ws_pairs) + len(tiers["cross-branch-IE"]) + len(tiers["between-family"])
    return {
        "within_subfamily_nld": ws_nld,
        "within_subfamily_ldnd": ws_ldnd,
        "within_subfamily_block_p": block_p,
        "within_subfamily_cross_script": ws_xscript,
        "within_subfamily_partial_rho": float(partial_rho),
        "cross_branch_ie": ie_nld,
        "between_family": bf_nld,
        "between_family_pct": float(100.0 * len(tiers["between-family"]) / max(tot_pairs, 1)),
        "total_pairs": int(tot_pairs),
        "global_ldnd_rho": float(ldnd_global_r),
        "global_ldnd_p": float(ldnd_global_p),
    }


def compute_phylogenetic_analysis(
    ctx_emb: Dict[str, Dict[str, np.ndarray]],
    bare_emb: Dict[str, Dict[str, np.ndarray]],
    languages: Sequence[str],
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full Study 4 suite: embedding distances, MDS, dendrogram, 3D PCA, ASJP NLD/LDND, RHM tiers."""
    emb_dist = compute_language_distance_matrix(ctx_emb, languages)
    emb_dist_bare = compute_language_distance_matrix(bare_emb, languages)

    # 2D MDS
    mds_obj = MDS(n_components=2, dissimilarity="precomputed", random_state=42, normalized_stress="auto")
    coords = mds_obj.fit_transform(emb_dist)
    mds = {
        "coordinates": [
            {
                "lang": l,
                "family": LANGUAGE_FAMILY_MAP.get(l, "Unknown"),
                "dim0": float(coords[i, 0]),
                "dim1": float(coords[i, 1]),
            }
            for i, l in enumerate(languages)
        ],
        "stress": float(mds_obj.stress_),
    }

    # UPGMA Dendrogram
    Z = linkage(squareform(emb_dist, checks=False), method="average")
    leaf_order_idx = leaves_list(Z).tolist()
    n = len(languages)
    leaf_x = {leaf_order_idx[i]: i for i in range(n)}
    node_pos = {i: (float(leaf_x[i]), 0.0) for i in range(n)}
    segments = []
    for step, (c1, c2, d, _cnt) in enumerate(Z):
        c1, c2 = int(c1), int(c2)
        x1, y1 = node_pos[c1]
        x2, y2 = node_pos[c2]
        h = float(d)
        segments.extend([
            {"x0": x1, "y0": y1, "x1": x1, "y1": h},
            {"x0": x2, "y0": y2, "x1": x2, "y1": h},
            {"x0": x1, "y0": h, "x1": x2, "y1": h},
        ])
        node_pos[n + step] = ((x1 + x2) / 2.0, h)
    dendro = {
        "leaf_order": [languages[i] for i in leaf_order_idx],
        "tree_segments": segments,
        "leaf_positions": [
            {
                "lang": languages[leaf_order_idx[i]],
                "family": LANGUAGE_FAMILY_MAP.get(languages[leaf_order_idx[i]], "Unknown"),
                "x": float(i),
                "y": 0.0,
            }
            for i in range(n)
        ],
    }

    # 3D classical MDS / PCA coordinates from distance matrix
    D2 = np.nan_to_num(emb_dist ** 2, nan=0.0)
    H = np.eye(n) - np.ones((n, n)) / n
    G = -0.5 * H @ D2 @ H
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    pos_idx = [i for i in order if eigvals[i] > 1e-10]

    def _pca_pts(comp_idx):
        c = eigvecs[:, comp_idx] * np.sqrt(eigvals[comp_idx])
        return [
            {
                "label": languages[i],
                "lang": languages[i],
                "family": LANGUAGE_FAMILY_MAP.get(languages[i], "Unknown"),
                "x": round(float(c[i, 0]), 4),
                "y": round(float(c[i, 1]), 4) if c.shape[1] > 1 else 0.0,
                "z": round(float(c[i, 2]), 4) if c.shape[1] > 2 else 0.0,
            }
            for i in range(n)
        ]

    pca_raw = _pca_pts(pos_idx[:3]) if len(pos_idx) >= 3 else []
    pca_centered = _pca_pts(pos_idx[1:4]) if len(pos_idx) >= 4 else pca_raw

    # Family concept maps
    concept_order, overall_vecs = [], []
    for c, lmap in ctx_emb.items():
        avail = [l for l in languages if l in lmap]
        if avail:
            concept_order.append(c)
            overall_vecs.append(np.mean([lmap[l] for l in avail], axis=0))
    ov_arr = np.asarray(overall_vecs, dtype=np.float64)
    n_comp = min(3, ov_arr.shape[0], ov_arr.shape[1])
    pca_cm = PCA(n_components=n_comp)
    ov_proj = pca_cm.fit_transform(ov_arr)

    def _cpts(proj, lbls):
        return [
            {
                "concept": lbls[i],
                "x": float(proj[i, 0]),
                "y": float(proj[i, 1]) if n_comp >= 2 else 0.0,
                "z": float(proj[i, 2]) if n_comp >= 3 else 0.0,
            }
            for i in range(len(lbls))
        ]

    fam_groups: Dict[str, List[str]] = {}
    for l in languages:
        fam_groups.setdefault(LANGUAGE_FAMILY_MAP.get(l, "Unknown"), []).append(l)

    concept_maps: Dict[str, Any] = {
        "overall": {"concepts": _cpts(ov_proj, concept_order), "num_languages": len(languages)},
        "families": {},
        "explained_variance": [float(v) for v in pca_cm.explained_variance_ratio_],
    }
    for fam, flangs in sorted(fam_groups.items()):
        if len(flangs) < 2:
            continue
        lbls, vecs = [], []
        for c in concept_order:
            lmap = ctx_emb.get(c, {})
            avail = [l for l in flangs if l in lmap]
            if avail:
                lbls.append(c)
                vecs.append(np.mean([lmap[l] for l in avail], axis=0))
        if len(vecs) >= 3:
            concept_maps["families"][fam] = {
                "concepts": _cpts(pca_cm.transform(np.asarray(vecs, dtype=np.float64)), lbls),
                "num_languages": len(flangs),
                "languages": flangs,
            }

    # ASJP NLD + LDND Mantel & stratified controls
    nld_mat, ldnd_mat, asjp_langs = compute_asjp_matrices(languages, data_dir=data_dir)
    mantel_ctx = None
    mantel_bare = None
    if len(asjp_langs) >= 4:
        lang_idx = {l: i for i, l in enumerate(languages)}
        sub_idx = [lang_idx[l] for l in asjp_langs]
        emb_sub = emb_dist[np.ix_(sub_idx, sub_idx)]
        mantel_ctx = mantel_test(emb_sub, nld_mat, permutations=999, seed=42)
        mantel_ctx["num_languages"] = len(asjp_langs)
        mantel_ctx["languages"] = asjp_langs
        mantel_ctx["asjp_distance_matrix"] = nld_mat.tolist()
        mantel_ctx["embedding_distance_subset"] = emb_sub.tolist()
        mantel_ctx["stratified"] = _stratified_asjp_controls(emb_sub, nld_mat, ldnd_mat, asjp_langs)

        emb_sub_bare = emb_dist_bare[np.ix_(sub_idx, sub_idx)]
        mantel_bare = mantel_test(emb_sub_bare, nld_mat, permutations=999, seed=43)
        mantel_bare["num_languages"] = len(asjp_langs)
        mantel_bare["languages"] = asjp_langs
        mantel_bare["embedding_distance_subset"] = emb_sub_bare.tolist()
        mantel_bare["stratified"] = _stratified_asjp_controls(emb_sub_bare, nld_mat, ldnd_mat, asjp_langs)

    # RHM High- vs Lower-Resource mean distance to all other languages
    mean_lang_dist = (emb_dist.sum(axis=1)) / max(n - 1, 1)
    hr_dists = [float(mean_lang_dist[i]) for i, l in enumerate(languages) if l in HIGH_RESOURCE_LANGUAGES]
    lr_dists = [float(mean_lang_dist[i]) for i, l in enumerate(languages) if l not in HIGH_RESOURCE_LANGUAGES]
    if len(hr_dists) >= 2 and len(lr_dists) >= 2:
        u_rhm, p_rhm = sp_stats.mannwhitneyu(hr_dists, lr_dists, alternative="less")
    else:
        u_rhm, p_rhm = 0.0, 1.0
    rhm_resource = {
        "high_resource_count": len(hr_dists),
        "low_resource_count": len(lr_dists),
        "high_resource_mean_dist": float(np.mean(hr_dists)) if hr_dists else 0.0,
        "low_resource_mean_dist": float(np.mean(lr_dists)) if lr_dists else 0.0,
        "U_statistic": float(u_rhm),
        "p_value": float(p_rhm),
        "cohen_d": cohen_d(lr_dists, hr_dists),
    }

    return {
        "num_languages": len(languages),
        "languages": list(languages),
        "embedding_distance_matrix": emb_dist.tolist(),
        "mds": mds,
        "dendrogram": dendro,
        "mantel_test": mantel_ctx,
        "mantel_test_bare_word": mantel_bare,
        "rhm_resource_asymmetry": rhm_resource,
        "concept_maps": concept_maps,
        "pca_raw": pca_raw,
        "pca_centered": pca_centered,
    }


# ---------------------------------------------------------------------------
# Study 5: Universal Colexification Structure (CLICS³) + All Controls
# ---------------------------------------------------------------------------

def compute_colexification_analysis(
    ctx_emb: Dict[str, Dict[str, np.ndarray]],
    bare_emb: Dict[str, Dict[str, np.ndarray]],
    corpus: Corpus,
    languages: Sequence[str],
    data_dir: Optional[Path] = None,
    min_families: int = 3,
) -> Dict[str, Any]:
    """Full 5,050-pair CLICS³ colexification test + string-distinct, cognate, within-cat, POS, bare & centroid controls."""
    freqs = load_clics_frequencies(data_dir=data_dir)
    concepts = sorted(c for c in corpus.concepts if c in ctx_emb)
    C = len(concepts)
    L = len(languages)

    # Build tensors for vectorized within-language cosine similarities
    E_ctx, P_ctx = embeddings_dict_to_tensor(ctx_emb, concepts, languages)
    E_bare, P_bare = embeddings_dict_to_tensor(bare_emb, concepts, languages)

    # Language-center bare embeddings for bare-word colexification control
    l_cnt = P_bare.sum(axis=0)
    l_mean_bare = np.zeros((L, E_bare.shape[2]), dtype=np.float64)
    vl = l_cnt > 0
    l_mean_bare[vl] = np.where(P_bare[:, :, None], E_bare, 0.0)[:, vl, :].sum(axis=0) / l_cnt[vl, None]
    E_bare_cen = np.where(P_bare[:, :, None], E_bare - l_mean_bare[None, :, :], 0.0)

    # Pre-normalize per (c, l)
    U_ctx = l2_normalize(E_ctx)  # (C, L, D)
    U_bare_cen = l2_normalize(E_bare_cen)

    # Per-language cosine similarity tensors: S_ctx[l, a, b] = dot(U_ctx[a, l], U_ctx[b, l])
    # Compute concept centroids (C, D)
    cent_ctx = l2_normalize(np.where(P_ctx[:, :, None], E_ctx, 0.0).sum(axis=1) / np.clip(P_ctx.sum(axis=1, keepdims=True), 1, None))
    cent_bare = l2_normalize(np.where(P_bare[:, :, None], E_bare_cen, 0.0).sum(axis=1) / np.clip(P_bare.sum(axis=1, keepdims=True), 1, None))
    cent_sim_ctx = np.clip(cent_ctx @ cent_ctx.T, -1.0, 1.0)
    cent_sim_bare = np.clip(cent_bare @ cent_bare.T, -1.0, 1.0)

    # Pre-cache surface strings for string-distinct and cognate-excluded controls
    forms = [
        [corpus.concepts.get(c, {}).get(l, "").strip().lower() for l in languages]
        for c in concepts
    ]

    # Precompute per-language C×C similarity matrices (fast BLAS!)
    # U_ctx_T: (L, C, D) -> S_ctx_all: (L, C, C)
    U_ctx_T = np.transpose(U_ctx, (1, 0, 2))
    S_ctx_all = np.clip(np.einsum("lcd,led->lce", U_ctx_T, U_ctx_T), -1.0, 1.0)
    U_bc_T = np.transpose(U_bare_cen, (1, 0, 2))
    S_bare_all = np.clip(np.einsum("lcd,led->lce", U_bc_T, U_bc_T), -1.0, 1.0)
    P_ctx_T = P_ctx.T  # (L, C)
    P_bare_T = P_bare.T

    pair_records = []
    sd_records = []
    cog_records = []
    bare_sd_records = []
    cent_ctx_records = []
    cent_bare_records = []

    for ai in range(C):
        ca = concepts[ai]
        cat_a = CONCEPT_TO_CATEGORY.get(ca, "Other")
        pos_a = SWADESH_POS.get(ca, "other")
        for bi in range(ai + 1, C):
            cb = concepts[bi]
            freq = int(freqs.get((ca, cb), freqs.get((cb, ca), 0)))
            valid = P_ctx_T[:, ai] & P_ctx_T[:, bi]
            if not np.any(valid):
                continue
            sims_ctx = S_ctx_all[:, ai, bi]
            mean_sim = float(sims_ctx[valid].mean())

            # String-distinct & cognate-excluded masks across languages
            fa = forms[ai]
            fb = forms[bi]
            distinct = np.array([valid[li] and (fa[li] != fb[li]) for li in range(L)], dtype=bool)
            sd_sim = float(sims_ctx[distinct].mean()) if np.any(distinct) else mean_sim

            # Cognate-excluded (NLD >= 0.2)
            non_cog = np.array(
                [distinct[li] and normalized_edit_distance(fa[li], fb[li]) >= 0.2 for li in range(L)],
                dtype=bool,
            )
            cog_sim = float(sims_ctx[non_cog].mean()) if np.any(non_cog) else sd_sim

            valid_b = P_bare_T[:, ai] & P_bare_T[:, bi]
            distinct_b = np.array([valid_b[li] and (fa[li] != fb[li]) for li in range(L)], dtype=bool)
            bare_sd_sim = float(S_bare_all[distinct_b, ai, bi].mean()) if np.any(distinct_b) else 0.0

            same_cat = cat_a == CONCEPT_TO_CATEGORY.get(cb, "Other")
            same_pos = pos_a == SWADESH_POS.get(cb, "other")

            pair_records.append({
                "concept_a": ca,
                "concept_b": cb,
                "frequency": freq,
                "similarity": mean_sim,
                "same_category": same_cat,
                "same_pos": same_pos,
            })
            sd_records.append((freq, sd_sim, same_cat, same_pos))
            cog_records.append((freq, cog_sim))
            bare_sd_records.append((freq, bare_sd_sim))
            cent_ctx_records.append((freq, float(cent_sim_ctx[ai, bi])))
            cent_bare_records.append((freq, float(cent_sim_bare[ai, bi])))

    def _summarize(recs: List[Tuple[int, float]]) -> Dict[str, Any]:
        fs = np.array([r[0] for r in recs], dtype=np.float64)
        ss = np.array([r[1] for r in recs], dtype=np.float64)
        rho, sp_p = sp_stats.spearmanr(fs, ss)
        col = ss[fs >= min_families]
        ncol = ss[fs == 0]
        if len(col) >= 2 and len(ncol) >= 2:
            u, p = sp_stats.mannwhitneyu(col, ncol, alternative="greater")
        else:
            u, p = 0.0, 1.0
        return {
            "num_pairs": len(recs),
            "colexified_count": int(len(col)),
            "non_colexified_count": int(len(ncol)),
            "colexified_mean": float(col.mean()) if len(col) else 0.0,
            "colexified_std": float(col.std()) if len(col) else 0.0,
            "non_colexified_mean": float(ncol.mean()) if len(ncol) else 0.0,
            "non_colexified_std": float(ncol.std()) if len(ncol) else 0.0,
            "U_statistic": float(u),
            "p_value": float(p),
            "cohen_d": cohen_d(col, ncol),
            "spearman_rho": float(rho),
            "spearman_p": float(sp_p),
        }

    primary = _summarize([(r["frequency"], r["similarity"]) for r in pair_records])
    within_cat = _summarize([(f, s) for (f, s, sc, _sp) in sd_records if sc])
    same_pos_s = _summarize([(f, s) for (f, s, _sc, sp) in sd_records if sp])

    # Frequency tiers
    fs_all = np.array([r["frequency"] for r in pair_records])
    ss_all = np.array([r["similarity"] for r in pair_records])
    tiers = {
        "zero_fam": {"count": int((fs_all == 0).sum()), "mean": float(ss_all[fs_all == 0].mean()) if np.any(fs_all == 0) else 0.0},
        "one_fam": {"count": int((fs_all == 1).sum()), "mean": float(ss_all[fs_all == 1].mean()) if np.any(fs_all == 1) else 0.0},
        "ge3_fam": {"count": int((fs_all >= 3).sum()), "mean": float(ss_all[fs_all >= 3].mean()) if np.any(fs_all >= 3) else 0.0},
        "ge5_fam": {"count": int((fs_all >= 5).sum()), "mean": float(ss_all[fs_all >= 5].mean()) if np.any(fs_all >= 5) else 0.0},
        "ge10_fam": {"count": int((fs_all >= 10).sum()), "mean": float(ss_all[fs_all >= 10].mean()) if np.any(fs_all >= 10) else 0.0},
    }

    colex_sims = [r["similarity"] for r in pair_records if r["frequency"] >= min_families]
    non_colex_sims = [r["similarity"] for r in pair_records if r["frequency"] == 0]

    return {
        "pair_records": pair_records,
        **primary,
        "colexified_sims": colex_sims,
        "non_colexified_sims": non_colex_sims,
        "tiers": tiers,
        "controls": {
            "string_distinct": _summarize([(f, s) for (f, s, _, _) in sd_records]),
            "cognate_excluded": _summarize(cog_records),
            "within_category": within_cat,
            "same_pos": same_pos_s,
            "bare_string_distinct": _summarize(bare_sd_records),
            "centroid_ctx": _summarize(cent_ctx_records),
            "centroid_bare": _summarize(cent_bare_records),
            "within_cat_colex_count": int(sum(1 for r in pair_records if r["same_category"] and r["frequency"] > 0)),
            "cross_cat_colex_count": int(sum(1 for r in pair_records if (not r["same_category"]) and r["frequency"] > 0)),
        },
    }


# ---------------------------------------------------------------------------
# Study 6a: Berlin & Kay Color Hierarchy + Partial Length + RHM Controls
# ---------------------------------------------------------------------------

def _bk_stats_for_centroids(centroids: List[Dict[str, Any]], color_mean_len: Dict[str, float]) -> Dict[str, Any]:
    bk = BERLIN_KAY_STAGES
    bk7 = dict(bk, grey=7.0)
    pc1_all = [c["x"] for c in centroids if c["label"] in bk]
    st_all = [bk[c["label"]] for c in centroids if c["label"] in bk]
    st_7 = [bk7[c["label"]] for c in centroids if c["label"] in bk7]
    len_all = [color_mean_len.get(c["label"], 4.0) for c in centroids if c["label"] in bk]

    pc1_can = [c["x"] for c in centroids if c["label"] in bk and c["label"] != "grey"]
    st_can = [bk[c["label"]] for c in centroids if c["label"] in bk and c["label"] != "grey"]

    if len(pc1_all) < 5:
        return {}
    rho_can, p_can = sp_stats.spearmanr(pc1_can, st_can)
    rho_all, p_all = sp_stats.spearmanr(pc1_all, st_all)
    r_all, pr_all = sp_stats.pearsonr(pc1_all, st_all)
    r_7, pr_7 = sp_stats.pearsonr(pc1_all, st_7)

    # Partial correlation between PC1 and BK stage controlling for mean cross-lingual char length
    x = np.asarray(pc1_all, dtype=np.float64)
    y = np.asarray(st_all, dtype=np.float64)
    z = np.asarray(len_all, dtype=np.float64)
    X_z = np.column_stack([np.ones(len(z)), z])
    rx = x - X_z @ np.linalg.lstsq(X_z, x, rcond=None)[0]
    ry = y - X_z @ np.linalg.lstsq(X_z, y, rcond=None)[0]
    r_part, p_part = sp_stats.pearsonr(rx, ry)

    return {
        "spearman_rho_canonical": float(abs(rho_can)),
        "spearman_p_canonical": float(p_can),
        "spearman_rho_all": float(abs(rho_all)),
        "spearman_p_all": float(p_all),
        "pearson_r_all": float(abs(r_all)),
        "pearson_p_all": float(pr_all),
        "pearson_r_grey7": float(abs(r_7)),
        "pearson_p_grey7": float(pr_7),
        "partial_length_r": float(abs(r_part)),
        "partial_length_p": float(p_part),
    }


def compute_color_analysis(
    ctx_vecs: np.ndarray,
    bare_vecs: np.ndarray,
    keys: Sequence[Tuple[str, str]],
    color_corpus: Corpus,
) -> Dict[str, Any]:
    """Study 6a: 3D color PCA (ctx & bare), Berlin & Kay hierarchy recovery, partial length & RHM dispersion."""
    color_idx: Dict[str, List[int]] = {}
    for i, (cname, _lc) in enumerate(keys):
        color_idx.setdefault(cname, []).append(i)

    labels = list(color_idx.keys())
    c_vecs_ctx = np.array([ctx_vecs[idxs].mean(axis=0) for idxs in color_idx.values()], dtype=np.float64)
    c_vecs_bare = np.array([bare_vecs[idxs].mean(axis=0) for idxs in color_idx.values()], dtype=np.float64)

    n_comp = min(3, c_vecs_ctx.shape[0], c_vecs_ctx.shape[1])
    pca_ctx = PCA(n_components=n_comp).fit(c_vecs_ctx)
    proj_c_ctx = pca_ctx.transform(c_vecs_ctx)
    pca_bare = PCA(n_components=n_comp).fit(c_vecs_bare)
    proj_c_bare = pca_bare.transform(c_vecs_bare)

    # Orient PC1 so Stage 1 (white/black) sits on the negative/consistent side if needed
    def _to_pts(proj):
        return [
            {
                "label": labels[i],
                "x": float(proj[i, 0]),
                "y": float(proj[i, 1]) if n_comp >= 2 else 0.0,
                "z": float(proj[i, 2]) if n_comp >= 3 else 0.0,
            }
            for i in range(len(labels))
        ]

    centroids = _to_pts(proj_c_ctx)
    bare_centroids = _to_pts(proj_c_bare)

    all_proj = pca_ctx.transform(np.asarray(ctx_vecs, dtype=np.float64))
    per_language = []
    centroid_by_color = {labels[i]: proj_c_ctx[i] for i in range(len(labels))}
    lang_dists: Dict[str, List[float]] = {}
    for i, (cname, lc) in enumerate(keys):
        pt = all_proj[i]
        per_language.append({
            "color": cname,
            "lang": lc,
            "family": LANGUAGE_FAMILY_MAP.get(lc, "Unknown"),
            "x": float(pt[0]),
            "y": float(pt[1]) if n_comp >= 2 else 0.0,
            "z": float(pt[2]) if n_comp >= 3 else 0.0,
        })
        lang_dists.setdefault(lc, []).append(float(np.linalg.norm(pt - centroid_by_color[cname])))

    color_mean_len = {
        cname: float(np.mean([len(w) for w in trans.values() if w]))
        for cname, trans in color_corpus.concepts.items()
    }

    hr_d = [float(np.mean(ds)) for lc, ds in lang_dists.items() if lc in HIGH_RESOURCE_LANGUAGES]
    lr_d = [float(np.mean(ds)) for lc, ds in lang_dists.items() if lc not in HIGH_RESOURCE_LANGUAGES]
    u_c, p_c = sp_stats.mannwhitneyu(hr_d, lr_d, alternative="less") if (len(hr_d) >= 2 and len(lr_d) >= 2) else (0.0, 1.0)

    return {
        "num_colors": len(labels),
        "num_languages": len(set(lc for _, lc in keys)),
        "centroids": centroids,
        "bare_word_centroids": bare_centroids,
        "per_language": per_language,
        "explained_variance": [float(v) for v in pca_ctx.explained_variance_ratio_],
        "bare_word_explained_variance": [float(v) for v in pca_bare.explained_variance_ratio_],
        "berlin_kay_stats": _bk_stats_for_centroids(centroids, color_mean_len),
        "bare_berlin_kay_stats": _bk_stats_for_centroids(bare_centroids, color_mean_len),
        "rhm_color_dispersion": {
            "high_resource_mean_dist": float(np.mean(hr_d)) if hr_d else 0.0,
            "low_resource_mean_dist": float(np.mean(lr_d)) if lr_d else 0.0,
            "U_statistic": float(u_c),
            "p_value": float(p_c),
        },
    }


# ---------------------------------------------------------------------------
# Study 6b: Semantic Offset Invariance, Perturbation Coupling, Matched Controls
# ---------------------------------------------------------------------------

def _evaluate_offset_pairs(
    concept_embeddings: Dict[str, Dict[str, np.ndarray]],
    languages: Sequence[str],
    concept_pairs: Sequence[Tuple[str, str]],
    control_set: set[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    lang_vecs_all: Dict[str, List[np.ndarray]] = {}
    for _c, lmap in concept_embeddings.items():
        for l in languages:
            if l in lmap:
                lang_vecs_all.setdefault(l, []).append(np.asarray(lmap[l], dtype=np.float64))
    lang_means = {l: np.mean(vs, axis=0) for l, vs in lang_vecs_all.items() if vs}

    results = []
    for ca, cb in concept_pairs:
        va = concept_embeddings.get(ca, {})
        vb = concept_embeddings.get(cb, {})
        common = [l for l in languages if l in va and l in vb]
        if len(common) < 3:
            continue
        A = np.array([np.asarray(va[l], dtype=np.float64) for l in common])
        B = np.array([np.asarray(vb[l], dtype=np.float64) for l in common])
        LM = np.array([lang_means[l] for l in common])

        # Doubly-centered perturbations eps_a, eps_b
        Ac = A - LM
        Bc = B - LM
        ea = Ac - Ac.mean(axis=0, keepdims=True)
        eb = Bc - Bc.mean(axis=0, keepdims=True)
        na = np.linalg.norm(ea, axis=1)
        nb = np.linalg.norm(eb, axis=1)
        ve = (na > 1e-8) & (nb > 1e-8)
        coupling = float(np.mean(np.sum(ea[ve] * eb[ve], axis=1) / (na[ve] * nb[ve]))) if np.any(ve) else 0.0

        offsets = B - A
        centroid = offsets.mean(axis=0)
        c_norm = float(np.linalg.norm(centroid))
        off_norms = np.linalg.norm(offsets, axis=1)

        # Standard consistency
        cons = np.where((off_norms > 1e-8) & (c_norm > 1e-8), (offsets @ centroid) / np.clip(off_norms * c_norm, 1e-8, None), 0.0)

        # Leave-one-language-out consistency
        sum_off = offsets.sum(axis=0, keepdims=True)
        loo_c = (sum_off - offsets) / max(len(common) - 1, 1)
        loo_norms = np.linalg.norm(loo_c, axis=1)
        v_loo = (off_norms > 1e-8) & (loo_norms > 1e-8)
        loo_cons = float(np.mean(np.sum(offsets[v_loo] * loo_c[v_loo], axis=1) / (off_norms[v_loo] * loo_norms[v_loo]))) if np.any(v_loo) else 0.0

        per_lang = []
        fam_groups: Dict[str, List[float]] = {}
        for i, l in enumerate(common):
            fam = LANGUAGE_FAMILY_MAP.get(l, "Unknown")
            val = float(cons[i])
            per_lang.append({"lang": l, "family": fam, "consistency": val})
            fam_groups.setdefault(fam, []).append(val)

        per_fam = [
            {"family": fam, "mean_consistency": float(np.mean(vs)), "n": len(vs)}
            for fam, vs in sorted(fam_groups.items())
        ]
        is_ctrl = (ca, cb) in control_set or (cb, ca) in control_set
        results.append({
            "concept_a": ca,
            "concept_b": cb,
            "is_control": is_ctrl,
            "centroid_offset_norm": c_norm,
            "mean_consistency": float(cons.mean()),
            "loo_mean_consistency": loo_cons,
            "std_consistency": float(cons.std()),
            "perturbation_coupling": coupling,
            "n_languages": len(common),
            "per_language": per_lang,
            "per_family": per_fam,
        })

    if len(results) >= 3:
        norms = np.array([r["centroid_offset_norm"] for r in results], dtype=np.float64)
        cons_arr = np.array([r["mean_consistency"] for r in results], dtype=np.float64)
        slope, intercept = np.polyfit(norms, cons_arr, 1)
        lin_res = cons_arr - (slope * norms + intercept)

        # Scale-adaptive upper bound for concave saturation parameter c
        max_c = float(max(np.mean(norms ** 2) * 20.0, 500.0))
        opt = minimize_scalar(
            lambda cp: float(np.sum((cons_arr - norms / np.sqrt(norms ** 2 + max(cp, 1e-6))) ** 2)),
            bounds=(1e-6, max_c),
            method="bounded",
        )
        c_best = float(opt.x)
        conc_res = cons_arr - norms / np.sqrt(norms ** 2 + c_best)
        for r, lr, cr in zip(results, lin_res, conc_res):
            r["residual_consistency"] = float(lr)
            r["concave_residual_consistency"] = float(cr)
    return results


def compute_offset_analysis(
    ctx_emb: Dict[str, Dict[str, np.ndarray]],
    bare_emb: Dict[str, Dict[str, np.ndarray]],
    languages: Sequence[str],
    data_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute Study 6b offset_invariance.json AND offset_vector_demo.json."""
    pairs = _evaluate_offset_pairs(ctx_emb, languages, DEFAULT_OFFSET_PAIRS, SEMANTIC_OFFSET_CONTROL_PAIRS)
    bare_pairs = _evaluate_offset_pairs(bare_emb, languages, DEFAULT_OFFSET_PAIRS, SEMANTIC_OFFSET_CONTROL_PAIRS)

    # Summary stats on semantic vs control pairs
    def _pair_summary(plist):
        sem = [p for p in plist if not p["is_control"]]
        ctrl = [p for p in plist if p["is_control"]]
        if not sem or not ctrl:
            return {}
        u_lin, p_lin = sp_stats.mannwhitneyu([p["residual_consistency"] for p in sem], [p["residual_consistency"] for p in ctrl], alternative="greater")
        u_con, p_con = sp_stats.mannwhitneyu([p["concave_residual_consistency"] for p in sem], [p["concave_residual_consistency"] for p in ctrl], alternative="greater")
        u_loo, p_loo = sp_stats.mannwhitneyu([p["loo_mean_consistency"] for p in sem], [p["loo_mean_consistency"] for p in ctrl], alternative="greater")
        u_cp, p_cp = sp_stats.mannwhitneyu([p["perturbation_coupling"] for p in sem], [p["perturbation_coupling"] for p in ctrl], alternative="greater")
        return {
            "semantic_count": len(sem),
            "control_count": len(ctrl),
            "semantic_mean": float(np.mean([p["mean_consistency"] for p in sem])),
            "control_mean": float(np.mean([p["mean_consistency"] for p in ctrl])),
            "linear_resid_U": float(u_lin), "linear_resid_p": float(p_lin),
            "linear_resid_d": cohen_d([p["residual_consistency"] for p in sem], [p["residual_consistency"] for p in ctrl]),
            "concave_resid_U": float(u_con), "concave_resid_p": float(p_con),
            "loo_U": float(u_loo), "loo_p": float(p_loo),
            "coupling_sem_mean": float(np.mean([p["perturbation_coupling"] for p in sem])),
            "coupling_ctrl_mean": float(np.mean([p["perturbation_coupling"] for p in ctrl])),
            "coupling_U": float(u_cp), "coupling_p": float(p_cp),
        }

    # Distance- and POS-matched 15 vs 15 never-colexified negative control test
    clics = load_clics_frequencies(data_dir=data_dir)
    sem_only = [p for p in pairs if not p["is_control"]]
    all_concepts = sorted(ctx_emb.keys())
    # Precompute centroids for fast distance matching
    centroids_c = {
        c: np.mean([ctx_emb[c][l] for l in languages if l in ctx_emb[c]], axis=0)
        for c in all_concepts if any(l in ctx_emb[c] for l in languages)
    }
    sem_set = {(p["concept_a"], p["concept_b"]) for p in sem_only} | {(p["concept_b"], p["concept_a"]) for p in sem_only}
    matched_ctrl_pairs: List[Tuple[str, str]] = []
    used_ctrl: set[Tuple[str, str]] = set()
    for sp in sem_only:
        ca, cb = sp["concept_a"], sp["concept_b"]
        pos_pair = tuple(sorted([SWADESH_POS.get(ca, "other"), SWADESH_POS.get(cb, "other")]))
        target_d = sp["centroid_offset_norm"]
        best_cand = None
        best_diff = float("inf")
        for i in range(len(all_concepts)):
            for j in range(i + 1, len(all_concepts)):
                x, y = all_concepts[i], all_concepts[j]
                if (x, y) in sem_set or (x, y) in used_ctrl:
                    continue
                if clics.get((x, y), clics.get((y, x), 0)) > 0:
                    continue
                if tuple(sorted([SWADESH_POS.get(x, "other"), SWADESH_POS.get(y, "other")])) != pos_pair:
                    continue
                if x not in centroids_c or y not in centroids_c:
                    continue
                d = float(np.linalg.norm(centroids_c[y] - centroids_c[x]))
                diff = abs(d - target_d)
                if diff < best_diff:
                    best_diff = diff
                    best_cand = (x, y)
        if best_cand is not None:
            matched_ctrl_pairs.append(best_cand)
            used_ctrl.add(best_cand)

    matched_summary = {}
    if len(matched_ctrl_pairs) >= 5:
        matched_set = set(matched_ctrl_pairs)
        comb_pairs = [(p["concept_a"], p["concept_b"]) for p in sem_only] + matched_ctrl_pairs
        eval_m = _evaluate_offset_pairs(ctx_emb, languages, comb_pairs, matched_set)
        ms = [p for p in eval_m if not p["is_control"]]
        mc = [p for p in eval_m if p["is_control"]]
        u_raw, p_raw = sp_stats.mannwhitneyu([p["mean_consistency"] for p in ms], [p["mean_consistency"] for p in mc], alternative="greater")
        u_res, p_res = sp_stats.mannwhitneyu([p["residual_consistency"] for p in ms], [p["residual_consistency"] for p in mc], alternative="greater")
        u_cp, p_cp = sp_stats.mannwhitneyu([p["perturbation_coupling"] for p in ms], [p["perturbation_coupling"] for p in mc], alternative="greater")
        _, p_norm = sp_stats.mannwhitneyu([p["centroid_offset_norm"] for p in ms], [p["centroid_offset_norm"] for p in mc], alternative="two-sided")
        matched_summary = {
            "count": len(mc),
            "sem_mean": float(np.mean([p["mean_consistency"] for p in ms])),
            "ctrl_mean": float(np.mean([p["mean_consistency"] for p in mc])),
            "sem_norm_mean": float(np.mean([p["centroid_offset_norm"] for p in ms])),
            "ctrl_norm_mean": float(np.mean([p["centroid_offset_norm"] for p in mc])),
            "norm_p": float(p_norm),
            "raw_U": float(u_raw), "raw_p": float(p_raw),
            "resid_U": float(u_res), "resid_p": float(p_res),
            "coupling_U": float(u_cp), "coupling_p": float(p_cp),
        }

    # RHM High- vs Low-Resource offset consistency across languages
    lang_off_scores: Dict[str, List[float]] = {}
    for p in sem_only:
        for entry in p["per_language"]:
            lang_off_scores.setdefault(entry["lang"], []).append(entry["consistency"])
    hr_off = [float(np.mean(vs)) for l, vs in lang_off_scores.items() if l in HIGH_RESOURCE_LANGUAGES]
    lr_off = [float(np.mean(vs)) for l, vs in lang_off_scores.items() if l not in HIGH_RESOURCE_LANGUAGES]
    u_ro, p_ro = sp_stats.mannwhitneyu(hr_off, lr_off, alternative="greater") if (len(hr_off) >= 2 and len(lr_off) >= 2) else (0.0, 1.0)
    rhm_offset = {
        "high_resource_mean": float(np.mean(hr_off)) if hr_off else 0.0,
        "low_resource_mean": float(np.mean(lr_off)) if lr_off else 0.0,
        "U_statistic": float(u_ro),
        "p_value": float(p_ro),
    }

    # Build joint_vector_plot & offset_vector_demo (exact v2 blog schema)
    top_k = sorted(sem_only, key=lambda p: p["centroid_offset_norm"], reverse=True)[:15]
    unique_concepts = list(dict.fromkeys(c for p in top_k for c in (p["concept_a"], p["concept_b"])))
    joint_langs = sorted(set.intersection(*(
        {l for l in languages if l in ctx_emb.get(c, {})} for c in unique_concepts
    ))) if unique_concepts else []

    joint_plot = None
    vector_plot = None
    demo = {}
    if len(joint_langs) >= 3 and len(unique_concepts) >= 3:
        all_vecs = np.array(
            [ctx_emb[c][l] for c in unique_concepts for l in joint_langs],
            dtype=np.float64,
        )
        nl = len(joint_langs)
        pca = PCA(n_components=2)
        proj = pca.fit_transform(all_vecs)
        blocks = {c: proj[ci * nl : (ci + 1) * nl] for ci, c in enumerate(unique_concepts)}
        centroids = {
            c: {"x": float(blocks[c].mean(axis=0)[0]), "y": float(blocks[c].mean(axis=0)[1])}
            for c in unique_concepts
        }
        per_language = {}
        for li, l in enumerate(joint_langs):
            per_language[l] = {
                "family": LANGUAGE_FAMILY_MAP.get(l, "Unknown"),
                "points": {c: {"x": float(blocks[c][li, 0]), "y": float(blocks[c][li, 1])} for c in unique_concepts},
            }
        joint_plot = {
            "pairs": [
                {
                    "concept_a": p["concept_a"],
                    "concept_b": p["concept_b"],
                    "centroid_offset_norm": float(p["centroid_offset_norm"]),
                    "mean_consistency": float(p["mean_consistency"]),
                }
                for p in top_k
            ],
            "concepts": unique_concepts,
            "centroids": centroids,
            "per_language": per_language,
            "explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        }

        best = max(joint_plot["pairs"], key=lambda p: p["mean_consistency"])
        ca, cb = best["concept_a"], best["concept_b"]
        vector_plot = {
            "concept_a": ca,
            "concept_b": cb,
            "centroid_a": centroids[ca],
            "centroid_b": centroids[cb],
            "per_language": [
                {
                    "lang": l,
                    "family": per_language[l]["family"],
                    "ax": per_language[l]["points"][ca]["x"],
                    "ay": per_language[l]["points"][ca]["y"],
                    "bx": per_language[l]["points"][cb]["x"],
                    "by": per_language[l]["points"][cb]["y"],
                }
                for l in joint_langs
            ],
            "reference_concepts": [
                {"concept": c, "x": centroids[c]["x"], "y": centroids[c]["y"]}
                for c in unique_concepts if c not in (ca, cb)
            ],
            "explained_variance": joint_plot["explained_variance"],
        }

        # Build offset_vector_demo JSON
        pair_colors = [
            "#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd",
            "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#393b79",
            "#e6550d", "#637939", "#7b4173", "#3182bd", "#ad494a",
        ]
        demo_langs = ["eng_Latn", "zho_Hans", "arb_Arab", "hin_Deva", "swh_Latn", "jpn_Jpan", "spa_Latn"]
        panel_a = [
            {"lang": l, "family": per_language[l]["family"], **per_language[l]["points"]}
            for l in joint_langs
        ]
        panel_b = []
        for l in joint_langs:
            pts = per_language[l]["points"]
            offs = {}
            for p in joint_plot["pairs"]:
                a, b = p["concept_a"], p["concept_b"]
                offs[f"{a}\u2192{b}"] = {"dx": pts[b]["x"] - pts[a]["x"], "dy": pts[b]["y"] - pts[a]["y"]}
            panel_b.append({"lang": l, "family": per_language[l]["family"], "offsets": offs})
        c_offs = {
            f"{p['concept_a']}\u2192{p['concept_b']}": {
                "dx": centroids[p["concept_b"]]["x"] - centroids[p["concept_a"]]["x"],
                "dy": centroids[p["concept_b"]]["y"] - centroids[p["concept_a"]]["y"],
            }
            for p in joint_plot["pairs"]
        }
        top_set = {(p["concept_a"], p["concept_b"]) for p in joint_plot["pairs"]}
        bar_chart = [
            {
                "pair": f"{p['concept_a']}\u2192{p['concept_b']}",
                "concept_a": p["concept_a"],
                "concept_b": p["concept_b"],
                "mean_consistency": round(p["mean_consistency"], 4),
                "std_consistency": round(p["std_consistency"], 4),
                "is_top5": (p["concept_a"], p["concept_b"]) in top_set,
            }
            for p in sorted(pairs, key=lambda x: -x["mean_consistency"])
        ]
        fam_bk: Dict[str, Dict[str, float]] = {}
        for p in pairs:
            if (p["concept_a"], p["concept_b"]) not in top_set:
                continue
            k = f"{p['concept_a']}\u2192{p['concept_b']}"
            for e in p["per_family"]:
                fam_bk.setdefault(e["family"], {})[k] = round(e["mean_consistency"], 4)
        demo = {
            "pairs": [
                {
                    "concept_a": p["concept_a"],
                    "concept_b": p["concept_b"],
                    "label": f"{p['concept_a']}\u2192{p['concept_b']}",
                    "color": pair_colors[i % len(pair_colors)],
                    "consistency": round(p["mean_consistency"], 4),
                    "centroid_offset_norm": round(p["centroid_offset_norm"], 2),
                }
                for i, p in enumerate(joint_plot["pairs"])
            ],
            "concepts": unique_concepts,
            "centroids": centroids,
            "explained_variance": joint_plot["explained_variance"],
            "demo_langs": demo_langs,
            "panel_a": panel_a,
            "panel_b": panel_b,
            "centroid_offsets": c_offs,
            "bar_chart": bar_chart,
            "family_breakdown": fam_bk,
            "num_languages": len(joint_langs),
        }

    offset_json = {
        "num_pairs": len(pairs),
        "num_languages": len(languages),
        "pairs": pairs,
        "bare_word_pairs": bare_pairs,
        "summary": _pair_summary(pairs),
        "bare_summary": _pair_summary(bare_pairs),
        "matched_controls": matched_summary,
        "rhm_offset_asymmetry": rhm_offset,
        "joint_vector_plot": joint_plot,
        "vector_plot": vector_plot,
    }
    return offset_json, demo


# ---------------------------------------------------------------------------
# Study 1b: Layerwise Emergence Across Normalized Depth 0% -> 100%
# ---------------------------------------------------------------------------

def compute_layerwise_analysis(
    model_id: str,
    E_ctx: np.ndarray,
    E_bare: Optional[np.ndarray],
    present: np.ndarray,
    concepts: Sequence[str],
    languages: Sequence[str],
) -> Dict[str, Any]:
    """Full layerwise trajectory across all transformer blocks 0..L-1.

    E_ctx: (n_layers, C, n_langs, D) float32
    E_bare: optional (n_layers, C, n_langs, D) float32
    """
    n_layers, C, L, D = E_ctx.shape
    concept_traj: Dict[str, Dict[int, float]] = {c: {} for c in concepts}
    layers_out = []

    conv_means, csm_cens, bare_csm_cens = [], [], []
    for lidx in range(n_layers):
        depth = float(lidx / max(n_layers - 1, 1))
        arr = E_ctx[lidx].astype(np.float64)

        # Per-concept convergence
        per_c = []
        for ci, c in enumerate(concepts):
            idx = np.where(present[ci])[0]
            if idx.size < 2:
                continue
            Vn = l2_normalize(arr[ci, idx, :])
            sim = np.clip(Vn @ Vn.T, -1.0, 1.0)
            score = float(sim[np.triu_indices(idx.size, k=1)].mean())
            per_c.append((c, score))
            concept_traj[c][lidx] = round(score, 4)

        scores_arr = np.array([s for _, s in per_c], dtype=np.float64)
        conv_mean = float(scores_arr.mean()) if scores_arr.size else 0.0
        conv_std = float(scores_arr.std()) if scores_arr.size else 0.0
        conv_means.append(conv_mean)

        # Category-level convergence at this layer (tracks POS-selective terminal unpacking!)
        sim_map = {c: s for c, s in per_c}
        cat_conv = {}
        for cat, members in SWADESH_CATEGORIES.items():
            vals = [sim_map[c] for c in members if c in sim_map]
            if vals:
                cat_conv[cat] = round(float(np.mean(vals)), 4)

        # Raw & Language-centered CSM + between/within distances
        csm_raw, raw_w, raw_b, _, _, _ = _csm_from_tensor(arr, present)
        l_cnt = present.sum(axis=0)
        l_means = np.zeros((L, D), dtype=np.float64)
        vl = l_cnt > 0
        l_means[vl] = np.where(present[:, :, None], arr, 0.0)[:, vl, :].sum(axis=0) / l_cnt[vl, None]
        arr_cen = np.where(present[:, :, None], arr - l_means[None, :, :], 0.0)
        csm_cen, cen_w, cen_b, _, _, _ = _csm_from_tensor(arr_cen, present)
        csm_cens.append(csm_cen)

        # Two-way SS decomposition & PR at this layer
        decomp = compute_two_way_decomposition(arr, present)

        # Bare-word metrics at this layer if available
        bare_block: Dict[str, Any] = {}
        if E_bare is not None:
            barr = E_bare[lidx].astype(np.float64)
            bcsm_raw, _, _, _, _, _ = _csm_from_tensor(barr, present)
            bl_means = np.zeros((L, D), dtype=np.float64)
            bl_means[vl] = np.where(present[:, :, None], barr, 0.0)[:, vl, :].sum(axis=0) / l_cnt[vl, None]
            barr_cen = np.where(present[:, :, None], barr - bl_means[None, :, :], 0.0)
            bcsm_cen, _, _, _, _, _ = _csm_from_tensor(barr_cen, present)
            bare_csm_cens.append(bcsm_cen)
            bdecomp = compute_two_way_decomposition(barr, present)
            bare_block = {
                "bare_csm_raw_ratio": round(float(bcsm_raw), 4),
                "bare_csm_centered_ratio": round(float(bcsm_cen), 4),
                "bare_ss_concept_pct": round(float(bdecomp["ss_concept_pct"]), 2),
                "bare_ss_lang_pct": round(float(bdecomp["ss_lang_pct"]), 2),
                "bare_pr_lang": round(float(bdecomp["pr_lang"]), 2),
                "bare_pr_concept": round(float(bdecomp["pr_concept"]), 2),
            }

        per_c.sort(key=lambda x: x[1], reverse=True)
        layers_out.append({
            "layer": int(lidx),
            "depth": round(depth, 4),
            "convergence_mean": round(conv_mean, 4),
            "convergence_std": round(conv_std, 4),
            "csm_raw_ratio": round(float(csm_raw), 4),
            "csm_centered_ratio": round(float(csm_cen), 4),
            "raw_mean_within": round(float(raw_w), 4),
            "raw_mean_between": round(float(raw_b), 4),
            "centered_mean_within": round(float(cen_w), 4),
            "centered_mean_between": round(float(cen_b), 4),
            "ss_concept_pct": round(float(decomp["ss_concept_pct"]), 2),
            "ss_lang_pct": round(float(decomp["ss_lang_pct"]), 2),
            "ss_resid_pct": round(float(decomp["ss_resid_pct"]), 2),
            "pr_lang": round(float(decomp["pr_lang"]), 2),
            "pr_concept": round(float(decomp["pr_concept"]), 2),
            "category_convergence": cat_conv,
            "top_5_concepts": [c for c, _ in per_c[:5]],
            "bottom_5_concepts": [c for c, _ in per_c[-5:]][::-1] if len(per_c) >= 5 else [c for c, _ in per_c],
            **bare_block,
        })

    diffs_conv = np.diff(np.array(conv_means)) if n_layers >= 2 else np.array([0.0])
    emergence_layer = int(np.argmax(diffs_conv) + 1) if diffs_conv.size else 0
    peak_conv_layer = int(np.argmax(conv_means)) if conv_means else 0

    # Peak conceptual layer: layer maximizing centered CSM across transformer blocks
    peak_csm_layer = int(np.argmax(csm_cens)) if csm_cens else 0
    diffs_csm = np.diff(np.array(csm_cens)) if n_layers >= 2 else np.array([0.0])
    phase_layer = int(np.argmax(diffs_csm) + 1) if diffs_csm.size else 0

    peak_bare_csm_layer = int(np.argmax(bare_csm_cens)) if bare_csm_cens else peak_csm_layer

    return {
        "model": model_id,
        "num_layers": int(n_layers),
        "languages": list(languages),
        "layers": layers_out,
        "summary": {
            "convergence_emergence_layer": emergence_layer,
            "convergence_emergence_depth": round(emergence_layer / max(n_layers - 1, 1), 3),
            "peak_convergence_layer": peak_conv_layer,
            "peak_convergence_depth": round(peak_conv_layer / max(n_layers - 1, 1), 3),
            "peak_convergence_mean": round(float(conv_means[peak_conv_layer]), 4) if conv_means else 0.0,
            "peak_csm_layer": peak_csm_layer,
            "peak_csm_depth": round(peak_csm_layer / max(n_layers - 1, 1), 3),
            "peak_csm_centered": round(float(csm_cens[peak_csm_layer]), 4) if csm_cens else 0.0,
            "peak_bare_csm_layer": peak_bare_csm_layer,
            "peak_bare_csm_centered": round(float(bare_csm_cens[peak_bare_csm_layer]), 4) if bare_csm_cens else 0.0,
            "csm_phase_transition_layer": phase_layer,
            "final_layer_convergence": round(float(conv_means[-1]), 4) if conv_means else 0.0,
            "final_layer_csm_centered": round(float(csm_cens[-1]), 4) if csm_cens else 0.0,
        },
        "concept_trajectories": concept_traj,
    }
