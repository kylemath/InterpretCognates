"""End-to-end model-agnostic benchmark pipeline generating standardized multi-model JSON artifacts."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp_stats
from sklearn.decomposition import PCA

from .adapters import DEFAULT_CONTEXT_TEMPLATE, ModelAdapter, PoolingMode, model_slug
from .corpora import (
    Corpus,
    DEFAULT_DATA_DIR,
    LANGUAGE_FAMILY_MAP,
    SAMPLE_DIVERSE_30,
    load_color_terms,
    load_non_swadesh_60,
    load_non_swadesh_controlled,
    load_swadesh_corpus,
)
from .geometry import (
    abtt_correct,
    compute_category_anova,
    compute_colexification_analysis,
    compute_color_analysis,
    compute_convergence_ranking,
    compute_csm,
    compute_isotropy_sensitivity,
    compute_layerwise_analysis,
    compute_offset_analysis,
    compute_phylogenetic_analysis,
    compute_surface_form_decomposition,
    compute_swadesh_comparison,
    project_embeddings,
    sentence_similarity_matrix,
)

ABTT_K_VALUES = (0, 1, 3, 5, 10)
REFERENCE_ABTT_K = 3


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.ndarray, np.generic)):
        if obj.ndim == 0 or obj.size == 1:
            val = obj.item()
            if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
                return None
            return val
        return [_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def _write_json(path: Path, data: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize(data)
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            json.dump(clean, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(clean, f, indent=2, ensure_ascii=False)
    kb = path.stat().st_size / 1024
    print(f"    -> wrote {path.name} ({kb:.1f} KB)")


def _flatten_corpus(corpus: Corpus, languages: Optional[Sequence[str]] = None) -> Tuple[List[str], List[str], List[Tuple[str, str]]]:
    langs = list(languages) if languages is not None else corpus.languages
    words, wlangs, keys = [], [], []
    for c, trans in corpus.concepts.items():
        for l in langs:
            w = trans.get(l)
            if w:
                words.append(w)
                wlangs.append(l)
                keys.append((c, l))
    return words, wlangs, keys


def _matrix_to_concept_dict(
    mat: np.ndarray, keys: Sequence[Tuple[str, str]]
) -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for (c, l), v in zip(keys, mat):
        out.setdefault(c, {})[l] = v
    return out


def _fertility_by_concept(
    fertilities: np.ndarray, keys: Sequence[Tuple[str, str]]
) -> Dict[str, float]:
    buckets: Dict[str, List[int]] = {}
    for (c, _l), f in zip(keys, fertilities):
        buckets.setdefault(c, []).append(int(f))
    return {c: float(np.mean(vs)) for c, vs in buckets.items()}


def _build_scorecard(
    layer_idx: int,
    num_layers: int,
    csm_json: Dict[str, Any],
    sw_conv_json: Dict[str, Any],
    dectx_json: Dict[str, Any],
    ctrl_comp_json: Dict[str, Any],
    phylo_json: Dict[str, Any],
    colex_json: Dict[str, Any],
    color_json: Dict[str, Any],
    offset_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Compact headline scorecard rendered in the MacBook-Compare top grid & manuscript Table 1."""
    vd_ctx = csm_json.get("variance_decomposition", {})
    bare = csm_json.get("bare_word", {})
    vd_bare = bare.get("variance_decomposition", {})
    cat_a = sw_conv_json.get("category_anova", {})
    surf = sw_conv_json.get("surface_decomposition", {})
    pos_c = ctrl_comp_json.get("pos_matched_nouns", {}).get("corrected", {})
    fert_a = ctrl_comp_json.get("fertility_ancova", {})
    mantel = phylo_json.get("mantel_test") or {}
    strat = mantel.get("stratified") or {}
    mantel_b = phylo_json.get("mantel_test_bare_word") or {}
    strat_b = mantel_b.get("stratified") or {}
    rhm_p = phylo_json.get("rhm_resource_asymmetry") or {}
    colex_sd = colex_json.get("controls", {}).get("string_distinct", {})
    colex_wc = colex_json.get("controls", {}).get("within_category", {})
    bk = color_json.get("berlin_kay_stats", {})
    bk_b = color_json.get("bare_berlin_kay_stats", {})
    off_s = offset_json.get("summary", {})
    off_b = offset_json.get("bare_summary", {})
    ranking = sw_conv_json.get("convergence_ranking_corrected", [])
    mean_conv = float(np.mean([r["mean_similarity"] for r in ranking])) if ranking else 0.0

    return {
        "layer_index": int(layer_idx),
        "layer_depth_pct": round(100.0 * layer_idx / max(num_layers - 1, 1), 1),
        "csm_ctx_raw": round(float(csm_json.get("raw_ratio", 0.0)), 3),
        "csm_ctx_centered": round(float(csm_json.get("centered_ratio", 0.0)), 3),
        "csm_ctx_gain": round(float(csm_json.get("improvement_factor", 0.0)), 2),
        "csm_bare_raw": round(float(bare.get("raw_ratio", 0.0)), 3),
        "csm_bare_centered": round(float(bare.get("centered_ratio", 0.0)), 3),
        "csm_bare_gain": round(float(bare.get("improvement_factor", 0.0)), 2),
        "csm_cross_script_bare_centered": round(float(bare.get("cross_script_centered_ratio", 0.0)), 3),
        "csm_perm_null": round(float(bare.get("permutation_null_ratio", 1.0)), 3),
        "ss_concept_ctx_pct": round(float(vd_ctx.get("ss_concept_pct", 0.0)), 1),
        "ss_lang_ctx_pct": round(float(vd_ctx.get("ss_lang_pct", 0.0)), 1),
        "ss_concept_bare_pct": round(float(vd_bare.get("ss_concept_pct", 0.0)), 1),
        "ss_lang_bare_pct": round(float(vd_bare.get("ss_lang_pct", 0.0)), 1),
        "pr_lang_bare": round(float(vd_bare.get("pr_lang", 0.0)), 1),
        "pr_lang_ctx": round(float(vd_ctx.get("pr_lang", 0.0)), 1),
        "pr_concept_ctx": round(float(vd_ctx.get("pr_concept", 0.0)), 1),
        "pr_concept_bare": round(float(vd_bare.get("pr_concept", 0.0)), 1),
        "swadesh_mean_conv_abtt": round(mean_conv, 3),
        "category_eta_pct": round(float(cat_a.get("eta_pct", 0.0)), 1),
        "category_anova_p": cat_a.get("anova_p", 1.0),
        "carrier_vs_bare_rho": round(float(dectx_json.get("comparison", {}).get("spearman_rho", 0.0)), 3),
        "ortho_r2": round(float(surf.get("orthographic", {}).get("r2", 0.0)), 4),
        "phonetic_r2": round(float(surf.get("phonetic", {}).get("r2", 0.0)), 4),
        "fertility_r2": round(float(surf.get("fertility", {}).get("r2", 0.0)), 4),
        "pos_noun_swadesh_d": round(float(pos_c.get("cohen_d", 0.0)), 2),
        "pos_noun_swadesh_p": pos_c.get("p_value", 1.0),
        "fertility_ancova_t": round(float(fert_a.get("fertility_t", 0.0)), 2),
        "fertility_ancova_p": fert_a.get("fertility_p", 1.0),
        "swadesh_given_fert_p": fert_a.get("swadesh_given_fertility_p", 1.0),
        "asjp_within_subfamily_rho": round(float(strat.get("within_subfamily_nld", {}).get("rho", 0.0)), 3),
        "asjp_within_subfamily_ldnd_rho": round(float(strat.get("within_subfamily_ldnd", {}).get("rho", 0.0)), 3),
        "asjp_within_subfamily_block_p": strat.get("within_subfamily_block_p", 1.0),
        "asjp_cross_script_subfamily_rho": round(float(strat.get("within_subfamily_cross_script", {}).get("rho", 0.0)), 3),
        "asjp_global_ctx_rho": round(float(mantel.get("rho", 0.0)), 3),
        "asjp_global_bare_rho": round(float(mantel_b.get("rho", 0.0)), 3),
        "asjp_bare_subfamily_rho": round(float(strat_b.get("within_subfamily_nld", {}).get("rho", 0.0)), 3),
        "rhm_high_res_dist": round(float(rhm_p.get("high_resource_mean_dist", 0.0)), 3),
        "rhm_low_res_dist": round(float(rhm_p.get("low_resource_mean_dist", 0.0)), 3),
        "rhm_resource_p": rhm_p.get("p_value", 1.0),
        "colex_cohen_d": round(float(colex_json.get("cohen_d", 0.0)), 2),
        "colex_p": colex_json.get("p_value", 1.0),
        "colex_string_distinct_d": round(float(colex_sd.get("cohen_d", 0.0)), 2),
        "colex_within_cat_rho": round(float(colex_wc.get("spearman_rho", 0.0)), 3),
        "color_bk_rho_ctx": round(float(bk.get("spearman_rho_canonical", 0.0)), 3),
        "color_bk_p_ctx": bk.get("spearman_p_canonical", 1.0),
        "color_bk_rho_bare": round(float(bk_b.get("spearman_rho_canonical", 0.0)), 3),
        "color_bk_p_bare": bk_b.get("spearman_p_canonical", 1.0),
        "color_pc1_var_pct": round(float((color_json.get("explained_variance") or [0.0])[0] * 100.0), 1),
        "offset_semantic_mean": round(float(off_s.get("semantic_mean", 0.0)), 3),
        "offset_resid_d": round(float(off_s.get("linear_resid_d", 0.0)), 2),
        "offset_resid_p": off_s.get("linear_resid_p", 1.0),
        "offset_coupling_sem": round(float(off_s.get("coupling_sem_mean", 0.0)), 3),
        "offset_coupling_ctrl": round(float(off_s.get("coupling_ctrl_mean", 0.0)), 3),
        "offset_coupling_p": off_s.get("coupling_p", 1.0),
        "offset_bare_coupling_sem": round(float(off_b.get("coupling_sem_mean", 0.0)), 3),
        "offset_bare_coupling_p": off_b.get("coupling_p", 1.0),
    }


def _compute_and_write_layer_suite(
    layer_dir: Path,
    layer_idx: int,
    num_layers: int,
    *,
    swadesh: Corpus,
    non_swadesh_60: Corpus,
    non_swadesh_ctrl: Corpus,
    color_corpus: Corpus,
    sw_ctx_mat: np.ndarray,
    sw_bare_mat: np.ndarray,
    sw_keys: Sequence[Tuple[str, str]],
    sw_fert_map: Dict[str, float],
    nsw60_mat: np.ndarray,
    nsw60_keys: Sequence[Tuple[str, str]],
    nsw60_fert_map: Dict[str, float],
    nsw_ctrl_mat: np.ndarray,
    nsw_ctrl_keys: Sequence[Tuple[str, str]],
    nsw_ctrl_fert_map: Dict[str, float],
    color_ctx_mat: np.ndarray,
    color_bare_mat: np.ndarray,
    color_keys: Sequence[Tuple[str, str]],
    water_mat: np.ndarray,
    water_langs: Sequence[str],
    data_dir: Path,
) -> Dict[str, Any]:
    """Compute and write all 12 Study 1–6 JSON files for one layer (peak or final) and return scorecard."""
    langs = swadesh.languages
    sw_emb_ctx = _matrix_to_concept_dict(sw_ctx_mat, sw_keys)
    sw_emb_bare = _matrix_to_concept_dict(sw_bare_mat, sw_keys)

    # 1. Swadesh convergence (raw + ABTT k=3) + category ANOVA + surface decomposition
    rank_raw = compute_convergence_ranking(sw_emb_ctx, langs)
    corr_mat = abtt_correct(sw_ctx_mat, k=REFERENCE_ABTT_K)
    sw_emb_corr = _matrix_to_concept_dict(corr_mat, sw_keys)
    rank_corr = compute_convergence_ranking(sw_emb_corr, langs)
    cat_anova_ctx = compute_category_anova(rank_corr, fertility_by_concept=sw_fert_map)
    surf_decomp = compute_surface_form_decomposition(swadesh, rank_corr, sw_fert_map)

    sw_conv_json = {
        "layer": int(layer_idx),
        "num_concepts": len(swadesh.concepts),
        "num_languages": len(langs),
        "total_embeddings": int(sw_ctx_mat.shape[0]),
        "convergence_ranking_raw": rank_raw,
        "convergence_ranking_corrected": rank_corr,
        "category_anova": cat_anova_ctx,
        "surface_decomposition": surf_decomp,
        "mean_subword_fertility": float(np.mean(list(sw_fert_map.values()))) if sw_fert_map else 1.0,
    }
    _write_json(layer_dir / "swadesh_convergence.json", sw_conv_json)

    # 2. Isotropy sensitivity (k in 0, 1, 3, 5, 10)
    iso_json = compute_isotropy_sensitivity(
        sw_ctx_mat, sw_keys, langs, k_values=ABTT_K_VALUES, reference_k=REFERENCE_ABTT_K
    )
    _write_json(layer_dir / "isotropy_sensitivity.json", iso_json)

    # 3. Decontextualized bare-word baseline
    bare_corr_mat = abtt_correct(sw_bare_mat, k=REFERENCE_ABTT_K)
    sw_emb_bare_corr = _matrix_to_concept_dict(bare_corr_mat, sw_keys)
    rank_bare_corr = compute_convergence_ranking(sw_emb_bare_corr, langs)
    cat_anova_bare = compute_category_anova(rank_bare_corr, fertility_by_concept=sw_fert_map)

    ctx_map = {r["concept"]: r["mean_similarity"] for r in rank_corr}
    bare_map = {r["concept"]: r["mean_similarity"] for r in rank_bare_corr}
    order = [r["concept"] for r in rank_corr if r["concept"] in bare_map]
    cv = np.array([ctx_map[c] for c in order])
    bv = np.array([bare_map[c] for c in order])
    rho_cb, p_cb = sp_stats.spearmanr(cv, bv)
    t_cb, tp_cb = sp_stats.ttest_rel(cv, bv)

    csm_bare = compute_csm(sw_emb_bare, langs)
    dectx_json = {
        "method": "decontextualized_baseline",
        "layer": int(layer_idx),
        "num_languages": len(langs),
        "num_concepts": len(swadesh.concepts),
        "comparison": {
            "contextualized_scores": [{"concept": c, "mean_similarity": float(ctx_map[c])} for c in order],
            "decontextualized_scores": sorted(
                [{"concept": c, "mean_similarity": float(bare_map[c])} for c in order],
                key=lambda x: -x["mean_similarity"],
            ),
            "spearman_rho": float(rho_cb),
            "spearman_p": float(p_cb),
            "mean_difference": float((cv - bv).mean()),
            "paired_t_stat": float(t_cb),
            "paired_t_p": float(tp_cb),
        },
        "category_anova_bare": cat_anova_bare,
        "bare_word_csm": csm_bare,
        "per_concept": [
            {
                "concept": c,
                "contextualized": float(ctx_map[c]),
                "decontextualized": float(bare_map[c]),
                "difference": float(ctx_map[c] - bare_map[c]),
            }
            for c in order
        ],
    }
    _write_json(layer_dir / "decontextualized_convergence.json", dectx_json)

    # 4. Conceptual store metric (carrier + bare + two-way SS + PR + cross-script + null)
    csm_json = compute_csm(sw_emb_ctx, langs)
    csm_json["layer"] = int(layer_idx)
    csm_json["bare_word"] = csm_bare
    _write_json(layer_dir / "conceptual_store.json", csm_json)

    # 5 & 6. Swadesh vs Non-Swadesh (loanword-heavy & controlled + POS + strict + fertility ANCOVA)
    langs_60 = sorted(set(swadesh.languages) & set(non_swadesh_60.languages))
    nsw60_emb = _matrix_to_concept_dict(nsw60_mat, nsw60_keys)
    sw_comp_json = compute_swadesh_comparison(
        swadesh, non_swadesh_60, sw_emb_ctx, nsw60_emb, sw_fert_map, nsw60_fert_map, langs_60, abtt_k=REFERENCE_ABTT_K
    )
    _write_json(layer_dir / "swadesh_comparison.json", sw_comp_json)

    langs_ctrl = sorted(set(swadesh.languages) & set(non_swadesh_ctrl.languages))
    nsw_ctrl_emb = _matrix_to_concept_dict(nsw_ctrl_mat, nsw_ctrl_keys)
    ctrl_comp_json = compute_swadesh_comparison(
        swadesh, non_swadesh_ctrl, sw_emb_ctx, nsw_ctrl_emb, sw_fert_map, nsw_ctrl_fert_map, langs_ctrl, abtt_k=REFERENCE_ABTT_K
    )
    _write_json(layer_dir / "improved_swadesh_comparison.json", ctrl_comp_json)

    # 7. Phylogenetic / ASJP NLD & LDND / RHM
    phylo_json = compute_phylogenetic_analysis(sw_emb_ctx, sw_emb_bare, langs, data_dir=data_dir)
    _write_json(layer_dir / "phylogenetic.json", phylo_json, compact=True)

    # 8. CLICS³ Colexification + all controls
    colex_json = compute_colexification_analysis(sw_emb_ctx, sw_emb_bare, swadesh, langs, data_dir=data_dir)
    _write_json(layer_dir / "colexification.json", colex_json, compact=True)

    # 9. Berlin & Kay Color Circle
    color_json = compute_color_analysis(color_ctx_mat, color_bare_mat, color_keys, color_corpus)
    _write_json(layer_dir / "color_circle.json", color_json, compact=True)

    # 10 & 11. Semantic Offset Invariance + Interactive Demo
    offset_json, demo_json = compute_offset_analysis(sw_emb_ctx, sw_emb_bare, langs, data_dir=data_dir)
    _write_json(layer_dir / "offset_invariance.json", offset_json, compact=True)
    _write_json(layer_dir / "offset_vector_demo.json", demo_json, compact=True)

    # 12. Sample concept ('water') 3D manifold
    water_pts = project_embeddings(water_mat, water_langs)
    for pt in water_pts:
        pt["family"] = LANGUAGE_FAMILY_MAP.get(pt["label"], "Unknown")
    water_sim = sentence_similarity_matrix(water_mat).tolist()
    water_trans = swadesh.concepts.get("water", {})
    sample_json = {
        "concept": "water",
        "context_template": "I drink {word}.",
        "labels": list(water_langs),
        "language_ids": list(water_langs),
        "translations": [{"lang": l, "word": water_trans[l], "text": water_trans[l]} for l in water_langs],
        "embedding_points": water_pts,
        "similarity_matrix": water_sim,
    }
    _write_json(layer_dir / "sample_concept.json", sample_json)

    return _build_scorecard(
        layer_idx, num_layers, csm_json, sw_conv_json, dectx_json,
        ctrl_comp_json, phylo_json, colex_json, color_json, offset_json,
    )


def _compute_color_layers_json(
    adapter: ModelAdapter,
    color_corpus: Corpus,
    sample_layers: Sequence[int],
    batch_size: int,
    ref_layer: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract Berlin & Kay color circle across sampled layers using intrinsic per-layer 3D PCA.

    Each sampled layer uses its own intrinsic 3D PCA fitted on its 11 color centroids (preventing
    norm-scale or subspace-rotation crushing across distant causal LLM blocks), with consistent
    axis sign alignment across layers (PC1 oriented along Berlin & Kay evolutionary stage, PC2/PC3
    sign-aligned to the anchor layer) and live raw vs. language-centered 3D cluster SNR.
    """
    from .corpora import BERLIN_KAY_STAGES
    from .geometry import _bk_stats_for_centroids

    words, langs, keys = _flatten_corpus(color_corpus)
    res = adapter.embed_words_batch_layers(
        words, langs, layers=sample_layers, context_template=DEFAULT_CONTEXT_TEMPLATE, batch_size=batch_size
    )
    vecs_by_layer = res["vectors"]
    color_indices: Dict[str, List[int]] = {}
    for i, (cname, _lc) in enumerate(keys):
        color_indices.setdefault(cname, []).append(i)

    anchor_layer = ref_layer if (ref_layer is not None and ref_layer in vecs_by_layer) else sample_layers[-1]
    c_labels = list(color_indices.keys())
    bk_vec = np.array([BERLIN_KAY_STAGES.get(c, 4.0) for c in c_labels], dtype=np.float64)

    # Fit anchor layer PCA first to establish a consistent PC2/PC3 sign reference
    ref_arr = vecs_by_layer[anchor_layer].astype(np.float64)
    ref_c_vecs = np.array([ref_arr[idxs].mean(axis=0) for idxs in color_indices.values()], dtype=np.float64)
    n_comp = min(3, ref_c_vecs.shape[0], ref_c_vecs.shape[1])
    pca_ref = PCA(n_components=n_comp).fit(ref_c_vecs)
    ref_proj = pca_ref.transform(ref_c_vecs)
    if np.corrcoef(ref_proj[:, 0], bk_vec)[0, 1] < 0:
        ref_proj[:, 0] *= -1.0

    color_mean_len = {
        cname: float(np.mean([len(w) for w in trans.values() if w]))
        for cname, trans in color_corpus.concepts.items()
    }

    layers_out: Dict[str, Any] = {}
    for lidx in sample_layers:
        arr = vecs_by_layer[lidx].astype(np.float64)
        lc_vecs = np.array([arr[idxs].mean(axis=0) for idxs in color_indices.values()], dtype=np.float64)
        pca_l = PCA(n_components=n_comp).fit(lc_vecs)
        p_cent = pca_l.transform(lc_vecs)
        p_all = pca_l.transform(arr)

        # Consistent sign orientation without distorting intrinsic PC1/PC2/PC3 axes
        signs = np.ones(n_comp, dtype=np.float64)
        if np.std(p_cent[:, 0]) > 1e-12 and np.corrcoef(p_cent[:, 0], bk_vec)[0, 1] < 0:
            signs[0] = -1.0
        for dim_i in range(1, n_comp):
            if float(np.dot(p_cent[:, dim_i], ref_proj[:, dim_i])) < 0:
                signs[dim_i] = -1.0
        p_cent = p_cent * signs[None, :]
        p_all = p_all * signs[None, :]

        # Compute 3D cluster SNR (centroid RMS radius / mean within-color scatter), raw & lang-centered
        c_rad = float(np.linalg.norm(p_cent - p_cent.mean(axis=0, keepdims=True), axis=1).mean())
        lang_buckets: Dict[str, List[np.ndarray]] = {}
        for i, (_cname, lc) in enumerate(keys):
            lang_buckets.setdefault(lc, []).append(p_all[i])
        lang_means = {lc: np.mean(vs, axis=0) for lc, vs in lang_buckets.items()}
        p_all_cen = np.array([p_all[i] - lang_means[keys[i][1]] for i in range(len(keys))], dtype=np.float64)

        w_raw_list, w_cen_list = [], []
        for idxs in color_indices.values():
            pts_r = p_all[idxs]
            pts_c = p_all_cen[idxs]
            w_raw_list.append(float(np.linalg.norm(pts_r - pts_r.mean(axis=0, keepdims=True), axis=1).mean()))
            w_cen_list.append(float(np.linalg.norm(pts_c - pts_c.mean(axis=0, keepdims=True), axis=1).mean()))
        snr_raw = c_rad / max(float(np.mean(w_raw_list)), 1e-8)
        snr_cen = c_rad / max(float(np.mean(w_cen_list)), 1e-8)

        centroids = [
            {
                "label": c_labels[ci],
                "x": round(float(p_cent[ci, 0]), 3),
                "y": round(float(p_cent[ci, 1]), 3) if n_comp >= 2 else 0.0,
                "z": round(float(p_cent[ci, 2]), 3) if n_comp >= 3 else 0.0,
            }
            for ci in range(len(c_labels))
        ]
        per_lang = [
            {
                "c": cname,
                "l": lc,
                "f": LANGUAGE_FAMILY_MAP.get(lc, "Unknown"),
                "x": round(float(p_all[i, 0]), 2),
                "y": round(float(p_all[i, 1]), 2) if n_comp >= 2 else 0.0,
                "z": round(float(p_all[i, 2]), 2) if n_comp >= 3 else 0.0,
            }
            for i, (cname, lc) in enumerate(keys)
        ]
        layers_out[str(lidx)] = {
            "layer": int(lidx),
            "depth": round(float(lidx / max(adapter.num_layers - 1, 1)), 4),
            "explained_variance": [round(float(v), 4) for v in pca_l.explained_variance_ratio_],
            "cluster_snr_raw": round(float(snr_raw), 3),
            "cluster_snr_centered": round(float(snr_cen), 3),
            "centroids": centroids,
            "per_language": per_lang,
            "berlin_kay_stats": _bk_stats_for_centroids(centroids, color_mean_len),
        }

    return {
        "num_colors": len(c_labels),
        "num_languages": len(set(lc for _, lc in keys)),
        "num_layers": int(adapter.num_layers),
        "anchor_layer": int(anchor_layer),
        "pca_mode": "intrinsic_sign_aligned",
        "sampled_layers": [int(l) for l in sample_layers],
        "pca_explained_variance": [round(float(v), 5) for v in pca_ref.explained_variance_ratio_],
        "layers": layers_out,
    }


def run_model_suite(
    model_id: str,
    output_dir: str | Path,
    *,
    data_dir: Optional[Path] = None,
    device: Optional[str] = None,
    pooling: PoolingMode = "auto",
    batch_size: int = 64,
    bare_include_special: bool = False,
) -> Dict[str, Any]:
    """Run the full 6-study InterpretCognates probing suite on any Hugging Face model.

    Automatically identifies the model's peak conceptual layer from the full all-layer sweep
    and evaluates Studies 1–6 at BOTH the peak conceptual layer and the final transformer block
    in a single set of forward passes.
    """
    t0 = time.time()
    root_data = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 72}")
    print(f"InterpretCognates Suite — {model_id}")
    print(f"Output: {out_dir}")
    print(f"{'=' * 72}")

    swadesh = load_swadesh_corpus(root_data)
    non_swadesh_60 = load_non_swadesh_60(root_data)
    non_swadesh_ctrl = load_non_swadesh_controlled(root_data)
    color_corpus = load_color_terms(root_data)

    print(f"[1/6] Loading model {model_id} …")
    adapter = ModelAdapter(
        model_id,
        device=device,
        pooling=pooling,
        bare_include_special=bare_include_special,
    )
    print(
        f"  Loaded on {adapter.device} ({adapter.dtype}) | arch={adapter.architecture} | "
        f"layers={adapter.num_layers} | hidden={adapter.hidden_size} | pooling={adapter.pooling} | "
        f"params={adapter.num_parameters / 1e6:.1f}M"
    )

    try:
        # Step 1: Full layerwise sweep on the 39-language subset (carrier + bare)
        print(f"[2/6] Layerwise sweep across all {adapter.num_layers} blocks (39 languages, carrier + bare) …")
        t_lw = time.time()
        lw_langs = [l for l in non_swadesh_ctrl.languages if l in swadesh.languages]
        lw_concepts = list(swadesh.concepts.keys())
        lw_words, lw_wlangs, lw_coords = [], [], []
        present_lw = np.zeros((len(lw_concepts), len(lw_langs)), dtype=bool)
        for ci, c in enumerate(lw_concepts):
            for li, l in enumerate(lw_langs):
                w = swadesh.concepts[c].get(l)
                if w:
                    lw_words.append(w)
                    lw_wlangs.append(l)
                    lw_coords.append((ci, li))
                    present_lw[ci, li] = True

        lw_ctx_res = adapter.embed_words_batch_layers(
            lw_words, lw_wlangs, layers="all", context_template=DEFAULT_CONTEXT_TEMPLATE, batch_size=batch_size
        )
        lw_bare_res = adapter.embed_words_batch_layers(
            lw_words, lw_wlangs, layers="all", context_template=None, batch_size=batch_size
        )

        E_lw_ctx = np.zeros((adapter.num_layers, len(lw_concepts), len(lw_langs), adapter.hidden_size), dtype=np.float32)
        E_lw_bare = np.zeros_like(E_lw_ctx)
        for lidx in range(adapter.num_layers):
            mc = lw_ctx_res["vectors"][lidx]
            mb = lw_bare_res["vectors"][lidx]
            for row_i, (ci, li) in enumerate(lw_coords):
                E_lw_ctx[lidx, ci, li] = mc[row_i]
                E_lw_bare[lidx, ci, li] = mb[row_i]
        del lw_ctx_res, lw_bare_res

        layerwise_json = compute_layerwise_analysis(
            model_id, E_lw_ctx, E_lw_bare, present_lw, lw_concepts, lw_langs
        )
        del E_lw_ctx, E_lw_bare
        _write_json(out_dir / "layerwise_metrics.json", layerwise_json)

        peak_layer = int(layerwise_json["summary"]["peak_csm_layer"])
        final_layer = adapter.num_layers - 1
        extract_layers = sorted({peak_layer, final_layer})
        print(
            f"  Layerwise complete in {time.time() - t_lw:.1f}s | "
            f"peak_csm_layer={peak_layer}/{final_layer} "
            f"(CSM={layerwise_json['summary']['peak_csm_centered']:.3f}, "
            f"final={layerwise_json['summary']['final_layer_csm_centered']:.3f})"
        )

        # Step 2: Single-pass extraction at [peak_layer, final_layer] for all 135-language corpora
        print(f"[3/6] Embedding full 135-language corpora at layers {extract_layers} …")
        t_emb = time.time()
        sw_words, sw_wlangs, sw_keys = _flatten_corpus(swadesh)
        sw_ctx_out = adapter.embed_words_batch_layers(
            sw_words, sw_wlangs, layers=extract_layers, context_template=DEFAULT_CONTEXT_TEMPLATE, batch_size=batch_size
        )
        sw_bare_out = adapter.embed_words_batch_layers(
            sw_words, sw_wlangs, layers=extract_layers, context_template=None, batch_size=batch_size
        )
        sw_fert_map = _fertility_by_concept(sw_ctx_out["fertilities"], sw_keys)
        align_rate_ctx = sw_ctx_out["exact_matches"] / max(sw_ctx_out["total"], 1)
        align_rate_bare = sw_bare_out["exact_matches"] / max(sw_bare_out["total"], 1)
        print(
            f"  Swadesh (135 langs, {len(sw_words)} items): ctx_align={100*align_rate_ctx:.2f}%, "
            f"bare_align={100*align_rate_bare:.2f}%, mean_fert={np.mean(sw_ctx_out['fertilities']):.2f}"
        )

        # Non-Swadesh 60 & Controlled Non-Swadesh
        langs_60 = sorted(set(swadesh.languages) & set(non_swadesh_60.languages))
        n60_words, n60_langs, n60_keys = _flatten_corpus(non_swadesh_60, langs_60)
        n60_out = adapter.embed_words_batch_layers(
            n60_words, n60_langs, layers=extract_layers, context_template=DEFAULT_CONTEXT_TEMPLATE, batch_size=batch_size
        )
        n60_fert_map = _fertility_by_concept(n60_out["fertilities"], n60_keys)

        langs_ctrl = sorted(set(swadesh.languages) & set(non_swadesh_ctrl.languages))
        nc_words, nc_langs, nc_keys = _flatten_corpus(non_swadesh_ctrl, langs_ctrl)
        nc_out = adapter.embed_words_batch_layers(
            nc_words, nc_langs, layers=extract_layers, context_template=DEFAULT_CONTEXT_TEMPLATE, batch_size=batch_size
        )
        nc_fert_map = _fertility_by_concept(nc_out["fertilities"], nc_keys)

        # Berlin & Kay colors (peak + final)
        col_words, col_langs, col_keys = _flatten_corpus(color_corpus)
        col_ctx_out = adapter.embed_words_batch_layers(
            col_words, col_langs, layers=extract_layers, context_template=DEFAULT_CONTEXT_TEMPLATE, batch_size=batch_size
        )
        col_bare_out = adapter.embed_words_batch_layers(
            col_words, col_langs, layers=extract_layers, context_template=None, batch_size=batch_size
        )

        # Sample concept 'water'
        water_trans = swadesh.concepts.get("water", {})
        water_langs = [l for l in swadesh.languages if l in water_trans and l in set(SAMPLE_DIVERSE_30)]
        water_words = [water_trans[l] for l in water_langs]
        water_out = adapter.embed_words_batch_layers(
            water_words, water_langs, layers=extract_layers, context_template="I drink {word}.", batch_size=batch_size
        )
        print(f"  Full extraction complete in {time.time() - t_emb:.1f}s")

        # Step 3: Layer-sampled Berlin & Kay color circle (at most 12 evenly spaced layers including 0, peak, final)
        print("[4/6] Computing color circle layer trajectory …")
        if adapter.num_layers <= 12:
            color_sample_layers = list(range(adapter.num_layers))
        else:
            raw_lin = np.linspace(0, adapter.num_layers - 1, 12)
            color_sample_layers = sorted({int(round(x)) for x in raw_lin} | {0, peak_layer, final_layer})
        color_layers_json = _compute_color_layers_json(
            adapter, color_corpus, color_sample_layers, batch_size, ref_layer=peak_layer
        )
        _write_json(out_dir / "color_circle_layers.json", color_layers_json, compact=True)
    finally:
        # Free model weights before heavy CPU statistical computation
        meta_dict = adapter.metadata.to_dict()
        model_specs = {
            "num_layers": int(adapter.num_layers),
            "hidden_size": int(adapter.hidden_size),
            "vocab_size": int(adapter.vocab_size),
            "num_parameters": int(adapter.num_parameters),
            "pooling": adapter.pooling,
            "dtype": str(adapter.dtype).replace("torch.", ""),
            "device_used": str(adapter.device),
            "bare_include_special": bool(adapter.bare_include_special),
        }
        adapter.close()

    # Step 4: Compute Study 1–6 analyses at peak_layer and (if distinct) final_layer
    print(f"[5/6] Running Studies 1–6 at peak layer ({peak_layer}) …")
    peak_scorecard = _compute_and_write_layer_suite(
        out_dir / "peak",
        peak_layer,
        model_specs["num_layers"],
        swadesh=swadesh,
        non_swadesh_60=non_swadesh_60,
        non_swadesh_ctrl=non_swadesh_ctrl,
        color_corpus=color_corpus,
        sw_ctx_mat=sw_ctx_out["vectors"][peak_layer],
        sw_bare_mat=sw_bare_out["vectors"][peak_layer],
        sw_keys=sw_keys,
        sw_fert_map=sw_fert_map,
        nsw60_mat=n60_out["vectors"][peak_layer],
        nsw60_keys=n60_keys,
        nsw60_fert_map=n60_fert_map,
        nsw_ctrl_mat=nc_out["vectors"][peak_layer],
        nsw_ctrl_keys=nc_keys,
        nsw_ctrl_fert_map=nc_fert_map,
        color_ctx_mat=col_ctx_out["vectors"][peak_layer],
        color_bare_mat=col_bare_out["vectors"][peak_layer],
        color_keys=col_keys,
        water_mat=water_out["vectors"][peak_layer],
        water_langs=water_langs,
        data_dir=root_data,
    )

    final_same_as_peak = (peak_layer == final_layer)
    if final_same_as_peak:
        final_scorecard = dict(peak_scorecard)
        print(f"  Peak layer == Final layer ({final_layer}); skipping duplicate final/ write.")
    else:
        print(f"[6/6] Running Studies 1–6 at final layer ({final_layer}) …")
        final_scorecard = _compute_and_write_layer_suite(
            out_dir / "final",
            final_layer,
            model_specs["num_layers"],
            swadesh=swadesh,
            non_swadesh_60=non_swadesh_60,
            non_swadesh_ctrl=non_swadesh_ctrl,
            color_corpus=color_corpus,
            sw_ctx_mat=sw_ctx_out["vectors"][final_layer],
            sw_bare_mat=sw_bare_out["vectors"][final_layer],
            sw_keys=sw_keys,
            sw_fert_map=sw_fert_map,
            nsw60_mat=n60_out["vectors"][final_layer],
            nsw60_keys=n60_keys,
            nsw60_fert_map=n60_fert_map,
            nsw_ctrl_mat=nc_out["vectors"][final_layer],
            nsw_ctrl_keys=nc_keys,
            nsw_ctrl_fert_map=nc_fert_map,
            color_ctx_mat=col_ctx_out["vectors"][final_layer],
            color_bare_mat=col_bare_out["vectors"][final_layer],
            color_keys=col_keys,
            water_mat=water_out["vectors"][final_layer],
            water_langs=water_langs,
            data_dir=root_data,
        )

    elapsed = time.time() - t0
    model_info = {
        **meta_dict,
        **model_specs,
        "peak_layer": int(peak_layer),
        "peak_layer_depth_pct": round(100.0 * peak_layer / max(model_specs["num_layers"] - 1, 1), 1),
        "final_layer": int(final_layer),
        "final_same_as_peak": bool(final_same_as_peak),
        "ctx_span_alignment_pct": round(100.0 * align_rate_ctx, 2),
        "bare_span_alignment_pct": round(100.0 * align_rate_bare, 2),
        "mean_subword_fertility": round(float(np.mean(sw_ctx_out["fertilities"])), 3),
        "runtime_seconds": round(elapsed, 1),
        "layerwise_summary": layerwise_json["summary"],
        "scorecard": {
            "peak": peak_scorecard,
            "final": final_scorecard,
        },
    }
    _write_json(out_dir / "model_info.json", model_info)
    print(f"\nCompleted {model_id} in {elapsed:.1f}s -> {out_dir}")
    return model_info


def build_models_manifest(
    models_dir: str | Path,
    output_path: str | Path,
    preferred_order: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Scan models_dir/*/model_info.json and write docs/data/models_manifest.json."""
    mdir = Path(models_dir)
    entries: List[Dict[str, Any]] = []
    for info_path in sorted(mdir.glob("*/model_info.json")):
        with open(info_path, encoding="utf-8") as f:
            info = json.load(f)
        slug = info_path.parent.name
        info["slug"] = slug
        info["base_path"] = f"data/models/{slug}"
        entries.append(info)

    order = list(preferred_order or [
        "nllb-200-600m",
        "bge-m3",
        "qwen3-8b",
        "gemma-3-4b",
        "translategemma-4b",
        "xlm-roberta-large",
        "labse",
    ])
    rank_map = {s: i for i, s in enumerate(order)}
    entries.sort(key=lambda e: (rank_map.get(e["slug"], 999), e.get("year", 2026), e["slug"]))

    manifest = {
        "schema_version": "3.0",
        "num_models": len(entries),
        "default_compare": [e["slug"] for e in entries[: min(3, len(entries))]],
        "models": entries,
    }
    _write_json(Path(output_path), manifest)
    return manifest
