"""Unit tests for InterpretCognates geometry engine and multi-architecture adapters."""

from __future__ import annotations

import numpy as np

from interpretcognates.adapters import MODEL_REGISTRY, infer_model_metadata, model_slug
from interpretcognates.corpora import load_swadesh_corpus
from interpretcognates.geometry import (
    abtt_correct,
    compute_csm,
    compute_participation_ratio,
    compute_two_way_decomposition,
)


def test_participation_ratio_exact_subspace():
    rng = np.random.default_rng(0)
    # 5 equal-variance orthogonal directions -> PR must equal 5.0 exactly
    Q, _ = np.linalg.qr(rng.normal(size=(50, 5)))
    # Center rows so mean is zero and singular values stay identical via orthogonal matrix
    X = np.vstack([np.eye(5), -np.eye(5)])  # 10 samples, 5 equal nonzero eigenvalues
    # Pad to 32 dimensions
    X_pad = np.hstack([X, np.zeros((10, 27))])
    res = compute_participation_ratio(X_pad)
    assert abs(res["pr"] - 5.0) < 1e-6
    assert abs(res["top10_var_pct"] - 100.0) < 1e-6


def test_two_way_decomposition_recovers_additive_geometry():
    rng = np.random.default_rng(7)
    C, L, D = 20, 15, 64
    # Construct orthogonal concept subspace (dim 16) + low-dim language shift (dim 3)
    mu = rng.normal(scale=1.0, size=(C, 16))
    mu -= mu.mean(axis=0, keepdims=True)
    ell = rng.normal(scale=2.0, size=(L, 3))
    ell -= ell.mean(axis=0, keepdims=True)

    E = np.zeros((C, L, D), dtype=np.float64)
    E[:, :, :16] += mu[:, None, :]
    E[:, :, 16:19] += ell[None, :, :]
    E += rng.normal(scale=0.05, size=(C, L, D))
    present = np.ones((C, L), dtype=bool)

    decomp = compute_two_way_decomposition(E, present)
    assert abs((decomp["ss_concept_pct"] + decomp["ss_lang_pct"] + decomp["ss_resid_pct"]) - 100.0) < 1e-6
    assert decomp["ss_concept_pct"] > 50.0
    assert decomp["ss_lang_pct"] > 30.0
    assert decomp["ss_resid_pct"] < 5.0
    assert decomp["pr_lang"] < 3.5
    assert decomp["pr_concept"] > 6.0


def test_csm_improves_sharply_when_language_shift_subtracted():
    rng = np.random.default_rng(11)
    concepts = [f"c{i}" for i in range(15)]
    langs = [f"l{i}_Latn" if i % 2 == 0 else f"l{i}_Cyrl" for i in range(12)]
    D = 48
    mu = {c: rng.normal(scale=1.0, size=D) for c in concepts}
    ell = {l: rng.normal(scale=2.5, size=D) for l in langs}
    emb = {
        c: {l: (mu[c] + ell[l] + rng.normal(scale=0.15, size=D)).astype(np.float32) for l in langs}
        for c in concepts
    }
    res = compute_csm(emb, langs, n_bootstrap=50, n_perm_null=5)
    assert res["centered_ratio"] > res["raw_ratio"] * 2.0
    assert res["improvement_factor"] > 2.0
    assert res["cross_script_centered_ratio"] > res["cross_script_raw_ratio"] * 2.0
    assert abs(res["permutation_null_ratio"] - 1.0) < 0.25


def test_abtt_removes_top_k_directions():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 32))
    # Inject massive rank-2 anisotropy
    u = rng.normal(size=(100, 2)) * 20.0
    v = rng.normal(size=(2, 32))
    X_aniso = (X + u @ v).astype(np.float32)
    X_corr = abtt_correct(X_aniso, k=3)
    assert X_corr.shape == X_aniso.shape
    # Mean vector norm after ABTT should be ~0
    assert float(np.linalg.norm(X_corr.mean(axis=0))) < 1e-4


def test_model_registry_and_slugs():
    assert model_slug("Qwen/Qwen3-8B") == "qwen3-8b"
    assert model_slug("BAAI/bge-m3") == "bge-m3"
    assert "facebook/nllb-200-distilled-600M" in MODEL_REGISTRY
    meta = infer_model_metadata("BAAI/bge-m3")
    assert meta.architecture == "bidirectional_encoder"
    assert not meta.uses_lang_prefix


def test_corpora_loads_135_langs_101_concepts():
    sw = load_swadesh_corpus()
    assert len(sw.languages) == 135
    assert len(sw.concepts) == 101
