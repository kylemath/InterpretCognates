"""Command-line interface for InterpretCognates."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul.*")

from .adapters import MODEL_REGISTRY, ModelAdapter, model_slug
from .corpora import DEFAULT_DATA_DIR, load_corpus_from_csv
from .geometry import compute_convergence_ranking, compute_csm
from .pipeline import build_models_manifest, run_model_suite


def _cmd_list_models(_args: argparse.Namespace) -> None:
    print(f"{'Slug':<20} {'Architecture':<24} {'Params':<8} {'Model ID'}")
    print("-" * 92)
    for m in MODEL_REGISTRY.values():
        print(f"{m.slug:<20} {m.architecture:<24} {m.params_label:<8} {m.model_id}")


def _cmd_run(args: argparse.Namespace) -> None:
    slug = args.slug or model_slug(args.model)
    out_dir = Path(args.out) if args.out else Path("docs/data/models") / slug
    run_model_suite(
        args.model,
        out_dir,
        data_dir=Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR,
        device=args.device,
        pooling=args.pooling,
        batch_size=args.batch_size,
        bare_include_special=args.bare_include_special,
    )
    if args.update_manifest:
        models_root = out_dir.parent
        manifest_out = Path(args.manifest_path) if args.manifest_path else models_root.parent / "models_manifest.json"
        build_models_manifest(models_root, manifest_out)


def _cmd_manifest(args: argparse.Namespace) -> None:
    manifest = build_models_manifest(args.models_dir, args.out)
    print(f"Manifest built with {manifest['num_models']} model(s): {[m['slug'] for m in manifest['models']]}")


def _cmd_probe(args: argparse.Namespace) -> None:
    corpus = load_corpus_from_csv(args.csv)
    adapter = ModelAdapter(args.model, device=args.device, pooling=args.pooling)
    try:
        words, langs, keys = [], [], []
        for c, trans in corpus.concepts.items():
            for l in corpus.languages:
                if l in trans:
                    words.append(trans[l])
                    langs.append(l)
                    keys.append((c, l))
        layer_idx = args.layer if args.layer is not None else adapter.num_layers - 1
        template = None if args.bare else args.template
        out = adapter.embed_words_batch_layers(
            words, langs, layers=[layer_idx], context_template=template, batch_size=args.batch_size
        )
        emb = {}
        for (c, l), v in zip(keys, out["vectors"][layer_idx]):
            emb.setdefault(c, {})[l] = v
        csm = compute_csm(emb, corpus.languages, n_bootstrap=200)
        ranking = compute_convergence_ranking(emb, corpus.languages)
        summary = {
            "model": args.model,
            "layer": layer_idx,
            "regime": "bare" if args.bare else "carrier",
            "csm_raw": csm["raw_ratio"],
            "csm_centered": csm["centered_ratio"],
            "csm_gain": csm["improvement_factor"],
            "variance_decomposition": csm["variance_decomposition"],
            "top_concepts": ranking[:10],
        }
        print(json.dumps(summary, indent=2))
    finally:
        adapter.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="interpretcognates",
        description="Model-agnostic probing of multilingual conceptual geometry.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-models", help="List curated multilingual models.")
    p_list.set_defaults(func=_cmd_list_models)

    p_run = sub.add_parser("run", help="Run the full 6-study benchmark suite on any HF model.")
    p_run.add_argument("--model", required=True, help="Hugging Face model ID (e.g., Qwen/Qwen3-8B)")
    p_run.add_argument("--slug", default=None, help="Optional output folder slug")
    p_run.add_argument("--out", default=None, help="Output directory (defaults to docs/data/models/<slug>)")
    p_run.add_argument("--data-dir", default=None, help="Path to corpora/external data directory")
    p_run.add_argument("--device", default=None, help="Device override (cuda, mps, cpu)")
    p_run.add_argument("--pooling", choices=["auto", "mean", "last"], default="auto")
    p_run.add_argument("--batch-size", type=int, default=64)
    p_run.add_argument("--bare-include-special", action="store_true", help="Include special tokens in bare-word pooling (matches v2 NLLB exactly)")
    p_run.add_argument("--update-manifest", action="store_true", help="Rebuild models_manifest.json after running")
    p_run.add_argument("--manifest-path", default=None)
    p_run.set_defaults(func=_cmd_run)

    p_man = sub.add_parser("manifest", help="Rebuild models_manifest.json from computed model folders.")
    p_man.add_argument("--models-dir", default="docs/data/models")
    p_man.add_argument("--out", default="docs/data/models_manifest.json")
    p_man.set_defaults(func=_cmd_manifest)

    p_probe = sub.add_parser("probe", help="Probe any custom CSV word list with any HF model.")
    p_probe.add_argument("--model", required=True)
    p_probe.add_argument("--csv", required=True, help="Wide CSV: first col = concept, remaining cols = language codes")
    p_probe.add_argument("--layer", type=int, default=None)
    p_probe.add_argument("--bare", action="store_true")
    p_probe.add_argument("--template", default="I saw a {word} near the river.")
    p_probe.add_argument("--device", default=None)
    p_probe.add_argument("--pooling", choices=["auto", "mean", "last"], default="auto")
    p_probe.add_argument("--batch-size", type=int, default=64)
    p_probe.set_defaults(func=_cmd_probe)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
