"""Model-agnostic Hugging Face adapter for Seq2Seq NMT, Bidirectional Encoders, and Causal LLMs."""

from __future__ import annotations

import gc
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

ArchitectureKind = Literal["seq2seq_encoder", "bidirectional_encoder", "causal_decoder"]
PoolingMode = Literal["auto", "mean", "last"]

DEFAULT_CONTEXT_TEMPLATE = "I saw a {word} near the river."


@dataclass(frozen=True)
class ModelMetadata:
    """Structured descriptor for a probed multilingual model (used in manifests & comparison UI)."""

    model_id: str
    slug: str
    display_name: str
    short_name: str
    organization: str
    year: int
    architecture: ArchitectureKind
    architecture_label: str
    training_objective: str
    params_label: str
    uses_lang_prefix: bool
    default_pooling: Literal["mean", "last"]
    color: str
    language_coverage_note: str
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def model_slug(model_id: str) -> str:
    """Convert any Hugging Face model ID into a clean filesystem/URL slug."""
    tail = model_id.split("/")[-1].lower()
    return re.sub(r"[^a-z0-9]+", "-", tail).strip("-")


MODEL_REGISTRY: Dict[str, ModelMetadata] = {
    "facebook/nllb-200-distilled-600M": ModelMetadata(
        model_id="facebook/nllb-200-distilled-600M",
        slug="nllb-200-600m",
        display_name="NLLB-200 Distilled 600M",
        short_name="NLLB-200 (600M)",
        organization="Meta AI",
        year=2022,
        architecture="seq2seq_encoder",
        architecture_label="Seq2Seq NMT Encoder",
        training_objective="Supervised Machine Translation (200 languages)",
        params_label="600M",
        uses_lang_prefix=True,
        default_pooling="mean",
        color="#2563eb",
        language_coverage_note="200 languages (explicit src_lang prefix)",
        description="Dense 600M encoder-decoder translation model distilled from NLLB-200 54.5B MoE; explicit BCP-47 source language token.",
    ),
    "BAAI/bge-m3": ModelMetadata(
        model_id="BAAI/bge-m3",
        slug="bge-m3",
        display_name="BGE-M3 (568M)",
        short_name="BGE-M3",
        organization="BAAI",
        year=2024,
        architecture="bidirectional_encoder",
        architecture_label="Bidirectional Contrastive Encoder",
        training_objective="Multilingual Contrastive Alignment + MLM (XLM-R backbone)",
        params_label="568M",
        uses_lang_prefix=False,
        default_pooling="mean",
        color="#059669",
        language_coverage_note="100+ languages (no language tag)",
        description="24-layer XLM-RoBERTa-large backbone trained with cross-lingual contrastive semantic retrieval objectives and no explicit language tag.",
    ),
    "Qwen/Qwen3-8B": ModelMetadata(
        model_id="Qwen/Qwen3-8B",
        slug="qwen3-8b",
        display_name="Qwen3 8B",
        short_name="Qwen3-8B",
        organization="Alibaba Qwen",
        year=2025,
        architecture="causal_decoder",
        architecture_label="Frontier Causal Decoder LLM",
        training_objective="Autoregressive Next-Token Prediction + Post-Training",
        params_label="8.2B",
        uses_lang_prefix=False,
        default_pooling="last",
        color="#7c3aed",
        language_coverage_note="119 languages & dialects (no language tag)",
        description="36-layer frontier multilingual causal decoder LLM trained on 36T tokens across 119 languages.",
    ),
    "google/gemma-3-4b-it": ModelMetadata(
        model_id="google/gemma-3-4b-it",
        slug="gemma-3-4b",
        display_name="Gemma 3 4B Instruct",
        short_name="Gemma-3-4B",
        organization="Google DeepMind",
        year=2025,
        architecture="causal_decoder",
        architecture_label="Frontier Causal Decoder LLM (Base Pair)",
        training_objective="General Multilingual Pretraining + Instruction Tuning",
        params_label="4.3B",
        uses_lang_prefix=False,
        default_pooling="last",
        color="#d97706",
        language_coverage_note="140+ languages (262k SentencePiece vocab)",
        description="General-purpose Gemma 3 4B model serving as the exact architectural control twin for TranslateGemma 4B.",
    ),
    "google/translategemma-4b-it": ModelMetadata(
        model_id="google/translategemma-4b-it",
        slug="translategemma-4b",
        display_name="TranslateGemma 4B",
        short_name="TranslateGemma-4B",
        organization="Google DeepMind",
        year=2026,
        architecture="causal_decoder",
        architecture_label="Translation-Tuned Causal LLM",
        training_objective="Gemma 3 4B + Translation Specialization (SFT + RL)",
        params_label="4.3B",
        uses_lang_prefix=False,
        default_pooling="last",
        color="#dc2626",
        language_coverage_note="55+ core / 140+ inherited languages",
        description="Translation-specialized fine-tune of Gemma 3 4B—identical architecture, tokenizer, and parameter count isolating the effect of translation training.",
    ),
    "FacebookAI/xlm-roberta-large": ModelMetadata(
        model_id="FacebookAI/xlm-roberta-large",
        slug="xlm-roberta-large",
        display_name="XLM-RoBERTa Large",
        short_name="XLM-R-Large",
        organization="Meta AI",
        year=2019,
        architecture="bidirectional_encoder",
        architecture_label="Bidirectional Masked LM",
        training_objective="Unsupervised Multilingual Masked Language Modeling (CC100)",
        params_label="560M",
        uses_lang_prefix=False,
        default_pooling="mean",
        color="#0891b2",
        language_coverage_note="100 languages (no language tag)",
        description="Classic 24-layer bidirectional multilingual masked language model trained without any parallel translation supervision.",
    ),
    "sentence-transformers/LaBSE": ModelMetadata(
        model_id="sentence-transformers/LaBSE",
        slug="labse",
        display_name="LaBSE (471M)",
        short_name="LaBSE",
        organization="Google Research",
        year=2020,
        architecture="bidirectional_encoder",
        architecture_label="Bidirectional Dual-Encoder (Translation Ranking)",
        training_objective="Translation Pair Ranking + MLM (109 languages)",
        params_label="471M",
        uses_lang_prefix=False,
        default_pooling="mean",
        color="#db2777",
        language_coverage_note="109 languages (no language tag)",
        description="12-layer BERT-based dual encoder explicitly trained with additive-margin softmax over parallel translation pairs.",
    ),
}


def infer_model_metadata(model_id: str, config: Optional[Any] = None) -> ModelMetadata:
    """Return curated metadata if registered, or auto-infer from a Hugging Face config."""
    if model_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_id]
    cfg = config or AutoConfig.from_pretrained(model_id)
    archs = " ".join(getattr(cfg, "architectures", None) or []).lower()
    mtype = str(getattr(cfg, "model_type", "")).lower()

    if any(k in archs for k in ("seq2seq", "conditionalgeneration")) and any(
        k in mtype for k in ("m2m", "mbart", "mt5", "t5", "bart", "marian", "nllb")
    ):
        arch: ArchitectureKind = "seq2seq_encoder"
        arch_label = "Seq2Seq NMT Encoder"
        pooling: Literal["mean", "last"] = "mean"
        uses_lang_prefix = mtype in ("m2m_100", "mbart")
    elif any(k in archs for k in ("causallm", "conditionalgeneration")) or mtype in (
        "qwen2", "qwen3", "llama", "gemma", "gemma2", "gemma3", "mistral", "cohere", "cohere2", "phi", "gpt2", "opt"
    ):
        arch = "causal_decoder"
        arch_label = "Causal Decoder LLM"
        pooling = "last"
        uses_lang_prefix = False
    else:
        arch = "bidirectional_encoder"
        arch_label = "Bidirectional Encoder"
        pooling = "mean"
        uses_lang_prefix = False

    org = model_id.split("/")[0] if "/" in model_id else "Custom"
    tail = model_id.split("/")[-1]
    return ModelMetadata(
        model_id=model_id,
        slug=model_slug(model_id),
        display_name=tail,
        short_name=tail,
        organization=org,
        year=2026,
        architecture=arch,
        architecture_label=arch_label,
        training_objective="Hugging Face pretrained checkpoint",
        params_label="Auto",
        uses_lang_prefix=uses_lang_prefix,
        default_pooling=pooling,
        color="#475569",
        language_coverage_note="Custom Hugging Face model",
        description=f"User-selected Hugging Face model ({model_id}).",
    )


def select_device(device: Optional[str] = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ModelAdapter:
    """Unified interface for extracting word-span hidden states across any HF architecture."""

    def __init__(
        self,
        model_id: str,
        *,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        pooling: PoolingMode = "auto",
        bare_include_special: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = select_device(device)
        self.config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self.metadata = infer_model_metadata(model_id, config=self.config)
        self.architecture: ArchitectureKind = self.metadata.architecture
        self.pooling: Literal["mean", "last"] = (
            self.metadata.default_pooling if pooling == "auto" else pooling
        )
        self.bare_include_special = bare_include_special

        # Choose sensible dtype: bf16 for >= 1.5B causal LLMs on GPU/MPS, fp32 for small encoders
        if dtype is None:
            if self.architecture == "causal_decoder" and self.device.type in ("cuda", "mps"):
                self.dtype = torch.bfloat16
            else:
                self.dtype = torch.float32
        else:
            self.dtype = dtype

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, use_fast=True, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token

        # For causal decoders, left-padding keeps batching consistent; right-padding works fine
        # when we slice explicit token indices per row via attention_mask + offset_mapping.
        self.tokenizer.padding_side = "right"

        # Load the exact backbone module needed for hidden-state extraction
        self._full_model = None
        self.encoder_or_model = self._load_backbone(trust_remote_code=trust_remote_code)
        self.encoder_or_model.eval()

        # Infer exact transformer block count, hidden dim, vocab size, param count
        self.num_layers, self.hidden_size = self._infer_dimensions()
        self.vocab_size = int(getattr(self.tokenizer, "vocab_size", len(self.tokenizer)))
        self.num_parameters = int(sum(p.numel() for p in self.encoder_or_model.parameters()))
        self._supports_offsets = bool(getattr(self.tokenizer, "is_fast", False))
        self._known_lang_tokens: set[str] = self._detect_lang_tokens()
        # For BOS-less causal decoder LLMs (e.g., Qwen3), 1-token bare inputs land at
        # sequence position 0 and absorb massive attention-sink activations (Sun et al., 2024).
        # Detecting this automatically and prepending the model's neutral document-boundary
        # token (<|endoftext|> / eos_token) absorbs the position-0 sink cleanly while
        # keeping target word span extraction strictly restricted to the word tokens.
        self._causal_bare_bos_prefix: str = self._detect_causal_bare_bos_prefix()

    def _detect_causal_bare_bos_prefix(self) -> str:
        if self.architecture != "causal_decoder":
            return ""
        probe_with_spec = self.tokenizer.encode("water", add_special_tokens=True)
        probe_no_spec = self.tokenizer.encode("water", add_special_tokens=False)
        if len(probe_with_spec) > len(probe_no_spec):
            # Tokenizer already prepends a BOS token (e.g., Gemma-3, Llama-3)
            return ""
        vocab = self.tokenizer.get_vocab() if hasattr(self.tokenizer, "get_vocab") else {}
        for cand in ("<|endoftext|>", self.tokenizer.bos_token, self.tokenizer.eos_token):
            if cand and cand in vocab:
                return cand
        return "\n"

    def _load_backbone(self, trust_remote_code: bool = False) -> torch.nn.Module:
        if self.architecture == "seq2seq_encoder":
            full = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                trust_remote_code=trust_remote_code,
            )
            self._full_model = full
            enc = full.get_encoder().to(self.device)
            # Free decoder memory since probing only uses the encoder
            if hasattr(full, "model") and hasattr(full.model, "decoder"):
                full.model.decoder = None
            if hasattr(full, "lm_head"):
                full.lm_head = None
            return enc

        if self.architecture == "causal_decoder":
            # Handle multimodal wrappers (e.g., Gemma3ForConditionalGeneration) by loading
            # the text transformer directly via AutoModelForCausalLM / language_model unwrap.
            mtype = str(getattr(self.config, "model_type", "")).lower()
            if mtype == "gemma3" and hasattr(self.config, "text_config"):
                from transformers import Gemma3ForConditionalGeneration

                full = Gemma3ForConditionalGeneration.from_pretrained(
                    self.model_id,
                    torch_dtype=self.dtype,
                    trust_remote_code=trust_remote_code,
                )
                lm = full.language_model.model if hasattr(full.language_model, "model") else full.language_model
                lm = lm.to(self.device)
                del full
                return lm

            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                trust_remote_code=trust_remote_code,
            )
            # Unwrap base transformer (skips huge vocab lm_head projection!)
            backbone = getattr(model, "model", None) or getattr(model, "transformer", None) or model
            backbone = backbone.to(self.device)
            if backbone is not model and hasattr(model, "lm_head"):
                del model.lm_head
            return backbone

        # Bidirectional encoder (BGE-M3, XLM-R, LaBSE, mBERT, mDeBERTa, etc.)
        model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            trust_remote_code=trust_remote_code,
        ).to(self.device)
        return model

    def _infer_dimensions(self) -> Tuple[int, int]:
        cfg = getattr(self.encoder_or_model, "config", self.config)
        if hasattr(cfg, "text_config"):
            cfg = cfg.text_config
        n_layers = (
            getattr(cfg, "encoder_layers", None)
            or getattr(cfg, "num_hidden_layers", None)
            or getattr(cfg, "n_layer", None)
        )
        hidden = (
            getattr(cfg, "d_model", None)
            or getattr(cfg, "hidden_size", None)
            or getattr(cfg, "n_embd", None)
        )
        if n_layers is None or hidden is None:
            # Empirical probe fallback
            probe = self.embed_words_batch_layers(["water"], ["eng_Latn"], layers=[0], context_template=None)
            hidden = int(probe["vectors"][0].shape[1])
            probe_all = self.embed_words_batch_layers(["water"], ["eng_Latn"], layers="all", context_template=None)
            n_layers = len(probe_all["vectors"])
        return int(n_layers), int(hidden)

    def _detect_lang_tokens(self) -> set[str]:
        if not self.metadata.uses_lang_prefix:
            return set()
        vocab = self.tokenizer.get_vocab() if hasattr(self.tokenizer, "get_vocab") else {}
        return {tok for tok in vocab if "_" in tok and len(tok) in (8, 9)}

    def _set_src_lang_if_supported(self, lang: str) -> None:
        if self.metadata.uses_lang_prefix and hasattr(self.tokenizer, "src_lang"):
            if not self._known_lang_tokens or lang in self._known_lang_tokens:
                self.tokenizer.src_lang = lang

    def _locate_span_indices(
        self,
        input_ids_row: List[int],
        attention_mask_row: List[int],
        word: str,
        sentence: str,
        char_start: int,
        char_end: int,
        offset_row: Optional[List[Tuple[int, int]]] = None,
        special_mask_row: Optional[List[int]] = None,
    ) -> Tuple[List[int], bool]:
        """Locate exact token indices for `word` inside `sentence`.

        Returns (token_indices, exact_match_flag).
        """
        valid_len = int(sum(attention_mask_row))

        # 1. Exact character-span overlap via fast tokenizer offset_mapping
        if offset_row is not None:
            matched = []
            for idx in range(valid_len):
                if special_mask_row is not None and special_mask_row[idx] == 1:
                    continue
                s, e = offset_row[idx]
                if e <= s:
                    continue
                # Require strict positive overlap with [char_start, char_end)
                if min(e, char_end) - max(s, char_start) > 0:
                    matched.append(idx)
            if matched:
                return matched, True

        # 2. Exact token-ID subsequence match (works for slow/SentencePiece tokenizers)
        word_ids = self.tokenizer.encode(word, add_special_tokens=False)
        row_valid = input_ids_row[:valid_len]
        if word_ids:
            n = len(word_ids)
            for i in range(len(row_valid) - n + 1):
                if row_valid[i : i + n] == word_ids:
                    return list(range(i, i + n)), True

        # 3. Piece-by-piece normalized surface reconstruction fallback
        tokens = self.tokenizer.convert_ids_to_tokens(row_valid)
        word_norm = word.lower().strip()
        for start in range(len(tokens)):
            if special_mask_row is not None and special_mask_row[start] == 1:
                continue
            reconstructed = ""
            for end in range(start, len(tokens)):
                if special_mask_row is not None and special_mask_row[end] == 1:
                    break
                piece = tokens[end].replace("\u2581", "").replace("\u0120", "").replace("##", "")
                reconstructed += piece
                if reconstructed.lower().strip() == word_norm:
                    return list(range(start, end + 1)), True
                if len(reconstructed) > len(word_norm) * 3 + 4:
                    break

        # 4. Safe fallback: all non-special valid tokens
        content = [
            i for i in range(valid_len)
            if special_mask_row is None or special_mask_row[i] == 0
        ]
        if not content:
            content = list(range(max(valid_len, 1)))
        return content, False

    def count_subwords(self, word: str, lang: str) -> int:
        """Count the number of subword tokens needed by this model's tokenizer for `word`."""
        self._set_src_lang_if_supported(lang)
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        return max(len(ids), 1)

    def _pool_indices(self, hidden_row: torch.Tensor, indices: List[int]) -> np.ndarray:
        """Pool hidden states at `indices` using self.pooling ('mean' or 'last')."""
        if self.pooling == "last":
            vec = hidden_row[indices[-1]]
        else:
            vec = hidden_row[indices].mean(dim=0)
        return vec.float().cpu().numpy()

    def embed_words_batch_layers(
        self,
        words: Sequence[str],
        langs: Sequence[str],
        *,
        layers: Sequence[int] | Literal["all"] = (-1,),
        context_template: Optional[str] = DEFAULT_CONTEXT_TEMPLATE,
        batch_size: int = 64,
    ) -> Dict[str, Any]:
        """Extract hidden states for a batch of (word, lang) items at one or more transformer blocks.

        Transformer blocks are indexed `0 .. num_layers - 1` (excluding the raw input token
        embedding state at `hidden_states[0]`, matching v2 NLLB conventions). Negative indices
        like `-1` are resolved relative to `num_layers`.

        Returns dict with:
          - `vectors`: dict[int, np.ndarray] mapping canonical layer_idx -> (N, hidden_size) float32
          - `fertilities`: np.ndarray (N,) int32 subword count per target word
          - `exact_matches`: int count of exact target-span alignments
          - `total`: int N
        """
        n_items = len(words)
        if n_items == 0:
            return {"vectors": {}, "fertilities": np.zeros(0, dtype=np.int32), "exact_matches": 0, "total": 0}

        if layers == "all":
            target_layers = list(range(self.num_layers))
        else:
            target_layers = sorted({(l if l >= 0 else self.num_layers + l) for l in layers})

        out_mats = {
            lidx: np.zeros((n_items, self.hidden_size), dtype=np.float32)
            for lidx in target_layers
        }
        fertilities = np.ones(n_items, dtype=np.int32)
        exact_matches = 0

        # Group by language if model uses src_lang prefix; otherwise keep sequential for uniform batching
        if self.metadata.uses_lang_prefix:
            by_group: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
            for idx, (w, l) in enumerate(zip(words, langs)):
                by_group[l].append((idx, w))
            groups = [(lang, by_group[lang]) for lang in sorted(by_group.keys())]
        else:
            groups = [("_all_", list(enumerate(words)))]

        bare_prefix = "" if (context_template or self.bare_include_special) else self._causal_bare_bos_prefix
        template_prefix_len = context_template.index("{word}") if context_template else len(bare_prefix)

        for lang_key, items in groups:
            if self.metadata.uses_lang_prefix:
                self._set_src_lang_if_supported(lang_key)

            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                chunk_words = [w for _, w in chunk]
                if context_template:
                    sentences = [context_template.format(word=w) for w in chunk_words]
                elif bare_prefix:
                    sentences = [bare_prefix + w for w in chunk_words]
                else:
                    sentences = chunk_words

                tok_kwargs: Dict[str, Any] = {
                    "return_tensors": "pt",
                    "padding": True,
                    "truncation": True,
                    "max_length": 128,
                    "return_special_tokens_mask": True,
                }
                if self._supports_offsets:
                    tok_kwargs["return_offsets_mapping"] = True

                encoded = self.tokenizer(sentences, **tok_kwargs)
                offsets = encoded.pop("offset_mapping", None)
                special_masks = encoded.pop("special_tokens_mask", None)

                input_ids_cpu = encoded["input_ids"].tolist()
                attn_mask_cpu = encoded["attention_mask"].tolist()
                offsets_cpu = offsets.tolist() if offsets is not None else None
                special_cpu = special_masks.tolist() if special_masks is not None else None

                model_inputs = {
                    "input_ids": encoded["input_ids"].to(self.device),
                    "attention_mask": encoded["attention_mask"].to(self.device),
                }

                need_all_hs = not (len(target_layers) == 1 and target_layers[0] == self.num_layers - 1)
                fwd_kwargs: Dict[str, Any] = {
                    "output_hidden_states": need_all_hs,
                    "return_dict": True,
                }
                if self.architecture == "causal_decoder":
                    fwd_kwargs["use_cache"] = False
                with torch.inference_mode():
                    outputs = self.encoder_or_model(**model_inputs, **fwd_kwargs)

                if need_all_hs:
                    hs_tuple = outputs.hidden_states
                    # hs_tuple has length num_layers + 1: index 0 is token embedding, 1..L are blocks
                    block_states = {lidx: hs_tuple[lidx + 1] for lidx in target_layers}
                else:
                    block_states = {target_layers[0]: outputs.last_hidden_state}

                for row_i, (orig_idx, word) in enumerate(chunk):
                    sent = sentences[row_i]
                    if context_template is None and self.bare_include_special:
                        valid_len = int(sum(attn_mask_cpu[row_i]))
                        indices = list(range(valid_len))
                        matched = True
                    else:
                        c_start = template_prefix_len
                        c_end = c_start + len(word)
                        indices, matched = self._locate_span_indices(
                            input_ids_cpu[row_i],
                            attn_mask_cpu[row_i],
                            word,
                            sent,
                            c_start,
                            c_end,
                            offset_row=offsets_cpu[row_i] if offsets_cpu is not None else None,
                            special_mask_row=special_cpu[row_i] if special_cpu is not None else None,
                        )
                    if matched:
                        exact_matches += 1
                    fertilities[orig_idx] = max(len(indices), 1)
                    for lidx in target_layers:
                        out_mats[lidx][orig_idx] = self._pool_indices(block_states[lidx][row_i], indices)

                del outputs, block_states, model_inputs

        return {
            "vectors": out_mats,
            "fertilities": fertilities,
            "exact_matches": exact_matches,
            "total": n_items,
        }

    def close(self) -> None:
        """Release GPU/MPS memory cleanly when moving between models."""
        self.encoder_or_model = None
        self._full_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def load_model(
    model_id: str,
    *,
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    pooling: PoolingMode = "auto",
    bare_include_special: bool = False,
) -> ModelAdapter:
    """Convenience constructor for ModelAdapter."""
    return ModelAdapter(
        model_id,
        device=device,
        dtype=dtype,
        pooling=pooling,
        bare_include_special=bare_include_special,
    )
