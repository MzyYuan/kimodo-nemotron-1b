"""Standalone Multilingual Text Encoder for NVIDIA Kimodo-SOMA-RP-v1.2.

Distills Kimodo's official 8B English-only text encoder (LLM2Vec-Llama-3-8B-Instruct,
~17 GB VRAM) into a 1.14B multilingual Nemotron-3-Embed-1B-BF16 student (~2.4 GB VRAM,
92.4 MB stripped BF16 adapter + connector checkpoint) supporting English, Chinese,
Japanese, and Korean end-to-end.

Drop-in compatible with ``kimodo.model.load_model(..., text_encoder=encoder)``:
  - Input:  str or list[str]
  - Output: (embeddings: Tensor[B, 1, 4096] float32, lengths: list[int])
  - Empty/whitespace prompts return exact zeros and length 0 (Kimodo CFG uncond contract).

Fail-closed environment & parity guards:
  1. Rejects ``transformers < 5.20.0`` (e.g., ``5.1.0`` silently drops Nemotron
     bidirectional attention and degrades EN cosine by ~0.077).
  2. Verifies exact backbone revision ``c0c9fea93ea424587517f2c59e20db9f1d6bf615`` and
     LoRA adapter slot/shape integrity.
  3. Runs a mandatory 4-language (EN/ZH/JA/KO) golden-vector parity self-test on load
     (``cos >= 0.9995`` and ``rel_l2 <= 0.01``) unless explicitly disabled.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import transformers
from transformers import AutoModel, AutoTokenizer

DEFAULT_HF_BACKBONE = "nvidia/Nemotron-3-Embed-1B-BF16"
EXPECTED_BACKBONE_REVISION = "c0c9fea93ea424587517f2c59e20db9f1d6bf615"
MIN_TRANSFORMERS_VERSION = (5, 20)

LORA_SLOTS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}

GOLDEN_PROMPTS: Dict[str, str] = {
    "en": "A person walks forward three steps, turns left, and raises their right hand.",
    "zh": "一个人向前走三步，向左转身，然后举起右手。",
    "ja": "人が前に三歩歩き、左に曲がってから右手を上げる。",
    "ko": "한 사람이 앞으로 세 걸음 걸어가 왼쪽으로 돌아 오른손을 들어 올린다.",
}


def sanitize_text(text: str, paragraph: bool = True) -> str:
    """Exact match for ``kimodo.sanitize.sanitize_text`` (stdlib-only standalone copy)."""
    text = " ".join(text.strip().split())
    if text == "":
        return text

    for i, c in enumerate(text):
        if not str.isalnum(c):
            continue
        break
    text = text[i:]
    text = text.capitalize()

    final_punctuations = ".!?\"])'"
    for i, c in reversed(list(enumerate(text))):
        if not str.isalnum(c) and c not in final_punctuations:
            continue
        break
    text = text[: i + 1]

    if text[-1] not in ".!?":
        text = text + "."

    if paragraph:
        for sentence_break in ".!?":
            subtexts = text.split(sentence_break)
            text = f"{sentence_break} ".join(
                [
                    y[0].capitalize() + y[1:] if y else y
                    for x in subtexts
                    for y in [x.strip()]
                ]
            ).strip()
    return text


def check_transformers_version(min_version: Tuple[int, int] = MIN_TRANSFORMERS_VERSION) -> str:
    """Fail-closed check against silent Nemotron bidirectional-attention degradation."""
    ver = transformers.__version__
    parts: List[int] = []
    for tok in ver.split(".")[:2]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    if tuple(parts) < min_version:
        raise RuntimeError(
            f"UNSAFE transformers=={ver} detected! Nemotron-3-Embed-1B bidirectional attention "
            f"silently degrades on transformers < {min_version[0]}.{min_version[1]} "
            f"(EN cosine drops ~0.077). Upgrade to transformers>=5.23.0 in an isolated environment."
        )
    return ver


class LocalResidual(nn.Module):
    """Optional RBF local residual correction (present only if saved in checkpoint)."""

    def __init__(self, anchors: torch.Tensor, bandwidth: torch.Tensor, coeff: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.register_buffer("anchors", anchors)
        self.register_buffer("bandwidth", bandwidth)
        self.register_buffer("coeff", coeff)
        self.register_buffer("bias", bias)

    @staticmethod
    def features(pooled: torch.Tensor, anchors: torch.Tensor, bandwidth: torch.Tensor) -> torch.Tensor:
        distance = (1.0 - pooled.float() @ anchors.T).clamp_min(0.0)
        return torch.exp(-distance / bandwidth)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.features(pooled, self.anchors, self.bandwidth) @ self.coeff + self.bias


class SentenceConnector(nn.Module):
    """Projects L2-normalized 2048D Nemotron sentence embeddings into Kimodo's 4096D teacher space."""

    def __init__(self, residual: bool = True, hidden_size: int = 512):
        super().__init__()
        self.linear = nn.Linear(2048, 4096)
        self.branch = (
            nn.Sequential(nn.Linear(2048, hidden_size), nn.GELU(), nn.Linear(hidden_size, 4096))
            if residual
            else None
        )
        if self.branch is not None:
            nn.init.zeros_(self.branch[-1].weight)
            nn.init.zeros_(self.branch[-1].bias)
        self.register_buffer("center", torch.zeros(4096))
        self.register_buffer("scale", torch.ones(()))
        self.local: Optional[LocalResidual] = None

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        u = pooled.float() * math.sqrt(2048)
        z = self.linear(u)
        if self.branch is not None:
            z = z + self.branch(u)
        prediction = self.center + self.scale * z
        if self.local is not None:
            prediction = prediction + self.local(pooled)
        return prediction

    @classmethod
    def from_bundle(cls, ck: dict, device: Union[str, torch.device]) -> "SentenceConnector":
        if ck["residual"]:
            model = cls(residual=True, hidden_size=ck["state"]["branch.0.weight"].shape[0])
        else:
            model = cls(residual=False)
        if "local.anchors" in ck["state"]:
            model.local = LocalResidual(
                **{k[6:]: v for k, v in ck["state"].items() if k.startswith("local.")}
            )
        model.to(device)
        model.load_state_dict(ck["state"])
        return model


class LowRankLinear(nn.Module):
    """Lightweight LoRA linear wrapper matching Phase 1A / v1.0 checkpoint slots."""

    def __init__(self, linear: nn.Linear, rank: int, scale: float = 0.5):
        super().__init__()
        self.linear = linear
        self.a = nn.Parameter(torch.empty(rank, linear.in_features, device=linear.weight.device))
        self.b = nn.Parameter(torch.zeros(linear.out_features, rank, device=linear.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = scale

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        delta = F.linear(F.linear(inputs, self.a.to(inputs.dtype)), self.b.to(inputs.dtype))
        return self.linear(inputs) + self.scale * delta


def _attach_lora_adapters(backbone: nn.Module, layers: int, rank: int) -> None:
    modules = backbone.layers
    if not 1 <= layers <= len(modules) or rank < 1:
        raise ValueError(f"Invalid LoRA shape: layers={layers}, rank={rank}")
    for i in range(len(modules) - layers, len(modules)):
        for group, slots in LORA_SLOTS.items():
            parent = getattr(modules[i], group)
            for slot in slots:
                original = getattr(parent, slot)
                if not isinstance(original, nn.Linear):
                    raise TypeError(f"Expected nn.Linear at layer {i}.{group}.{slot}, got {type(original)}")
                setattr(parent, slot, LowRankLinear(original, rank))


class KimodoNemotronEncoder(nn.Module):
    """Drop-in multilingual text encoder for Kimodo-SOMA-RP-v1.2."""

    def __init__(
        self,
        backbone_path: Union[str, Path],
        prefix: str = "query: ",
        device: Union[str, torch.device] = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: Optional[bool] = None,
        auto_sanitize: bool = False,
    ):
        super().__init__()
        self.prefix = prefix
        self.device = torch.device(device)
        self.auto_sanitize = auto_sanitize

        backbone_str = str(backbone_path)
        is_local_dir = Path(backbone_str).is_dir()
        if local_files_only is None:
            local_files_only = is_local_dir

        load_kwargs = {"local_files_only": local_files_only, "trust_remote_code": False}
        if not is_local_dir:
            load_kwargs["revision"] = EXPECTED_BACKBONE_REVISION

        self.tokenizer = AutoTokenizer.from_pretrained(backbone_str, **load_kwargs)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.backbone = AutoModel.from_pretrained(backbone_str, dtype=dtype, **load_kwargs).to(self.device)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        self.projector = SentenceConnector().to(self.device)

    @staticmethod
    def _mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled, p=2, dim=-1, eps=1e-6)

    @torch.no_grad()
    def _encode_nonempty(self, texts: List[str]) -> torch.Tensor:
        prefixed = [self.prefix + t for t in texts]
        enc = self.tokenizer(prefixed, return_tensors="pt", padding=True, truncation=False)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.backbone(**enc, use_cache=False)
        pooled = self._mean_pool(out.last_hidden_state, enc["attention_mask"])
        return self.projector(pooled).float()

    @torch.no_grad()
    def forward(self, texts: Union[str, Sequence[str]]) -> Tuple[torch.Tensor, List[int]]:
        """Encode prompts to Kimodo-compatible ``(Tensor[B, 1, 4096], list[int])``."""
        text_list = [texts] if isinstance(texts, str) else list(texts)
        if self.auto_sanitize:
            text_list = [sanitize_text(str(t)) for t in text_list]
        else:
            text_list = [str(t) for t in text_list]

        nonempty = [i for i, t in enumerate(text_list) if t.strip()]
        result = torch.zeros(len(text_list), 1, 4096, device=self.device, dtype=torch.float32)
        if nonempty:
            result[nonempty, 0] = self._encode_nonempty([text_list[i] for i in nonempty])
        lengths = [int(bool(t.strip())) for t in text_list]
        return result, lengths

    encode = forward

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Union[str, Path],
        backbone_path: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: Optional[bool] = None,
        auto_sanitize: bool = False,
    ) -> "KimodoNemotronEncoder":
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

        if backbone_path is None:
            backbone_path = os.environ.get(
                "KIMODO_NEMOTRON_BACKBONE",
                os.environ.get("KIMODO_PHASE1A_BACKBONE_DIR", DEFAULT_HF_BACKBONE),
            )

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ck.get("backbone_revision") != EXPECTED_BACKBONE_REVISION:
            raise ValueError(
                f"Unsupported backbone_revision={ck.get('backbone_revision')!r}; "
                f"expected {EXPECTED_BACKBONE_REVISION!r}."
            )

        if "connector" in ck:
            connector_ck = ck["connector"]
            if connector_ck.get("backbone_revision") != EXPECTED_BACKBONE_REVISION:
                raise ValueError("Unsupported connector backbone_revision.")
            encoder = cls(
                backbone_path=backbone_path,
                prefix=connector_ck["prefix"],
                device=device,
                dtype=dtype,
                local_files_only=local_files_only,
                auto_sanitize=auto_sanitize,
            )
            _attach_lora_adapters(encoder.backbone, ck["layers"], ck["rank"])
            encoder.projector = SentenceConnector.from_bundle(connector_ck, encoder.device)
            state = dict(encoder.backbone.named_parameters())
            expected = {name for name, p in state.items() if p.requires_grad}
            if set(ck["adapter"]) != expected:
                raise ValueError("LoRA adapter keys do not match expected Nemotron slots.")
            with torch.no_grad():
                for name, value in ck["adapter"].items():
                    if state[name].shape != value.shape:
                        raise ValueError(f"Wrong LoRA shape for {name}: got {tuple(value.shape)}, expected {tuple(state[name].shape)}")
                    state[name].copy_(value)
            return encoder.eval()

        encoder = cls(
            backbone_path=backbone_path,
            prefix=ck["prefix"],
            device=device,
            dtype=dtype,
            local_files_only=local_files_only,
            auto_sanitize=auto_sanitize,
        )
        encoder.projector = SentenceConnector.from_bundle(ck, encoder.device)
        return encoder.eval()


def _verify_anchor_vectors(
    vecs: torch.Tensor,
    ref_vecs: Dict[str, torch.Tensor],
    keys: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    """Fail-closed 4-language anchor verification (explicitly rejects NaN/Inf)."""
    if vecs.ndim != 2 or tuple(vecs.shape) != (len(keys), 4096):
        raise RuntimeError(
            f"Golden anchor self-test FAILED: unexpected output shape {tuple(vecs.shape)}, "
            f"expected ({len(keys)}, 4096)."
        )
    anchor_report: Dict[str, Dict[str, float]] = {}
    for i, k in enumerate(keys):
        if not bool(torch.isfinite(vecs[i]).all().item()):
            raise RuntimeError(
                f"Golden anchor self-test FAILED on lang={k}: "
                f"non-finite (NaN/Inf) embedding output detected."
            )
        ref = ref_vecs[k]
        cos = float(F.cosine_similarity(vecs[i : i + 1], ref[None], dim=-1).item())
        rel_l2 = float((vecs[i] - ref).norm().item() / ref.norm().clamp_min(1e-8).item())
        norm_val = float(vecs[i].norm().item())
        if not (
            math.isfinite(cos)
            and math.isfinite(rel_l2)
            and math.isfinite(norm_val)
            and cos >= 0.9995
            and rel_l2 <= 0.01
        ):
            raise RuntimeError(
                f"Golden anchor self-test FAILED on lang={k}: cos={cos:.6f}, rel_l2={rel_l2:.6f}. "
                f"Check transformers version (>=5.20) and Nemotron backbone revision."
            )
        anchor_report[k] = {
            "cos": round(cos, 6),
            "rel_l2": round(rel_l2, 6),
            "norm": round(norm_val, 2),
        }
    return anchor_report


@torch.no_grad()
def load_kimodo_nemotron_encoder(
    ckpt_path: Optional[Union[str, Path]] = None,
    backbone_path: Optional[Union[str, Path]] = None,
    anchor_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cuda:0",
    verify_anchors: bool = True,
    local_files_only: Optional[bool] = None,
    auto_sanitize: bool = False,
) -> Tuple[KimodoNemotronEncoder, Dict]:
    """Load the multilingual encoder with fail-closed version & 4-language anchor verification."""
    ver = check_transformers_version()

    pkg_dir = Path(__file__).resolve().parent
    ckpt_path = Path(ckpt_path) if ckpt_path is not None else pkg_dir / "v1_quad_bf16.pt"
    anchor_path = Path(anchor_path) if anchor_path is not None else pkg_dir / "v1_quad_golden_anchors.npz"

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Encoder checkpoint not found: {ckpt_path}")

    ref_vecs: Optional[Dict[str, torch.Tensor]] = None
    if verify_anchors:
        if not anchor_path.is_file():
            raise FileNotFoundError(
                f"Golden anchor file missing: {anchor_path}. "
                f"Refusing to skip load-time self-test when verify_anchors=True."
            )
        with np.load(anchor_path, allow_pickle=False) as ref_npz:
            missing_keys = [k for k in GOLDEN_PROMPTS if k not in ref_npz.files]
            if missing_keys:
                raise ValueError(f"Anchor file {anchor_path} missing required language keys: {missing_keys}")
            ref_vecs = {k: torch.from_numpy(ref_npz[k]).float() for k in GOLDEN_PROMPTS}
            for k, rv in ref_vecs.items():
                if rv.shape != (4096,) or not torch.isfinite(rv).all():
                    raise ValueError(f"Invalid golden anchor for lang={k}: shape={tuple(rv.shape)}")

    t0 = time.monotonic()
    encoder = KimodoNemotronEncoder.from_checkpoint(
        ckpt_path=ckpt_path,
        backbone_path=backbone_path,
        device=device,
        local_files_only=local_files_only,
        auto_sanitize=auto_sanitize,
    )
    load_s = time.monotonic() - t0

    anchor_report = None
    if verify_anchors and ref_vecs is not None:
        keys = list(GOLDEN_PROMPTS.keys())
        sanitized = [sanitize_text(GOLDEN_PROMPTS[k]) for k in keys]
        # Temporarily bypass auto_sanitize since we already sanitized explicitly
        prev_auto = encoder.auto_sanitize
        encoder.auto_sanitize = False
        try:
            out, lens = encoder(sanitized)
        finally:
            encoder.auto_sanitize = prev_auto
        if lens != [1] * len(keys):
            raise RuntimeError(f"Unexpected anchor output lengths: {lens}")
        vecs = out[:, 0].float().cpu()
        anchor_report = _verify_anchor_vectors(vecs, ref_vecs, keys)

    info = {
        "transformers": ver,
        "load_s": round(load_s, 2),
        "ckpt_path": str(ckpt_path),
        "anchor_file": str(anchor_path) if verify_anchors else None,
        "anchors": anchor_report,
    }
    return encoder, info
