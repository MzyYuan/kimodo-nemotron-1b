"""Standalone Single-Process Inference CLI for Kimodo-SOMA-RP-v1.2 + Nemotron-1B Multilingual Encoder.

Examples:
  # Single-prompt inference (EN / ZH / JA / KO)
  python example_infer.py --prompts "一个人向前走三步，向左转身，然后举起右手。" --frames 120 --post-process

  # Multi-prompt sequential inference (pure text: share_transition defaults to False)
  python example_infer.py --prompts "A person walks forward." "Then stops and waves with their right hand." \
      --frames 90 90 --post-process --save-npz out_motion.npz

  # Point to a local mirror of nvidia/Nemotron-3-Embed-1B-BF16 (optional; otherwise uses HF Hub)
  KIMODO_NEMOTRON_BACKBONE=/path/to/Nemotron-3-Embed-1B-BF16 python example_infer.py ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from kimodo.model.load_model import load_model

from kimodo_nemotron_encoder import load_kimodo_nemotron_encoder
from multiprompt_v12 import output_to_soma30, patch_kimodo_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Kimodo-SOMA-RP-v1.2 with the 92 MB Nemotron-1B quad-lingual encoder."
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        required=True,
        help="One prompt for single-segment generation, or 2+ prompts for sequential multi-prompt generation.",
    )
    parser.add_argument(
        "--frames",
        nargs="+",
        type=int,
        default=[120],
        help="Frame count (single int applied to all segments, or one int per prompt at 30 fps).",
    )
    parser.add_argument("--steps", type=int, default=100, help="DDIM denoising steps (default: 100).")
    parser.add_argument("--seed", type=int, default=37, help="Random seed (default: 37).")
    parser.add_argument("--num-samples", type=int, default=None, help="Batch size (None -> squeezed single sample).")
    parser.add_argument("--cfg-text", type=float, default=2.0, help="Text CFG weight (default: 2.0).")
    parser.add_argument("--cfg-constraint", type=float, default=2.0, help="Constraint CFG weight (default: 2.0).")
    parser.add_argument("--transition-frames", type=int, default=10, help="Transition overlap frames (default: 10).")
    parser.add_argument(
        "--share-transition",
        action="store_true",
        help="Enable UE 5.9 shared transition overlap (default False for pure text; recommended True with Root2D tracks).",
    )
    parser.add_argument(
        "--no-lookahead-1f",
        action="store_true",
        help="Disable conditional 1-frame boundary lookahead (only active when constraints exist at segment boundaries).",
    )
    parser.add_argument("--post-process", action="store_true", help="Enable foot-skate cleanup post-processing.")
    parser.add_argument("--model-name", default="Kimodo-SOMA-RP-v1.2", help="Kimodo model name or checkpoint path.")
    parser.add_argument("--ckpt", type=Path, default=THIS_DIR / "v1_quad_bf16.pt", help="Path to v1_quad_bf16.pt.")
    parser.add_argument(
        "--anchors",
        type=Path,
        default=THIS_DIR / "v1_quad_golden_anchors.npz",
        help="Path to 4-language golden anchor verification file.",
    )
    parser.add_argument(
        "--backbone",
        default=None,
        help="Local directory or HF repo for Nemotron-3-Embed-1B (overrides KIMODO_NEMOTRON_BACKBONE).",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0).")
    parser.add_argument("--save-npz", type=Path, default=None, help="Optional output .npz path (SOMA77 + SOMA30).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    is_multi = len(args.prompts) > 1
    num_frames = args.frames[0] if len(args.frames) == 1 else args.frames
    if is_multi and isinstance(num_frames, list) and len(num_frames) != len(args.prompts):
        raise ValueError(f"len(--frames)={len(num_frames)} must be 1 or match len(--prompts)={len(args.prompts)}.")

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    encoder, enc_info = load_kimodo_nemotron_encoder(
        ckpt_path=args.ckpt,
        backbone_path=args.backbone,
        anchor_path=args.anchors,
        device=args.device,
        verify_anchors=True,
    )
    model = load_model(args.model_name, device=args.device, text_encoder=encoder)
    patch_kimodo_model(
        model,
        default_share_transition=False,
        default_lookahead_1f=not args.no_lookahead_1f,
    )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    t_gen0 = time.perf_counter()
    out = model(
        prompts=args.prompts if is_multi else args.prompts[0],
        num_frames=num_frames,
        num_denoising_steps=args.steps,
        multi_prompt=is_multi,
        num_samples=args.num_samples,
        cfg_weight=[args.cfg_text, args.cfg_constraint],
        cfg_type="separated",
        num_transition_frames=args.transition_frames,
        share_transition=args.share_transition,
        lookahead_1f=not args.no_lookahead_1f,
        post_processing=args.post_process,
        return_numpy=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gen_s = time.perf_counter() - t_gen0
    total_s = time.perf_counter() - t0

    out30 = output_to_soma30(model, out)
    joint_names30 = [name for name, _ in model.skeleton.bone_order_names_with_parents]

    summary = {
        "mode": "multi_prompt" if is_multi else "single_prompt",
        "prompts": args.prompts,
        "frames": num_frames,
        "steps": args.steps,
        "post_processing": args.post_process,
        "share_transition": args.share_transition if is_multi else None,
        "lookahead_1f": (not args.no_lookahead_1f) if is_multi else None,
        "transformers": enc_info["transformers"],
        "anchors_verified": {k: v["cos"] for k, v in enc_info["anchors"].items()},
        "posed_joints_77_shape": list(out["posed_joints"].shape),
        "posed_joints_30_shape": list(out30["posed_joints"].shape),
        "gen_seconds": round(gen_s, 3),
        "total_seconds": round(total_s, 2),
    }
    if args.device.startswith("cuda") and torch.cuda.is_available():
        summary["peak_vram_alloc_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        summary["peak_vram_reserved_GiB"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)

    if args.save_npz is not None:
        args.save_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.save_npz,
            posed_joints_77=out["posed_joints"],
            local_rot_mats_77=out["local_rot_mats"],
            global_rot_mats_77=out["global_rot_mats"],
            foot_contacts_77=out["foot_contacts"],
            posed_joints_30=out30["posed_joints"],
            local_rot_mats_30=out30["local_rot_mats"],
            foot_contacts_30=out30["foot_contacts"],
            joint_names_30=np.array(joint_names30),
            root_positions=out["root_positions"],
            smooth_root_pos=out["smooth_root_pos"],
            global_root_heading=out["global_root_heading"],
            fps=np.int32(30),
        )
        summary["saved_npz"] = str(args.save_npz)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
