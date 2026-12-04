"""Standalone Unit & Self-Check Suite for Kimodo v1.2 Nemotron Multilingual Release.

Covers:
  1. Fail-closed Nemotron encoder guards (missing anchor -> FileNotFoundError,
     corrupted anchor -> RuntimeError, 4-language EN/ZH/JA/KO anchor parity).
  2. Single-sample default (num_samples=None, tosqueeze=True) + post_processing=True
     on both multi-prompt (including num_frames: int) and single-prompt paths.
  3. Batched candidates (num_samples=2) with shared flat AND per-sample batched
     Root2D constraints triggering conditional lookahead_1f.
  4. Post-processed root_positions, smooth_root_pos, global_root_heading, and
     SOMA77 -> SOMA30 export consistency (26-body-joint FK & 77-joint FK roundtrip < 1e-5 m).
  5. patch_kimodo_model / unpatch_kimodo_model isolation and idempotency.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from kimodo.constraints import Root2DConstraintSet
from kimodo.model.load_model import load_model
from kimodo.motion_rep.feature_utils import compute_heading_angle
from kimodo.motion_rep.smooth_root import get_smooth_root_pos

from kimodo_nemotron_encoder import (
    GOLDEN_PROMPTS,
    KimodoNemotronEncoder,
    _verify_anchor_vectors,
    load_kimodo_nemotron_encoder,
)
from multiprompt_v12 import (
    _has_boundary_constraint,
    generate_multiprompt,
    output_to_soma30,
    patch_kimodo_model,
    unpatch_kimodo_model,
)


def make_dummy_root2d(model, kf_indices, x_scale=0.5, z_scale=1.0):
    idx_t = torch.tensor(kf_indices, dtype=torch.long, device=model.device)
    t = torch.linspace(0.0, 1.0, len(kf_indices), device=model.device)
    xz = torch.stack([t * x_scale, t * z_scale], dim=-1)
    heading = torch.tensor([[0.0, 1.0]] * len(kf_indices), dtype=torch.float32, device=model.device)
    return Root2DConstraintSet(model.skeleton, idx_t, xz, to_crop=False, global_root_heading=heading)


def check_derived_and_soma30(model, out, batched: bool, label: str):
    out30 = output_to_soma30(model, out)
    pj30 = out30["posed_joints"]
    lrm30 = out30["local_rot_mats"]
    rp = out30["root_positions"]
    grh = out30["global_root_heading"]
    srp = out30["smooth_root_pos"]
    fc30 = out30["foot_contacts"]

    if batched:
        assert pj30.ndim == 4 and pj30.shape[2:] == (30, 3), f"[{label}] bad pj30 shape {pj30.shape}"
        assert out["posed_joints"].shape[2:] == (77, 3)
        assert fc30.shape[-1] == 4 and out["foot_contacts"].shape[-1] == 6
    else:
        assert pj30.ndim == 3 and pj30.shape[1:] == (30, 3), f"[{label}] bad pj30 shape {pj30.shape}"
        assert out["posed_joints"].shape[1:] == (77, 3)
        assert fc30.shape[-1] == 4 and out["foot_contacts"].shape[-1] == 6

    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            assert torch.isfinite(v.float()).all(), f"[{label}] NaN/Inf in {k}"

    # 1) Root position matches pelvis joint
    root_idx = model.skeleton.root_idx
    root_diff = float((pj30[..., root_idx, :] - rp).abs().max().item())
    assert root_diff < 1e-5, f"[{label}] root_positions vs pelvis mismatch: {root_diff}"

    # 2) FK roundtrip consistency:
    #    - SOMA30.fk matches SOMA77->30 sliced posed_joints on all 26 non-finger-end body joints
    #      (the 4 *Hand*End finger tips curl ~1.7-5.5cm in SOMA77 due to relaxed_hands_rest_pose).
    #    - Re-expanding local_rot_mats_30 via to_SOMASkeleton77 + somaskel77.fk matches ALL 77 joints.
    pj_b = pj30 if batched else pj30.unsqueeze(0)
    lrm_b = lrm30 if batched else lrm30.unsqueeze(0)
    rp_b = rp if batched else rp.unsqueeze(0)
    _, fk_pj30, fk_noroot = model.skeleton.fk(lrm_b, rp_b)
    jnames30 = [n for n, _ in model.skeleton.bone_order_names_with_parents]
    body26_idx = [i for i, n in enumerate(jnames30) if "Hand" not in n or not n.endswith("End")]
    fk26_diff = float((fk_pj30[:, :, body26_idx, :] - pj_b[:, :, body26_idx, :]).abs().max().item())
    assert fk26_diff < 1e-5, f"[{label}] SOMA30 26-body-joint FK roundtrip mismatch: {fk26_diff}"

    pj77_b = out["posed_joints"] if batched else out["posed_joints"].unsqueeze(0)
    lrm77_rt = model.skeleton.to_SOMASkeleton77(lrm_b)
    _, fk_pj77, _ = model.skeleton.somaskel77.fk(lrm77_rt, rp_b)
    fk77_diff = float((fk_pj77 - pj77_b).abs().max().item())
    assert fk77_diff < 1e-5, f"[{label}] SOMA77 full 77-joint FK roundtrip mismatch: {fk77_diff}"

    # 3) global_root_heading matches post-processed posed_joints
    ang = compute_heading_angle(pj_b, model.skeleton)
    exp_heading = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    if not batched:
        exp_heading = exp_heading[0]
    head_diff = float((grh - exp_heading).abs().max().item())
    assert head_diff < 1e-5, f"[{label}] global_root_heading mismatch after PP: {head_diff}"

    # 4) smooth_root_pos matches get_smooth_root_pos(root_positions) for KimodoMotionRep
    if type(model.motion_rep).__name__ == "KimodoMotionRep":
        exp_srp = get_smooth_root_pos(rp_b).to(device=rp_b.device, dtype=rp_b.dtype)
        if not batched:
            exp_srp = exp_srp[0]
        srp_diff = float((srp - exp_srp).abs().max().item())
        assert srp_diff < 1e-5, f"[{label}] smooth_root_pos mismatch after PP: {srp_diff}"

    # 5) posed_joints_norootpos consistency (all 30 joints before SOMA77 expansion)
    if "posed_joints_norootpos" in out and out["posed_joints_norootpos"] is not None:
        nr = out["posed_joints_norootpos"]
        exp_nr = fk_noroot if batched else fk_noroot[0]
        nr_diff = float((nr - exp_nr).abs().max().item())
        assert nr_diff < 1e-5, f"[{label}] posed_joints_norootpos mismatch: {nr_diff}"

    print(
        f"[PASS] {label}: shapes OK, root_diff={root_diff:.2e}, fk26_diff={fk26_diff:.2e}, "
        f"fk77_diff={fk77_diff:.2e}, heading_diff={head_diff:.2e}",
        flush=True,
    )


def run_core_tests(model, ckpt_path: Path, anchor_path: Path, backbone_path: str | None = None):
    # Guard tests: missing anchor & corrupted anchor must fail closed
    with tempfile.TemporaryDirectory() as td:
        missing_anc = Path(td) / "does_not_exist.npz"
        try:
            load_kimodo_nemotron_encoder(
                ckpt_path=ckpt_path, backbone_path=backbone_path, anchor_path=missing_anc, verify_anchors=True
            )
            raise AssertionError("Expected FileNotFoundError for missing anchor file")
        except FileNotFoundError:
            print("[PASS] Fail-closed missing anchor guard raised FileNotFoundError", flush=True)

        bad_anc = Path(td) / "bad_anchors.npz"
        with np.load(anchor_path, allow_pickle=False) as orig:
            bad_dict = {k: orig[k].copy() for k in orig.files}
        bad_dict["ko"] = bad_dict["ko"] * -1.0
        np.savez(bad_anc, **bad_dict)
        try:
            load_kimodo_nemotron_encoder(
                ckpt_path=ckpt_path, backbone_path=backbone_path, anchor_path=bad_anc, verify_anchors=True
            )
            raise AssertionError("Expected RuntimeError for corrupted anchor vector")
        except RuntimeError:
            print("[PASS] Fail-closed corrupted anchor guard raised RuntimeError", flush=True)

        # Non-finite (NaN / Inf) inference output must fail closed!
        keys = list(GOLDEN_PROMPTS.keys())
        with np.load(anchor_path, allow_pickle=False) as orig:
            ref_vecs = {k: torch.from_numpy(orig[k]).float() for k in keys}
        valid_vecs = torch.stack([ref_vecs[k] for k in keys], dim=0)

        nan_vecs = valid_vecs.clone()
        nan_vecs[0, 0] = float("nan")
        try:
            _verify_anchor_vectors(nan_vecs, ref_vecs, keys)
            raise AssertionError("Expected RuntimeError for NaN anchor output")
        except RuntimeError:
            print("[PASS] Fail-closed NaN anchor output raised RuntimeError", flush=True)

        inf_vecs = valid_vecs.clone()
        inf_vecs[1, 0] = float("inf")
        try:
            _verify_anchor_vectors(inf_vecs, ref_vecs, keys)
            raise AssertionError("Expected RuntimeError for Inf anchor output")
        except RuntimeError:
            print("[PASS] Fail-closed Inf anchor output raised RuntimeError", flush=True)

        class _DummyNaNEncoder:
            auto_sanitize = False

            def __call__(self, texts):
                out = torch.zeros((len(texts), 1, 4096), dtype=torch.float32)
                out[0, 0, 0] = float("nan")
                return out, [1] * len(texts)

        orig_from_ckpt = KimodoNemotronEncoder.from_checkpoint
        KimodoNemotronEncoder.from_checkpoint = classmethod(lambda cls, *a, **kw: _DummyNaNEncoder())
        try:
            try:
                load_kimodo_nemotron_encoder(
                    ckpt_path=ckpt_path, backbone_path=backbone_path, anchor_path=anchor_path, verify_anchors=True
                )
                raise AssertionError("Expected RuntimeError for end-to-end NaN encoder output")
            except RuntimeError:
                print("[PASS] End-to-end load_kimodo_nemotron_encoder rejected NaN output", flush=True)
        finally:
            KimodoNemotronEncoder.from_checkpoint = orig_from_ckpt

    # Boundary detector helper
    c_hit = make_dummy_root2d(model, [0, 60, 119])
    c_miss = make_dummy_root2d(model, [0, 59, 119])
    assert _has_boundary_constraint([c_hit], 60) is True
    assert _has_boundary_constraint([c_miss], 60) is False
    assert _has_boundary_constraint([[c_miss], [c_hit]], 60) is True
    assert _has_boundary_constraint([], 60) is False
    print("[PASS] Boundary constraint detection (flat & batched)", flush=True)

    # Patch model instance & verify global class untouched
    orig_cls = model.__class__
    orig_cls_call = orig_cls.__call__
    patch_kimodo_model(model)
    patch_kimodo_model(model)  # idempotent check
    assert orig_cls.__call__ is orig_cls_call, "Global Kimodo.__call__ must NOT be mutated!"
    assert model._multiprompt_v12_patched is True

    # Test 1A: num_samples=None (tosqueeze=True) + num_frames=int + post_processing=True (multi-prompt)
    torch.manual_seed(37)
    torch.cuda.manual_seed_all(37)
    out_mp_single = model(
        ["一个人向前走。", "然后停下举起右手。"],
        60,
        num_denoising_steps=15,
        multi_prompt=True,
        num_samples=None,
        num_transition_frames=10,
        post_processing=True,
        return_numpy=False,
        progress_bar=lambda it: it,
    )
    assert out_mp_single["posed_joints"].shape == (120, 77, 3)
    check_derived_and_soma30(model, out_mp_single, batched=False, label="T1A_multiprompt_num_samples_None_int_PP")

    # Test 1B: return_numpy=True with num_samples=None
    torch.manual_seed(37)
    torch.cuda.manual_seed_all(37)
    out_mp_np = model(
        ["一个人向前走。", "然后停下举起右手。"],
        60,
        num_denoising_steps=15,
        multi_prompt=True,
        num_samples=None,
        num_transition_frames=10,
        post_processing=True,
        return_numpy=True,
        progress_bar=lambda it: it,
    )
    assert isinstance(out_mp_np["posed_joints"], np.ndarray) and out_mp_np["posed_joints"].shape == (120, 77, 3)
    out30_np = output_to_soma30(model, out_mp_np)
    assert isinstance(out30_np["posed_joints"], np.ndarray) and out30_np["posed_joints"].shape == (120, 30, 3)
    assert out30_np["foot_contacts"].shape == (120, 4)
    print("[PASS] T1B_multiprompt_return_numpy + output_to_soma30 numpy", flush=True)

    # Test 1C: Single-prompt num_samples=None + post_processing=True
    torch.manual_seed(37)
    torch.cuda.manual_seed_all(37)
    out_sp_single = model(
        "한 사람이 앞으로 걸어가며 오른손을 든다.",
        60,
        num_denoising_steps=15,
        multi_prompt=False,
        num_samples=None,
        post_processing=True,
        return_numpy=False,
        progress_bar=lambda it: it,
    )
    assert out_sp_single["posed_joints"].shape == (60, 77, 3)
    check_derived_and_soma30(model, out_sp_single, batched=False, label="T1C_singleprompt_num_samples_None_PP")

    # Test 2A: num_samples=2 + shared flat Root2D constraint on boundary (kf=60) + share_transition=True
    c_shared = [make_dummy_root2d(model, [0, 30, 60, 90, 119], x_scale=0.6, z_scale=1.2)]
    torch.manual_seed(37)
    torch.cuda.manual_seed_all(37)
    out_b_shared = model(
        ["A person walks forward.", "A person turns left and walks."],
        [60, 60],
        num_denoising_steps=15,
        multi_prompt=True,
        num_samples=2,
        constraint_lst=c_shared,
        num_transition_frames=10,
        share_transition=True,
        lookahead_1f=True,
        post_processing=True,
        return_numpy=False,
        progress_bar=lambda it: it,
    )
    assert out_b_shared["posed_joints"].shape == (2, 120, 77, 3)
    check_derived_and_soma30(model, out_b_shared, batched=True, label="T2A_batched2_shared_Root2D_la1f_E_PP")

    # Test 2B: num_samples=2 + per-sample batched Root2D constraints [[c0], [c1]] going opposite X directions
    c_b0 = [make_dummy_root2d(model, [0, 60, 119], x_scale=+1.0, z_scale=0.5)]
    c_b1 = [make_dummy_root2d(model, [0, 60, 119], x_scale=-1.0, z_scale=0.5)]
    torch.manual_seed(37)
    torch.cuda.manual_seed_all(37)
    out_b_per = generate_multiprompt(
        model,
        ["人が前に歩く。", "人が止まって手を振る。"],
        [60, 60],
        num_denoising_steps=15,
        num_samples=2,
        constraint_lst=[c_b0, c_b1],
        num_transition_frames=10,
        share_transition=True,
        lookahead_1f=True,
        post_processing=True,
        return_numpy=False,
        progress_bar=lambda it: it,
    )
    assert out_b_per["posed_joints"].shape == (2, 120, 77, 3)
    end_x0 = float(out_b_per["root_positions"][0, -1, 0].item())
    end_x1 = float(out_b_per["root_positions"][1, -1, 0].item())
    assert end_x0 > 0.5 and end_x1 < -0.5, f"Expected opposite X targets, got end_x0={end_x0:.2f}, end_x1={end_x1:.2f}"
    check_derived_and_soma30(model, out_b_per, batched=True, label="T2B_batched2_persample_Root2D_la1f_E_PP")
    print(f"       per-sample endpoint X verified: sample0={end_x0:+.2f}m, sample1={end_x1:+.2f}m", flush=True)

    # Unpatch check
    unpatch_kimodo_model(model)
    assert model.__class__ is orig_cls and not getattr(model, "_multiprompt_v12_patched", False)
    print("[PASS] T4_unpatch_restores_original_class", flush=True)

    return {"core_tests": "ALL_PASS"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=THIS_DIR / "v1_quad_bf16.pt")
    parser.add_argument("--anchors", type=Path, default=THIS_DIR / "v1_quad_golden_anchors.npz")
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--model-name", default="Kimodo-SOMA-RP-v1.2")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    enc, enc_info = load_kimodo_nemotron_encoder(
        ckpt_path=args.ckpt, backbone_path=args.backbone, anchor_path=args.anchors, device=args.device
    )
    print("[PASS] Loaded verified v1_quad encoder:", json.dumps(enc_info["anchors"]), flush=True)

    model = load_model(args.model_name, device=args.device, text_encoder=enc)
    report = run_core_tests(model, args.ckpt, args.anchors, backbone_path=args.backbone)
    print("\n=== ALL TESTS PASSED ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
