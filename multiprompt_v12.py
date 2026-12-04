"""Non-invasive Kimodo-SOMA-RP-v1.2 Multi-Prompt & Post-Processing Module.

Implements the empirically verified UE 5.9 + boundary-lookahead multi-prompt improvements
as a standalone module without modifying upstream ``kimodo`` source files:

1. Single post-stitch ``post_process_motion`` (eliminates per-segment re-encoding
   teleport spikes and preserves Kimodo v1.2's ``FullBodyConstraintSet(global_rot_mats) +
   EndEffectorConstraintSet`` transition constraints).
2. Runs ``post_process_motion`` BEFORE ``tosqueeze`` (fixes the upstream 4D tensor crash
   when ``num_samples=None`` and ``post_processing=True`` in both multi-prompt and
   single-prompt paths) and refreshes derived ``global_root_heading``,
   ``smooth_root_pos``, and ``posed_joints_norootpos`` tensors so exports stay consistent.
3. Conditional ``lookahead_1f=True``: on non-final segments, if any constraint sits on
   the half-open segment boundary ``seg_end = current_frame + num_frame``, samples 1 extra
   lookahead frame with ``crop_move(start, end + 1)`` and trims it before stitching.
   Adds zero overhead to unconstrained pure-text prompts while eliminating boundary drift.
4. Exposes ``share_transition: bool = False`` (safe default for pure-text prompts; set
   ``share_transition=True`` with ``percentage_transition_override=0.10`` for Root2D/keyframe
   tracks), plus fixes upstream ``num_frames: int``, ``bs = num_samples``, batched
   ``constraint_lst``, and ``progress_bar`` forwarding.

Usage:
    # Option 1: Direct functional call
    from multiprompt_v12 import generate_multiprompt
    out = generate_multiprompt(model, prompts, [120, 120], 100, post_processing=True)

    # Option 2: Reversible instance patch (keeps upstream kimodo files untouched)
    from multiprompt_v12 import patch_kimodo_model
    patch_kimodo_model(model)
    out = model(prompts, [120, 120], 100, multi_prompt=True, post_processing=True)
"""

from __future__ import annotations

import inspect
import types
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from tqdm import tqdm

from kimodo.constraints import EndEffectorConstraintSet, FullBodyConstraintSet
from kimodo.motion_rep.feature_utils import compute_heading_angle, length_to_mask
from kimodo.motion_rep.smooth_root import get_smooth_root_pos
from kimodo.postprocess import post_process_motion
from kimodo.sanitize import sanitize_texts
from kimodo.skeleton import SOMASkeleton30
from kimodo.tools import to_numpy


def _is_batched_constraints(constraint_lst: Optional[list]) -> bool:
    return bool(constraint_lst) and isinstance(constraint_lst[0], list)


def _crop_move_constraints(constraint_lst: list, start: int, end: int) -> list:
    if not constraint_lst:
        return []
    if _is_batched_constraints(constraint_lst):
        return [[c.crop_move(start, end) for c in per_sample] for per_sample in constraint_lst]
    return [c.crop_move(start, end) for c in constraint_lst]


def _has_boundary_constraint(constraint_lst: list, boundary_frame: int) -> bool:
    """Return True if any constraint (flat or per-sample batched) targets ``boundary_frame``."""
    if not constraint_lst:
        return False
    groups = constraint_lst if _is_batched_constraints(constraint_lst) else [constraint_lst]
    for group in groups:
        for constraint in group:
            fi = getattr(constraint, "frame_indices", None)
            if fi is None:
                continue
            if isinstance(fi, torch.Tensor):
                if bool((fi == boundary_frame).any().item()):
                    return True
            else:
                if boundary_frame in fi:
                    return True
    return False


def _refresh_derived_after_pp(model, output: Dict[str, torch.Tensor]) -> None:
    """Keep heading, smooth root, and root-local pose consistent with post-processed FK."""
    posed_joints = output["posed_joints"]
    root_positions = output["root_positions"]

    heading_angle = compute_heading_angle(posed_joints, model.skeleton)
    output["global_root_heading"] = torch.stack(
        [torch.cos(heading_angle), torch.sin(heading_angle)], dim=-1
    )

    if "posed_joints_norootpos" in output and output["posed_joints_norootpos"] is not None:
        output["posed_joints_norootpos"] = posed_joints - root_positions[..., None, :]

    if "smooth_root_pos" in output and output["smooth_root_pos"] is not None:
        if type(model.motion_rep).__name__ == "KimodoMotionRep":
            output["smooth_root_pos"] = get_smooth_root_pos(root_positions).to(
                device=root_positions.device,
                dtype=root_positions.dtype,
            )
        else:
            output["smooth_root_pos"] = root_positions


def _squeeze_batch_dim(output: Dict) -> Dict:
    squeezed = {}
    for k, v in output.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1:
            squeezed[k] = v[0]
        elif isinstance(v, dict):
            squeezed[k] = _squeeze_batch_dim(v)
        else:
            squeezed[k] = v
    return squeezed


def _verify_kimodo_model_contract(model) -> None:
    required = ("_generate", "motion_rep", "skeleton", "device")
    missing = [attr for attr in required if not hasattr(model, attr)]
    if missing:
        raise TypeError(f"Incompatible Kimodo model object; missing required attributes: {missing}")


@torch.no_grad()
def generate_multiprompt(
    model,
    prompts: Sequence[str],
    num_frames: Union[int, Sequence[int]],
    num_denoising_steps: int,
    constraint_lst: Optional[list] = None,
    cfg_weight: Optional[Union[float, Sequence[float]]] = (2.0, 2.0),
    num_samples: Optional[int] = None,
    cfg_type: Optional[str] = None,
    return_numpy: bool = False,
    first_heading_angle: Optional[Union[float, torch.Tensor]] = None,
    # Transition settings
    num_transition_frames: int = 5,
    share_transition: bool = False,
    percentage_transition_override: float = 0.10,
    lookahead_1f: bool = True,
    # Post-processing settings
    post_processing: bool = False,
    root_margin: float = 0.04,
    contact_threshold: float = 0.5,
    update_derived_after_pp: bool = True,
    # Progress bar
    progress_bar=tqdm,
) -> Dict:
    """Generate a stitched multi-prompt motion sequence on a Kimodo-SOMA-RP-v1.2 model.

    Defaults keep ``share_transition=False`` (verified safest for unconstrained pure-text
    multi-prompt) and ``lookahead_1f=True`` (only activates when a non-final segment
    boundary has a constraint frame, so pure-text calls incur zero extra compute).
    For Root2D / sparse-keyframe multi-stage tracks, pass ``share_transition=True``.
    """
    _verify_kimodo_model_contract(model)
    device = model.device

    tosqueeze = False
    if num_samples is None:
        num_samples = 1
        tosqueeze = True
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    bs = num_samples

    texts = sanitize_texts(list(prompts))
    if not texts:
        raise ValueError("prompts must be a non-empty sequence of strings.")

    if isinstance(num_frames, int):
        seg_num_frames = [num_frames for _ in range(len(texts))]
    else:
        seg_num_frames = [int(nf) for nf in num_frames]
    if len(seg_num_frames) != len(texts):
        raise ValueError(
            f"The number of prompts ({len(texts)}) must match len(num_frames) ({len(seg_num_frames)})."
        )
    if any(nf < 1 for nf in seg_num_frames):
        raise ValueError(f"All segment frame counts must be >= 1, got {seg_num_frames}")

    if num_transition_frames < 1:
        raise ValueError(f"num_transition_frames must be at least 1, got {num_transition_frames}")

    constraint_lst = list(constraint_lst) if constraint_lst is not None else []
    if _is_batched_constraints(constraint_lst) and len(constraint_lst) != bs:
        raise ValueError(
            f"Batched constraint_lst length ({len(constraint_lst)}) must match num_samples ({bs})."
        )

    cfg_w = list(cfg_weight) if isinstance(cfg_weight, (tuple, list)) else cfg_weight
    gen_sig = inspect.signature(model._generate)
    gen_extra = {"progress_bar": progress_bar} if "progress_bar" in gen_sig.parameters else {}

    current_frame = 0
    generated_motions: List[torch.Tensor] = []

    for idx, (text, num_frame) in enumerate(zip(texts, seg_num_frames)):
        texts_bs = [text for _ in range(bs)]
        is_first_motion = not generated_motions
        is_last_motion = idx == len(texts) - 1

        seg_end = current_frame + num_frame
        use_la = bool(lookahead_1f) and (not is_last_motion) and _has_boundary_constraint(constraint_lst, seg_end)
        gen_num_frame = num_frame + (1 if use_la else 0)

        lengths = torch.tensor([gen_num_frame for _ in range(bs)], device=device)

        constraint_lst_base = _crop_move_constraints(constraint_lst, current_frame, current_frame + gen_num_frame)
        observed_motion, motion_mask = model.motion_rep.create_conditions_from_constraints_batched(
            constraint_lst_base,
            lengths,
            to_normalize=False,
            device=device,
        )

        if not is_first_motion:
            prev_num_frame = seg_num_frames[idx - 1]
            if share_transition:
                nb_transition_frames = num_transition_frames + int(prev_num_frame * percentage_transition_override)
            else:
                nb_transition_frames = num_transition_frames

            latest_motions = generated_motions.pop()
            if latest_motions.shape[1] < nb_transition_frames:
                raise ValueError(
                    f"Previous segment length ({latest_motions.shape[1]}) < nb_transition_frames ({nb_transition_frames}). "
                    f"Reduce num_transition_frames or percentage_transition_override."
                )
            generated_motions.append(latest_motions[:, :-nb_transition_frames])
            latest_frames = latest_motions[:, -nb_transition_frames:]

            last_output = model.motion_rep.inverse(
                latest_frames,
                is_normalized=False,
                return_numpy=False,
            )
            smooth_root_2d = last_output["smooth_root_pos"][..., [0, 2]]

            # Preserve Kimodo v1.2 transition constraints (global_rot_mats + EndEffector)
            constraint_lst_transition = []
            for batch_id in range(bs):
                new_constraint = FullBodyConstraintSet(
                    model.skeleton,
                    torch.arange(num_transition_frames),
                    last_output["posed_joints"][batch_id, :num_transition_frames],
                    last_output["global_rot_mats"][batch_id, :num_transition_frames],
                    smooth_root_2d[batch_id, :num_transition_frames],
                )
                new_ee_constraint = EndEffectorConstraintSet(
                    model.skeleton,
                    torch.arange(num_transition_frames),
                    last_output["posed_joints"][batch_id, :num_transition_frames],
                    last_output["global_rot_mats"][batch_id, :num_transition_frames],
                    smooth_root_2d[batch_id, :num_transition_frames],
                    joint_names=["LeftHand", "RightHand", "LeftFoot", "RightFoot"],
                )
                constraint_lst_transition.append([new_constraint, new_ee_constraint])

            transition_lengths = torch.tensor([nb_transition_frames for _ in range(bs)], device=device)
            observed_motion_transition, motion_mask_transition = (
                model.motion_rep.create_conditions_from_constraints_batched(
                    constraint_lst_transition,
                    transition_lengths,
                    to_normalize=False,
                    device=device,
                )
            )

            observed_motion = torch.cat([observed_motion_transition, observed_motion], dim=1)
            motion_mask = torch.cat([motion_mask_transition, motion_mask], dim=1)

            last_smooth_root_2d = smooth_root_2d[:, 0]
            observed_motion = model.motion_rep.translate_2d(observed_motion, -last_smooth_root_2d)
            observed_motion = observed_motion * motion_mask

            lengths = lengths + transition_lengths
            seg_first_heading = compute_heading_angle(last_output["posed_joints"], model.skeleton)[:, 0]
        else:
            if first_heading_angle is None:
                seg_first_heading = torch.zeros(bs, device=device, dtype=torch.float32)
            else:
                seg_first_heading = torch.as_tensor(first_heading_angle, device=device, dtype=torch.float32)
                if seg_first_heading.ndim == 0:
                    seg_first_heading = seg_first_heading.repeat(bs)
                elif seg_first_heading.numel() == 1:
                    seg_first_heading = seg_first_heading.reshape(1).repeat(bs)
                elif seg_first_heading.shape[0] != bs:
                    raise ValueError(
                        f"first_heading_angle batch dim ({seg_first_heading.shape[0]}) != num_samples ({bs})."
                    )

        observed_motion = model.motion_rep.normalize(observed_motion)
        max_frames = int(lengths.max().item())
        motion_pad_mask = length_to_mask(lengths)

        motion = model._generate(
            texts_bs,
            max_frames,
            num_denoising_steps=num_denoising_steps,
            pad_mask=motion_pad_mask,
            first_heading_angle=seg_first_heading,
            motion_mask=motion_mask,
            observed_motion=observed_motion,
            cfg_weight=cfg_w,
            cfg_type=cfg_type,
            **gen_extra,
        )
        motion = model.motion_rep.unnormalize(motion)

        if use_la:
            motion = motion[:, :-1]

        if not is_first_motion:
            motion_with_transition = model.motion_rep.translate_2d(motion, last_smooth_root_2d)
            motion = motion_with_transition[:, num_transition_frames:]
            transition_frames = motion_with_transition[:, :num_transition_frames]
            alpha = torch.linspace(1.0, 0.0, num_transition_frames, device=device)[:, None]
            new_transition_frames = (
                latest_frames[:, :num_transition_frames] * alpha + (1.0 - alpha) * transition_frames
            )
            generated_motions.append(new_transition_frames)

        generated_motions.append(motion)
        current_frame += num_frame

    # Stitch full sequence in motion_rep space (B, T_total, D)
    stitched = torch.cat(generated_motions, dim=1)

    # Decode while STILL batched so post_process_motion receives 5D local_rot_mats!
    inv_sig = inspect.signature(model.motion_rep.inverse)
    inv_extra = {"contact_threshold": contact_threshold} if "contact_threshold" in inv_sig.parameters else {}
    output = model.motion_rep.inverse(
        stitched,
        is_normalized=False,
        return_numpy=False,
        **inv_extra,
    )

    if post_processing:
        corrected = post_process_motion(
            output["local_rot_mats"],
            output["root_positions"],
            output["foot_contacts"],
            model.skeleton,
            constraint_lst,
            contact_threshold=contact_threshold,
            root_margin=root_margin,
        )
        output.update(corrected)
        if update_derived_after_pp:
            _refresh_derived_after_pp(model, output)

    # Expand SOMA30 -> SOMA77 while still batched
    if isinstance(model.skeleton, SOMASkeleton30):
        output = model.skeleton.output_to_SOMASkeleton77(output)

    # Squeeze batch dim ONLY AFTER post-processing and skeleton expansion
    if tosqueeze:
        output = _squeeze_batch_dim(output)

    if return_numpy:
        output = to_numpy(output)
    return output


@torch.no_grad()
def generate_single_prompt(
    model,
    prompts: Union[str, Sequence[str]],
    num_frames: Union[int, Sequence[int]],
    num_denoising_steps: int,
    constraint_lst: Optional[list] = None,
    cfg_weight: Optional[Union[float, Sequence[float]]] = (2.0, 2.0),
    num_samples: Optional[int] = None,
    cfg_type: Optional[str] = None,
    return_numpy: bool = False,
    first_heading_angle: Optional[Union[float, torch.Tensor]] = None,
    post_processing: bool = False,
    root_margin: float = 0.04,
    contact_threshold: float = 0.5,
    update_derived_after_pp: bool = True,
    progress_bar=tqdm,
) -> Dict:
    """Single-prompt Kimodo v1.2 generation fixing the upstream ``tosqueeze``-before-PP crash."""
    _verify_kimodo_model_contract(model)
    device = model.device

    tosqueeze = False
    if isinstance(prompts, list) and isinstance(num_frames, list):
        assert len(prompts) == len(num_frames), "The number of prompts should match the number of num_frames."
        num_samples = len(prompts)
    elif isinstance(prompts, list):
        num_samples = len(prompts)
        num_frames = [num_frames for _ in range(num_samples)]
    elif isinstance(num_frames, list):
        num_samples = len(num_frames)
        prompts = [prompts for _ in range(num_samples)]
    else:
        if num_samples is None:
            tosqueeze = True
            num_samples = 1
        prompts = [prompts for _ in range(num_samples)]
        num_frames = [num_frames for _ in range(num_samples)]

    bs = num_samples
    texts = sanitize_texts(prompts)
    lengths = torch.tensor(num_frames, device=device)
    max_frames = int(lengths.max().item())
    motion_pad_mask = length_to_mask(lengths)

    if first_heading_angle is None:
        seg_first_heading = torch.zeros(bs, device=device, dtype=torch.float32)
    else:
        seg_first_heading = torch.as_tensor(first_heading_angle, device=device, dtype=torch.float32)
        if seg_first_heading.ndim == 0:
            seg_first_heading = seg_first_heading.repeat(bs)
        elif seg_first_heading.numel() == 1:
            seg_first_heading = seg_first_heading.reshape(1).repeat(bs)

    constraint_lst = list(constraint_lst) if constraint_lst is not None else []
    observed_motion, motion_mask = None, None
    if constraint_lst:
        observed_motion, motion_mask = model.motion_rep.create_conditions_from_constraints_batched(
            constraint_lst,
            lengths,
            to_normalize=True,
            device=device,
        )

    cfg_w = list(cfg_weight) if isinstance(cfg_weight, (tuple, list)) else cfg_weight
    gen_sig = inspect.signature(model._generate)
    gen_extra = {"progress_bar": progress_bar} if "progress_bar" in gen_sig.parameters else {}

    motion = model._generate(
        texts,
        max_frames,
        num_denoising_steps=num_denoising_steps,
        pad_mask=motion_pad_mask,
        first_heading_angle=seg_first_heading,
        motion_mask=motion_mask,
        observed_motion=observed_motion,
        cfg_weight=cfg_w,
        cfg_type=cfg_type,
        **gen_extra,
    )

    # Keep batched during inverse + post_process_motion + SOMA77 expansion, then squeeze!
    output = model.motion_rep.inverse(motion, is_normalized=True, return_numpy=False)

    if post_processing:
        corrected = post_process_motion(
            output["local_rot_mats"],
            output["root_positions"],
            output["foot_contacts"],
            model.skeleton,
            constraint_lst,
            contact_threshold=contact_threshold,
            root_margin=root_margin,
        )
        output.update(corrected)
        if update_derived_after_pp:
            _refresh_derived_after_pp(model, output)

    if isinstance(model.skeleton, SOMASkeleton30):
        output = model.skeleton.output_to_SOMASkeleton77(output)

    if tosqueeze:
        output = _squeeze_batch_dim(output)

    if return_numpy:
        output = to_numpy(output)
    return output


def output_to_soma30(model, output: Dict) -> Dict:
    """Project a Kimodo SOMA77 output dictionary consistently down to SOMA30 joints & 4 foot contacts.

    Supports both batched ``(B, T, ...)`` and unbatched ``(T, ...)`` outputs, as torch Tensors or numpy arrays.
    """
    if not isinstance(model.skeleton, SOMASkeleton30):
        raise TypeError(f"output_to_soma30 expects a SOMASkeleton30 model, got {type(model.skeleton).__name__}")

    subset = model.skeleton.get_skel_slice(model.output_skeleton)
    out30 = dict(output)
    for key in ("posed_joints", "local_rot_mats", "global_rot_mats"):
        if key in output and output[key] is not None:
            val = output[key]
            # Joint axis is -2 for posed_joints (..., J, 3) and -3 for rot mats (..., J, 3, 3)
            if key == "posed_joints":
                out30[key] = val[..., subset, :]
            else:
                out30[key] = val[..., subset, :, :]

    if "foot_contacts" in output and output["foot_contacts"] is not None:
        fc = output["foot_contacts"]
        if fc.shape[-1] == 6:
            out30["foot_contacts"] = fc[..., [0, 1, 3, 4]]
    return out30


def patch_kimodo_model(
    model,
    default_share_transition: bool = False,
    default_percentage_transition_override: float = 0.10,
    default_lookahead_1f: bool = True,
    default_update_derived_after_pp: bool = True,
):
    """Non-invasively attach the v1.2 multi-prompt & PP fixes to a loaded Kimodo model instance.

    Leaves upstream ``kimodo`` source files completely untouched. Reversible via ``unpatch_kimodo_model``.
    """
    _verify_kimodo_model_contract(model)
    if getattr(model, "_multiprompt_v12_patched", False):
        return model

    model._orig_multiprompt_v12 = model._multiprompt
    model._orig_call_v12 = model.__call__

    def _patched_multiprompt(
        self,
        prompts,
        num_frames,
        num_denoising_steps,
        constraint_lst=None,
        cfg_weight=(2.0, 2.0),
        num_samples=None,
        cfg_type=None,
        return_numpy=False,
        first_heading_angle=None,
        num_transition_frames=5,
        post_processing=False,
        root_margin=0.04,
        progress_bar=tqdm,
        share_transition=default_share_transition,
        percentage_transition_override=default_percentage_transition_override,
        lookahead_1f=default_lookahead_1f,
        contact_threshold=0.5,
        update_derived_after_pp=default_update_derived_after_pp,
    ):
        return generate_multiprompt(
            self,
            prompts=prompts,
            num_frames=num_frames,
            num_denoising_steps=num_denoising_steps,
            constraint_lst=constraint_lst,
            cfg_weight=cfg_weight,
            num_samples=num_samples,
            cfg_type=cfg_type,
            return_numpy=return_numpy,
            first_heading_angle=first_heading_angle,
            num_transition_frames=num_transition_frames,
            share_transition=share_transition,
            percentage_transition_override=percentage_transition_override,
            lookahead_1f=lookahead_1f,
            post_processing=post_processing,
            root_margin=root_margin,
            contact_threshold=contact_threshold,
            update_derived_after_pp=update_derived_after_pp,
            progress_bar=progress_bar,
        )

    def _patched_call(
        self,
        prompts,
        num_frames,
        num_denoising_steps,
        multi_prompt=False,
        constraint_lst=None,
        cfg_weight=(2.0, 2.0),
        num_samples=None,
        cfg_type=None,
        return_numpy=False,
        first_heading_angle=None,
        num_transition_frames=5,
        post_processing=False,
        root_margin=0.04,
        progress_bar=tqdm,
        share_transition=default_share_transition,
        percentage_transition_override=default_percentage_transition_override,
        lookahead_1f=default_lookahead_1f,
        contact_threshold=0.5,
        update_derived_after_pp=default_update_derived_after_pp,
    ):
        if multi_prompt:
            return self._multiprompt(
                prompts=prompts,
                num_frames=num_frames,
                num_denoising_steps=num_denoising_steps,
                constraint_lst=constraint_lst,
                cfg_weight=cfg_weight,
                num_samples=num_samples,
                cfg_type=cfg_type,
                return_numpy=return_numpy,
                first_heading_angle=first_heading_angle,
                num_transition_frames=num_transition_frames,
                post_processing=post_processing,
                root_margin=root_margin,
                progress_bar=progress_bar,
                share_transition=share_transition,
                percentage_transition_override=percentage_transition_override,
                lookahead_1f=lookahead_1f,
                contact_threshold=contact_threshold,
                update_derived_after_pp=update_derived_after_pp,
            )
        return generate_single_prompt(
            self,
            prompts=prompts,
            num_frames=num_frames,
            num_denoising_steps=num_denoising_steps,
            constraint_lst=constraint_lst,
            cfg_weight=cfg_weight,
            num_samples=num_samples,
            cfg_type=cfg_type,
            return_numpy=return_numpy,
            first_heading_angle=first_heading_angle,
            post_processing=post_processing,
            root_margin=root_margin,
            contact_threshold=contact_threshold,
            update_derived_after_pp=update_derived_after_pp,
            progress_bar=progress_bar,
        )

    model._multiprompt = types.MethodType(_patched_multiprompt, model)
    # Note: Python looks up __call__ on the class, so keep __call__ accessible via
    # a dedicated wrapper OR bind .generate; to make model(...) dispatch cleanly on
    # this instance without mutating Kimodo's class globally, create a lightweight
    # per-instance subclass!
    orig_cls = model.__class__
    model._orig_cls_v12 = orig_cls

    class _PatchedKimodoInstance(orig_cls):
        __call__ = _patched_call

    _PatchedKimodoInstance.__name__ = orig_cls.__name__
    model.__class__ = _PatchedKimodoInstance
    model._multiprompt_v12_patched = True
    return model


def unpatch_kimodo_model(model):
    """Restore a model instance previously patched by ``patch_kimodo_model``."""
    if not getattr(model, "_multiprompt_v12_patched", False):
        return model
    model.__class__ = model._orig_cls_v12
    model._multiprompt = model._orig_multiprompt_v12
    delattr(model, "_orig_cls_v12")
    delattr(model, "_orig_multiprompt_v12")
    delattr(model, "_orig_call_v12")
    delattr(model, "_multiprompt_v12_patched")
    return model
