"""End-to-end CPU integration regression tests for merged Footstep-Walk Wave 1+2 (v3).

Covers cross-branch contracts across ``env-sampler``, ``wm-data``, ``policy-train``,
and ``deploy-planner``:
  1. Double ``done=1.0`` fix (``recorder.py`` + ``replay_buffer.py``) across ``k=8`` and ``k=12``,
     plus optional ``contacts`` alignment and ring-seam ``a_exec_prev`` wrap guard.
  2. Merged closed-loop imagination (``rollout.py`` + ``compiled.py`` + ``footstep_sampler.py`` +
     ``world_model.py`` + ``heads.py``): live detached sole reanchoring, zero gradient leak into
     plan targets, finite non-zero landing grads, push OFF vs push ON replanning, and 84-D ``e_step_priv``.
  3. ``StateSpec.integrate`` piecewise ``C^1`` soft velocity clamp.
  4. ``WorldModel.window_loss`` (FK foot loss + contact head), ``WorldModelTrainer.set_lr``
     backbone scaling, and real ``e11c_0220000`` Tier-A warm-start ``xi_scale`` surgery ratio.
  5. Twin Critic + LayerNorm + Polyak EMA + ``smooth_l1`` + ``AdamW`` + ``PolicyTrainer.set_lr``
     custom ``critic_lr`` ratio + ``critic_only=True`` warmup step.
  6. ``FootstepWalkPolicy`` 17-D ONNX export parity via ``supermimic.deploy.export``.
  7. External push toggle defaults (OFF), opt-in ``enable_push=True`` clamp (``<= 0.45 m/s``)
     & ``u=0.72`` cooldown, ``make_env_cfg`` & ``RandomVelocityImpulse`` wiring.
  8. ``scripts/train/train_footstep_walk.sh`` syntax & CLI dry-run defaults (incl. ``--resume``).
  9. ``heading_yaw`` gimbal-lock grad, bout sampler ``V_SWING_MAX`` & 4-step forward cruise,
     ``DS-stop`` L/R symmetry & walking parity, flat ``dp1.z``, and ``loop.py`` AMP-off /
     ``reward_cfg`` / ``--resume`` metadata preservation / term-reason fraction logging.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.config import TrainConfig
from supermimic.data.motion_convert import load_g1_model
from supermimic.data.recorder import ReplayRecorder
from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.deploy import export as deploy_export
from supermimic.envs import SuperMimicEnvCfgArgs, make_default_footstep_walk_reward_cfg, make_env_cfg
from supermimic.envs.footstep_sampler import (
    FOOTSTEP_CMD_DIM,
    FOOTSTEP_PRIV_ERR_DIM,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    V_SWING_MAX,
    FootstepStepTargets,
    apply_world_rel_step,
    build_footstep_goal_tensor,
    fk_sole_centers_and_yaw,
    init_plan_state_from_robot_state,
    rollout_footstep_horizon,
)
from supermimic.envs.mdp.events import FootstepTerminationStats, RandomVelocityImpulse
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.imagination.compiled import ImagStep
from supermimic.imagination.policy_trainer import PolicyTrainer, PolicyTrainerCfg
from supermimic.imagination.rollout import imagine
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import heading_yaw, quat_from_rotvec
from supermimic.policy.nets import (
    Critic,
    CriticCfg,
    FootstepWalkPolicy,
    warmstart_wm_from_mimic_ckpt,
)
from supermimic.training.loop import (
    Trainer,
    _log_footstep_term_reasons,
    _resolve_amp_library,
    _restore_resume_metadata,
)
from supermimic.training.schedule import FootstepCurriculumCfg, footstep_walk_curriculum_at
from supermimic.world_model.heads import AnalyticHeads, ReferenceFrame
from supermimic.world_model.state_spec import StateSpec, StateSpecCfg
from supermimic.world_model.wm_trainer import WMTrainerCfg, WorldModelTrainer
from supermimic.world_model.world_model import WorldModel, WorldModelCfg

REPO_ROOT = Path(__file__).resolve().parents[1]
E11C_CKPT = REPO_ROOT / "downloads/e11c_0220000/ckpt_e11c_0220000.pt"
TRAIN_SH = REPO_ROOT / "scripts/train/train_footstep_walk.sh"


@pytest.fixture(scope="module")
def g1_cpu_bundle():
    fk = G1Kinematics(load_g1_model(), device="cpu")
    q0 = torch.tensor(
        [
            -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
            -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
            0.0, 0.0, 0.0,
            0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
            0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32,
    )
    soft = torch.stack([torch.full((29,), -2.0), torch.full((29,), 2.0)], dim=-1)
    soft[[18, 25], 1] = 1.30
    args = SuperMimicEnvCfgArgs(footstep_walk=True, joint_torque_weight=-0.02, joint_vel_hinge_weight=-0.05)
    rcfg = make_default_footstep_walk_reward_cfg(args)
    heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft, q0, rcfg)
    return fk, q0, soft, rcfg, heads


def _grounded_stand_states(fk: G1Kinematics, q0: torch.Tensor, batch: int) -> torch.Tensor:
    s = torch.zeros(batch, 71, dtype=torch.float32)
    s[:, 2] = 0.757
    s[:, 3] = 1.0
    s[:, 7:36] = q0[None, :]
    p_l, _, p_r, _ = fk_sole_centers_and_yaw(s, fk)
    s[:, 2] -= 0.5 * (p_l[:, 2] + p_r[:, 2])
    return s


def _make_stub_recorder(buf: ReplayBuffer, num_envs: int):
    state_box = {"s": torch.zeros(num_envs, 71), "xi": torch.zeros(num_envs, 41)}
    act_term = SimpleNamespace(
        raw_actions=torch.zeros(num_envs, 29),
        executed_raw=torch.zeros(num_envs, 29),
    )
    env = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        reward_buf=torch.zeros(num_envs),
        reset_buf=torch.zeros(num_envs, dtype=torch.bool),
        reset_terminated=torch.zeros(num_envs, dtype=torch.bool),
        _sm_push_step_mask=torch.zeros(num_envs, dtype=torch.bool),
        _sm_foot_contacts=torch.zeros(num_envs, 2),
        action_manager=SimpleNamespace(action=act_term.raw_actions, get_term=lambda name: act_term),
        command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace()),
    )
    rec = object.__new__(ReplayRecorder)
    rec._env = env
    rec.buffer = buf
    rec.command_name = "motion"
    rec.action_name = "joint_pos"
    rec.enabled = True
    rec.omni_walk = True
    rec.free_walk = False
    rec.footstep_walk = True
    rec._use_vel_ctx = True
    rec.prev_s = torch.zeros(num_envs, 71)
    rec.prev_xi = torch.zeros(num_envs, 41)
    rec.prev_frame = torch.zeros(num_envs, dtype=torch.long)
    rec.prev_clip = torch.zeros(num_envs, dtype=torch.long)
    rec.prev_ema_vel_err = torch.zeros(num_envs, 3)
    rec.prev_cmd_raw = torch.zeros(num_envs, 3)
    rec.prev_c_cmd = torch.zeros(num_envs, 12)
    rec.prev_ref_root_pos = torch.zeros(num_envs, 3)
    rec.prev_ref_root_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(num_envs, 4).clone()
    rec.prev_extra = {}
    rec.prev_contacts = None
    rec.ep_start = torch.ones(num_envs, dtype=torch.bool)
    rec.state_io = SimpleNamespace(read=lambda: state_box["s"].clone(), origins=torch.zeros(num_envs, 3))
    rec.ctx = SimpleNamespace(read=lambda: state_box["xi"].clone())
    rec._read_cmd_frame_clip = lambda ids: (
        torch.zeros(ids.numel(), dtype=torch.long),
        torch.zeros(ids.numel(), dtype=torch.long),
    )
    return rec, env, act_term, state_box


# --------------------------------------------------------------------------- 1. Double done=1.0 fix + contacts + wrap


@pytest.mark.parametrize("k", [8, 12])
def test_recorder_replay_buffer_done_labels_no_double_positive(k: int):
    # Env 0: unpushed fall at step 18; Env 1: pushed fall at step 18; Env 2: timeout at step 18
    E, T = 3, 64
    buf = ReplayBuffer(E, T, 71, 29, 41, device="cpu", omni_walk=True, footstep_walk=True)
    rec, env, act_term, state_box = _make_stub_recorder(buf, E)
    all_ids = torch.arange(E, dtype=torch.long)

    # Encode row timestamp in s[:, 0] and contact labels to verify exact alignment
    state_box["s"][:, 0] = 0.0
    env._sm_foot_contacts[:] = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    rec.record_post_reset(all_ids)

    fall_step = 18
    for step in range(1, fall_step):
        act_term.raw_actions.fill_(float(step))
        act_term.executed_raw.fill_(float(step))
        state_box["s"][:, 0] = float(step)
        env._sm_foot_contacts[:] = torch.tensor([[float(step % 2), float((step + 1) % 2)]] * E)
        env._sm_push_step_mask[:] = False
        env.reset_terminated[:] = False
        rec.record_post_step()

    # Step 18: terminal transition for all 3 envs (env 0 unpushed fall, env 1 pushed fall, env 2 timeout)
    act_term.raw_actions.fill_(float(fall_step))
    act_term.executed_raw.fill_(float(fall_step))
    state_box["s"][:, 0] = float(fall_step)
    env._sm_foot_contacts[:] = torch.tensor([[0.0, 0.0]] * E)
    env._sm_push_step_mask[:] = torch.tensor([False, True, False])
    env.reset_terminated[:] = torch.tensor([True, True, False])
    rec.record_pre_reset(all_ids)

    # Surviving pre-terminal row (index fall_step - 1) MUST carry done == 0.0 for every env!
    assert torch.equal(buf.done[:, fall_step - 1], torch.zeros(E))
    # Terminal row (index fall_step) carries terminated only for env 0 and env 1 (NOT timeout env 2)
    assert buf.done[0, fall_step].item() == 1.0
    assert buf.done[1, fall_step].item() == 1.0
    assert buf.done[2, fall_step].item() == 0.0

    # Check exact FP / TP counts over ALL valid k-step windows per env
    def _valid_window_fp_tp(env_i: int) -> tuple[int, int]:
        fp = 0
        tp = 0
        for t0 in range(T):
            idxs = [(t0 + o) % T for o in range(k + 1)]
            if not all(bool(buf.valid[env_i, j]) for j in idxs):
                continue
            ep0 = int(buf.ep_id[env_i, idxs[0]])
            if any(int(buf.ep_id[env_i, j]) != ep0 for j in idxs):
                continue
            if any(bool(buf.terminal[env_i, j]) for j in idxs[:-1]):
                continue
            if any(bool(buf.pushed[env_i, j]) for j in idxs[:-1]):
                continue
            # Window target labels are done[1:] corresponding to states[1:]
            for j in idxs[1:]:
                d_val = float(buf.done[env_i, j])
                is_term_row = bool(buf.terminal[env_i, j])
                if d_val > 0.5:
                    if is_term_row and env_i in (0, 1):
                        tp += 1
                    else:
                        fp += 1
        return fp, tp

    assert _valid_window_fp_tp(0) == (0, 1), f"unpushed fall k={k}"
    assert _valid_window_fp_tp(1) == (0, 0), f"pushed fall k={k}"
    assert _valid_window_fp_tp(2) == (0, 0), f"timeout k={k}"

    # Verify sample_windows matches contacts alignment and ring-seam a_exec_prev zeroing
    wb = buf.sample_windows(64, k)
    assert wb.contacts is not None and wb.contacts.shape == (k, 64, 2)
    # Any surviving non-terminal target row in sampled windows must have done == 0.0
    non_term_mask = wb.states[1:, :, 0] < float(fall_step) - 0.5
    assert torch.all(wb.done[non_term_mask] == 0.0)

    # Ring-seam wrap guard: overwrite ring with a single long episode so ptr wraps around
    buf_wrap = ReplayBuffer(1, 16, 71, 29, 41, device="cpu", omni_walk=True)
    for t in range(22):
        buf_wrap.add(
            torch.tensor([0]),
            s=torch.full((1, 71), float(t)),
            a=torch.full((1, 29), float(t + 1)),
            a_exec=torch.full((1, 29), float(t + 1)),
            xi=torch.zeros(1, 41),
            r=torch.zeros(1),
            done=torch.zeros(1),
            frame=torch.tensor([t]),
            clip=torch.tensor([0]),
            terminal=torch.tensor([False]),
            ep_start=torch.tensor([t == 0]),
        )
    # Oldest retained row sits at t == ptr[0] (slot 6, value s=6.0); its predecessor slot 5 holds NEWEST s=21.0!
    oldest_slot = int(buf_wrap.ptr[0].item())
    wb_wrap = buf_wrap.sample_windows(512, 4)
    at_seam = wb_wrap.states[0, :, 0] == float(buf_wrap.s[0, oldest_slot, 0].item())
    assert bool(at_seam.any()), "expected at least one sampled window starting at ring seam"
    assert torch.all(wb_wrap.a_exec_prev[at_seam] == 0.0), "ring-seam leaked newest a_exec into oldest window!"


# --------------------------------------------------------------------------- 2. Merged closed-loop imagination


def test_merged_closed_loop_imagination_reanchor_grad_isolation_and_push(g1_cpu_bundle, monkeypatch):
    import supermimic.imagination.compiled as comp_mod

    fk, q0, _, _, heads = g1_cpu_bundle
    torch.manual_seed(101)
    wm = WorldModel(
        WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True, soft_clamp_vel=True)),
        heads,
        "cpu",
    )
    # Un-zero the final residual output layer (WorldModel zero-inits it; keep hidden Kaiming init)
    with torch.no_grad():
        wm.dynamics.mlp.net[-1].weight.normal_(0.0, 0.05)
    policy = FootstepWalkPolicy()
    B = 4
    s0 = _grounded_stand_states(fk, q0, B)
    p_l0, psi_l0, p_r0, psi_r0 = fk_sole_centers_and_yaw(s0, fk)

    # Start right before touchdown (phi=0.98) so step 0 lands and triggers live closed-loop reanchoring!
    p1_far = p_r0 + torch.tensor([[0.30, 0.24, 0.0]]).expand(B, 3)  # intentionally far from live p_l0
    p2_far = p1_far + torch.tensor([[0.20, -0.24, 0.0]]).expand(B, 3)
    plan = init_plan_state_from_robot_state(s0, fk, step_scale=1.0, ds_prob=0.0)
    plan["mode"].fill_(MODE_LEFT_SWING)
    plan["p0_w"] = p_r0.clone()
    plan["psi0_w"] = psi_r0.clone()
    plan["p1_w"] = p1_far.clone()
    plan["psi1_w"] = psi_l0.clone() + 0.12
    plan["p2_w"] = p2_far.clone()
    plan["psi2_w"] = psi_r0.clone()
    plan["phi"].fill_(0.98)
    plan["t1_dur"].fill_(0.40)
    plan["t2_dur"].fill_(0.40)
    plan["stop_flag_1"].fill_(0.0)
    plan["stop_flag_2"].fill_(0.0)

    istep = ImagStep(wm, q0, compile_mode=None, footstep_walk=True, stand_pelvis_z=0.757, imag_reward_min=-0.25)
    s_in = s0.clone().requires_grad_(True)
    a_in = torch.randn(B, 29, requires_grad=True)
    a_prev = torch.zeros(B, 29)
    xi = wm.spec.xi_offset[None].expand(B, -1).clone()
    dt_t = torch.tensor(0.02)
    sc_t = torch.tensor(1.0)
    rp_t = torch.tensor(0.0)

    s_next, r, term_vec, logits, obs_clean, g_next, e_sp, ankle_z, plan_next = istep.step_footstep_closed_loop(
        s_in, a_in, a_prev, a_prev, xi, xi, plan, dt_t, sc_t, rp_t
    )
    assert g_next.shape == (B, 17) and e_sp.shape == (B, 84)
    assert (plan_next["mode"] == MODE_RIGHT_SWING).all()

    # Live sole reanchoring: new p0_w[:, :2] matches DETACHED live imagined left sole, NOT open-loop p1_far!
    p_l_next, _, _, _ = fk_sole_centers_and_yaw(s_next.detach(), fk)
    torch.testing.assert_close(plan_next["p0_w"][:, :2], p_l_next[:, :2], atol=1e-6, rtol=0)
    assert float((plan_next["p0_w"][:, :2] - p1_far[:, :2]).abs().max()) > 0.10

    # Zero gradient leak into any plan target tensor!
    for k, v in plan_next.items():
        assert not v.requires_grad, f"plan_next[{k}] leaked requires_grad=True!"

    # Landing XY & Z/yaw gradients wrt action AND state remain finite and non-zero!
    (g_xy_a, g_xy_s) = torch.autograd.grad(-term_vec[0].sum(), (a_in, s_in), retain_graph=True)
    (g_zy_a, g_zy_s) = torch.autograd.grad(-term_vec[1].sum(), (a_in, s_in), retain_graph=True)
    for g in (g_xy_a, g_xy_s, g_zy_a, g_zy_s):
        assert torch.isfinite(g).all() and float(g.abs().max()) > 1e-6

    # Analytic push lin_vel shift inside step_footstep_closed_loop matches full FK
    push_mask = torch.tensor([True, False, True, False])
    push_delta = torch.zeros(B, 71)
    push_delta[:, 36:38] = torch.tensor([[0.35, -0.25]] * B)
    push_delta[:, 39:42] = torch.tensor([[0.4, -0.3, 0.5]] * B)
    s_np, _, _, _, _, _, e_sp_p, _, plan_np = istep.step_footstep_closed_loop(
        s0.clone(), a_in.detach(), a_prev, a_prev, xi, xi, plan, dt_t, sc_t, rp_t,
        push_mask=push_mask, push_delta=push_delta,
    )
    st_np = comp_mod.footstep_plan_to_targets(plan_np)
    e_sp_ref = heads.footstep_error_features(
        s_np, st_np, stand_pelvis_z=0.757, prev_action=a_in.detach(), prev_prev_action=a_prev, roughness_amp=xi[:, 5]
    )
    torch.testing.assert_close(e_sp_p, e_sp_ref, atol=1e-5, rtol=0)

    # Full imagine(): compare enable_push OFF vs ON replan invocation count + exact (1 + H) FK calls
    buf = ReplayBuffer(B, 24, 71, 29, 41, device="cpu", footstep_walk=True)
    for t in range(18):
        buf.add(
            torch.arange(B), s=s0, a=torch.zeros(B, 29), a_exec=torch.zeros(B, 29),
            xi=xi, r=torch.zeros(B), done=torch.zeros(B), frame=torch.full((B,), t, dtype=torch.long),
            clip=torch.zeros(B, dtype=torch.long), terminal=torch.zeros(B, dtype=torch.bool),
            ep_start=torch.full((B,), t == 0, dtype=torch.bool),
            ref_root_pos=torch.tensor([[0.0, 0.0, 0.757]]).expand(B, 3),
            ref_root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(B, 4),
            extra_state=plan,
        )
    start = buf.sample_starts(B, 15)

    replan_hits = 0
    orig_replan = comp_mod.replan_footstep_plan_on_push

    def _cnt_replan(*args, **kwargs):
        nonlocal replan_hits
        replan_hits += 1
        return orig_replan(*args, **kwargs)

    fk_hits = 0
    orig_fk = G1Kinematics.__call__

    def _cnt_fk(self_fk, *args, **kwargs):
        nonlocal fk_hits
        fk_hits += 1
        return orig_fk(self_fk, *args, **kwargs)

    monkeypatch.setattr(comp_mod, "replan_footstep_plan_on_push", _cnt_replan)
    monkeypatch.setattr(G1Kinematics, "__call__", _cnt_fk)

    H = 8
    ro_off = imagine(
        wm, policy, None, start, horizon=H, obs_noise=False, footstep_walk=True,
        default_joint_pos=q0, imag_push_prob=0.0, push_scale=0.0,
    )
    assert replan_hits == 0 and fk_hits == 1 + H
    assert ro_off.e_root.shape == (H + 1, B, 84) and ro_off.goals.shape == (H + 1, B, 17)

    fk_hits = 0
    ro_on = imagine(
        wm, policy, None, start, horizon=H, obs_noise=False, footstep_walk=True,
        default_joint_pos=q0, imag_push_prob=1.0, push_scale=0.85, push_dv_xy_max=0.45,
    )
    assert replan_hits > 0 and fk_hits == 1 + H
    assert ro_on.e_root.shape == (H + 1, B, 84) and torch.isfinite(ro_on.e_root).all()


# --------------------------------------------------------------------------- 3. StateSpec.integrate soft clamp


def test_state_spec_integrate_soft_vel_clamp_identity_and_saturation():
    spec_off = StateSpec(StateSpecCfg(omni_walk=True, soft_clamp_vel=False), device="cpu")
    spec_on = StateSpec(StateSpecCfg(omni_walk=True, soft_clamp_vel=True), device="cpu")

    torch.manual_seed(17)
    s = torch.zeros(8, 71)
    s[:, 2] = 0.757
    s[:, 3] = 1.0
    # Velocities well inside knees (8, 20, 30)
    s[:, 36:39] = (torch.rand(8, 3) * 2 - 1) * 7.5
    s[:, 39:42] = (torch.rand(8, 3) * 2 - 1) * 19.0
    s[:, 42:71] = (torch.rand(8, 29) * 2 - 1) * 29.0
    delta_zero = torch.zeros(8, 70)

    out_off = spec_off.integrate(s, delta_zero)
    out_on = spec_on.integrate(s, delta_zero)
    assert torch.equal(out_on, out_off), "soft clamp must be bit-exact identity inside knees!"

    # Extreme 1e4 impulses saturate smoothly to +-(knee + margin) = (12, 30, 45) with finite gradients
    delta_huge = torch.zeros(2, 70, requires_grad=True)
    signs = torch.tensor([[1.0], [-1.0]])
    d_in = delta_huge + signs * 1.0e4
    s2 = torch.zeros(2, 71)
    s2[:, 2] = 0.757
    s2[:, 3] = 1.0
    out_sat = spec_on.integrate(s2, d_in)
    assert torch.isfinite(out_sat).all()
    torch.testing.assert_close(out_sat[:, 36:39].abs(), torch.full((2, 3), 12.0), atol=1e-4, rtol=0)
    torch.testing.assert_close(out_sat[:, 39:42].abs(), torch.full((2, 3), 30.0), atol=1e-4, rtol=0)
    torch.testing.assert_close(out_sat[:, 42:71].abs(), torch.full((2, 29), 45.0), atol=1e-4, rtol=0)
    (g_d,) = torch.autograd.grad(out_sat.sum(), delta_huge)
    assert torch.isfinite(g_d).all()

    # Keyword override clamp_vel=False/True works regardless of cfg flag
    assert float(spec_on.integrate(s2, d_in.detach(), clamp_vel=False)[:, 36:39].abs().max()) > 100.0
    assert float(spec_off.integrate(s2, d_in.detach(), clamp_vel=True)[:, 36:39].abs().max()) <= 12.0 + 1e-5


# --------------------------------------------------------------------------- 4. WM window_loss, diff LR & e11c warmstart


def test_wm_window_loss_diff_lr_and_real_e11c_tier_a_warmstart(g1_cpu_bundle):
    fk, q0, _, _, heads = g1_cpu_bundle
    torch.manual_seed(23)

    wcfg = WorldModelCfg(
        omni_walk=True,
        state_spec=StateSpecCfg(omni_walk=True, soft_clamp_vel=True),
        fk_foot_loss_weight=2.0,
        use_contact_head=True,
        contact_loss_weight=0.5,
    )
    wm = WorldModel(wcfg, heads, "cpu")
    assert wm.contact_head is not None
    contact_before = {k: v.detach().clone() for k, v in wm.contact_head.state_dict().items()}

    if not E11C_CKPT.exists():
        pytest.skip(f"real e11c checkpoint not found at {E11C_CKPT}")
    ck = torch.load(E11C_CKPT, map_location="cpu", weights_only=False)
    ws_info = warmstart_wm_from_mimic_ckpt(wm, ck)
    assert ws_info["wm_layers"] == len(ck["wm"])

    # Exact xi_scale surgery ratio 0.5 * (0.50 / 0.45) on columns 129 & 130
    w_old = ck["wm"]["dynamics.mlp.net.0.weight"]
    w_new = wm.dynamics.mlp.net[0].weight.detach()
    expected_col = (0.5 * (0.50 / 0.45)) * w_old[:, 100]
    torch.testing.assert_close(w_new[:, 129], expected_col, atol=1e-6, rtol=0)
    torch.testing.assert_close(w_new[:, 130], expected_col, atol=1e-6, rtol=0)
    assert torch.all(w_new[:, 100:129] == 0.0)

    # contact_head must remain strictly untouched by warm-start
    for k, v0 in contact_before.items():
        assert torch.equal(wm.contact_head.state_dict()[k], v0), f"contact_head.{k} mutated!"

    # Physical friction parity vs source 133-D WM across mu in [0.20, 1.35]
    wm_133 = WorldModel(WorldModelCfg(omni_walk=False, state_spec=StateSpecCfg(omni_walk=False)), heads, "cpu")
    wm_133.load_state_dict(ck["wm"])
    wm_133.eval()
    wm.eval()
    B = 8
    s_chk = _grounded_stand_states(fk, q0, B)
    a_chk = torch.randn(B, 29) * 0.1
    mu = torch.linspace(0.20, 1.35, B).unsqueeze(-1)
    bias = torch.randn(B, 29) * 0.004
    com = torch.randn(B, 3) * 0.01
    xi_33 = torch.cat([mu, bias, com], dim=-1)
    xi_41 = wm.spec.xi_offset[None].expand(B, -1).clone()
    xi_41[:, 0:1] = mu
    xi_41[:, 1:2] = mu
    xi_41[:, 8:37] = bias
    xi_41[:, 37:40] = com
    with torch.no_grad():
        diff = (wm_133.step(s_chk, a_chk, xi_33) - wm.step(s_chk, a_chk, xi_41, prev_action=a_chk, clamp_vel=False)).abs().max()
    assert float(diff) < 1e-5, f"e11c physical friction parity diff={float(diff)}"

    # WorldModel.window_loss with FK foot loss + contact head (both heuristic & explicit contacts)
    wm.train()
    k = 3
    states = s_chk[None].expand(k + 1, B, 71).clone()
    states[1:] += torch.randn(k, B, 71) * 0.002
    a_exec = torch.randn(k, B, 29) * 0.05
    xi_seq = xi_41[None].expand(k, B, 41).clone()
    done = torch.zeros(k, B)
    refs = [
        ReferenceFrame(None, None, None, None, torch.tensor([[0.0, 0.0, 0.757]]).expand(B, 3), torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(B, 4))
        for _ in range(k)
    ]
    contacts_gt = torch.randint(0, 2, (k, B, 2), dtype=torch.float32)
    loss, metrics = wm.window_loss(states, a_exec, xi_seq, done, refs, a_exec_prev=torch.zeros(B, 29), contacts=contacts_gt)
    assert torch.isfinite(loss)
    for key in ("fk_foot_loss", "fk_foot_pos_err_m", "contact_bce", "contact_acc"):
        assert key in metrics and torch.isfinite(metrics[key])
    wm.zero_grad(set_to_none=True)
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0 for p in wm.dynamics.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0 for p in wm.contact_head.parameters())

    # Heuristic contact target path (contacts=None)
    loss_h, _ = wm.window_loss(states, a_exec, xi_seq, done, refs, contacts=None)
    assert torch.isfinite(loss_h)

    # WorldModelTrainer AdamW + differential backbone_scale LR
    wmt = WorldModelTrainer(wm, lib=None, cfg=WMTrainerCfg(lr=2e-4, weight_decay=1e-4, compile=None))
    assert isinstance(wmt.opt, torch.optim.AdamW)
    wmt.set_lr(2e-4, backbone_scale=0.25)
    lrs = {g["name"]: g["lr"] for g in wmt.opt.param_groups}
    assert lrs["backbone"] == pytest.approx(5e-5, rel=1e-12)
    assert lrs["heads"] == pytest.approx(2e-4, rel=1e-12)


# --------------------------------------------------------------------------- 5. Twin Critic, EMA, smooth_l1, critic_only


def test_twin_critic_layernorm_ema_adamw_lr_ratio_and_critic_only(g1_cpu_bundle):
    fk, q0, _, _, heads = g1_cpu_bundle
    torch.manual_seed(31)

    ccfg = CriticCfg(footstep_walk=True)
    assert ccfg.hidden == (1024, 512, 256)
    assert ccfg.err_dim == 84 and ccfg.twin is True and ccfg.use_layernorm is True and ccfg.ema_tau == pytest.approx(0.01)
    assert CriticCfg(footstep_walk=True, twin=False).twin is False

    policy = FootstepWalkPolicy()
    critic = Critic(ccfg, pcfg=policy.cfg)
    assert critic.mlp2 is not None
    assert any(isinstance(m, torch.nn.LayerNorm) for m in critic.mlp.modules())
    assert any(isinstance(m, torch.nn.LayerNorm) for m in critic.mlp2.modules())

    feat = torch.randn(6, 71)
    goal = torch.randn(6, 17)
    xi_n = torch.randn(6, 41)
    err = torch.randn(6, 84)
    v1, v2 = critic.forward_both(feat, goal, xi_n, err)
    torch.testing.assert_close(critic(feat, goal, xi_n, err), torch.minimum(v1, v2), atol=0, rtol=0)

    wm = WorldModel(WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True)), heads, "cpu")
    pt_cfg = PolicyTrainerCfg(
        footstep_walk=True,
        horizon=4,
        batch_size=4,
        lr=2e-4,
        critic_lr=6e-4,
        critic_loss_type="smooth_l1",
        critic_smooth_l1_beta=1.0,
        weight_decay=5e-4,
        critic_epochs=2,
        critic_minibatches=1,
        compile=None,
    )
    pt = PolicyTrainer(wm, policy, critic, lib=None, cfg=pt_cfg, default_joint_pos=q0)
    assert isinstance(pt.opt, torch.optim.AdamW) and isinstance(pt.critic_opt, torch.optim.AdamW)
    # 1-D biases/LayerNorm weights get weight_decay=0.0; >=2-D weights get 5e-4
    for opt in (pt.opt, pt.critic_opt):
        wds = [float(g["weight_decay"]) for g in opt.param_groups]
        assert any(math.isclose(w, 0.0, abs_tol=1e-12) for w in wds)
        assert any(math.isclose(w, 5e-4, rel_tol=1e-9) for w in wds)
        for g in opt.param_groups:
            if g["weight_decay"] == 0.0:
                assert all(p.ndim < 2 for p in g["params"])
            else:
                assert all(p.ndim >= 2 for p in g["params"])

    # set_lr preserves custom critic_lr / lr == 3.0 ratio
    pt.set_lr(1e-4)
    assert all(g["lr"] == pytest.approx(1e-4, rel=1e-12) for g in pt.opt.param_groups)
    assert all(g["lr"] == pytest.approx(3e-4, rel=1e-12) for g in pt.critic_opt.param_groups)
    pt.set_lr(2e-4)

    # Tiny replay buffer
    E = 4
    buf = ReplayBuffer(E, 24, 71, 29, 41, device="cpu", footstep_walk=True)
    s0 = _grounded_stand_states(fk, q0, E)
    plan = init_plan_state_from_robot_state(s0, fk, step_scale=0.8, ds_prob=0.25)
    xi = wm.spec.xi_offset[None].expand(E, -1).clone()
    for t in range(18):
        buf.add(
            torch.arange(E), s=s0, a=torch.zeros(E, 29), a_exec=torch.zeros(E, 29),
            xi=xi, r=torch.zeros(E), done=torch.zeros(E), frame=torch.full((E,), t, dtype=torch.long),
            clip=torch.zeros(E, dtype=torch.long), terminal=torch.zeros(E, dtype=torch.bool),
            ep_start=torch.full((E,), t == 0, dtype=torch.bool),
            ref_root_pos=torch.tensor([[0.0, 0.0, 0.757]]).expand(E, 3),
            ref_root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(E, 4),
            extra_state=plan,
        )

    assert pt.target_critic is not None
    pol_before = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    crit_before = {k: v.detach().clone() for k, v in critic.state_dict().items()}
    tgt_before = {k: v.detach().clone() for k, v in pt.target_critic.state_dict().items()}

    m_warm = pt.update(buf, critic_only=True)
    assert all(math.isfinite(v) for v in m_warm.values()), m_warm
    for k in ("critic_v1_mean", "critic_v2_mean", "critic_twin_gap"):
        assert k in m_warm
    # Policy untouched during critic_only warmup!
    for k, v0 in pol_before.items():
        assert torch.equal(policy.state_dict()[k], v0), f"policy.{k} mutated during critic_only=True!"
    # Critic moved AND Polyak EMA target_critic moved smoothly toward critic
    c_delta = max(float((critic.state_dict()[k] - crit_before[k]).abs().max()) for k in crit_before)
    t_delta = max(float((pt.target_critic.state_dict()[k] - tgt_before[k]).abs().max()) for k in tgt_before)
    assert c_delta > 1e-6 and 0.0 < t_delta < c_delta


# --------------------------------------------------------------------------- 6. 17-D ONNX export parity


def test_footstep_policy_17d_onnx_export_parity(tmp_path: Path):
    import onnx
    from onnx.reference import ReferenceEvaluator

    torch.manual_seed(41)
    tcfg = TrainConfig(footstep_walk=True)
    pol = FootstepWalkPolicy().eval()
    ckpt_path = tmp_path / "fs_v3_test.pt"
    torch.save({"iteration": 1, "policy": pol.state_dict(), "config": dataclasses.asdict(tcfg)}, ckpt_path)

    out_root = tmp_path / "artifacts"
    deploy_export.config(ckpts=(str(ckpt_path),), device="cpu", out_root=out_root, deploy_table=None)
    deploy_export.onnx(ckpts=(str(ckpt_path),), out_root=out_root, deploy_table=None, allow_reference_fallback=True)
    tag = deploy_export.ckpt_tag(str(ckpt_path))
    bundle_dir = out_root / tag

    dcfg = json.loads((bundle_dir / "deploy_config.json").read_text())
    assert dcfg["footstep_walk"] is True
    assert dcfg["goal_dim"] == FOOTSTEP_CMD_DIM == 17

    onnx_path = bundle_dir / "policy.onnx"
    model = onnx.load(str(onnx_path))
    inp_names = [i.name for i in model.graph.input]
    inp_dims = [i.type.tensor_type.shape.dim[-1].dim_value for i in model.graph.input]
    assert 17 in inp_dims and 1395 in inp_dims, (inp_names, inp_dims)

    obs_np = np.random.default_rng(0).standard_normal((8, 1395)).astype(np.float32)
    goal_np = np.random.default_rng(1).standard_normal((8, 17)).astype(np.float32)
    with torch.no_grad():
        ref_act = pol(torch.from_numpy(obs_np), torch.from_numpy(goal_np)).numpy()

    ev = ReferenceEvaluator(model)
    feed = {inp_names[0]: obs_np, inp_names[1]: goal_np} if inp_dims[0] == 1395 else {inp_names[0]: goal_np, inp_names[1]: obs_np}
    ort_act = np.asarray(ev.run(None, feed)[0], dtype=np.float32)
    assert ort_act.shape == (8, 29)
    assert float(np.max(np.abs(ort_act - ref_act))) < 1e-5


# --------------------------------------------------------------------------- 7. External push toggle


def test_external_push_toggle_defaults_and_opt_in_cooldown():
    cfg_off = TrainConfig(footstep_walk=True)
    assert cfg_off.footstep_curriculum.enable_push is False
    assert cfg_off.env.free_push_enabled is False
    assert cfg_off.policy_trainer.push_dv_xy_max == 0.0
    for it in range(0, 60_001, 2_000):
        s = footstep_walk_curriculum_at(it, 60_000, cfg_off.footstep_curriculum)
        assert s.push_scale == 0.0 and s.imag_push_prob == 0.0

    cfg_on = TrainConfig(footstep_walk=True, footstep_curriculum=FootstepCurriculumCfg(enable_push=True))
    assert cfg_on.env.free_push_enabled is True
    assert cfg_on.env.free_push_dv_xy <= 0.45 + 1e-9
    assert cfg_on.policy_trainer.push_dv_xy_max <= 0.45 + 1e-9
    # Ramp completes at u=0.72 and stays strictly constant across [0.72, 1.0]
    it_72 = int(round(0.72 * 60_000))
    s72 = footstep_walk_curriculum_at(it_72, 60_000, cfg_on.footstep_curriculum)
    assert s72.push_scale == pytest.approx(cfg_on.footstep_curriculum.push_scale_end)
    assert s72.imag_push_prob == pytest.approx(cfg_on.footstep_curriculum.imag_push_prob_end)
    for it in (it_72, 48_000, 54_000, 60_000):
        sc = footstep_walk_curriculum_at(it, 60_000, cfg_on.footstep_curriculum)
        assert sc.push_scale == pytest.approx(s72.push_scale)
        assert sc.imag_push_prob == pytest.approx(s72.imag_push_prob)
        assert sc.retarget_prob == pytest.approx(s72.retarget_prob)
        assert sc.mu_range == pytest.approx(s72.mu_range)

    # make_env_cfg wires/omits random_velocity_impulse and clamps dv_xy <= 0.45
    ecfg_off = make_env_cfg(SuperMimicEnvCfgArgs(footstep_walk=True, free_push_enabled=False))
    assert "random_velocity_impulse" not in ecfg_off.events
    ecfg_on = make_env_cfg(SuperMimicEnvCfgArgs(footstep_walk=True, free_push_enabled=True, free_push_dv_xy=1.2))
    assert "random_velocity_impulse" in ecfg_on.events
    p = ecfg_on.events["random_velocity_impulse"].params
    assert p["dv_xy_max"] <= 0.45 + 1e-9 and p["dv_xy_clamp"] == pytest.approx(0.45) and p["replan_on_push"] is True

    # RandomVelocityImpulse unit behavior: clamps mag <= 0.45 and calls cmd.replan_on_push
    n = 16
    written_vel = []
    replan_calls = []
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_vel_w=torch.zeros(n, 6),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4).clone(),
        ),
        write_root_link_velocity_to_sim=lambda v, env_ids=None: written_vel.append((v.clone(), env_ids.clone())),
    )
    cmd = SimpleNamespace(replan_on_push=lambda ids, root_lin_vel_w=None: replan_calls.append(ids.clone()))
    fake_env = SimpleNamespace(
        num_envs=n,
        device=torch.device("cpu"),
        scene={"robot": robot},
        command_manager=SimpleNamespace(active_terms=("motion",), get_term=lambda name: cmd),
    )
    ev = RandomVelocityImpulse(
        SimpleNamespace(
            params={
                "interval_steps": (1, 1),
                "dv_xy_max": 1.2,
                "dv_xy_clamp": 0.45,
                "push_scale": 1.0,
                "enabled": False,
                "command_name": "motion",
                "replan_on_push": True,
            }
        ),
        fake_env,  # type: ignore[arg-type]
    )
    ev(fake_env)  # disabled -> zero impulses
    assert len(written_vel) == 0 and not bool(ev.push_step_mask.any())
    ev.set_enabled(True)
    ev.steps_until_push.fill_(1)
    ev(fake_env)
    assert len(written_vel) == 1 and len(replan_calls) == 1
    assert float(written_vel[0][0][:, :2].norm(dim=-1).max()) <= 0.45 + 1e-6


# --------------------------------------------------------------------------- 8. train_footstep_walk.sh defaults


def test_train_footstep_walk_sh_syntax_and_dry_run_defaults(tmp_path: Path):
    res_chk = subprocess.run(["bash", "-n", str(TRAIN_SH)], capture_output=True, text=True, check=False)
    assert res_chk.returncode == 0, res_chk.stderr

    # Shim `uv` so we can execute the real launcher argument builder without GPU or launching torchrun
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    uv_shim = shim_dir / "uv"
    uv_shim.write_text(
        "#!/bin/bash\n"
        "if [ \"$1\" = \"run\" ] && [ \"$2\" = \"python\" ] && [ \"$3\" = \"-c\" ]; then exit 0; fi\n"
        "printf '%s\\n' \"$@\"\n"
    )
    uv_shim.chmod(uv_shim.stat().st_mode | stat.S_IEXEC)

    def _run_sh(extra_env: dict[str, str]) -> list[str]:
        env = {k: v for k, v in os.environ.items() if k not in ("RESUME_CKPT", "PHASE1_END", "ENABLE_PUSH", "AMP_LIBRARY", "WARMSTART_FREE_CKPT", "WARMSTART_WM_CKPT", "RUN_NAME", "NPROC")}
        env["PATH"] = f"{shim_dir}:{env.get('PATH', '')}"
        env.update(extra_env)
        r = subprocess.run(["bash", str(TRAIN_SH)], env=env, capture_output=True, text=True, check=True)
        return [line for line in r.stdout.splitlines() if line]

    # Default v3 launch
    toks = _run_sh({})
    assert "--footstep-walk" in toks
    assert toks[toks.index("--run-name") + 1] == "footstep_walk_v3_2gpu"
    assert toks[toks.index("--amp.amp-library") + 1] == "None"
    assert "--footstep-curriculum.no-enable-push" in toks
    assert "--warmstart-free-ckpt" not in toks
    if E11C_CKPT.exists():
        assert toks[toks.index("--warmstart-wm-ckpt") + 1] == "downloads/e11c_0220000/ckpt_e11c_0220000.pt"

    # ENABLE_PUSH=1 opt-in
    toks_push = _run_sh({"ENABLE_PUSH": "1"})
    assert "--footstep-curriculum.enable-push" in toks_push
    assert "--footstep-curriculum.no-enable-push" not in toks_push

    # RESUME_CKPT must NOT inject stale phase1-end or enable-push unless explicitly supplied
    toks_res = _run_sh({"RESUME_CKPT": "logs/footstep_walk_v3_2gpu/ckpt_latest.pt"})
    assert toks_res[toks_res.index("--resume") + 1] == "logs/footstep_walk_v3_2gpu/ckpt_latest.pt"
    assert "--footstep-curriculum.phase1-end" not in toks_res
    assert "--footstep-curriculum.no-enable-push" not in toks_res
    assert "--footstep-curriculum.enable-push" not in toks_res


# --------------------------------------------------------------------------- 9. Heading yaw, bouts, DS-stop, dz1 & loop


def test_heading_yaw_gimbal_grad_bouts_ds_symmetry_dz1_and_loop_helpers(g1_cpu_bundle, tmp_path: Path):
    fk, q0, _, _, heads = g1_cpu_bundle
    torch.manual_seed(73)

    # 9a. heading_yaw finite bounded grad at pitch == +-pi/2
    for sign in (1.0, -1.0):
        rv = torch.tensor([[0.0, sign * 0.5 * math.pi, 0.0]], dtype=torch.float32, requires_grad=True)
        q_gimbal = quat_from_rotvec(rv)
        yaw = heading_yaw(q_gimbal)
        (g_rv,) = torch.autograd.grad(yaw.sum(), rv)
        assert torch.isfinite(yaw).all() and torch.isfinite(g_rv).all()
        assert float(g_rv.abs().max()) < 1.0e4, f"gimbal grad exploded: {float(g_rv.abs().max())}"

    # 9b. Bout sampler: ||p2 - p0|| / T_2 <= V_SWING_MAX & sustained 4-step forward cruise rate
    n_env = 256
    s_b = _grounded_stand_states(fk, q0, n_env)
    plan_b = init_plan_state_from_robot_state(s_b, fk, step_scale=1.0, ds_prob=0.0)
    ht = rollout_footstep_horizon(s_b, plan_b, horizon=90, dt=0.02, fk=fk, step_scale=1.0, retarget_prob=0.0)
    sw_mask = (ht.mode != MODE_DS_STOP) & (ht.stop_flag_2 < 0.5)
    if ht.stop_flag_1 is not None:
        sw_mask = sw_mask & (ht.stop_flag_1 < 0.5)
    v_sw = torch.norm(ht.p2_w[..., :2] - ht.p0_w[..., :2], dim=-1) / ht.t2_dur.clamp(min=0.1)
    assert float(v_sw[sw_mask].max()) <= V_SWING_MAX + 1e-4

    # Track consecutive forward steps (dx1 > 0.12 m in stance heading frame) per env
    dx_consec = torch.zeros(n_env, dtype=torch.long)
    max_consec = torch.zeros(n_env, dtype=torch.long)
    for t in range(1, ht.mode.shape[0]):
        switched = (ht.mode[t] != ht.mode[t - 1]) & (ht.mode[t] != MODE_DS_STOP)
        d = ht.p1_w[t, :, :2] - ht.p0_w[t, :, :2]
        c0, s0 = torch.cos(ht.psi0_w[t]), torch.sin(ht.psi0_w[t])
        dx1 = c0 * d[:, 0] + s0 * d[:, 1]
        is_fwd = switched & (dx1 > 0.12)
        dx_consec = torch.where(switched, torch.where(is_fwd, dx_consec + 1, torch.zeros_like(dx_consec)), dx_consec)
        max_consec = torch.maximum(max_consec, dx_consec)
    # 90 ticks = 1.8 s (~4-5 steps); legacy i.i.d. 4-step fwd probability was ~0.18%
    assert float((max_consec >= 3).float().mean()) > 0.08

    # 9c. DS-stop strict L/R symmetry & scaled parity vs walking average (~1.0x)
    s_sym = _grounded_stand_states(fk, q0, 2)
    p_l, psi_l, p_r, psi_r = fk_sole_centers_and_yaw(s_sym, fk)
    a_zero = torch.zeros(2, 29)
    # Row 0: perturb Left foot target by (+0.08, +0.03, +0.01), yaw +0.15
    # Row 1: mirror-perturb Right foot target by (+0.08, -0.03, +0.01), yaw -0.15
    p0_ds = p_l.clone()
    p1_ds = p_r.clone()
    psi0_ds = psi_l.clone()
    psi1_ds = psi_r.clone()
    p0_ds[0] += torch.tensor([0.08, 0.03, 0.01])
    psi0_ds[0] += 0.15
    p1_ds[1] += torch.tensor([0.08, -0.03, 0.01])
    psi1_ds[1] -= 0.15
    r_ds = heads.footstep_walk_reward(
        s_sym, a_zero, a_zero,
        mode=torch.full((2,), MODE_DS_STOP, dtype=torch.long),
        p0_w=p0_ds, psi0_w=psi0_ds, p1_w=p1_ds, psi1_w=psi1_ds,
        phi=torch.ones(2), p2_w=p_l, stop_flag_2=torch.ones(2), t2_dur=torch.full((2,), 0.42),
    )
    for key in ("footstep_landing_xy", "footstep_landing_z_yaw", "footstep_ds_stand", "total"):
        torch.testing.assert_close(r_ds[key][0], r_ds[key][1], atol=1e-5, rtol=0)

    # DS-stop vs mean-over-phase walking landing reward parity (~1.0x instead of 2.1x-3.4x)
    s_one = _grounded_stand_states(fk, q0, 1)
    pl1, psil1, pr1, psir1 = fk_sole_centers_and_yaw(s_one, fk)
    r_ds_exact = heads.footstep_walk_reward(
        s_one, torch.zeros(1, 29), torch.zeros(1, 29),
        mode=torch.tensor([MODE_DS_STOP]), p0_w=pl1, psi0_w=psil1, p1_w=pr1, psi1_w=psir1,
        phi=torch.ones(1), p2_w=pl1, stop_flag_2=torch.ones(1), t2_dur=torch.tensor([0.42]),
    )
    phis = torch.linspace(0.0, 1.0, 21)
    walk_land = 0.0
    for ph in phis:
        rw = heads.footstep_walk_reward(
            s_one, torch.zeros(1, 29), torch.zeros(1, 29),
            mode=torch.tensor([MODE_LEFT_SWING]), p0_w=pr1, psi0_w=psir1, p1_w=pl1, psi1_w=psil1,
            phi=ph.view(1), p2_w=pr1, stop_flag_2=torch.zeros(1), t2_dur=torch.tensor([0.42]),
        )
        walk_land += float((rw["footstep_landing_xy"] + rw["footstep_landing_z_yaw"]).item())
    walk_land /= len(phis)
    ds_land = float((r_ds_exact["footstep_landing_xy"] + r_ds_exact["footstep_landing_z_yaw"]).item())
    ratio = ds_land / max(walk_land, 1e-6)
    assert 0.65 <= ratio <= 1.35, f"DS-stop/walking landing ratio out of parity: {ratio:.3f} (ds={ds_land}, walk={walk_land})"

    # 9d. Flat dp1.z = p1_w.z - p0_w.z (no live -p_st.z height leakage when use_target_dz=True)
    s_hi = s_one.clone()
    s_hi[:, 2] += 0.035  # lift live stance sole by 3.5 cm
    p1_elev, psi1_elev = apply_world_rel_step(pr1, psir1, torch.tensor([0.22]), torch.tensor([0.24]), torch.tensor([0.05]), torch.zeros(1))
    st_z = FootstepStepTargets(
        mode=torch.tensor([MODE_LEFT_SWING]), p0_w=pr1, psi0_w=psir1, p1_w=p1_elev, psi1_w=psi1_elev,
        phi=torch.tensor([0.4]), t_rem=torch.tensor([0.25]), p2_w=pr1, psi2_w=psir1,
        stop_flag_2=torch.zeros(1), t2_dur=torch.tensor([0.42]),
    )
    g_lo = build_footstep_goal_tensor(s_one, st_z, fk)  # default use_target_dz=True
    g_hi = build_footstep_goal_tensor(s_hi, st_z, fk)
    assert g_lo[0, 5].item() == pytest.approx(0.05, abs=1e-6)
    assert g_hi[0, 5].item() == pytest.approx(0.05, abs=1e-6)
    g_hi_legacy = build_footstep_goal_tensor(s_hi, st_z, fk, use_target_dz=False)
    assert g_hi_legacy[0, 5].item() == pytest.approx(0.015, abs=1e-5)

    # 9e. loop.py AMP disable, reward_cfg checkpoint saving, --resume metadata preservation & term fractions
    for raw_amp in (None, "", "   ", "none", "None", "NONE"):
        assert _resolve_amp_library(raw_amp) is None
    assert _resolve_amp_library("data/amp.pt") == Path("data/amp.pt")

    cfg_res = TrainConfig(footstep_walk=True)
    prior = {
        "warmstart_wm_ckpt": "downloads/e11c_0220000/ckpt_e11c_0220000.pt",
        "footstep_curriculum": {"phase1_end": 0.15, "enable_push": True},
    }
    restored = _restore_resume_metadata(cfg_res, prior, argv=["--footstep-walk", "--resume", "ck.pt"])
    assert cfg_res.warmstart_wm_ckpt == Path("downloads/e11c_0220000/ckpt_e11c_0220000.pt")
    assert cfg_res.footstep_curriculum.phase1_end == pytest.approx(0.15)
    assert cfg_res.footstep_curriculum.enable_push is True
    assert len(restored) == 3

    # Explicit CLI flag must override prior config.json
    cfg_ovr = TrainConfig(footstep_walk=True)
    _restore_resume_metadata(cfg_ovr, prior, argv=["--footstep-walk", "--footstep-curriculum.no-enable-push"])
    assert cfg_ovr.footstep_curriculum.enable_push is False
    assert cfg_ovr.footstep_curriculum.phase1_end == pytest.approx(0.15)

    # Trainer.save writes reward_cfg, footstep_curriculum, target_critic
    tr_stub = object.__new__(Trainer)
    tr_stub.cfg = TrainConfig(footstep_walk=True)
    tr_stub.is_main = True
    tr_stub.log_dir = tmp_path
    tr_stub.iteration = 10
    tr_stub.num_updates = 5
    tr_stub.wm = torch.nn.Linear(2, 2)
    tr_stub.policy = torch.nn.Linear(2, 2)
    tr_stub.critic = torch.nn.Linear(2, 1)
    tr_stub.wm_trainer = SimpleNamespace(opt=torch.optim.Adam(tr_stub.wm.parameters(), lr=1e-4))
    tr_stub.policy_trainer = SimpleNamespace(
        opt=torch.optim.Adam(tr_stub.policy.parameters(), lr=1e-4),
        critic_opt=torch.optim.Adam(tr_stub.critic.parameters(), lr=1e-4),
        target_critic=torch.nn.Linear(2, 1),
    )
    tr_stub.amp_disc = None
    tr_stub.amp_trainer = None
    tr_stub.command = SimpleNamespace()
    tr_stub.reward_cfg = heads.reward_cfg
    tr_stub.save("stub_v3.pt")
    ck_saved = torch.load(tmp_path / "stub_v3.pt", map_location="cpu", weights_only=False)
    assert "reward_cfg" in ck_saved and ck_saved["reward_cfg"]["w_footstep_clear"] == pytest.approx(-250.0)
    assert "target_critic" in ck_saved and "footstep_curriculum" in ck_saved

    # FootstepTerminationStats + _log_footstep_term_reasons does NOT double-count total_terminated/total_timeout
    tm_masks = {
        "root_tilt": torch.tensor([True, True, True, False]),
        "footstep_td_miss": torch.tensor([False, False, False, True]),
    }
    term_env = SimpleNamespace(
        device=torch.device("cpu"),
        termination_manager=SimpleNamespace(active_terms=("root_tilt", "footstep_td_miss"), get_term=lambda k: tm_masks[k]),
        reset_terminated=torch.tensor([True, True, True, True]),
        reset_time_outs=torch.zeros(4, dtype=torch.bool),
    )
    stats = FootstepTerminationStats(SimpleNamespace(params={}), term_env)  # type: ignore[arg-type]
    stats(term_env)  # type: ignore[arg-type]
    scalars: dict[str, float] = {}
    writer_stub = SimpleNamespace(add_scalar=lambda tag, val, step: scalars.__setitem__(tag, float(val)))
    _log_footstep_term_reasons(writer_stub, term_env, None, step=10)  # type: ignore[arg-type]
    assert scalars["footstep/term_frac_root_tilt"] == pytest.approx(0.75, abs=1e-6)
    assert scalars["footstep/term_frac_footstep_td_miss"] == pytest.approx(0.25, abs=1e-6)
    assert "footstep/term_frac_total_terminated" not in scalars
