"""Comprehensive unit & smoke tests for Lower-Body AMP (Omni-Walk V2 ``free_walk``)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import _SpectralNorm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.prepare_amp_loco import (
    _extract_amp_transitions,
    _slice_clean_segments,
    build_amp_loco_dataset,
    select_bones_loco_csvs,
    select_lafan_loco_npzs,
)
from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model
from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.data.vel_synthesizer import build_symmetric_stand_ref71
from supermimic.kinematics.rotations import (
    heading_quat,
    projected_gravity,
    quat_apply,
    quat_apply_inverse,
    quat_from_yaw,
    quat_mul,
    quat_normalize,
)
from supermimic.policy.amp import (
    AMP_FEAT_DIM,
    AMPCfg,
    AMPDiscriminator,
    AMPExpertBuffer,
    AMPTrainer,
    extract_amp_features,
)

MAIN_LAFAN_DIR = Path("/home/genghaoyang/devel/SuperMimic-Repro-Sim2Real/data/npz/lafan1")
LOCAL_LAFAN_DIR = ROOT / "data/npz/lafan1"
LAFAN_DIR = LOCAL_LAFAN_DIR if LOCAL_LAFAN_DIR.exists() else MAIN_LAFAN_DIR

MAIN_BONES_DIR = Path("/home/genghaoyang/devel/SuperMimic-Repro-Sim2Real/data/raw/bones_seed/g1")
LOCAL_BONES_DIR = ROOT / "data/raw/bones_seed/g1"
BONES_DIR = LOCAL_BONES_DIR if LOCAL_BONES_DIR.exists() else MAIN_BONES_DIR


def _make_random_states(shape: tuple[int, ...], seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    s = torch.randn((*shape, 71), generator=g, dtype=torch.float32) * 0.25
    # Upright-ish unit quaternion wxyz.
    q = torch.randn((*shape, 4), generator=g, dtype=torch.float32) * 0.15
    q[..., 0] += 1.0
    s[..., 3:7] = quat_normalize(q)
    s[..., 2] = 0.76 + 0.03 * torch.randn(shape, generator=g)
    ankle_z = 0.05 + 0.02 * torch.rand((*shape, 2), generator=g)
    q0 = torch.randn((29,), generator=g, dtype=torch.float32) * 0.1
    return s, ankle_z, q0


# ----------------------------------------------------------------------------- 1. Features & Differentiability


def test_amp_cfg_defaults_and_feature_layout_and_shapes():
    assert AMP_FEAT_DIM == 36
    cfg = AMPCfg()
    assert cfg.amp_library == Path("data/library/amp_loco_v2.pt")
    assert cfg.hidden == (512, 256)
    assert cfg.lr == 1e-4
    assert cfg.gp_weight == 10.0
    assert cfg.batch_size == 2048
    assert cfg.batches_per_update == 4
    assert cfg.grad_clip == 1.0

    for batch_shape in ((), (8,), (4, 6)):
        s, az, q0 = _make_random_states(batch_shape, seed=11)
        phi = extract_amp_features(s, az, q0)
        assert phi.shape == (*batch_shape, AMP_FEAT_DIM)
        assert torch.isfinite(phi).all()

        # Verify exact slice-by-slice numerical layout.
        q = quat_normalize(s[..., 3:7])
        torch.testing.assert_close(phi[..., 0:12], s[..., 7:19] - q0[:12])
        torch.testing.assert_close(phi[..., 12:24], s[..., 42:54] / 5.0)
        torch.testing.assert_close(phi[..., 24:25], s[..., 2:3])
        torch.testing.assert_close(phi[..., 25:28], quat_apply_inverse(heading_quat(q), s[..., 36:39]))
        torch.testing.assert_close(phi[..., 28:31], s[..., 39:42] / 2.0)
        torch.testing.assert_close(phi[..., 31:34], projected_gravity(q))
        torch.testing.assert_close(phi[..., 34:36], az)


def test_extract_amp_features_differentiable_and_waist_arm_xy_yaw_invariant():
    s, az, q0 = _make_random_states((16,), seed=22)

    # 1. Waist (12..14) and arm (15..28) positions & velocities + root xy have ZERO effect.
    s_pert = s.clone()
    s_pert[:, 0:2] += 12.34  # world xy
    s_pert[:, 19:36] += 0.91  # waist (12..14) + arms (15..28) joint_pos
    s_pert[:, 54:71] -= 3.21  # waist (12..14) + arms (15..28) joint_vel
    phi_base = extract_amp_features(s, az, q0)
    phi_pert = extract_amp_features(s_pert, az, q0)
    torch.testing.assert_close(phi_pert, phi_base, atol=0.0, rtol=0.0)

    # 2. World yaw rotation invariance.
    yaw = torch.linspace(-math.pi, math.pi, 16)
    q_yaw = quat_from_yaw(yaw)
    s_rot = s.clone()
    s_rot[:, 3:7] = quat_mul(q_yaw, s[:, 3:7])
    s_rot[:, 36:39] = quat_apply(q_yaw, s[:, 36:39])
    phi_rot = extract_amp_features(s_rot, az, q0)
    torch.testing.assert_close(phi_rot, phi_base, atol=1e-5, rtol=1e-5)

    # 3. Exact differentiability: non-zero finite grad on lower-body/pelvis/ankle_z; exact zero on waist/arms/xy.
    s_req = s.clone().requires_grad_(True)
    az_req = az.clone().requires_grad_(True)
    phi = extract_amp_features(s_req, az_req, q0)
    loss = (phi * torch.linspace(0.5, 1.5, AMP_FEAT_DIM)).sum()
    loss.backward()

    assert s_req.grad is not None and torch.isfinite(s_req.grad).all()
    assert az_req.grad is not None and torch.isfinite(az_req.grad).all()
    assert az_req.grad.abs().min().item() > 0.0

    # Zero gradient on xy (0:2), waist+arms pos (19:36), waist+arms vel (54:71).
    assert s_req.grad[:, 0:2].abs().max().item() == 0.0
    assert s_req.grad[:, 19:36].abs().max().item() == 0.0
    assert s_req.grad[:, 54:71].abs().max().item() == 0.0

    # Non-zero gradient on root_z (2), root_quat (3:7), legs pos (7:19), lin_vel (36:39), ang_vel (39:42), legs vel (42:54).
    for sl in (slice(2, 3), slice(3, 7), slice(7, 19), slice(36, 39), slice(39, 42), slice(42, 54)):
        assert s_req.grad[:, sl].abs().max().item() > 0.0, f"expected non-zero grad on {sl}"


# ----------------------------------------------------------------------------- 2. Discriminator & Spectral Norm & BPTT


def test_discriminator_spectral_norm_architecture_and_bptt_reward():
    cfg = AMPCfg(hidden=(512, 256))
    disc = AMPDiscriminator(cfg)

    linears = [m for m in disc.modules() if isinstance(m, nn.Linear)]
    silus = [m for m in disc.modules() if isinstance(m, nn.SiLU)]
    assert len(linears) == 3
    assert len(silus) == 2
    assert [(m.in_features, m.out_features) for m in linears] == [(72, 512), (512, 256), (256, 1)]

    for lin in linears:
        assert parametrize.is_parametrized(lin, "weight"), "every Linear must have spectral_norm parametrization"
        assert any(isinstance(p, _SpectralNorm) for p in lin.parametrizations.weight)

    # Run several forward passes in train mode to converge power iteration, then verify spectral norm ~ 1.0.
    phi0 = torch.randn(32, AMP_FEAT_DIM)
    phi1 = torch.randn(32, AMP_FEAT_DIM)
    disc.train()
    for _ in range(15):
        _ = disc(phi0, phi1)
    disc.eval()
    for lin in linears:
        sigma = float(torch.linalg.matrix_norm(lin.weight.detach(), ord=2).item())
        assert sigma <= 1.05, f"expected spectral norm <= 1.05, got {sigma}"

    # Verify forward == logits, shapes across 1D/2D/3D, and reward == sigmoid(logits) in (0, 1).
    for shape in ((), (10,), (5, 7)):
        a = torch.randn(*shape, AMP_FEAT_DIM)
        b = torch.randn(*shape, AMP_FEAT_DIM)
        lg = disc.logits(a, b)
        fw = disc(a, b)
        rw = disc.reward(a, b)
        assert lg.shape == shape and fw.shape == shape and rw.shape == shape
        torch.testing.assert_close(fw, lg)
        torch.testing.assert_close(rw, torch.sigmoid(lg))
        assert ((rw > 0.0) & (rw < 1.0)).all()

    # Multi-step H=32 BPTT with frozen discriminator parameters (mimics PolicyTrainer imagination rollout).
    for p in disc.parameters():
        p.requires_grad_(False)
    s0, az0, q0 = _make_random_states((8,), seed=33)
    s_leaf = s0.clone().requires_grad_(True)
    az_leaf = az0.clone().requires_grad_(True)
    s_cur, az_cur = s_leaf, az_leaf
    total_rew = torch.zeros(8)
    phi_prev = extract_amp_features(s_cur, az_cur, q0)
    for t in range(32):
        # Smooth differentiable state evolution proxy.
        s_next = s_cur + 0.01 * torch.sin(s_cur + 0.1 * t)
        az_next = az_cur + 0.002 * torch.cos(az_cur + 0.1 * t)
        phi_next = extract_amp_features(s_next, az_next, q0)
        r = disc.reward(phi_prev, phi_next)
        assert ((r > 0.0) & (r < 1.0)).all()
        total_rew = total_rew + 0.02 * r
        s_cur, az_cur, phi_prev = s_next, az_next, phi_next

    total_rew.mean().backward()
    assert total_rew.detach().isfinite().all()
    assert s_leaf.grad is not None and torch.isfinite(s_leaf.grad).all() and s_leaf.grad.abs().max().item() > 0.0
    assert az_leaf.grad is not None and torch.isfinite(az_leaf.grad).all() and az_leaf.grad.abs().max().item() > 0.0
    # Zero gradient on waist/arms/xy across full H=32 BPTT rollout too!
    assert s_leaf.grad[:, 0:2].abs().max().item() == 0.0
    assert s_leaf.grad[:, 19:36].abs().max().item() == 0.0
    assert s_leaf.grad[:, 54:71].abs().max().item() == 0.0


# ----------------------------------------------------------------------------- 3. Expert Buffer, R1 GP & AMPTrainer


class _MockReplayBuffer:
    """Minimal replay buffer stub returning (2, B, 71) state transitions for AMPTrainer tests."""

    def __init__(self, states_t: torch.Tensor, states_tp1: torch.Tensor):
        self.s_t = states_t
        self.s_tp1 = states_tp1
        self.calls: list[tuple[int, int]] = []

    def sample_windows(self, n: int, k: int):
        assert k == 1
        self.calls.append((n, k))
        idx = torch.randint(0, self.s_t.shape[0], (n,))
        return SimpleNamespace(states=torch.stack([self.s_t[idx], self.s_tp1[idx]], dim=0))


def test_expert_buffer_and_amp_trainer_update_gp_and_state_dict(tmp_path: Path):
    torch.manual_seed(7)
    N = 256
    # Distinct expert vs policy distributions so discriminator should cleanly separate them.
    s_exp_t, az_exp_t, q0 = _make_random_states((N,), seed=100)
    s_exp_tp1 = s_exp_t.clone()
    s_exp_tp1[:, 7:19] += 0.05
    phi_exp_t = extract_amp_features(s_exp_t, az_exp_t, q0)
    phi_exp_tp1 = extract_amp_features(s_exp_tp1, az_exp_t, q0)

    # Save fp16 .pt and reload via AMPExpertBuffer.
    pt_path = tmp_path / "expert.pt"
    torch.save({"phi_t": phi_exp_t.to(torch.float16), "phi_tp1": phi_exp_tp1.to(torch.float16), "meta": {"ok": True}}, pt_path)
    expert = AMPExpertBuffer(path=pt_path, device="cpu")
    assert len(expert) == N
    assert expert.phi_t.dtype == torch.float16 and expert.phi_tp1.dtype == torch.float16
    assert expert.meta == {"ok": True}
    st_sample, st1_sample = expert.sample(32)
    assert st_sample.shape == (32, AMP_FEAT_DIM) and st1_sample.shape == (32, AMP_FEAT_DIM)
    assert st_sample.dtype == torch.float32 and st1_sample.dtype == torch.float32

    # Direct tensor construction also works.
    expert_direct = AMPExpertBuffer(phi_t=phi_exp_t, phi_tp1=phi_exp_tp1, device="cpu")
    assert len(expert_direct) == N

    # Policy transitions shifted away from expert.
    s_pol_t, az_pol_t, _ = _make_random_states((N,), seed=200)
    s_pol_t[:, 7:19] += 1.2
    s_pol_t[:, 36:39] -= 1.5
    s_pol_tp1 = s_pol_t.clone()
    s_pol_tp1[:, 7:19] -= 0.1
    mock_buf = _MockReplayBuffer(s_pol_t, s_pol_tp1)

    fk_calls: list[tuple[int, ...]] = []

    def mock_fk_ankle_z(states: torch.Tensor) -> torch.Tensor:
        fk_calls.append(tuple(states.shape))
        assert states.ndim == 2 and states.shape[1] == 71
        return torch.full((states.shape[0], 2), 0.04, dtype=states.dtype, device=states.device)

    cfg = AMPCfg(hidden=(64, 32), lr=1e-3, gp_weight=10.0, batch_size=64, batches_per_update=2, grad_clip=1.0)
    disc = AMPDiscriminator(cfg)
    trainer = AMPTrainer(disc, expert, cfg)

    # Simulate PolicyTrainer leaving disc frozen & eval before AMPTrainer.update() runs.
    disc.eval()
    for p in disc.parameters():
        p.requires_grad_(False)

    m0 = trainer.update(mock_buf, mock_fk_ankle_z, q0)
    expected_keys = {"loss", "bce_exp", "bce_pol", "gp", "score_exp", "score_pol", "grad_norm"}
    assert set(m0.keys()) == expected_keys
    assert all(math.isfinite(v) for v in m0.values()), m0
    assert m0["gp"] >= 0.0
    assert 0.0 < m0["score_exp"] < 1.0 and 0.0 < m0["score_pol"] < 1.0
    assert m0["grad_norm"] >= 0.0
    assert mock_buf.calls == [(64, 1), (64, 1)]
    assert all(sh == (64, 71) for sh in fk_calls)

    # Several updates should separate expert vs policy scores cleanly while keeping R1 GP finite.
    m_last = m0
    for _ in range(15):
        m_last = trainer.update(mock_buf, mock_fk_ankle_z, q0)
    assert all(math.isfinite(v) for v in m_last.values()), m_last
    assert m_last["score_exp"] > m_last["score_pol"] + 0.15, m_last

    # Test set_lr and state_dict / load_state_dict round-trip.
    trainer.set_lr(2.5e-4)
    assert all(abs(g["lr"] - 2.5e-4) < 1e-12 for g in trainer.opt.param_groups)
    sd = trainer.state_dict()
    assert "disc" in sd and "opt" in sd

    disc2 = AMPDiscriminator(cfg)
    trainer2 = AMPTrainer(disc2, expert, cfg)
    trainer2.load_state_dict(sd)
    assert all(abs(g["lr"] - 2.5e-4) < 1e-12 for g in trainer2.opt.param_groups)
    disc.eval()
    disc2.eval()
    torch.testing.assert_close(disc(st_sample, st1_sample), disc2(st_sample, st1_sample))

    # Also test against a real ReplayBuffer (k=1 transitions).
    rb = ReplayBuffer(num_envs=4, capacity=16, state_dim=71, act_dim=29, xi_dim=41, device="cpu", omni_walk=True)
    env_ids = torch.arange(4)
    z_act = torch.zeros(4, 29)
    z_xi = torch.zeros(4, 41)
    z_r = torch.zeros(4)
    z_l = torch.zeros(4, dtype=torch.long)
    for step in range(6):
        s_step, _, _ = _make_random_states((4,), seed=300 + step)
        rb.add(
            env_ids,
            s_step,
            z_act,
            z_act,
            z_xi,
            z_r,
            z_r,
            z_l + step,
            z_l,
            torch.zeros(4, dtype=torch.bool),
            torch.full((4,), step == 0, dtype=torch.bool),
        )
    m_rb = trainer.update(rb, mock_fk_ankle_z, q0)
    assert all(math.isfinite(v) for v in m_rb.values())


# ----------------------------------------------------------------------------- 4. Dataset Builder & CLI Smoke Test


def test_clip_selection_filters(tmp_path: Path):
    lafan_dir = tmp_path / "lafan"
    lafan_dir.mkdir()
    for name in (
        "walk1_subject1.npz",
        "run2_subject4.npz",
        "sprint1_subject2.npz",
        "jumps1_subject2.npz",
        "dance1_subject1.npz",
        "fight1_subject3.npz",
        "fallAndGetUp1_subject1.npz",
    ):
        (lafan_dir / name).write_bytes(b"")
    sel_lafan = [p.stem for p in select_lafan_loco_npzs(lafan_dir)]
    assert sel_lafan == ["run2_subject4", "walk1_subject1"]

    bones_dir = tmp_path / "bones"
    (bones_dir / "sub").mkdir(parents=True)
    for name in (
        "walk_forward_001.csv",
        "jog_sideway_002.csv",
        "idle_turn_360.csv",
        "strafe_left_001.csv",
        "walk_backward_003.csv",
        "walk_transition_001.csv",  # must NOT be excluded by 'sit' substring!
        "walk_jump_over_001.csv",
        "walk_and_dance_001.csv",
        "walk_sit_chair_001.csv",
        "walk_box_step_001.csv",
        "walk_stair_up_001.csv",
        "walk_climb_ladder_001.csv",
        "walk_fall_down_001.csv",
        "acrobatics_walk_001.csv",
        "fight_walk_001.csv",
        "sprint_fast_001.csv",
    ):
        (bones_dir / "sub" / name).write_bytes(b"")
    sel_bones = [p.stem for p in select_bones_loco_csvs(bones_dir)]
    assert sel_bones == [
        "idle_turn_360",
        "jog_sideway_002",
        "strafe_left_001",
        "walk_backward_003",
        "walk_forward_001",
        "walk_transition_001",
    ]


def test_world_to_body_ang_vel_conversion_and_clip_boundary_isolation():
    model = load_g1_model()
    stand_ref, q0 = build_symmetric_stand_ref71(model=model)

    # Two separate 10-frame clips with 90 deg yaw (+pi/2 about +Z) and world angular vel w_w = [1, 0, 0].
    # Under R_z(+90 deg), world +X maps to body -Y, so w_b = R_z^T [1, 0, 0] = [0, -1, 0] -> w_b/2 = [0, -0.5, 0].
    q_90 = np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)], dtype=np.float32)
    clip_a = np.repeat(stand_ref[None, :], 10, axis=0)
    clip_a[:, 3:7] = q_90
    clip_a[:, 39:42] = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # world ang vel!

    # Second clip has distinct pelvis_z = 0.80 so any leaked cross-boundary pair is immediately caught.
    clip_b = np.repeat(stand_ref[None, :], 10, axis=0)
    clip_b[:, 2] = 0.80
    clip_b[:, 3:7] = q_90
    clip_b[:, 39:42] = np.array([0.0, 2.0, 0.0], dtype=np.float32)  # world +Y -> body +X = [2, 0, 0] -> w_b/2 = [1, 0, 0]

    ref_all = np.concatenate([clip_a, clip_b], axis=0)
    phi_t, phi_tp1, _ = _extract_amp_transitions(ref_all, starts=[0, 10], lengths=[10, 10], q0=q0, model=model, device="cpu")
    # 9 transitions from clip_a + 9 transitions from clip_b = 18 (NOT 19!).
    assert phi_t.shape == (18, AMP_FEAT_DIM)
    assert phi_tp1.shape == (18, AMP_FEAT_DIM)

    # Verify body-frame conversion on clip_a and clip_b!
    torch.testing.assert_close(phi_t[:9, 28:31], torch.tensor([[0.0, -0.5, 0.0]]).expand(9, 3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(phi_t[9:, 28:31], torch.tensor([[1.0, 0.0, 0.0]]).expand(9, 3), atol=1e-5, rtol=1e-5)

    # Verify zero cross-boundary transition (z_t == z_{t+1} inside both constant-z clips).
    torch.testing.assert_close(phi_t[:, 24], phi_tp1[:, 24], atol=1e-6, rtol=1e-6)


def test_slice_clean_segments_enforces_strict_upright_gates():
    model = load_g1_model()
    stand_ref, _ = build_symmetric_stand_ref71(model=model)
    T = 260
    pos = np.repeat(stand_ref[None, 0:3], T, axis=0).astype(np.float64)
    quat = np.repeat(stand_ref[None, 3:7], T, axis=0).astype(np.float64)
    jp = np.repeat(stand_ref[None, 7:36], T, axis=0).astype(np.float64)
    lin_w = np.zeros((T, 3), dtype=np.float64)
    ang_w = np.zeros((T, 3), dtype=np.float64)
    jv = np.zeros((T, 29), dtype=np.float64)
    zmin = np.full(T, 0.035, dtype=np.float64)

    # Inject a 15 deg tilt spike in the middle (frames 120..140) -> should cleanly split into 2 upright segments.
    ang = math.radians(15.0)
    quat[120:140] = [math.cos(0.5 * ang), math.sin(0.5 * ang), 0.0, 0.0]
    segs = _slice_clean_segments("test_tilt", pos, quat, lin_w, ang_w, jp, jv, zmin, model.jnt_range[1:], min_frames=100)
    assert len(segs) == 2
    for _, seg_ref in segs:
        assert seg_ref.shape[0] >= 100
        gz = -(1.0 - 2.0 * (seg_ref[:, 4] ** 2 + seg_ref[:, 5] ** 2))
        tilt_deg = np.degrees(np.arccos(np.clip(-gz, -1.0, 1.0)))
        assert float(tilt_deg.max()) < 12.0

    # Pelvis height out of [0.68, 0.83] rejected.
    pos_low = pos.copy()
    pos_low[:, 2] = 0.60
    assert _slice_clean_segments("low_z", pos_low, np.repeat(stand_ref[None, 3:7], T, axis=0), lin_w, ang_w, jp, jv, zmin, model.jnt_range[1:], min_frames=100) == []

    # High leg velocity (>= 12) rejected, whereas high arm velocity is unaffected.
    quat_up = np.repeat(stand_ref[None, 3:7], T, axis=0).astype(np.float64)
    jv_bad_leg = jv.copy()
    jv_bad_leg[:, 3] = 15.0
    assert _slice_clean_segments("fast_leg", pos, quat_up, lin_w, ang_w, jp, jv_bad_leg, zmin, model.jnt_range[1:], min_frames=100) == []
    jv_fast_arm = jv.copy()
    jv_fast_arm[:, 18] = 15.0
    assert len(_slice_clean_segments("fast_arm", pos, quat_up, lin_w, ang_w, jp, jv_fast_arm, zmin, model.jnt_range[1:], min_frames=100)) == 1


def test_prepare_amp_loco_cli_smoke(tmp_path: Path):
    """End-to-end CLI smoke test with ``--limit-clips 2`` writing into ``tmp_path``."""
    out_pt = tmp_path / "amp_smoke.pt"

    if LAFAN_DIR.exists():
        lafan_arg = LAFAN_DIR
    else:
        # Synthetic fallback npz if local LAFAN1 data is unavailable in CI.
        lafan_arg = tmp_path / "synth_lafan"
        lafan_arg.mkdir()
        model = load_g1_model()
        stand_ref, q0 = build_symmetric_stand_ref71(model=model)
        body_names = [
            "pelvis" if i == 1 else f"body_{i}"
            for i in range(1, model.nbody)
        ]
        T = 180
        body_pos = np.full((T, model.nbody - 1, 3), 0.035, dtype=np.float32)
        body_pos[:, 0, :] = stand_ref[0:3]
        body_quat = np.zeros((T, model.nbody - 1, 4), dtype=np.float32)
        body_quat[..., 0] = 1.0
        body_lin = np.zeros((T, model.nbody - 1, 3), dtype=np.float32)
        body_lin[:, 0, 0] = 0.8
        body_ang = np.zeros((T, model.nbody - 1, 3), dtype=np.float32)
        jp = np.repeat(q0[None, :], T, axis=0)
        jv = np.zeros((T, 29), dtype=np.float32)
        np.savez(
            lafan_arg / "walk1_synth.npz",
            fps=np.array([50.0], dtype=np.float32),
            body_names=np.array(body_names),
            joint_names=np.array(G1_JOINT_NAMES),
            body_pos_w=body_pos,
            body_quat_w=body_quat,
            body_lin_vel_w=body_lin,
            body_ang_vel_w=body_ang,
            joint_pos=jp,
            joint_vel=jv,
        )

    cmd = [
        sys.executable,
        str(ROOT / "scripts/data/prepare_amp_loco.py"),
        "--lafan-npz-dir",
        str(lafan_arg),
        "--out",
        str(out_pt),
        "--limit-clips",
        "2",
        "--workers",
        "1",
    ]
    if BONES_DIR.exists():
        cmd += ["--bones-raw-dir", str(BONES_DIR)]
    else:
        cmd += ["--bones-raw-dir", str(tmp_path / "no_bones")]

    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_pt.exists()

    pack = torch.load(out_pt, map_location="cpu", weights_only=False)
    assert pack["feat_dim"] == AMP_FEAT_DIM
    assert pack["phi_t"].dtype == torch.float16 and pack["phi_tp1"].dtype == torch.float16
    assert pack["phi_t"].ndim == 2 and pack["phi_t"].shape[1] == AMP_FEAT_DIM
    assert pack["phi_t"].shape == pack["phi_tp1"].shape
    assert pack["phi_t"].shape[0] > 100
    assert torch.isfinite(pack["phi_t"]).all() and torch.isfinite(pack["phi_tp1"]).all()

    # Verify strict flat upright quality gates on saved transitions.
    phi_f32 = pack["phi_t"].float()
    assert float(phi_f32[:, 24].min()) >= 0.68 - 1e-2
    assert float(phi_f32[:, 24].max()) <= 0.83 + 1e-2
    assert float(phi_f32[:, 33].max()) < -math.cos(math.radians(12.5))
    assert float(phi_f32[:, 12:24].abs().max()) <= 12.0 / 5.0 + 1e-2

    # Verify exact L-R sagittal symmetry on mirrored library.
    assert abs(float(phi_f32[:, 26].mean())) < 1e-2  # mean vy ~ 0
    assert abs(float((phi_f32[:, 30] * 2.0).mean())) < 1e-2  # mean wz_b ~ 0
    assert abs(float((phi_f32[:, 34] - phi_f32[:, 35]).mean())) < 1e-2  # mean ankle z_L ~ z_R

    # Verify AMPExpertBuffer loads the CLI artifact cleanly and feeds AMPTrainer.
    expert = AMPExpertBuffer(path=out_pt, device="cpu")
    assert len(expert) == int(pack["phi_t"].shape[0])
    e0, e1 = expert.sample(32)
    assert e0.dtype == torch.float32 and e0.shape == (32, AMP_FEAT_DIM)

    # Also verify Python API directly with mirror=False (smoke check).
    out_nomirror = tmp_path / "amp_nomirror.pt"
    summary = build_amp_loco_dataset(
        lafan_npz_dir=lafan_arg,
        bones_raw_dir=None,
        out=out_nomirror,
        limit_clips=1,
        mirror=False,
        workers=1,
    )
    assert out_nomirror.exists() and summary["num_transitions"] > 100
