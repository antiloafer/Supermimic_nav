"""Batched device-side height-band scatter, exact 2-pass GPU ESDF, and zero-sync BEV grid."""

from __future__ import annotations

import math
import os
import tempfile

import numpy as np
import torch

from supermimic.planner.ego_grid import (
    EGO_GRID_CHANNELS,
    EGO_GRID_RES_M,
    EGO_GRID_X_MIN,
    EGO_GRID_Y_MIN,
    EGO_VEL_NORM_MPS,
    LocalEgoGridBuilder,
    LocalEgoGridCfg,
)
from supermimic.planner.ego_sampler_np import (
    EGO_PATH_LOOKAHEAD_M,
    EGO_PATH_NUM_WAYPOINTS,
    EGO_PATH_WAYPOINT_DIM,
)


def _ensure_triton_cache_dir() -> None:
    if "TRITON_CACHE_DIR" in os.environ:
        return
    home = os.path.expanduser("~")
    default_dir = os.path.join(home, ".triton")
    writable = os.access(default_dir, os.W_OK) if os.path.exists(default_dir) else os.access(home, os.W_OK)
    if not writable:
        os.environ["TRITON_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), f"triton_cache_{os.getuid()}")


_ensure_triton_cache_dir()

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _tl_libdevice

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only or non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _tl_libdevice = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _normalize_device(device: str | torch.device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


# ---------------------------------------------------------------------------
# Cached 1D EDT coordinate / squared-distance tables per (device, size)
# ---------------------------------------------------------------------------

_TORCH_EDT_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
_TORCH_SHIFT_GRID_CACHE: dict[tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_torch_edt_tables(device: torch.device, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, n)
    cached = _TORCH_EDT_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(n, device=device, dtype=torch.int32)
    diff = idx[:, None] - idx[None, :]
    d2 = (diff * diff).to(torch.float32)
    _TORCH_EDT_CACHE[key] = (idx.reshape(1, n, 1), d2)
    return _TORCH_EDT_CACHE[key]


def _get_shift_grid_centers(
    device: torch.device, nx: int, ny: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, nx, ny)
    cached = _TORCH_SHIFT_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    x = EGO_GRID_X_MIN + EGO_GRID_RES_M * (torch.arange(nx, device=device, dtype=torch.float32) + 0.5)
    y = EGO_GRID_Y_MIN + EGO_GRID_RES_M * (torch.arange(ny, device=device, dtype=torch.float32) + 0.5)
    _TORCH_SHIFT_GRID_CACHE[key] = (x.reshape(1, nx, 1), y.reshape(1, 1, ny))
    return _TORCH_SHIFT_GRID_CACHE[key]


# ---------------------------------------------------------------------------
# Fused Triton Kernels (CUDA zero-sync, exact numerical parity)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _max_combine(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def _min_combine(a, b):
        return tl.minimum(a, b)

    @triton.jit
    def _esdf_pass1_x_kernel(
        occ_ptr,
        vis_ptr,
        g_ext_ptr,
        g_int_ptr,
        nx: tl.constexpr,
        ny: tl.constexpr,
        sentinel: tl.constexpr,
        HAS_VIS: tl.constexpr,
        BLOCK_X: tl.constexpr,
        BLOCK_Y: tl.constexpr,
    ):
        b = tl.program_id(0)
        yb = tl.program_id(1)
        x = tl.arange(0, BLOCK_X)[:, None]
        y = yb * BLOCK_Y + tl.arange(0, BLOCK_Y)[None, :]
        in_x = x < nx
        in_y = y < ny
        in_xy = in_x & in_y
        offs = b * (nx * ny) + x * ny + y

        occ = tl.load(occ_ptr + offs, mask=in_xy, other=0) != 0
        if HAS_VIS:
            vis = tl.load(vis_ptr + offs, mask=in_xy, other=0.0)
            occ = occ & (vis > 0.0)

        neg_inf = -2 * nx - 8
        pos_inf = 3 * nx + 8
        x_i32 = x.to(tl.int32)

        occ_in = occ & in_x
        pos_l = tl.where(occ_in, x_i32, neg_inf)
        left = tl.associative_scan(pos_l, axis=0, combine_fn=_max_combine, reverse=False)
        pos_r = tl.where(occ_in, x_i32, pos_inf)
        right = tl.associative_scan(pos_r, axis=0, combine_fn=_min_combine, reverse=True)
        d_ext = tl.minimum(x_i32 - left, right - x_i32).to(tl.float32)
        has_occ = tl.max(occ_in.to(tl.int32), axis=0)[None, :] > 0
        g_ext = tl.where(has_occ, d_ext * d_ext, sentinel)

        free_in = (~occ) & in_x
        pos_fl = tl.where(free_in, x_i32, neg_inf)
        fleft = tl.associative_scan(pos_fl, axis=0, combine_fn=_max_combine, reverse=False)
        pos_fr = tl.where(free_in, x_i32, pos_inf)
        fright = tl.associative_scan(pos_fr, axis=0, combine_fn=_min_combine, reverse=True)
        d_int = tl.minimum(x_i32 - fleft, fright - x_i32).to(tl.float32)
        has_free = tl.max(free_in.to(tl.int32), axis=0)[None, :] > 0
        g_int = tl.where(has_free, d_int * d_int, sentinel)

        tl.store(g_ext_ptr + offs, g_ext, mask=in_xy)
        tl.store(g_int_ptr + offs, g_int, mask=in_xy)

    @triton.jit
    def _esdf_pass2_y_kernel(
        g_ext_ptr,
        g_int_ptr,
        out_ptr,
        nx: tl.constexpr,
        ny: tl.constexpr,
        res,
        empty_val,
        full_val,
        sentinel: tl.constexpr,
        BLOCK_Y: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        b = tl.program_id(0)
        x = tl.program_id(1)
        y = tl.arange(0, BLOCK_Y)
        in_y = y < ny
        base = b * (nx * ny) + x * ny

        g_ext_self = tl.load(g_ext_ptr + base + y, mask=in_y, other=sentinel)
        is_occ = g_ext_self < 0.5

        d2_ext = tl.full((BLOCK_Y,), sentinel, dtype=tl.float32)
        d2_int = tl.full((BLOCK_Y,), sentinel, dtype=tl.float32)
        y_col = y[:, None]

        for k0 in tl.static_range(0, BLOCK_Y, TILE_K):
            k = k0 + tl.arange(0, TILE_K)
            in_k = k < ny
            ge_k = tl.load(g_ext_ptr + base + k, mask=in_k, other=sentinel)
            gi_k = tl.load(g_int_ptr + base + k, mask=in_k, other=sentinel)
            diff = (y_col - k[None, :]).to(tl.float32)
            dy2 = diff * diff
            d2_ext = tl.minimum(d2_ext, tl.min(ge_k[None, :] + dy2, axis=1))
            d2_int = tl.minimum(d2_int, tl.min(gi_k[None, :] + dy2, axis=1))

        half_s = 0.5 * sentinel
        no_occ = d2_ext > half_s
        all_occ = d2_int > half_s

        d_ext = tl.sqrt(tl.where(no_occ, 0.0, d2_ext)) * res
        d_int = tl.sqrt(tl.where(all_occ, 0.0, d2_int)) * res
        esdf = tl.where(is_occ, -d_int, d_ext)
        esdf = tl.where(all_occ, full_val, esdf)
        esdf = tl.where(no_occ, empty_val, esdf)

        tl.store(out_ptr + base + y, esdf, mask=in_y)

    @triton.jit
    def _decay_grid_kernel(
        l_low_ptr,
        l_body_ptr,
        vis_ptr,
        scan_ptr,
        shifts_ptr,
        active_ptr,
        batch,
        cells,
        factor,
        stale_thr,
        HAS_ACTIVE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        if HAS_ACTIVE:  # noqa: SIM102
            if tl.load(active_ptr + b) == 0:
                return
        cb = tl.program_id(1)
        offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        m = offs < cells
        g_offs = b * cells + offs

        vis = tl.load(vis_ptr + g_offs, mask=m, other=0.0) * factor
        evict = vis < stale_thr
        new_vis = tl.where(evict, 0.0, vis)
        tl.store(vis_ptr + g_offs, new_vis, mask=m)

        l_low = tl.load(l_low_ptr + g_offs, mask=m, other=0.0)
        l_body = tl.load(l_body_ptr + g_offs, mask=m, other=0.0)
        tl.store(l_low_ptr + g_offs, tl.where(evict, 0.0, l_low), mask=m)
        tl.store(l_body_ptr + g_offs, tl.where(evict, 0.0, l_body), mask=m)

        shifts = tl.load(shifts_ptr + b)
        if shifts > 0:
            stride_bin = batch * cells
            zero_blk = tl.zeros([BLOCK_C], dtype=tl.float32)
            s0_l = tl.load(scan_ptr + 0 * stride_bin + g_offs, mask=m, other=0.0)
            s0_b = tl.load(scan_ptr + 1 * stride_bin + g_offs, mask=m, other=0.0)
            s1_l = tl.load(scan_ptr + 2 * stride_bin + g_offs, mask=m, other=0.0)
            s1_b = tl.load(scan_ptr + 3 * stride_bin + g_offs, mask=m, other=0.0)
            if shifts >= 3:
                ns0_l, ns0_b = zero_blk, zero_blk
                ns1_l, ns1_b = zero_blk, zero_blk
                ns2_l, ns2_b = zero_blk, zero_blk
            elif shifts == 2:
                ns0_l, ns0_b = zero_blk, zero_blk
                ns1_l, ns1_b = zero_blk, zero_blk
                ns2_l, ns2_b = s0_l, s0_b
            else:
                ns0_l, ns0_b = zero_blk, zero_blk
                ns1_l, ns1_b = s0_l, s0_b
                ns2_l, ns2_b = s1_l, s1_b
            tl.store(scan_ptr + 0 * stride_bin + g_offs, ns0_l, mask=m)
            tl.store(scan_ptr + 1 * stride_bin + g_offs, ns0_b, mask=m)
            tl.store(scan_ptr + 2 * stride_bin + g_offs, ns1_l, mask=m)
            tl.store(scan_ptr + 3 * stride_bin + g_offs, ns1_b, mask=m)
            tl.store(scan_ptr + 4 * stride_bin + g_offs, ns2_l, mask=m)
            tl.store(scan_ptr + 5 * stride_bin + g_offs, ns2_b, mask=m)

    @triton.jit
    def _roll_grid_kernel(
        src_low_ptr,
        src_body_ptr,
        src_vis_ptr,
        src_scan_ptr,
        dst_low_ptr,
        dst_body_ptr,
        dst_vis_ptr,
        dst_scan_ptr,
        cell_cx_ptr,
        cell_cy_ptr,
        dxy_ptr,
        dyaw_ptr,
        switched_ptr,
        batch,
        nx: tl.constexpr,
        ny: tl.constexpr,
        x_min,
        y_min,
        inv_res,
        stale_thr,
        HAS_SWITCH: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        if HAS_SWITCH:  # noqa: SIM102
            if tl.load(switched_ptr + b) == 0:
                return
        cb = tl.program_id(1)
        cells = nx * ny
        stride_bin = batch * cells
        offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        m = offs < cells

        dx = tl.load(dxy_ptr + b * 2 + 0)
        dy = tl.load(dxy_ptr + b * 2 + 1)
        dyaw = tl.load(dyaw_ptr + b)
        c = tl.cos(dyaw)
        s = tl.sin(dyaw)

        cx = tl.load(cell_cx_ptr + offs, mask=m, other=0.0)
        cy = tl.load(cell_cy_ptr + offs, mask=m, other=0.0)
        x_old = dx + c * cx - s * cy
        y_old = dy + s * cx + c * cy

        ix_old = tl.floor((x_old - x_min) * inv_res).to(tl.int32)
        iy_old = tl.floor((y_old - y_min) * inv_res).to(tl.int32)
        valid = m & (ix_old >= 0) & (ix_old < nx) & (iy_old >= 0) & (iy_old < ny)
        old_idx = b * cells + ix_old * ny + iy_old

        new_vis = tl.load(src_vis_ptr + old_idx, mask=valid, other=0.0)
        keep = valid & (new_vis >= stale_thr)
        new_low = tl.load(src_low_ptr + old_idx, mask=keep, other=0.0)
        new_body = tl.load(src_body_ptr + old_idx, mask=keep, other=0.0)
        new_vis = tl.where(keep, new_vis, 0.0)

        dst_idx = b * cells + offs
        tl.store(dst_low_ptr + dst_idx, new_low, mask=m)
        tl.store(dst_body_ptr + dst_idx, new_body, mask=m)
        tl.store(dst_vis_ptr + dst_idx, new_vis, mask=m)
        for k in tl.static_range(6):
            sv = tl.load(src_scan_ptr + k * stride_bin + old_idx, mask=valid, other=0.0)
            tl.store(dst_scan_ptr + k * stride_bin + dst_idx, sv, mask=m)

    @triton.jit
    def _copy_masked_9buf_kernel(
        src_low_ptr,
        src_body_ptr,
        src_vis_ptr,
        src_scan_ptr,
        dst_low_ptr,
        dst_body_ptr,
        dst_vis_ptr,
        dst_scan_ptr,
        switched_ptr,
        batch,
        cells,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        if tl.load(switched_ptr + b) == 0:
            return
        cb = tl.program_id(1)
        offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        m = offs < cells
        g_offs = b * cells + offs
        stride_bin = batch * cells
        tl.store(dst_low_ptr + g_offs, tl.load(src_low_ptr + g_offs, mask=m, other=0.0), mask=m)
        tl.store(dst_body_ptr + g_offs, tl.load(src_body_ptr + g_offs, mask=m, other=0.0), mask=m)
        tl.store(dst_vis_ptr + g_offs, tl.load(src_vis_ptr + g_offs, mask=m, other=0.0), mask=m)
        for k in tl.static_range(6):
            tl.store(
                dst_scan_ptr + k * stride_bin + g_offs,
                tl.load(src_scan_ptr + k * stride_bin + g_offs, mask=m, other=0.0),
                mask=m,
            )

    @triton.jit
    def _ground_cand_prep_kernel(
        pts_ptr,
        hit_ptr,
        valid_ptr,
        active_ptr,
        z_sort_ptr,
        n_cand_ptr,
        R,
        max_range,
        HAS_VALID: tl.constexpr,
        HAS_ACTIVE: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        b = tl.program_id(0)
        if HAS_ACTIVE:  # noqa: SIM102
            if tl.load(active_ptr + b) == 0:
                tl.store(n_cand_ptr + b, 0)
                return

        acc_n = tl.zeros((), dtype=tl.int32)
        base_br = b * R
        for r0 in range(0, R, BLOCK_R):
            r_offs = r0 + tl.arange(0, BLOCK_R)
            m = r_offs < R
            p_off = (base_br + r_offs) * 3
            px = tl.load(pts_ptr + p_off + 0, mask=m, other=0.0)
            py = tl.load(pts_ptr + p_off + 1, mask=m, other=0.0)
            pz = tl.load(pts_ptr + p_off + 2, mask=m, other=0.0)
            fin = (
                (tl.abs(px) < float("inf"))
                & (tl.abs(py) < float("inf"))
                & (tl.abs(pz) < float("inf"))
            )
            px = tl.where(fin, px, 0.0)
            py = tl.where(fin, py, 0.0)
            pz = tl.where(fin, pz, 0.0)
            hit = tl.load(hit_ptr + base_br + r_offs, mask=m, other=0) != 0
            if HAS_VALID:
                val = tl.load(valid_ptr + base_br + r_offs, mask=m, other=0) != 0
                vh = m & fin & hit & val
            else:
                vh = m & fin & hit
            r_xy = _tl_libdevice.hypot(px, py)
            cand = vh & (r_xy <= max_range) & (tl.abs(pz) <= 0.16)
            z_out = tl.where(cand, pz, 10.0)
            tl.store(z_sort_ptr + base_br + r_offs, z_out, mask=m)
            acc_n += tl.sum(cand.to(tl.int32), axis=0)

        tl.store(n_cand_ptr + b, acc_n)

    @triton.jit
    def _solve_3x3_f64(n, sx, sy, sz, sxx, sxy, syy, sxz, syz):
        a00 = sxx + 0.25
        a01 = sxy
        a11 = syy + 0.25
        a02 = sx
        a12 = sy
        a22 = n + 1.0
        b0 = sxz
        b1 = syz
        b2 = sz

        c00 = a11 * a22 - a12 * a12
        c01 = a12 * a02 - a01 * a22
        c02 = a01 * a12 - a11 * a02
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01

        det = a00 * c00 + a01 * c01 + a02 * c02
        valid = tl.abs(det) > 1e-12
        safe_det = tl.where(valid, det, 1.0)
        inv_det = tl.where(valid, 1.0 / safe_det, 0.0)

        sa = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        sb = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
        sc = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
        sa = tl.minimum(tl.maximum(sa, -0.08), 0.08)
        sb = tl.minimum(tl.maximum(sb, -0.08), 0.08)
        sc = tl.minimum(tl.maximum(sc, -0.035), 0.035)
        return sa, sb, sc

    @triton.jit
    def _ground_plane_fit_kernel(
        pts_ptr,
        hit_ptr,
        valid_ptr,
        active_ptr,
        z_sorted_ptr,
        n_cand_ptr,
        plane_ptr,
        last_plane_ptr,
        R,
        max_range,
        min_pts,
        HAS_VALID: tl.constexpr,
        HAS_ACTIVE: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        b = tl.program_id(0)
        if HAS_ACTIVE:  # noqa: SIM102
            if tl.load(active_ptr + b) == 0:
                tl.store(plane_ptr + b * 3 + 0, 0.0)
                tl.store(plane_ptr + b * 3 + 1, 0.0)
                tl.store(plane_ptr + b * 3 + 2, 0.0)
                return

        nc = tl.load(n_cand_ptr + b)
        if nc < min_pts:
            tl.store(plane_ptr + b * 3 + 0, 0.0)
            tl.store(plane_ptr + b * 3 + 1, 0.0)
            tl.store(plane_ptr + b * 3 + 2, 0.0)
            tl.store(last_plane_ptr + b * 3 + 0, 0.0)
            tl.store(last_plane_ptr + b * 3 + 1, 0.0)
            tl.store(last_plane_ptr + b * 3 + 2, 0.0)
            return

        base_br = b * R
        pos = 0.70 * tl.maximum(nc - 1, 0).to(tl.float32)
        lo = tl.floor(pos).to(tl.int32)
        hi = tl.ceil(pos).to(tl.int32)
        lo = tl.minimum(tl.maximum(lo, 0), R - 1)
        hi = tl.minimum(tl.maximum(hi, 0), R - 1)
        frac = pos - lo.to(tl.float32)
        z_lo = tl.load(z_sorted_ptr + base_br + lo)
        z_hi = tl.load(z_sorted_ptr + base_br + hi)
        z_cut = z_lo + frac * (z_hi - z_lo) + 0.025

        n_s = tl.zeros((), dtype=tl.float64)
        sx_s = tl.zeros((), dtype=tl.float64)
        sy_s = tl.zeros((), dtype=tl.float64)
        sz_s = tl.zeros((), dtype=tl.float64)
        sxx_s = tl.zeros((), dtype=tl.float64)
        sxy_s = tl.zeros((), dtype=tl.float64)
        syy_s = tl.zeros((), dtype=tl.float64)
        sxz_s = tl.zeros((), dtype=tl.float64)
        syz_s = tl.zeros((), dtype=tl.float64)

        n_c = tl.zeros((), dtype=tl.float64)
        sx_c = tl.zeros((), dtype=tl.float64)
        sy_c = tl.zeros((), dtype=tl.float64)
        sz_c = tl.zeros((), dtype=tl.float64)
        sxx_c = tl.zeros((), dtype=tl.float64)
        sxy_c = tl.zeros((), dtype=tl.float64)
        syy_c = tl.zeros((), dtype=tl.float64)
        sxz_c = tl.zeros((), dtype=tl.float64)
        syz_c = tl.zeros((), dtype=tl.float64)

        for r0 in range(0, R, BLOCK_R):
            r_offs = r0 + tl.arange(0, BLOCK_R)
            m = r_offs < R
            p_off = (base_br + r_offs) * 3
            px = tl.load(pts_ptr + p_off + 0, mask=m, other=0.0)
            py = tl.load(pts_ptr + p_off + 1, mask=m, other=0.0)
            pz = tl.load(pts_ptr + p_off + 2, mask=m, other=0.0)
            fin = (
                (tl.abs(px) < float("inf"))
                & (tl.abs(py) < float("inf"))
                & (tl.abs(pz) < float("inf"))
            )
            px = tl.where(fin, px, 0.0)
            py = tl.where(fin, py, 0.0)
            pz = tl.where(fin, pz, 0.0)
            hit = tl.load(hit_ptr + base_br + r_offs, mask=m, other=0) != 0
            if HAS_VALID:
                val = tl.load(valid_ptr + base_br + r_offs, mask=m, other=0) != 0
                vh = m & fin & hit & val
            else:
                vh = m & fin & hit
            r_xy = _tl_libdevice.hypot(px, py)
            cand = vh & (r_xy <= max_range) & (tl.abs(pz) <= 0.16)
            sub1 = cand & (pz <= z_cut)

            wc = cand.to(tl.float64)
            ws = sub1.to(tl.float64)
            xd = px.to(tl.float64)
            yd = py.to(tl.float64)
            zd = pz.to(tl.float64)

            xwc = xd * wc
            ywc = yd * wc
            zwc = zd * wc
            n_c += tl.sum(wc, axis=0)
            sx_c += tl.sum(xwc, axis=0)
            sy_c += tl.sum(ywc, axis=0)
            sz_c += tl.sum(zwc, axis=0)
            sxx_c += tl.sum(xwc * xd, axis=0)
            sxy_c += tl.sum(xwc * yd, axis=0)
            syy_c += tl.sum(ywc * yd, axis=0)
            sxz_c += tl.sum(xwc * zd, axis=0)
            syz_c += tl.sum(ywc * zd, axis=0)

            xws = xd * ws
            yws = yd * ws
            zws = zd * ws
            n_s += tl.sum(ws, axis=0)
            sx_s += tl.sum(xws, axis=0)
            sy_s += tl.sum(yws, axis=0)
            sz_s += tl.sum(zws, axis=0)
            sxx_s += tl.sum(xws * xd, axis=0)
            sxy_s += tl.sum(xws * yd, axis=0)
            syy_s += tl.sum(yws * yd, axis=0)
            sxz_s += tl.sum(xws * zd, axis=0)
            syz_s += tl.sum(yws * zd, axis=0)

        use_s = n_s >= min_pts.to(tl.float64)
        a1, b1, c1 = _solve_3x3_f64(
            tl.where(use_s, n_s, n_c),
            tl.where(use_s, sx_s, sx_c),
            tl.where(use_s, sy_s, sy_c),
            tl.where(use_s, sz_s, sz_c),
            tl.where(use_s, sxx_s, sxx_c),
            tl.where(use_s, sxy_s, sxy_c),
            tl.where(use_s, syy_s, syy_c),
            tl.where(use_s, sxz_s, sxz_c),
            tl.where(use_s, syz_s, syz_c),
        )
        a1f = a1.to(tl.float32)
        b1f = b1.to(tl.float32)
        c1f = c1.to(tl.float32)

        n_i = tl.zeros((), dtype=tl.float64)
        sx_i = tl.zeros((), dtype=tl.float64)
        sy_i = tl.zeros((), dtype=tl.float64)
        sz_i = tl.zeros((), dtype=tl.float64)
        sxx_i = tl.zeros((), dtype=tl.float64)
        sxy_i = tl.zeros((), dtype=tl.float64)
        syy_i = tl.zeros((), dtype=tl.float64)
        sxz_i = tl.zeros((), dtype=tl.float64)
        syz_i = tl.zeros((), dtype=tl.float64)

        for r0 in range(0, R, BLOCK_R):
            r_offs = r0 + tl.arange(0, BLOCK_R)
            m = r_offs < R
            p_off = (base_br + r_offs) * 3
            px = tl.load(pts_ptr + p_off + 0, mask=m, other=0.0)
            py = tl.load(pts_ptr + p_off + 1, mask=m, other=0.0)
            pz = tl.load(pts_ptr + p_off + 2, mask=m, other=0.0)
            fin = (
                (tl.abs(px) < float("inf"))
                & (tl.abs(py) < float("inf"))
                & (tl.abs(pz) < float("inf"))
            )
            px = tl.where(fin, px, 0.0)
            py = tl.where(fin, py, 0.0)
            pz = tl.where(fin, pz, 0.0)
            hit = tl.load(hit_ptr + base_br + r_offs, mask=m, other=0) != 0
            if HAS_VALID:
                val = tl.load(valid_ptr + base_br + r_offs, mask=m, other=0) != 0
                vh = m & fin & hit & val
            else:
                vh = m & fin & hit
            r_xy = _tl_libdevice.hypot(px, py)
            cand = vh & (r_xy <= max_range) & (tl.abs(pz) <= 0.16)
            res1 = tl.abs(pz - (a1f * px + b1f * py + c1f))
            inl = cand & (res1 <= 0.025)

            wi = inl.to(tl.float64)
            xd = px.to(tl.float64)
            yd = py.to(tl.float64)
            zd = pz.to(tl.float64)
            xwi = xd * wi
            ywi = yd * wi
            zwi = zd * wi
            n_i += tl.sum(wi, axis=0)
            sx_i += tl.sum(xwi, axis=0)
            sy_i += tl.sum(ywi, axis=0)
            sz_i += tl.sum(zwi, axis=0)
            sxx_i += tl.sum(xwi * xd, axis=0)
            sxy_i += tl.sum(xwi * yd, axis=0)
            syy_i += tl.sum(ywi * yd, axis=0)
            sxz_i += tl.sum(xwi * zd, axis=0)
            syz_i += tl.sum(ywi * zd, axis=0)

        a2, b2, c2 = _solve_3x3_f64(n_i, sx_i, sy_i, sz_i, sxx_i, sxy_i, syy_i, sxz_i, syz_i)
        ok = (n_i >= min_pts.to(tl.float64)) & (
            (tl.abs(a2) > 1e-6) | (tl.abs(b2) > 1e-6) | (tl.abs(c2) > 1e-6)
        )
        pa = tl.where(ok, a2, 0.0).to(tl.float32)
        pb = tl.where(ok, b2, 0.0).to(tl.float32)
        pc = tl.where(ok, c2, 0.0).to(tl.float32)

        tl.store(plane_ptr + b * 3 + 0, pa)
        tl.store(plane_ptr + b * 3 + 1, pb)
        tl.store(plane_ptr + b * 3 + 2, pc)
        tl.store(last_plane_ptr + b * 3 + 0, pa)
        tl.store(last_plane_ptr + b * 3 + 1, pb)
        tl.store(last_plane_ptr + b * 3 + 2, pc)

    @triton.jit
    def _integrate_hits_and_clear_kernel(
        orig_ptr,
        pts_ptr,
        hit_ptr,
        valid_ptr,
        active_ptr,
        plane_ptr,
        cell_z_clr_ptr,
        cnt_low_ptr,
        cnt_body_ptr,
        free_low_ptr,
        free_body_ptr,
        R,
        nx: tl.constexpr,
        ny: tl.constexpr,
        x_min,
        y_min,
        inv_res,
        z_base,
        z_slope,
        z_low_max,
        z_body_max,
        HAS_VALID: tl.constexpr,
        HAS_ACTIVE: tl.constexpr,
        APPLY_PLANE: tl.constexpr,
        IS_MID360: tl.constexpr,
        ENABLE_CLEAR: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        b = tl.program_id(0)
        if HAS_ACTIVE:  # noqa: SIM102
            if tl.load(active_ptr + b) == 0:
                return

        rb = tl.program_id(1)
        r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        m = r_offs < R

        ox = tl.load(orig_ptr + b * 3 + 0)
        oy = tl.load(orig_ptr + b * 3 + 1)
        oz = tl.load(orig_ptr + b * 3 + 2)

        base_br = b * R
        p_off = (base_br + r_offs) * 3
        px = tl.load(pts_ptr + p_off + 0, mask=m, other=0.0)
        py = tl.load(pts_ptr + p_off + 1, mask=m, other=0.0)
        pz = tl.load(pts_ptr + p_off + 2, mask=m, other=0.0)

        fin = (
            (tl.abs(px) < float("inf"))
            & (tl.abs(py) < float("inf"))
            & (tl.abs(pz) < float("inf"))
        )
        px = tl.where(fin, px, 0.0)
        py = tl.where(fin, py, 0.0)
        pz = tl.where(fin, pz, 0.0)

        hit = tl.load(hit_ptr + base_br + r_offs, mask=m, other=0) != 0
        if HAS_VALID:
            valid = (tl.load(valid_ptr + base_br + r_offs, mask=m, other=0) != 0) & fin & m
        else:
            valid = fin & m

        if APPLY_PLANE:
            ga = tl.load(plane_ptr + b * 3 + 0)
            gb = tl.load(plane_ptr + b * 3 + 1)
            gc = tl.load(plane_ptr + b * 3 + 2)
            oz = oz - (ga * ox + gb * oy + gc)
            pz = pz - (ga * px + gb * py + gc)

        ix = tl.floor((px - x_min) * inv_res).to(tl.int32)
        iy = tl.floor((py - y_min) * inv_res).to(tl.int32)
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        is_hit = valid & hit & inside
        r_hit = _tl_libdevice.hypot(px, py)
        thresh = z_base + z_slope * r_hit
        idx = ix * ny + iy
        base_cell = b * (nx * ny)

        is_low = is_hit & (pz >= thresh) & (pz <= z_low_max)
        is_body = is_hit & (pz > z_low_max) & (pz <= z_body_max)
        is_gnd = is_hit & (pz >= -0.20) & (pz < thresh)

        if IS_MID360:
            tl.store(cnt_low_ptr + base_cell + idx, 1, mask=is_low)
            tl.store(cnt_body_ptr + base_cell + idx, 1, mask=is_body)
        else:
            tl.atomic_add(cnt_low_ptr + base_cell + idx, 1, mask=is_low)
            tl.atomic_add(cnt_body_ptr + base_cell + idx, 1, mask=is_body)
        tl.store(free_low_ptr + base_cell + idx, 1, mask=is_gnd)

        if ENABLE_CLEAR:
            dx = px - ox
            dy = py - oy
            dz = pz - oz
            length = _tl_libdevice.hypot(dx, dy)
            limit = tl.where(hit, tl.maximum(length - 0.06, 0.0), tl.minimum(length, 3.75))
            ray_ok = valid & (length > 0.10)
            safe_len = tl.maximum(length, 1e-8)
            max_lim = tl.max(tl.where(ray_ok, limit, 0.0), axis=0)

            for s in range(1, 59):
                step_d = s * 0.065
                if step_d < max_lim:
                    along = ray_ok & (step_d < limit)
                    frac = step_d / safe_len
                    sx = ox + dx * frac
                    sy = oy + dy * frac
                    sz = oz + dz * frac
                    ix_s = tl.floor((sx - x_min) * inv_res).to(tl.int32)
                    iy_s = tl.floor((sy - y_min) * inv_res).to(tl.int32)
                    act_s = along & (ix_s >= 0) & (ix_s < nx) & (iy_s >= 0) & (iy_s < ny)
                    idx_s = ix_s * ny + iy_s
                    z_clr = tl.load(cell_z_clr_ptr + idx_s, mask=act_s, other=0.0)
                    m_low = act_s & (sz >= z_clr) & (sz <= z_low_max)
                    m_body = act_s & (sz > z_low_max) & (sz <= z_body_max)
                    tl.store(free_low_ptr + base_cell + idx_s, 1, mask=m_low)
                    tl.store(free_body_ptr + base_cell + idx_s, 1, mask=m_body)

    @triton.jit
    def _update_log_odds_kernel(
        cnt_low_ptr,
        cnt_body_ptr,
        free_low_ptr,
        free_body_ptr,
        near_ptr,
        active_ptr,
        l_low_ptr,
        l_body_ptr,
        vis_ptr,
        scan_ptr,
        batch,
        cells,
        l_min,
        l_max,
        l_free,
        l_hit_mid,
        l_hit_near_multi,
        l_hit_single,
        HAS_ACTIVE: tl.constexpr,
        IS_MID360: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        if HAS_ACTIVE:  # noqa: SIM102
            if tl.load(active_ptr + b) == 0:
                return
        cb = tl.program_id(1)
        offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        m = offs < cells
        g_offs = b * cells + offs
        stride_bin = batch * cells

        c_low = tl.load(cnt_low_ptr + g_offs, mask=m, other=0)
        c_body = tl.load(cnt_body_ptr + g_offs, mask=m, other=0)
        f_low = tl.load(free_low_ptr + g_offs, mask=m, other=0) != 0
        f_body = tl.load(free_body_ptr + g_offs, mask=m, other=0) != 0

        # Reset scratch buffers in-place for next scan
        tl.store(cnt_low_ptr + g_offs, 0, mask=m)
        tl.store(cnt_body_ptr + g_offs, 0, mask=m)
        tl.store(free_low_ptr + g_offs, 0, mask=m)
        tl.store(free_body_ptr + g_offs, 0, mask=m)

        occ_low = c_low > 0
        occ_body = c_body > 0

        if IS_MID360:
            inc_low = tl.where(occ_low, l_hit_mid, 0.0)
            inc_body = tl.where(occ_body, l_hit_mid, 0.0)
        else:
            near = tl.load(near_ptr + offs, mask=m, other=0) != 0
            inc_low = tl.where(
                occ_low, tl.where(near & (c_low >= 2), l_hit_near_multi, l_hit_single), 0.0
            )
            inc_body = tl.where(
                occ_body, tl.where(near & (c_body >= 2), l_hit_near_multi, l_hit_single), 0.0
            )

        fl = f_low & (~occ_low)
        fb = f_body & (~occ_body)

        l_low = tl.load(l_low_ptr + g_offs, mask=m, other=0.0)
        l_body = tl.load(l_body_ptr + g_offs, mask=m, other=0.0)
        vis = tl.load(vis_ptr + g_offs, mask=m, other=0.0)

        nl = tl.minimum(tl.maximum(l_low + inc_low - tl.where(fl, l_free, 0.0), l_min), l_max)
        nb = tl.minimum(tl.maximum(l_body + inc_body - tl.where(fb, l_free, 0.0), l_min), l_max)
        obs = occ_low | occ_body | f_low | f_body
        nv = tl.where(obs, 1.0, vis)

        tl.store(l_low_ptr + g_offs, nl, mask=m)
        tl.store(l_body_ptr + g_offs, nb, mask=m)
        tl.store(vis_ptr + g_offs, nv, mask=m)

        prev_sl0 = tl.load(scan_ptr + 0 * stride_bin + g_offs, mask=m, other=0.0)
        prev_sb0 = tl.load(scan_ptr + 1 * stride_bin + g_offs, mask=m, other=0.0)
        tl.store(scan_ptr + 0 * stride_bin + g_offs, tl.where(occ_low, 1.0, prev_sl0), mask=m)
        tl.store(scan_ptr + 1 * stride_bin + g_offs, tl.where(occ_body, 1.0, prev_sb0), mask=m)

    @triton.jit
    def _sync_occ_and_masks_kernel(
        l_low_ptr,
        l_body_ptr,
        vis_ptr,
        scan_ptr,
        occ_low_ptr,
        occ_body_ptr,
        local_grid_ptr,
        masks_2b_ptr,
        batch,
        cells,
        thr,
        CHANNELS: tl.constexpr,
        SYNC_OCC: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        cb = tl.program_id(1)
        offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        m = offs < cells
        g_offs = b * cells + offs
        stride_bin = batch * cells

        if SYNC_OCC:
            ol = _tl_libdevice.tanh(0.5 * tl.load(l_low_ptr + g_offs, mask=m, other=0.0))
            ob = _tl_libdevice.tanh(0.5 * tl.load(l_body_ptr + g_offs, mask=m, other=0.0))
            tl.store(occ_low_ptr + g_offs, ol, mask=m)
            tl.store(occ_body_ptr + g_offs, ob, mask=m)
        else:
            ol = tl.load(occ_low_ptr + g_offs, mask=m, other=0.0)
            ob = tl.load(occ_body_ptr + g_offs, mask=m, other=0.0)

        vis = tl.load(vis_ptr + g_offs, mask=m, other=0.0)

        lg_base = b * CHANNELS * cells + offs
        tl.store(local_grid_ptr + lg_base + 0 * cells, ol, mask=m)
        tl.store(local_grid_ptr + lg_base + 1 * cells, ob, mask=m)
        tl.store(local_grid_ptr + lg_base + 3 * cells, vis, mask=m)
        for k in tl.static_range(6):
            sv = tl.load(scan_ptr + k * stride_bin + g_offs, mask=m, other=0.0)
            tl.store(local_grid_ptr + lg_base + (4 + k) * cells, sv, mask=m)

        vis_ok = vis > 0.0
        m_body = (ob > thr) & vis_ok
        m_union = m_body | ((ol > thr) & vis_ok)

        tl.store(masks_2b_ptr + g_offs, m_union.to(tl.uint8), mask=m)
        tl.store(masks_2b_ptr + (b + batch) * cells + offs, m_body.to(tl.uint8), mask=m)

    @triton.jit
    def _sample_bilinear_esdf_kernel(
        field_ptr,
        xy_ptr,
        out_ptr,
        n_q,
        nx: tl.constexpr,
        ny: tl.constexpr,
        x_min,
        y_min,
        res,
        BLOCK_Q: tl.constexpr,
    ):
        b = tl.program_id(0)
        qb = tl.program_id(1)
        q = qb * BLOCK_Q + tl.arange(0, BLOCK_Q)
        m = q < n_q

        xy_off = (b * n_q + q) * 2
        x = tl.load(xy_ptr + xy_off + 0, mask=m, other=0.0)
        y = tl.load(xy_ptr + xy_off + 1, mask=m, other=0.0)

        fx = (x - x_min) / res - 0.5
        fy = (y - y_min) / res - 0.5
        oob = (fx < -0.5) | (fx >= nx - 0.5) | (fy < -0.5) | (fy >= ny - 0.5)

        fx_c = tl.minimum(tl.maximum(fx, 0.0), float(nx - 1))
        fy_c = tl.minimum(tl.maximum(fy, 0.0), float(ny - 1))
        ix = tl.minimum(tl.maximum(fx_c.to(tl.int32), 0), nx - 2)
        iy = tl.minimum(tl.maximum(fy_c.to(tl.int32), 0), ny - 2)
        u = fx_c - ix.to(tl.float32)
        v = fy_c - iy.to(tl.float32)

        f_base = b * (nx * ny)
        in_b = m & (~oob)
        a = tl.load(field_ptr + f_base + ix * ny + iy, mask=in_b, other=1.0)
        bv = tl.load(field_ptr + f_base + (ix + 1) * ny + iy, mask=in_b, other=1.0)
        c = tl.load(field_ptr + f_base + ix * ny + (iy + 1), mask=in_b, other=1.0)
        d = tl.load(field_ptr + f_base + (ix + 1) * ny + (iy + 1), mask=in_b, other=1.0)

        dist = (1.0 - u) * ((1.0 - v) * a + v * c) + u * ((1.0 - v) * bv + v * d)
        dist = tl.where(oob, 1.0, dist)
        tl.store(out_ptr + b * n_q + q, dist, mask=m)


# ---------------------------------------------------------------------------
# Exact Batched Zero-Sync 2-Pass Parabolic ESDF on GPU/CPU
# ---------------------------------------------------------------------------


def _edt_pass1_x_sq_torch(target: torch.Tensor, idx_x: torch.Tensor, sentinel: float) -> torch.Tensor:
    """Exact 1D squared distance along dim=1 to nearest True cell in ``target (B, Nx, Ny)``."""
    nx = target.shape[1]
    neg_inf = -2 * nx - 8
    pos_inf = 3 * nx + 8

    pos_l = torch.where(target, idx_x, neg_inf)
    left = torch.cummax(pos_l, dim=1).values

    pos_r = torch.where(target.flip(1), idx_x.flip(1), pos_inf)
    right = torch.cummin(pos_r, dim=1).values.flip(1)

    d = torch.minimum(idx_x - left, right - idx_x).to(torch.float32)
    g = d * d
    col_has_target = target.any(dim=1, keepdim=True)
    return torch.where(col_has_target, g, sentinel)


def _edt_pass2_y_sq_torch(g_x: torch.Tensor, d2_y: torch.Tensor) -> torch.Tensor:
    """Exact chunked 2nd-pass parabolic minimization ``min_{y'} (g[b, x, y'] + (y - y')^2)``."""
    batch, nx, ny = g_x.shape
    # Cap temporary (B, Nx, chunk, Ny) buffer to ~64 MB in float32 (16M elements).
    denom = max(1, batch * nx * ny)
    chunk = max(1, min(ny, (16 * 1024 * 1024) // denom))
    if chunk >= ny:
        return (g_x.unsqueeze(2) + d2_y.unsqueeze(0).unsqueeze(0)).amin(dim=-1)

    d2 = torch.empty_like(g_x)
    g_exp = g_x.unsqueeze(2)
    for y0 in range(0, ny, chunk):
        y1 = min(ny, y0 + chunk)
        d2[:, :, y0:y1] = (g_exp + d2_y[y0:y1].unsqueeze(0).unsqueeze(0)).amin(dim=-1)
    return d2


def _batched_esdf_2d_triton(
    occ_u8: torch.Tensor,
    vis_f32: torch.Tensor | None,
    *,
    resolution: float,
    empty_val: float,
    full_val: float,
    g_ext: torch.Tensor | None = None,
    g_int: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, nx, ny = occ_u8.shape
    dev = occ_u8.device
    if batch == 0:
        return torch.empty((0, nx, ny), device=dev, dtype=torch.float32)
    if g_ext is None:
        g_ext = torch.empty((batch, nx, ny), device=dev, dtype=torch.float32)
    if g_int is None:
        g_int = torch.empty((batch, nx, ny), device=dev, dtype=torch.float32)
    if out is None:
        out = torch.empty((batch, nx, ny), device=dev, dtype=torch.float32)

    has_vis = vis_f32 is not None
    vis_arg = vis_f32 if has_vis else occ_u8
    bx = triton.next_power_of_2(max(16, nx))
    by = triton.next_power_of_2(max(8, ny))
    block_y1 = min(16, by)
    tile_k = min(8, by)
    sentinel = float(max(1e9, 4.0 * (nx * nx + ny * ny)))

    with torch.cuda.device(dev):
        _esdf_pass1_x_kernel[(batch, triton.cdiv(ny, block_y1))](
            occ_u8,
            vis_arg,
            g_ext,
            g_int,
            nx,
            ny,
            sentinel,
            HAS_VIS=has_vis,
            BLOCK_X=bx,
            BLOCK_Y=block_y1,
        )
        _esdf_pass2_y_kernel[(batch, nx)](
            g_ext,
            g_int,
            out,
            nx,
            ny,
            float(resolution),
            float(empty_val),
            float(full_val),
            sentinel,
            BLOCK_Y=by,
            TILE_K=tile_k,
        )
    return out


def batched_esdf_2d_torch(
    occ_mask: torch.Tensor,
    vis_conf: torch.Tensor | None = None,
    *,
    resolution: float = EGO_GRID_RES_M,
    empty_val: float = 1.0,
    full_val: float = -0.5,
) -> torch.Tensor:
    """Exact zero-sync batched 2-pass parabolic 2D Euclidean Signed Distance Field.

    Matches :func:`supermimic.planner.ego_grid.compute_esdf_2d_np` to ``< 1e-6`` with zero
    GPU->CPU synchronizations.

    Parameters
    ----------
    occ_mask:
        ``(B, Nx, Ny)`` (or ``(Nx, Ny)``) boolean occupancy mask.
    vis_conf:
        Optional ``(B, Nx, Ny)`` (or ``(Nx, Ny)``) float32 visibility confidence; cells with
        ``vis_conf <= 0`` are treated as free/unobserved.
    resolution:
        Cell width in meters (default ``0.07``).
    empty_val:
        Fill value [m] for grids with zero occupied cells (default ``+1.0``).
    full_val:
        Fill value [m] for grids where every cell is occupied (default ``-0.5``).
    """
    squeeze_batch = occ_mask.ndim == 2
    if occ_mask.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D occ_mask, got shape {tuple(occ_mask.shape)}.")

    occ = occ_mask.to(torch.bool)
    if squeeze_batch:
        occ = occ.unsqueeze(0)
    _, nx, ny = occ.shape
    dev = occ.device

    if _HAS_TRITON and dev.type == "cuda" and nx <= 128 and ny <= 128:
        occ_u8 = occ.contiguous().view(torch.uint8)
        if vis_conf is not None:
            vc = vis_conf.unsqueeze(0) if vis_conf.ndim == 2 else vis_conf
            vc_f32 = vc.to(device=dev, dtype=torch.float32).contiguous()
        else:
            vc_f32 = None
        esdf = _batched_esdf_2d_triton(
            occ_u8,
            vc_f32,
            resolution=resolution,
            empty_val=empty_val,
            full_val=full_val,
        )
        return esdf.squeeze(0) if squeeze_batch else esdf

    if vis_conf is not None:
        vc = vis_conf.unsqueeze(0) if vis_conf.ndim == 2 else vis_conf
        occ = occ & (vc > 0.0)

    idx_x, _ = _get_torch_edt_tables(dev, nx)
    _, d2_y = _get_torch_edt_tables(dev, ny)
    sentinel = float(max(1e9, 4.0 * (nx * nx + ny * ny)))

    g_ext = _edt_pass1_x_sq_torch(occ, idx_x, sentinel)
    d2_ext = _edt_pass2_y_sq_torch(g_ext, d2_y)

    free = ~occ
    g_int = _edt_pass1_x_sq_torch(free, idx_x, sentinel)
    d2_int = _edt_pass2_y_sq_torch(g_int, d2_y)

    res_f = float(resolution)
    d_ext = torch.sqrt(d2_ext) * res_f
    d_int = torch.sqrt(d2_int) * res_f
    esdf = torch.where(occ, -d_int, d_ext)

    any_occ = occ.any(dim=(1, 2), keepdim=True)
    all_occ = occ.all(dim=(1, 2), keepdim=True)
    esdf = torch.where(all_occ, float(full_val), esdf)
    esdf = torch.where(any_occ, esdf, float(empty_val))

    return esdf.squeeze(0) if squeeze_batch else esdf


# ---------------------------------------------------------------------------
# Batched Zero-Sync DS-Exit Grid & Intent Shift Helpers
# ---------------------------------------------------------------------------


def shift_ego_grid_torch(grid: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Batched GPU equivalent of ``ego_sampler_np.shift_ego_grid``.

    Parameters
    ----------
    grid:
        ``(*lead, 12, 64, 64)`` float32 BEV grid tensor (rotates ``[10:12]`` when ``C >= 12``).
    delta:
        ``(*lead, 3)`` float32 pose shift ``(dx, dy, dpsi)`` of new frame in old frame.
    """
    if grid.ndim < 3:
        raise ValueError(f"Expected grid with at least 3 dims (C, Nx, Ny), got {tuple(grid.shape)}.")
    lead_shape = grid.shape[:-3]
    c_ch, nx, ny = grid.shape[-3:]
    n_batch = int(math.prod(lead_shape)) if lead_shape else 1

    grid_b = grid.reshape(n_batch, c_ch, nx, ny)
    delta_b = delta.to(device=grid.device, dtype=torch.float32).reshape(n_batch, 3)

    x_c, y_c = _get_shift_grid_centers(grid.device, nx, ny)
    dx = delta_b[:, 0].reshape(n_batch, 1, 1)
    dy = delta_b[:, 1].reshape(n_batch, 1, 1)
    c = torch.cos(delta_b[:, 2]).reshape(n_batch, 1, 1)
    s = torch.sin(delta_b[:, 2]).reshape(n_batch, 1, 1)

    x_old = dx + c * x_c - s * y_c
    y_old = dy + s * x_c + c * y_c
    ix = torch.floor((x_old - EGO_GRID_X_MIN) / EGO_GRID_RES_M).to(torch.long)
    iy = torch.floor((y_old - EGO_GRID_Y_MIN) / EGO_GRID_RES_M).to(torch.long)

    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat_idx = (ix.clamp(0, nx - 1) * ny + iy.clamp(0, ny - 1)).reshape(n_batch, 1, nx * ny)
    gathered = (
        grid_b.reshape(n_batch, c_ch, nx * ny)
        .gather(2, flat_idx.expand(n_batch, c_ch, nx * ny))
        .reshape(n_batch, c_ch, nx, ny)
    )

    default = torch.zeros_like(gathered)
    if c_ch > 2:
        default[:, 2] = 1.0
    shifted = torch.where(valid.unsqueeze(1), gathered, default)
    if c_ch >= 12:
        vx = shifted[:, 10]
        vy = shifted[:, 11]
        c_rot = c.to(dtype=shifted.dtype)
        s_rot = s.to(dtype=shifted.dtype)
        vx_new = torch.where(valid, c_rot * vx + s_rot * vy, 0.0)
        vy_new = torch.where(valid, -s_rot * vx + c_rot * vy, 0.0)
        if c_ch == 12:
            shifted = torch.cat((shifted[:, :10], vx_new.unsqueeze(1), vy_new.unsqueeze(1)), dim=1)
        else:
            shifted = torch.cat(
                (shifted[:, :10], vx_new.unsqueeze(1), vy_new.unsqueeze(1), shifted[:, 12:]),
                dim=1,
            )
    return shifted.reshape(*lead_shape, c_ch, nx, ny)


def rasterize_dynamic_vel_channels_torch(
    columns: torch.Tensor,
    stance_pos_td: torch.Tensor,
    stance_yaw_td: torch.Tensor,
    vis_conf: torch.Tensor,
    occ_low: torch.Tensor | None = None,
    occ_body: torch.Tensor | None = None,
    *,
    out_vel: torch.Tensor | None = None,
    speed_thresh_mps: float = 0.10,
    vel_norm_mps: float = EGO_VEL_NORM_MPS,
    occ_binary_thresh: float = 0.50,
    require_occ_visible: bool = True,
    vel_noise_std: float = 0.0,
    vel_drop_prob: float = 0.0,
    generator: torch.Generator | None = None,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Zero-sync vectorized rasterization of moving cylinder velocities into ``(B, 2, Nx, Ny)``.

    Matches :func:`supermimic.planner.ego_cpa_guard.rasterize_confirmed_vel_channels` in
    ``F_stance_td`` without touching occupancy or ``DualESDF``. When ``vis_conf`` is provided,
    unobserved cells (``vis_conf <= 0``) remain strictly ``0.0``. When ``require_occ_visible`` is
    True and ``occ_low``/``occ_body`` are supplied, cylinders lacking any visible occupied cell
    within ``r + EGO_GRID_RES_M`` are masked out to avoid leaking velocities behind walls.
    """
    bsz, nx, ny = vis_conf.shape
    dev = vis_conf.device
    if out_vel is None:
        out_vel = torch.zeros((bsz, 2, nx, ny), device=dev, dtype=torch.float32)
    else:
        out_vel.zero_()
    m_cyl = int(columns.shape[1])
    if bsz == 0 or m_cyl == 0:
        return out_vel

    x_c, y_c = _get_shift_grid_centers(dev, nx, ny)  # (Nx, Ny)
    c_st = torch.cos(stance_yaw_td).to(dtype=torch.float32).unsqueeze(-1)
    s_st = torch.sin(stance_yaw_td).to(dtype=torch.float32).unsqueeze(-1)
    dxy = columns[..., :2].to(dtype=torch.float32) - stance_pos_td[:, None, :2].to(dtype=torch.float32)
    cx_td = c_st * dxy[..., 0] + s_st * dxy[..., 1]
    cy_td = -s_st * dxy[..., 0] + c_st * dxy[..., 1]
    r_td = columns[..., 2].to(dtype=torch.float32)
    v_w = columns[..., 4:6].to(dtype=torch.float32)
    vx_td = c_st * v_w[..., 0] + s_st * v_w[..., 1]
    vy_td = -s_st * v_w[..., 0] + c_st * v_w[..., 1]

    thr_sq = float(speed_thresh_mps) ** 2
    moving = (r_td > 0.0) & ((vx_td * vx_td + vy_td * vy_td) > thr_sq)
    if vel_drop_prob > 0.0:
        keep = torch.rand((bsz, m_cyl), device=dev, generator=generator) >= float(vel_drop_prob)
        moving = moving & keep
    if vel_noise_std > 0.0:
        std_f = float(vel_noise_std)
        vx_td = vx_td + torch.randn((bsz, m_cyl), device=dev, generator=generator) * std_f
        vy_td = vy_td + torch.randn((bsz, m_cyl), device=dev, generator=generator) * std_f

    inv_norm = 1.0 / max(float(vel_norm_mps), 1e-6)
    vx_n = (vx_td * inv_norm).clamp(-1.0, 1.0)
    vy_n = (vy_td * inv_norm).clamp(-1.0, 1.0)

    vis_ok = vis_conf > 0.0
    occ_vis: torch.Tensor | None = None
    if require_occ_visible and occ_low is not None and occ_body is not None:
        occ_thr = float(occ_binary_thresh)
        occ_vis = ((occ_low > occ_thr) | (occ_body > occ_thr)) & vis_ok

    best_d2 = torch.full((bsz, nx, ny), float("inf"), device=dev, dtype=torch.float32)
    out_vx = out_vel[:, 0]
    out_vy = out_vel[:, 1]
    step = max(1, int(chunk_size))
    x_g = x_c.unsqueeze(0)  # (1, 1, Nx, 1)
    y_g = y_c.unsqueeze(0)  # (1, 1, 1, Ny)
    vis_u = vis_ok.unsqueeze(1)
    occ_u = None if occ_vis is None else occ_vis.unsqueeze(1)

    for s in range(0, m_cyl, step):
        e = min(s + step, m_cyl)
        dx = x_g - cx_td[:, s:e, None, None]
        dy = y_g - cy_td[:, s:e, None, None]
        d2 = dx * dx + dy * dy
        rk = r_td[:, s:e, None, None]
        mk = moving[:, s:e, None, None]
        in_disk = (d2 <= rk * rk) & mk & vis_u
        if occ_u is not None:
            r_vis = rk + float(EGO_GRID_RES_M)
            near_occ = ((d2 <= r_vis * r_vis) & occ_u).any(dim=(2, 3))
            in_disk = in_disk & near_occ[:, :, None, None]
        d2_masked = d2.masked_fill(~in_disk, float("inf"))
        chunk_d2, chunk_arg = d2_masked.min(dim=1)
        take = chunk_d2 < best_d2
        best_d2 = torch.where(take, chunk_d2, best_d2)
        c_vx = vx_n[:, s:e].gather(1, chunk_arg.reshape(bsz, -1)).reshape(bsz, nx, ny)
        c_vy = vy_n[:, s:e].gather(1, chunk_arg.reshape(bsz, -1)).reshape(bsz, nx, ny)
        out_vx.copy_(torch.where(take, c_vx, out_vx))
        out_vy.copy_(torch.where(take, c_vy, out_vy))
    return out_vel


def shift_ref_path_torch(ref_path: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Batched GPU equivalent of ``ego_sampler_np.shift_ref_path_np``.

    Parameters
    ----------
    ref_path:
        ``(*lead, 12, 5)`` float32 local reference waypoints ``[x, y, cos_psi, sin_psi, is_terminal]``.
    delta:
        ``(*lead, 3)`` float32 pose shift ``(dx, dy, dpsi)`` of new frame in old frame.
    """
    if ref_path.ndim < 2 or ref_path.shape[-1] != EGO_PATH_WAYPOINT_DIM:
        raise ValueError(
            f"Expected ref_path with shape (*lead, N, {EGO_PATH_WAYPOINT_DIM}), "
            f"got {tuple(ref_path.shape)}."
        )
    if delta.shape[-1] != 3:
        raise ValueError(f"Expected delta with trailing dim 3, got {tuple(delta.shape)}.")

    d = delta.to(device=ref_path.device, dtype=ref_path.dtype)
    c = torch.cos(d[..., 2]).unsqueeze(-1)
    s = torch.sin(d[..., 2]).unsqueeze(-1)
    px = ref_path[..., 0] - d[..., 0].unsqueeze(-1)
    py = ref_path[..., 1] - d[..., 1].unsqueeze(-1)
    cx = ref_path[..., 2]
    cy = ref_path[..., 3]

    shifted = ref_path.clone()
    shifted[..., 0] = c * px + s * py
    shifted[..., 1] = -s * px + c * py
    shifted[..., 2] = c * cx + s * cy
    shifted[..., 3] = -s * cx + c * cy
    return shifted


# ---------------------------------------------------------------------------
# Batched Zero-Sync GPU SE(2) Path Cursor & 5D Reference Slicing
# ---------------------------------------------------------------------------


def _wrap_to_pi_torch(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def sample_path_point_at_s_torch(
    path_xy: torch.Tensor,
    path_psi: torch.Tensor,
    path_s: torch.Tensor,
    path_len: torch.Tensor,
    s_query: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync batched SE(2) polyline evaluation at arc-length ``s_query``."""
    b, k = path_psi.shape
    dev = path_xy.device
    dtype = path_xy.dtype
    squeeze_q = s_query.ndim == 1
    s_q = (s_query.unsqueeze(1) if squeeze_q else s_query).to(device=dev, dtype=dtype)
    m = s_q.shape[1]

    last_idx = (path_len.to(device=dev, dtype=torch.long) - 1).clamp(0, k - 1)
    s_start = path_s[:, 0:1].to(device=dev, dtype=dtype)
    s_end = torch.gather(path_s.to(device=dev, dtype=dtype), 1, last_idx.unsqueeze(1))

    xy_end = torch.gather(
        path_xy.to(device=dev, dtype=dtype),
        1,
        last_idx.view(b, 1, 1).expand(b, 1, 2),
    )
    psi_end = torch.gather(path_psi.to(device=dev, dtype=dtype), 1, last_idx.unsqueeze(1))

    if k == 1:
        xy = xy_end.expand(b, m, 2).clone()
        psi = psi_end.expand(b, m).clone()
        return (xy.squeeze(1), psi.squeeze(1)) if squeeze_q else (xy, psi)

    k_idx = torch.arange(k, device=dev, dtype=torch.long).unsqueeze(0)
    s_eff = torch.where(k_idx <= last_idx.unsqueeze(1), path_s.to(device=dev, dtype=dtype), s_end)
    s_clamped = torch.clamp(s_q, min=s_start, max=s_end)

    idx_hi = torch.minimum(
        torch.searchsorted(s_eff, s_clamped, right=True).clamp_min(1),
        last_idx.clamp_min(1).unsqueeze(1),
    )
    idx_lo = idx_hi - 1

    s_a = torch.gather(s_eff, 1, idx_lo)
    s_b = torch.gather(s_eff, 1, idx_hi)
    ds_seg = s_b - s_a
    safe_ds = torch.where(ds_seg > 1e-12, ds_seg, torch.ones_like(ds_seg))
    alpha = torch.where(ds_seg > 1e-12, (s_clamped - s_a) / safe_ds, torch.zeros_like(ds_seg)).clamp(
        0.0, 1.0
    )

    is_single = (path_len.to(device=dev) <= 1).unsqueeze(1)
    idx_lo = torch.where(is_single, torch.zeros_like(idx_lo), idx_lo)
    alpha = torch.where(is_single, torch.zeros_like(alpha), alpha)

    xy_t = path_xy.to(device=dev, dtype=dtype)
    psi_t = path_psi.to(device=dev, dtype=dtype)
    xy_a = torch.gather(xy_t, 1, idx_lo.unsqueeze(-1).expand(b, m, 2))
    xy_b = torch.gather(xy_t, 1, idx_hi.unsqueeze(-1).expand(b, m, 2))
    psi_a = torch.gather(psi_t, 1, idx_lo)
    psi_b = torch.gather(psi_t, 1, idx_hi)

    xy = xy_a + alpha.unsqueeze(-1) * (xy_b - xy_a)
    psi = _wrap_to_pi_torch(psi_a + alpha * _wrap_to_pi_torch(psi_b - psi_a))

    at_end = is_single | (s_clamped >= (s_end - 1e-9))
    xy = torch.where(at_end.unsqueeze(-1), xy_end.expand(b, m, 2), xy)
    psi = torch.where(at_end, psi_end.expand(b, m), psi)
    return (xy.squeeze(1), psi.squeeze(1)) if squeeze_q else (xy, psi)


def project_se2_cursor_torch(
    xy_w: torch.Tensor,
    yaw_w: torch.Tensor,
    path_xy: torch.Tensor,
    path_psi: torch.Tensor,
    path_s: torch.Tensor,
    path_len: torch.Tensor,
    s_cursor: torch.Tensor,
    *,
    search_ahead_m: float = 1.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync batched SE(2) cursor projection returning ``(s_new, e_lat, e_psi, target_psi)``."""
    _b, k = path_psi.shape
    dev = path_xy.device
    dtype = path_xy.dtype
    xy_q = xy_w[:, :2].to(device=dev, dtype=dtype)
    yaw_q = yaw_w.to(device=dev, dtype=dtype)
    xy_t = path_xy.to(device=dev, dtype=dtype)
    psi_t = path_psi.to(device=dev, dtype=dtype)
    s_t = path_s.to(device=dev, dtype=dtype)
    plen = path_len.to(device=dev, dtype=torch.long)

    last_idx = (plen - 1).clamp(0, k - 1)
    s_start = s_t[:, 0]
    s_end = torch.gather(s_t, 1, last_idx.unsqueeze(1)).squeeze(1)
    s_lo = torch.clamp(s_cursor.to(device=dev, dtype=dtype), min=s_start, max=s_end)
    s_hi = torch.maximum(torch.clamp(s_lo + float(search_ahead_m), min=s_start, max=s_end), s_lo)

    s_new = s_lo
    if k > 1:
        a, b = s_t[:, :-1], s_t[:, 1:]
        valid = (
            (torch.arange(k - 1, device=dev) < last_idx[:, None])
            & (b >= s_lo[:, None])
            & (a <= s_hi[:, None])
        )
        ds = (b - a).clamp_min(1e-12)
        t0 = ((s_lo[:, None] - a) / ds).clamp(0, 1)
        t1 = ((s_hi[:, None] - a) / ds).clamp(0, 1)
        dxy = xy_t[:, 1:] - xy_t[:, :-1]
        delta = xy_q[:, None] - xy_t[:, :-1]
        dp = _wrap_to_pi_torch(psi_t[:, 1:] - psi_t[:, :-1])
        ap = _wrap_to_pi_torch(yaw_q[:, None] - psi_t[:, :-1])
        chord2 = dxy.square().sum(-1)
        weight = 0.25 * (chord2 < 1e-12).to(dtype)
        t = ((delta * dxy).sum(-1) + weight * ap * dp) / (chord2 + weight * dp.square()).clamp_min(
            1e-12
        )
        t = t.clamp(min=t0, max=t1)
        err = (delta - t[..., None] * dxy).square().sum(-1) + weight * (ap - t * dp).square()
        best = err.masked_fill(~valid, torch.inf).argmin(-1, keepdim=True)
        s_new = (a + t * (b - a)).gather(1, best).squeeze(1).clamp(min=s_lo, max=s_hi)
    target_xy, target_psi = sample_path_point_at_s_torch(xy_t, psi_t, s_t, plen, s_new)
    e_lat = (target_xy - xy_q).norm(dim=-1)
    e_psi = _wrap_to_pi_torch(yaw_q - target_psi)
    return s_new, e_lat, e_psi, target_psi


def slice_ref_path_5d_torch(
    path_xy: torch.Tensor,
    path_psi: torch.Tensor,
    path_s: torch.Tensor,
    path_len: torch.Tensor,
    p_td_xy: torch.Tensor,
    psi_td: torch.Tensor,
    s_cursor: torch.Tensor,
    *,
    is_terminal: torch.Tensor,
    stop_req: torch.Tensor | None = None,
    p_mid_xy: torch.Tensor | None = None,
    mid_yaw: torch.Tensor | None = None,
    lookahead_m: float | torch.Tensor = EGO_PATH_LOOKAHEAD_M,
) -> torch.Tensor:
    """Zero-sync batched GPU equivalent of ``path_utils.resample_ref_path_5d_np`` -> ``(B, 12, 5)``."""
    b, k = path_psi.shape
    dev = path_xy.device
    dtype = torch.float32
    plen = path_len.to(device=dev, dtype=torch.long)
    # Normalize compatibility stop requests to padded two-knot terminal paths.
    if stop_req is not None:
        mask = stop_req.to(device=dev, dtype=torch.bool)
        anchor = p_td_xy if p_mid_xy is None else p_mid_xy
        heading = psi_td if mid_yaw is None else mid_yaw
        path_xy = torch.where(mask[:, None, None], anchor[:, None, :2], path_xy)
        path_psi = torch.where(mask[:, None], heading[:, None], path_psi)
        path_s = torch.where(mask[:, None], 0.0, path_s)
        plen = torch.where(mask, min(2, k), plen)
        is_terminal = is_terminal | mask

    last_idx = (plen - 1).clamp(0, k - 1)
    s_end = torch.gather(path_s.to(device=dev, dtype=dtype), 1, last_idx.unsqueeze(1))

    u = torch.linspace(0.0, 1.0, EGO_PATH_NUM_WAYPOINTS, device=dev, dtype=dtype).unsqueeze(0)
    if isinstance(lookahead_m, torch.Tensor):
        lh_t = lookahead_m.to(device=dev, dtype=dtype).reshape(-1, 1)
        if lh_t.shape[0] == 1 and b > 1:
            lh_t = lh_t.expand(b, 1)
        offsets = u * lh_t
    else:
        offsets = u * float(lookahead_m)
    s_q = s_cursor.to(device=dev, dtype=dtype).unsqueeze(1) + offsets

    xy_w, psi_w = sample_path_point_at_s_torch(
        path_xy.to(device=dev, dtype=dtype),
        path_psi.to(device=dev, dtype=dtype),
        path_s.to(device=dev, dtype=dtype),
        plen,
        s_q,
    )
    at_end = (plen.unsqueeze(1) <= 1) | (s_q >= (s_end - 1e-5))

    p_td = p_td_xy[:, :2].to(device=dev, dtype=dtype)
    psi_td_f = psi_td.to(device=dev, dtype=dtype)
    dx_w = xy_w[..., 0] - p_td[:, 0:1]
    dy_w = xy_w[..., 1] - p_td[:, 1:2]
    c_td = torch.cos(psi_td_f).unsqueeze(1)
    s_td = torch.sin(psi_td_f).unsqueeze(1)
    x_loc = c_td * dx_w + s_td * dy_w
    y_loc = -s_td * dx_w + c_td * dy_w
    psi_loc = _wrap_to_pi_torch(psi_w - psi_td_f.unsqueeze(1))
    is_term_col = (at_end & is_terminal.to(device=dev, dtype=torch.bool).unsqueeze(1)).to(dtype)
    out = torch.stack((x_loc, y_loc, torch.cos(psi_loc), torch.sin(psi_loc), is_term_col), dim=-1)

    return out


def _solve_sym3x3_plane_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync batched regularized 3x3 symmetric SPD plane fit matching ``_solve_plane_3``.

    Reduces moment sums in float32 (fast on consumer GPUs) and solves the 3x3 symmetric SPD
    normal equations ``(X^T X + diag(0.25, 0.25, 1.0)) [a, b, c]^T = X^T z`` in float64 via
    exact symmetric cofactors (strictly SPD, zero cuSOLVER sync), then clamps to
    ``([-0.08, 0.08], [-0.08, 0.08], [-0.035, 0.035])``.
    """
    w = mask.to(torch.float32)
    xw = x * w
    yw = y * w
    zw = z * w

    n = w.sum(dim=1).to(torch.float64)
    sx = xw.sum(dim=1).to(torch.float64)
    sy = yw.sum(dim=1).to(torch.float64)
    sz = zw.sum(dim=1).to(torch.float64)
    a00 = (xw * xw).sum(dim=1).to(torch.float64) + 0.25
    a01 = (xw * yw).sum(dim=1).to(torch.float64)
    a11 = (yw * yw).sum(dim=1).to(torch.float64) + 0.25
    a02 = sx
    a12 = sy
    a22 = n + 1.0
    b0 = (xw * zw).sum(dim=1).to(torch.float64)
    b1 = (yw * zw).sum(dim=1).to(torch.float64)
    b2 = sz

    c00 = a11 * a22 - a12 * a12
    c01 = a12 * a02 - a01 * a22
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01

    det = a00 * c00 + a01 * c01 + a02 * c02
    valid = det.abs() > 1e-12
    inv_det = torch.where(valid, 1.0 / torch.where(valid, det, 1.0), 0.0)

    sol_a = ((c00 * b0 + c01 * b1 + c02 * b2) * inv_det).clamp(-0.08, 0.08)
    sol_b = ((c01 * b0 + c11 * b1 + c12 * b2) * inv_det).clamp(-0.08, 0.08)
    sol_c = ((c02 * b0 + c12 * b1 + c22 * b2) * inv_det).clamp(-0.035, 0.035)
    return sol_a, sol_b, sol_c


class BatchedTorchEgoGrid:
    """Zero-sync batched GPU 2.5D BEV grid matching :class:`LocalEgoGridBuilder`."""

    def __init__(
        self,
        batch: int,
        device: str | torch.device,
        cfg: LocalEgoGridCfg | None = None,
    ) -> None:
        self.batch: int = int(batch)
        self.device: torch.device = _normalize_device(device)
        self.cfg: LocalEgoGridCfg = LocalEgoGridCfg() if cfg is None else cfg
        self._use_triton: bool = _HAS_TRITON and self.device.type == "cuda"

        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        res = float(self.cfg.resolution)
        self._nx: int = nx
        self._ny: int = ny
        self._cells: int = nx * ny
        self._inv_res: float = float(np.float32(1.0 / res))

        ix = torch.arange(nx, device=self.device, dtype=torch.float32)
        iy = torch.arange(ny, device=self.device, dtype=torch.float32)
        cell_x_1d = float(self.cfg.x_min) + (ix + 0.5) * res
        cell_y_1d = float(self.cfg.y_min) + (iy + 0.5) * res
        self._cell_x_1d: torch.Tensor = cell_x_1d.contiguous()
        self._cell_y_1d: torch.Tensor = cell_y_1d.contiguous()
        gx, gy = torch.meshgrid(cell_x_1d, cell_y_1d, indexing="ij")
        self._cell_cx: torch.Tensor = gx.contiguous()  # (Nx, Ny)
        self._cell_cy: torch.Tensor = gy.contiguous()  # (Nx, Ny)
        self._cell_r: torch.Tensor = torch.hypot(gx, gy)  # (Nx, Ny)
        self._cell_z_clr_flat: torch.Tensor = (
            float(self.cfg.z_ground_clear_base) + float(self.cfg.z_ground_clear_slope) * self._cell_r
        ).reshape(-1).contiguous()
        self._near_d435_flat: torch.Tensor = (
            self._cell_r <= float(self.cfg.d435_near_range_m)
        ).reshape(-1).contiguous()
        self._near_d435_u8: torch.Tensor = self._near_d435_flat.view(torch.uint8)
        self._ray_steps_m: torch.Tensor = (
            torch.arange(1, 59, device=self.device, dtype=torch.float32) * 0.065
        ).reshape(1, 1, -1)
        self._xy_min: torch.Tensor = torch.tensor(
            (self.cfg.x_min, self.cfg.y_min), device=self.device, dtype=torch.float32
        )
        self._sizes: torch.Tensor = torch.tensor((nx, ny), device=self.device, dtype=torch.long)

        # Primary evidence state in F_stance_td (contiguous, mutated in-place on GPU)
        # Scan bins: [scan_low_t0, scan_body_t0, scan_low_t1, scan_body_t1, scan_low_t2, scan_body_t2]
        self.l_low: torch.Tensor = torch.zeros((self.batch, nx, ny), device=self.device, dtype=torch.float32)
        self.l_body: torch.Tensor = torch.zeros((self.batch, nx, ny), device=self.device, dtype=torch.float32)
        self.vis_conf: torch.Tensor = torch.zeros((self.batch, nx, ny), device=self.device, dtype=torch.float32)
        self._scan_bins: torch.Tensor = torch.zeros(
            (6, self.batch, nx, ny), device=self.device, dtype=torch.float32
        )
        self.scan_bin_elapsed: torch.Tensor = torch.zeros(
            (self.batch,), device=self.device, dtype=torch.float32
        )
        self.last_ground_plane: torch.Tensor = torch.zeros((self.batch, 3), device=self.device, dtype=torch.float32)

        # Lazily computed caches (guarded by Python flags — zero GPU sync)
        self._occ_low: torch.Tensor = torch.zeros((self.batch, nx, ny), device=self.device, dtype=torch.float32)
        self._occ_body: torch.Tensor = torch.zeros((self.batch, nx, ny), device=self.device, dtype=torch.float32)
        self._esdf_2b: torch.Tensor = torch.ones((2 * self.batch, nx, ny), device=self.device, dtype=torch.float32)
        self._esdf_low_union_m: torch.Tensor = self._esdf_2b[: self.batch]
        self._esdf_body_m: torch.Tensor = self._esdf_2b[self.batch :]
        self._local_grid: torch.Tensor = torch.zeros(
            (self.batch, EGO_GRID_CHANNELS, nx, ny), device=self.device, dtype=torch.float32
        )
        self._local_grid[:, 2].fill_(1.0)
        self._occ_dirty: bool = False
        self._esdf_dirty: bool = False
        self._scan_bins_dirty: bool = False

        # Reusable Triton scratch buffers (always zero between integrate_scan_torch calls)
        if self._use_triton:
            self._cnt_low: torch.Tensor | None = torch.zeros(
                (self.batch, self._cells), device=self.device, dtype=torch.int32
            )
            self._cnt_body: torch.Tensor | None = torch.zeros(
                (self.batch, self._cells), device=self.device, dtype=torch.int32
            )
            self._free_low: torch.Tensor | None = torch.zeros(
                (self.batch, self._cells), device=self.device, dtype=torch.uint8
            )
            self._free_body: torch.Tensor | None = torch.zeros(
                (self.batch, self._cells), device=self.device, dtype=torch.uint8
            )
            self._plane_buf: torch.Tensor | None = torch.zeros(
                (self.batch, 3), device=self.device, dtype=torch.float32
            )
            self._n_cand_buf: torch.Tensor | None = torch.zeros(
                (self.batch,), device=self.device, dtype=torch.int32
            )
            self._masks_2b: torch.Tensor | None = torch.empty(
                (2 * self.batch, nx, ny), device=self.device, dtype=torch.uint8
            )
            self._esdf_g_ext: torch.Tensor | None = torch.empty(
                (2 * self.batch, nx, ny), device=self.device, dtype=torch.float32
            )
            self._esdf_g_int: torch.Tensor | None = torch.empty(
                (2 * self.batch, nx, ny), device=self.device, dtype=torch.float32
            )
            self._z_sort_bufs: dict[int, torch.Tensor] = {}
            self._roll_buf: torch.Tensor | None = None
        else:
            self._cnt_low = None
            self._cnt_body = None
            self._free_low = None
            self._free_body = None
            self._plane_buf = None
            self._n_cand_buf = None
            self._masks_2b = None
            self._esdf_g_ext = None
            self._esdf_g_int = None
            self._z_sort_bufs = {}
            self._roll_buf = None

    def reset(self, mask: torch.Tensor | None = None) -> None:
        """Clear all envs or boolean ``(B,)`` masked envs with zero GPU->CPU sync."""
        if mask is None:
            self.l_low.zero_()
            self.l_body.zero_()
            self.vis_conf.zero_()
            self._scan_bins.zero_()
            self.scan_bin_elapsed.zero_()
            self.last_ground_plane.zero_()
            self._occ_low.zero_()
            self._occ_body.zero_()
            self._esdf_2b.fill_(1.0)
            self._local_grid.zero_()
            self._local_grid[:, 2].fill_(1.0)
            self._occ_dirty = False
            self._esdf_dirty = False
            self._scan_bins_dirty = False
            return

        m1 = mask.to(device=self.device, dtype=torch.bool).reshape(self.batch)
        m2 = m1.unsqueeze(-1)
        m3 = m2.unsqueeze(-1)
        self.l_low.masked_fill_(m3, 0.0)
        self.l_body.masked_fill_(m3, 0.0)
        self.vis_conf.masked_fill_(m3, 0.0)
        self._scan_bins.masked_fill_(m3.unsqueeze(0), 0.0)
        self.scan_bin_elapsed.masked_fill_(m1, 0.0)
        self.last_ground_plane.masked_fill_(m2, 0.0)
        self._occ_dirty = True
        self._esdf_dirty = True
        self._scan_bins_dirty = True

    def decay(self, dt: float, active_mask: torch.Tensor | None = None) -> None:
        """Decay visibility confidence, evict ``vis_conf < stale_vis_thresh``, and advance scan bins."""
        dt_f = float(dt)
        if dt_f <= 0.0:
            return
        factor = float(math.exp(-dt_f / max(float(self.cfg.tau_mem), 1e-3)))
        stale_thr = float(self.cfg.stale_vis_thresh)
        bin_dt = float(self.cfg.scan_bin_dt_s)

        if active_mask is None:
            new_el = self.scan_bin_elapsed + dt_f
            shifts = torch.floor((new_el + 1e-6) / bin_dt).to(torch.int32)
            self.scan_bin_elapsed = torch.where(
                shifts > 0, torch.clamp(new_el - shifts.to(torch.float32) * bin_dt, min=0.0), new_el
            )
        else:
            act1 = active_mask.to(device=self.device, dtype=torch.bool).reshape(self.batch)
            new_el = self.scan_bin_elapsed + dt_f
            shifts_cand = torch.floor((new_el + 1e-6) / bin_dt).to(torch.int32)
            shifts = torch.where(act1, shifts_cand, torch.zeros_like(shifts_cand))
            upd_el = torch.where(
                shifts_cand > 0,
                torch.clamp(new_el - shifts_cand.to(torch.float32) * bin_dt, min=0.0),
                new_el,
            )
            self.scan_bin_elapsed = torch.where(act1, upd_el, self.scan_bin_elapsed)

        if self._use_triton and self.batch > 0:
            has_act = active_mask is not None
            act_u8 = (
                active_mask.to(device=self.device, dtype=torch.bool).contiguous().view(torch.uint8)
                if has_act
                else self.vis_conf
            )
            block_c = 256
            with torch.cuda.device(self.device):
                _decay_grid_kernel[(self.batch, triton.cdiv(self._cells, block_c))](
                    self.l_low,
                    self.l_body,
                    self.vis_conf,
                    self._scan_bins,
                    shifts,
                    act_u8,
                    self.batch,
                    self._cells,
                    factor,
                    stale_thr,
                    HAS_ACTIVE=has_act,
                    BLOCK_C=block_c,
                )
            self._occ_dirty = True
            self._esdf_dirty = True
            self._scan_bins_dirty = True
            return

        if active_mask is None:
            new_vis = self.vis_conf * factor
            evict = new_vis < stale_thr
            self.vis_conf = torch.where(evict, 0.0, new_vis)
            self.l_low = torch.where(evict, 0.0, self.l_low)
            self.l_body = torch.where(evict, 0.0, self.l_body)
        else:
            act = active_mask.to(device=self.device, dtype=torch.bool).reshape(self.batch, 1, 1)
            new_vis = self.vis_conf * factor
            evict = new_vis < stale_thr
            self.vis_conf = torch.where(act, torch.where(evict, 0.0, new_vis), self.vis_conf)
            self.l_low = torch.where(act & evict, 0.0, self.l_low)
            self.l_body = torch.where(act & evict, 0.0, self.l_body)

        sh3 = shifts.reshape(self.batch, 1, 1)
        zeros_p = torch.zeros_like(self._scan_bins[0])
        old_0 = self._scan_bins[0].clone()
        old_1 = self._scan_bins[1].clone()
        old_2 = self._scan_bins[2].clone()
        old_3 = self._scan_bins[3].clone()
        self._scan_bins[0].copy_(torch.where(sh3 == 0, old_0, zeros_p))
        self._scan_bins[1].copy_(torch.where(sh3 == 0, old_1, zeros_p))
        self._scan_bins[2].copy_(torch.where(sh3 == 1, old_0, torch.where(sh3 == 0, old_2, zeros_p)))
        self._scan_bins[3].copy_(torch.where(sh3 == 1, old_1, torch.where(sh3 == 0, old_3, zeros_p)))
        self._scan_bins[4].copy_(
            torch.where(
                sh3 == 1,
                old_2,
                torch.where(sh3 == 2, old_0, torch.where(sh3 == 0, self._scan_bins[4], zeros_p)),
            )
        )
        self._scan_bins[5].copy_(
            torch.where(
                sh3 == 1,
                old_3,
                torch.where(sh3 == 2, old_1, torch.where(sh3 == 0, self._scan_bins[5], zeros_p)),
            )
        )

        self._occ_dirty = True
        self._esdf_dirty = True
        self._scan_bins_dirty = True

    def roll_on_stance_switch_torch(
        self,
        delta_xy: torch.Tensor,
        delta_yaw: torch.Tensor,
        switched_mask: torch.Tensor | None = None,
    ) -> None:
        """Single-shot rigid backward grid warp upon stance touchdown switch."""
        dxy = delta_xy.to(device=self.device, dtype=torch.float32)
        dyaw = delta_yaw.to(device=self.device, dtype=torch.float32)

        if self._use_triton and self.batch > 0:
            if self._roll_buf is None or self._roll_buf.shape[0] != 9:
                self._roll_buf = torch.empty(
                    (9, self.batch, self._nx, self._ny), device=self.device, dtype=torch.float32
                )
            dst_low = self._roll_buf[0]
            dst_body = self._roll_buf[1]
            dst_vis = self._roll_buf[2]
            dst_scan = self._roll_buf[3:9]
            has_sw = switched_mask is not None
            sw_u8 = (
                switched_mask.to(device=self.device, dtype=torch.bool).contiguous().view(torch.uint8)
                if has_sw
                else dxy
            )
            block_c = 256
            grid_dims = (self.batch, triton.cdiv(self._cells, block_c))
            with torch.cuda.device(self.device):
                _roll_grid_kernel[grid_dims](
                    self.l_low,
                    self.l_body,
                    self.vis_conf,
                    self._scan_bins,
                    dst_low,
                    dst_body,
                    dst_vis,
                    dst_scan,
                    self._cell_cx,
                    self._cell_cy,
                    dxy.contiguous(),
                    dyaw.contiguous(),
                    sw_u8,
                    self.batch,
                    self._nx,
                    self._ny,
                    float(self.cfg.x_min),
                    float(self.cfg.y_min),
                    self._inv_res,
                    float(self.cfg.stale_vis_thresh),
                    HAS_SWITCH=has_sw,
                    BLOCK_C=block_c,
                )
                if has_sw:
                    _copy_masked_9buf_kernel[grid_dims](
                        dst_low,
                        dst_body,
                        dst_vis,
                        dst_scan,
                        self.l_low,
                        self.l_body,
                        self.vis_conf,
                        self._scan_bins,
                        sw_u8,
                        self.batch,
                        self._cells,
                        BLOCK_C=block_c,
                    )
                else:
                    self.l_low.copy_(dst_low)
                    self.l_body.copy_(dst_body)
                    self.vis_conf.copy_(dst_vis)
                    self._scan_bins.copy_(dst_scan)
            self._occ_dirty = True
            self._esdf_dirty = True
            self._scan_bins_dirty = True
            return

        dx = dxy[:, 0].reshape(self.batch, 1, 1)
        dy = dxy[:, 1].reshape(self.batch, 1, 1)
        c = torch.cos(dyaw).reshape(self.batch, 1, 1)
        s = torch.sin(dyaw).reshape(self.batch, 1, 1)

        x_old = dx + c * self._cell_cx.unsqueeze(0) - s * self._cell_cy.unsqueeze(0)
        y_old = dy + s * self._cell_cx.unsqueeze(0) + c * self._cell_cy.unsqueeze(0)

        ix_old = torch.floor((x_old - float(self.cfg.x_min)) * self._inv_res).to(torch.long)
        iy_old = torch.floor((y_old - float(self.cfg.y_min)) * self._inv_res).to(torch.long)

        nx, ny = self._nx, self._ny
        valid = (ix_old >= 0) & (ix_old < nx) & (iy_old >= 0) & (iy_old < ny)
        flat_idx = (ix_old.clamp(0, nx - 1) * ny + iy_old.clamp(0, ny - 1)).reshape(
            self.batch, self._cells
        )

        new_low = torch.where(
            valid,
            self.l_low.reshape(self.batch, self._cells).gather(1, flat_idx).reshape(self.batch, nx, ny),
            0.0,
        )
        new_body = torch.where(
            valid,
            self.l_body.reshape(self.batch, self._cells).gather(1, flat_idx).reshape(self.batch, nx, ny),
            0.0,
        )
        new_vis = torch.where(
            valid,
            self.vis_conf.reshape(self.batch, self._cells).gather(1, flat_idx).reshape(self.batch, nx, ny),
            0.0,
        )
        scan_gath = (
            self._scan_bins.reshape(6, self.batch, self._cells)
            .gather(2, flat_idx.unsqueeze(0).expand(6, self.batch, self._cells))
            .reshape(6, self.batch, nx, ny)
        )
        new_scan = torch.where(valid.unsqueeze(0), scan_gath, 0.0)

        evict = new_vis < float(self.cfg.stale_vis_thresh)
        new_low = torch.where(evict, 0.0, new_low)
        new_body = torch.where(evict, 0.0, new_body)
        new_vis = torch.where(evict, 0.0, new_vis)

        if switched_mask is None:
            self.l_low.copy_(new_low)
            self.l_body.copy_(new_body)
            self.vis_conf.copy_(new_vis)
            self._scan_bins.copy_(new_scan)
        else:
            sw = switched_mask.to(device=self.device, dtype=torch.bool).reshape(self.batch, 1, 1)
            self.l_low.copy_(torch.where(sw, new_low, self.l_low))
            self.l_body.copy_(torch.where(sw, new_body, self.l_body))
            self.vis_conf.copy_(torch.where(sw, new_vis, self.vis_conf))
            self._scan_bins.copy_(torch.where(sw.unsqueeze(0), new_scan, self._scan_bins))

        self._occ_dirty = True
        self._esdf_dirty = True
        self._scan_bins_dirty = True

    def _fit_near_ground_plane_torch(
        self,
        endpoints_td: torch.Tensor,
        valid_hit: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync batched 2-pass trimmed-LS ground plane fit matching ``_fit_near_ground_plane``."""
        x = endpoints_td[..., 0]
        y = endpoints_td[..., 1]
        z = endpoints_td[..., 2]
        r_xy = torch.hypot(x, y)
        cand_mask = valid_hit & (r_xy <= float(self.cfg.ground_fit_max_range_m)) & (z.abs() <= 0.16)
        n_cand = cand_mask.sum(dim=1)  # (B,) int64

        # Batched 70th percentile of candidate z via masked sort (all valid |z| <= 0.16 < 10.0)
        z_for_sort = torch.where(cand_mask, z, 10.0)
        z_sorted = torch.sort(z_for_sort, dim=1).values
        max_idx = endpoints_td.shape[1] - 1
        pos = 0.70 * (n_cand - 1).clamp_min(0).to(torch.float32)
        lo = torch.floor(pos).to(torch.long).clamp(0, max_idx)
        hi = torch.ceil(pos).to(torch.long).clamp(0, max_idx)
        frac = pos - lo.to(torch.float32)
        z_lo = z_sorted.gather(1, lo.unsqueeze(1)).squeeze(1)
        z_hi = z_sorted.gather(1, hi.unsqueeze(1)).squeeze(1)
        z_cut = z_lo + frac * (z_hi - z_lo) + 0.025

        sub1_mask = cand_mask & (z <= z_cut.unsqueeze(1))
        min_pts = int(self.cfg.ground_fit_min_points)
        use_sub1 = (sub1_mask.sum(dim=1) >= min_pts).unsqueeze(1)
        mask1 = torch.where(use_sub1, sub1_mask, cand_mask)

        a1, b1, c1 = _solve_sym3x3_plane_torch(x, y, z, mask1)

        res1 = (
            z
            - (
                a1.to(torch.float32).unsqueeze(1) * x
                + b1.to(torch.float32).unsqueeze(1) * y
                + c1.to(torch.float32).unsqueeze(1)
            )
        ).abs()
        inlier_mask = cand_mask & (res1 <= 0.025)
        n_inliers = inlier_mask.sum(dim=1)
        a2, b2, c2 = _solve_sym3x3_plane_torch(x, y, z, inlier_mask)

        plane = torch.stack((a2, b2, c2), dim=1)
        ok = (n_cand >= min_pts) & (n_inliers >= min_pts)
        has_tilt = (plane.abs() > 1e-6).any(dim=1)
        plane = torch.where((ok & has_tilt).unsqueeze(1), plane, 0.0)
        return plane.to(torch.float32)

    def _cell_indices(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ij = torch.floor((xy - self._xy_min) * self._inv_res).to(torch.long)
        inside = ((ij >= 0) & (ij < self._sizes)).all(dim=-1)
        flat = (ij[..., 0] * self._ny + ij[..., 1]).clamp(0, self._cells - 1)
        return flat, inside

    def _integrate_scan_triton(
        self,
        orig: torch.Tensor,
        pts: torch.Tensor,
        hit: torch.Tensor,
        valid_mask: torch.Tensor | None,
        act_b: torch.Tensor | None,
        *,
        is_mid360: bool,
        enable_ground_tilt_comp: bool,
        enable_ray_clearing: bool,
    ) -> None:
        assert self._cnt_low is not None and self._cnt_body is not None
        assert self._free_low is not None and self._free_body is not None
        assert self._plane_buf is not None and self._n_cand_buf is not None

        width = pts.shape[1]
        orig_c = orig.contiguous()
        pts_c = pts.contiguous()
        hit_u8 = hit.contiguous().view(torch.uint8)
        has_valid = valid_mask is not None
        val_u8 = (
            valid_mask.to(device=self.device, dtype=torch.bool).contiguous().view(torch.uint8)
            if has_valid
            else hit_u8
        )
        has_act = act_b is not None
        act_u8 = act_b.contiguous().view(torch.uint8) if has_act else hit_u8
        cfg = self.cfg

        with torch.cuda.device(self.device):
            if enable_ground_tilt_comp:
                z_sort = self._z_sort_bufs.get(width)
                if z_sort is None:
                    z_sort = torch.full(
                        (self.batch, width), 10.0, device=self.device, dtype=torch.float32
                    )
                    self._z_sort_bufs[width] = z_sort
                _ground_cand_prep_kernel[(self.batch,)](
                    pts_c,
                    hit_u8,
                    val_u8,
                    act_u8,
                    z_sort,
                    self._n_cand_buf,
                    width,
                    float(cfg.ground_fit_max_range_m),
                    HAS_VALID=has_valid,
                    HAS_ACTIVE=has_act,
                    BLOCK_R=512,
                )
                z_sorted = torch.sort(z_sort, dim=1).values
                _ground_plane_fit_kernel[(self.batch,)](
                    pts_c,
                    hit_u8,
                    val_u8,
                    act_u8,
                    z_sorted,
                    self._n_cand_buf,
                    self._plane_buf,
                    self.last_ground_plane,
                    width,
                    float(cfg.ground_fit_max_range_m),
                    int(cfg.ground_fit_min_points),
                    HAS_VALID=has_valid,
                    HAS_ACTIVE=has_act,
                    BLOCK_R=512,
                )
            else:
                if act_b is None:
                    self.last_ground_plane.zero_()
                else:
                    self.last_ground_plane.masked_fill_(act_b.unsqueeze(1), 0.0)

            block_r = 128
            _integrate_hits_and_clear_kernel[(self.batch, triton.cdiv(width, block_r))](
                orig_c,
                pts_c,
                hit_u8,
                val_u8,
                act_u8,
                self._plane_buf,
                self._cell_z_clr_flat,
                self._cnt_low,
                self._cnt_body,
                self._free_low,
                self._free_body,
                width,
                self._nx,
                self._ny,
                float(cfg.x_min),
                float(cfg.y_min),
                self._inv_res,
                float(cfg.z_ground_clear_base),
                float(cfg.z_ground_clear_slope),
                float(cfg.z_low_max),
                float(cfg.z_body_max),
                HAS_VALID=has_valid,
                HAS_ACTIVE=has_act,
                APPLY_PLANE=enable_ground_tilt_comp,
                IS_MID360=is_mid360,
                ENABLE_CLEAR=enable_ray_clearing,
                BLOCK_R=block_r,
            )

            block_c = 256
            _update_log_odds_kernel[(self.batch, triton.cdiv(self._cells, block_c))](
                self._cnt_low,
                self._cnt_body,
                self._free_low,
                self._free_body,
                self._near_d435_u8,
                act_u8,
                self.l_low,
                self.l_body,
                self.vis_conf,
                self._scan_bins,
                self.batch,
                self._cells,
                float(cfg.l_min),
                float(cfg.l_max),
                float(cfg.l_free),
                float(cfg.l_hit_mid360),
                float(cfg.l_hit_d435_near_multi),
                float(cfg.l_hit_d435_single),
                HAS_ACTIVE=has_act,
                IS_MID360=is_mid360,
                BLOCK_C=block_c,
            )

        self._occ_dirty = True
        self._esdf_dirty = True
        self._scan_bins_dirty = True

    def integrate_scan_torch(
        self,
        origins_td: torch.Tensor,
        endpoints_td: torch.Tensor,
        hit_mask: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        sensor: str,
        active_mask: torch.Tensor | None = None,
        enable_ground_tilt_comp: bool = True,
        enable_ray_clearing: bool = True,
    ) -> None:
        """Fuse batched 3D ray scans in ``F_stance_td`` with zero GPU->CPU sync."""
        stype = sensor.strip().lower()
        if stype not in ("d435", "d435i", "mid360", "lidar"):
            raise ValueError(f"Unsupported sensor {sensor!r}; expected 'd435' or 'mid360'.")
        is_mid360 = stype in ("mid360", "lidar")

        width = endpoints_td.shape[1]
        if width == 0 or self.batch == 0:
            return

        orig = origins_td.to(device=self.device, dtype=torch.float32)
        pts = endpoints_td.to(device=self.device, dtype=torch.float32)
        hit = hit_mask.to(device=self.device, dtype=torch.bool)
        act_b = (
            active_mask.to(device=self.device, dtype=torch.bool)
            if active_mask is not None
            else None
        )

        if self._use_triton:
            self._integrate_scan_triton(
                orig,
                pts,
                hit,
                valid_mask,
                act_b,
                is_mid360=is_mid360,
                enable_ground_tilt_comp=enable_ground_tilt_comp,
                enable_ray_clearing=enable_ray_clearing,
            )
            return

        finite = torch.isfinite(pts).all(dim=-1)
        if valid_mask is None:
            valid = finite
        else:
            valid = valid_mask.to(device=self.device, dtype=torch.bool) & finite
        if act_b is not None:
            valid = valid & act_b.unsqueeze(1)

        pts = torch.where(finite.unsqueeze(-1), pts, 0.0)

        # 1. Near-field 2-pass trimmed-LS ground tilt compensation
        if enable_ground_tilt_comp:
            plane = self._fit_near_ground_plane_torch(pts, valid & hit)
            ga = plane[:, 0:1]
            gb = plane[:, 1:2]
            gc = plane[:, 2:3]
            pts_z = pts[..., 2] - (ga * pts[..., 0] + gb * pts[..., 1] + gc)
            pts = torch.stack((pts[..., 0], pts[..., 1], pts_z), dim=-1)
            orig_z = orig[:, 2] - (plane[:, 0] * orig[:, 0] + plane[:, 1] * orig[:, 1] + plane[:, 2])
            orig = torch.stack((orig[:, 0], orig[:, 1], orig_z), dim=-1)
            if act_b is None:
                self.last_ground_plane = plane
            else:
                self.last_ground_plane = torch.where(act_b.unsqueeze(1), plane, self.last_ground_plane)
        else:
            if act_b is None:
                self.last_ground_plane.zero_()
            else:
                self.last_ground_plane = torch.where(act_b.unsqueeze(1), 0.0, self.last_ground_plane)

        # 2. Height-band hit classification
        indices, inside = self._cell_indices(pts[..., :2])
        is_hit = valid & hit & inside
        z = pts[..., 2]
        r_hit = torch.hypot(pts[..., 0], pts[..., 1])
        threshold = float(self.cfg.z_ground_clear_base) + float(self.cfg.z_ground_clear_slope) * r_hit
        z_low_max = float(self.cfg.z_low_max)
        z_body_max = float(self.cfg.z_body_max)

        counts = torch.zeros((self.batch, 2, self._cells), device=self.device, dtype=torch.float32)
        counts[:, 0].scatter_add_(1, indices, (is_hit & (z >= threshold) & (z <= z_low_max)).to(torch.float32))
        counts[:, 1].scatter_add_(1, indices, (is_hit & (z > z_low_max) & (z <= z_body_max)).to(torch.float32))

        # 3. Height-band-gated 3D ray-clearing (atomic-free bool scatter with dummy sink cell)
        sink = self._cells
        free_low_buf = torch.zeros((self.batch, sink + 1), device=self.device, dtype=torch.bool)
        free_body_buf = torch.zeros((self.batch, sink + 1), device=self.device, dtype=torch.bool)
        is_gnd = is_hit & (z >= -0.20) & (z < threshold)
        free_low_buf.scatter_(1, torch.where(is_gnd, indices, sink), True)
        if enable_ray_clearing:
            orig_u = orig.unsqueeze(1)  # (B, 1, 3)
            cell_height = self._cell_z_clr_flat
            ray_steps = self._ray_steps_m  # (1, 1, 58)
            x_min = float(self.cfg.x_min)
            y_min = float(self.cfg.y_min)
            inv_res = self._inv_res
            nx, ny = self._nx, self._ny
            for start in range(0, width, 128):
                stop = min(width, start + 128)
                dirs = pts[:, start:stop] - orig_u  # (B, C, 3)
                length = torch.hypot(dirs[..., 0], dirs[..., 1])  # (B, C)
                limit = torch.where(
                    hit[:, start:stop],
                    (length - 0.06).clamp_min(0.0),
                    length.clamp_max(3.75),
                )
                along = (
                    (ray_steps < limit.unsqueeze(-1))
                    & (length.unsqueeze(-1) > 0.10)
                    & valid[:, start:stop].unsqueeze(-1)
                )
                frac = ray_steps / length.clamp_min(1e-8).unsqueeze(-1)
                sx = orig_u[..., 0:1] + dirs[..., 0:1] * frac
                sy = orig_u[..., 1:2] + dirs[..., 1:2] * frac
                sz = orig_u[..., 2:3] + dirs[..., 2:3] * frac
                ix = torch.floor((sx - x_min) * inv_res).to(torch.long)
                iy = torch.floor((sy - y_min) * inv_res).to(torch.long)
                inside_s = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
                active_s = along & inside_s
                idx_s = ix.clamp(0, nx - 1) * ny + iy.clamp(0, ny - 1)
                m_low = active_s & (sz >= cell_height[idx_s]) & (sz <= z_low_max)
                m_body = active_s & (sz > z_low_max) & (sz <= z_body_max)
                free_low_buf.scatter_(1, torch.where(m_low, idx_s, sink).flatten(1), True)
                free_body_buf.scatter_(1, torch.where(m_body, idx_s, sink).flatten(1), True)

        # 4. Log-odds evidence update & visibility confidence
        occupied = counts > 0.0
        if is_mid360:
            increment = occupied.to(torch.float32) * float(self.cfg.l_hit_mid360)
        else:
            hit_inc = torch.where(
                self._near_d435_flat.reshape(1, 1, self._cells) & (counts >= 2.0),
                float(self.cfg.l_hit_d435_near_multi),
                float(self.cfg.l_hit_d435_single),
            )
            increment = torch.where(occupied, hit_inc, 0.0)

        free = torch.stack((free_low_buf[:, :sink], free_body_buf[:, :sink]), dim=1)
        free_only = (free & (~occupied)).to(torch.float32)
        l_min, l_max, l_free = float(self.cfg.l_min), float(self.cfg.l_max), float(self.cfg.l_free)

        new_low = (
            self.l_low.reshape(self.batch, self._cells) + increment[:, 0] - l_free * free_only[:, 0]
        ).clamp(l_min, l_max).reshape(self.batch, self._nx, self._ny)
        new_body = (
            self.l_body.reshape(self.batch, self._cells) + increment[:, 1] - l_free * free_only[:, 1]
        ).clamp(l_min, l_max).reshape(self.batch, self._nx, self._ny)
        observed = (occupied.any(dim=1) | free.any(dim=1)).reshape(self.batch, self._nx, self._ny)
        new_vis = torch.where(observed, 1.0, self.vis_conf)
        occ_l_2d = occupied[:, 0].reshape(self.batch, self._nx, self._ny)
        occ_b_2d = occupied[:, 1].reshape(self.batch, self._nx, self._ny)
        new_sl0 = torch.where(occ_l_2d, 1.0, self._scan_bins[0])
        new_sb0 = torch.where(occ_b_2d, 1.0, self._scan_bins[1])

        if act_b is None:
            self.l_low = new_low
            self.l_body = new_body
            self.vis_conf = new_vis
            self._scan_bins[0].copy_(new_sl0)
            self._scan_bins[1].copy_(new_sb0)
        else:
            act3 = act_b.reshape(self.batch, 1, 1)
            self.l_low = torch.where(act3, new_low, self.l_low)
            self.l_body = torch.where(act3, new_body, self.l_body)
            self.vis_conf = torch.where(act3, new_vis, self.vis_conf)
            self._scan_bins[0].copy_(torch.where(act3, new_sl0, self._scan_bins[0]))
            self._scan_bins[1].copy_(torch.where(act3, new_sb0, self._scan_bins[1]))

        self._occ_dirty = True
        self._esdf_dirty = True
        self._scan_bins_dirty = True

    def _sync_occ(self) -> None:
        if self._occ_dirty:
            torch.tanh(0.5 * self.l_low, out=self._occ_low)
            torch.tanh(0.5 * self.l_body, out=self._occ_body)
            self._occ_dirty = False

    def _sync_esdf_and_grid(self) -> None:
        if (
            self._esdf_dirty
            and self._use_triton
            and self.batch > 0
            and self._nx <= 128
            and self._ny <= 128
        ):
            assert self._masks_2b is not None
            assert self._esdf_g_ext is not None and self._esdf_g_int is not None
            thr = float(self.cfg.occ_binary_thresh)
            block_c = 256
            with torch.cuda.device(self.device):
                _sync_occ_and_masks_kernel[(self.batch, triton.cdiv(self._cells, block_c))](
                    self.l_low,
                    self.l_body,
                    self.vis_conf,
                    self._scan_bins,
                    self._occ_low,
                    self._occ_body,
                    self._local_grid,
                    self._masks_2b,
                    self.batch,
                    self._cells,
                    thr,
                    CHANNELS=EGO_GRID_CHANNELS,
                    SYNC_OCC=self._occ_dirty,
                    BLOCK_C=block_c,
                )
            self._occ_dirty = False
            _batched_esdf_2d_triton(
                self._masks_2b,
                None,
                resolution=self.cfg.resolution,
                empty_val=1.0,
                full_val=-0.5,
                g_ext=self._esdf_g_ext,
                g_int=self._esdf_g_int,
                out=self._esdf_2b,
            )
            torch.clamp(self._esdf_low_union_m, -0.5, 1.0, out=self._local_grid[:, 2])
            self._esdf_dirty = False
            self._scan_bins_dirty = False
            return

        if not self._esdf_dirty and self._scan_bins_dirty:
            self._local_grid[:, 4:10].copy_(self._scan_bins.transpose(0, 1))
            self._scan_bins_dirty = False
            if not self._occ_dirty:
                return

        self._sync_occ()
        if self._esdf_dirty:
            thr = float(self.cfg.occ_binary_thresh)
            vis_ok = self.vis_conf > 0.0
            mask_body = (self._occ_body > thr) & vis_ok
            mask_union = mask_body | ((self._occ_low > thr) & vis_ok)

            self._esdf_low_union_m.copy_(
                batched_esdf_2d_torch(
                    mask_union,
                    resolution=self.cfg.resolution,
                    empty_val=1.0,
                    full_val=-0.5,
                )
            )
            self._esdf_body_m.copy_(
                batched_esdf_2d_torch(
                    mask_body,
                    resolution=self.cfg.resolution,
                    empty_val=1.0,
                    full_val=-0.5,
                )
            )
            self._local_grid[:, 0].copy_(self._occ_low)
            self._local_grid[:, 1].copy_(self._occ_body)
            torch.clamp(self._esdf_low_union_m, -0.5, 1.0, out=self._local_grid[:, 2])
            self._local_grid[:, 3].copy_(self.vis_conf)
            self._local_grid[:, 4:10].copy_(self._scan_bins.transpose(0, 1))
            self._esdf_dirty = False
            self._scan_bins_dirty = False
        elif self._scan_bins_dirty:
            self._local_grid[:, 4:10].copy_(self._scan_bins.transpose(0, 1))
            self._scan_bins_dirty = False

    @property
    def occ_low(self) -> torch.Tensor:
        self._sync_occ()
        return self._occ_low

    @property
    def occ_body(self) -> torch.Tensor:
        self._sync_occ()
        return self._occ_body

    @property
    def scan_bins(self) -> torch.Tensor:
        """Return ``(B, 6, Nx, Ny)`` view ``[low_t0, body_t0, low_t1, body_t1, low_t2, body_t2]``."""
        return self._scan_bins.transpose(0, 1)

    @property
    def esdf_low_union_m(self) -> torch.Tensor:
        self._sync_esdf_and_grid()
        return self._esdf_low_union_m

    @property
    def esdf_body_m(self) -> torch.Tensor:
        self._sync_esdf_and_grid()
        return self._esdf_body_m

    def get_local_grid(self) -> torch.Tensor:
        """Return ``(B, 12, 64, 64)`` float32 BEV channels (``[10:12]`` stay ``0.0`` here)."""
        self._sync_esdf_and_grid()
        if self._scan_bins_dirty:
            self._local_grid[:, 4:10].copy_(self._scan_bins.transpose(0, 1))
            self._scan_bins_dirty = False
        return self._local_grid

    def get_dual_esdf_m(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(esdf_low_union_m, esdf_body_m)``, each ``(B, 64, 64)`` float32 [m]."""
        self._sync_esdf_and_grid()
        return self._esdf_low_union_m, self._esdf_body_m

    def sample_dual_esdf_torch(self, xy_td: torch.Tensor, *, body: bool) -> torch.Tensor:
        """Batched bilinear ESDF lookup at ``xy_td`` ``(B, ..., 2)`` in ``F_stance_td``.

        Matches :meth:`supermimic.planner.ego_esdf.DualESDF.sample`, returning ``1.0`` outside
        the grid bounds ``[x_min, x_max) x [y_min, y_max)``.
        """
        if xy_td.ndim < 2 or xy_td.shape[0] != self.batch or xy_td.shape[-1] != 2:
            raise ValueError(
                f"Expected xy_td of shape ({self.batch}, ..., 2), got {tuple(xy_td.shape)}."
            )
        self._sync_esdf_and_grid()
        field = self._esdf_body_m if body else self._esdf_low_union_m

        lead_shape = xy_td.shape[1:-1]
        n_q = int(math.prod(lead_shape)) if lead_shape else 1
        xy = xy_td.to(device=self.device, dtype=torch.float32).reshape(self.batch, n_q, 2)

        if self._use_triton and self.batch > 0 and n_q > 0 and self._nx >= 2 and self._ny >= 2:
            out = torch.empty((self.batch, n_q), device=self.device, dtype=torch.float32)
            block_q = min(128, triton.next_power_of_2(max(16, n_q)))
            with torch.cuda.device(self.device):
                _sample_bilinear_esdf_kernel[(self.batch, triton.cdiv(n_q, block_q))](
                    field.contiguous(),
                    xy.contiguous(),
                    out,
                    n_q,
                    self._nx,
                    self._ny,
                    float(self.cfg.x_min),
                    float(self.cfg.y_min),
                    float(self.cfg.resolution),
                    BLOCK_Q=block_q,
                )
            return out.reshape(self.batch, *lead_shape)

        nx, ny = self._nx, self._ny
        ij = (xy - self._xy_min) / float(self.cfg.resolution) - 0.5
        oob = (
            (ij[..., 0] < -0.5)
            | (ij[..., 0] >= nx - 0.5)
            | (ij[..., 1] < -0.5)
            | (ij[..., 1] >= ny - 0.5)
        )
        ij_x = ij[..., 0].clamp(0.0, float(nx - 1))
        ij_y = ij[..., 1].clamp(0.0, float(ny - 1))
        i = ij_x.to(torch.long).clamp(0, nx - 2)
        j = ij_y.to(torch.long).clamp(0, ny - 2)
        u = ij_x - i.to(torch.float32)
        v = ij_y - j.to(torch.float32)

        field_flat = field.reshape(self.batch, self._cells)
        a = field_flat.gather(1, i * ny + j)
        b = field_flat.gather(1, (i + 1) * ny + j)
        c = field_flat.gather(1, i * ny + (j + 1))
        d = field_flat.gather(1, (i + 1) * ny + (j + 1))

        dist = (1.0 - u) * ((1.0 - v) * a + v * c) + u * ((1.0 - v) * b + v * d)
        dist = torch.where(oob, 1.0, dist)
        return dist.reshape(self.batch, *lead_shape)


def fuse_grid_scans(
    grids: list[LocalEgoGridBuilder],
    scans: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    sensor: str,
    device: str,
) -> None:
    """Fuse one scan per grid on the training device and refresh CPU planner grids."""
    if not grids:
        return
    config = grids[0].cfg
    origins, points, hits = zip(*scans, strict=True)
    lengths = [len(row) for row in points]
    width = max(lengths)
    if width == 0:
        return
    padded = np.zeros((len(grids), width, 3), dtype=np.float32)
    hit = np.zeros((len(grids), width), dtype=bool)
    valid = np.arange(width)[None] < np.asarray(lengths)[:, None]
    origins = np.asarray(origins, dtype=np.float32).copy()
    for i, (grid, p, h) in enumerate(zip(grids, points, hits, strict=True)):
        padded[i, : len(p)] = p
        hit[i, : len(p)] = h
        # Reuse the deployment ground estimator prior to vectorized scatter.
        plane = grid._fit_near_ground_plane(p[h]) if np.any(h) else (0.0, 0.0, 0.0)
        grid._last_ground_plane = plane
        a, b, c = plane
        padded[i, : len(p), 2] -= a * p[:, 0] + b * p[:, 1] + c
        origins[i, 2] -= a * origins[i, 0] + b * origins[i, 1] + c

    as_device = torch.as_tensor
    origin = as_device(origins, device=device).unsqueeze(1)
    endpoints = as_device(padded, device=device)
    hit = as_device(hit, device=device)
    valid = as_device(valid, device=device)
    xy_min = endpoints.new_tensor((config.x_min, config.y_min))
    sizes = endpoints.new_tensor((config.nx, config.ny)).long()
    cells = config.nx * config.ny
    occupancy = np.stack([np.stack((g.l_low, g.l_body, g.vis_conf)) for g in grids])
    history = as_device(occupancy, device=device).reshape(len(grids), 3, cells)
    cell_height = as_device(grids[0]._cell_z_clr_flat, device=device)
    near = as_device(grids[0]._near_d435_mask.reshape(-1), device=device)
    ray_steps = as_device(grids[0]._ray_steps_m, device=device)

    def cell_indices(xy):
        ij = ((xy - xy_min) / config.resolution).floor().long()
        inside = ((ij >= 0) & (ij < sizes)).all(dim=-1)
        return (ij[..., 0] * config.ny + ij[..., 1]).clamp(0, cells - 1), inside

    def scatter(dest, indices, mask):
        dest.scatter_add_(1, indices.flatten(1), mask.flatten(1).to(dest.dtype))

    indices, inside = cell_indices(endpoints[..., :2])
    is_hit = valid & hit & inside
    z = endpoints[..., 2]
    threshold = config.z_ground_clear_base + config.z_ground_clear_slope * endpoints[..., :2].norm(
        dim=-1
    )
    counts = torch.zeros_like(history)
    scatter(counts[:, 0], indices, is_hit & (z >= threshold) & (z <= config.z_low_max))
    scatter(counts[:, 1], indices, is_hit & (z > config.z_low_max) & (z <= config.z_body_max))
    scatter(counts[:, 2], indices, is_hit & (z >= -0.20) & (z < threshold))

    clear = torch.zeros_like(history[:, :2])
    clear[:, 0] = counts[:, 2]
    for start in range(0, width, 128):
        stop = min(width, start + 128)
        dirs = endpoints[:, start:stop] - origin
        length = dirs[..., :2].norm(dim=-1)
        limit = torch.where(
            hit[:, start:stop], (length - 0.06).clamp_min(0.0), length.clamp_max(3.75)
        )
        distances = ray_steps.unsqueeze(1)
        along = (
            (distances < limit[..., None]) & (length[..., None] > 0.10) & valid[:, start:stop, None]
        )
        samples = origin.unsqueeze(2) + dirs.unsqueeze(2) * (
            distances / length.clamp_min(1e-8)[..., None]
        ).unsqueeze(-1)
        idx, inside = cell_indices(samples[..., :2])
        active = along & inside
        h = samples[..., 2]
        scatter(clear[:, 0], idx, active & (h >= cell_height[idx]) & (h <= config.z_low_max))
        scatter(clear[:, 1], idx, active & (h > config.z_low_max) & (h <= config.z_body_max))

    occupied = counts[:, :2] > 0
    if sensor == "mid360":
        increment = occupied * config.l_hit_mid360
    else:
        increment = occupied * torch.where(
            near & (counts[:, :2] >= 2), config.l_hit_d435_near_multi, config.l_hit_d435_single
        )
    free = clear > 0
    history[:, :2] = (history[:, :2] + increment - config.l_free * (free & ~occupied)).clamp(
        config.l_min, config.l_max
    )
    observed = occupied.any(dim=1) | free.any(dim=1)
    history[:, 2] = torch.where(observed, 1.0, history[:, 2])
    occ_masks = occupied.reshape(len(grids), 2, config.nx, config.ny).cpu().numpy()
    for grid, evidence, (occ_l, occ_b) in zip(
        grids, history.reshape(occupancy.shape).cpu().numpy(), occ_masks, strict=True
    ):
        grid.replace_evidence(*evidence)
        grid.record_scan_foreground(sensor, occ_l, occ_b)


__all__ = [
    "BatchedTorchEgoGrid",
    "batched_esdf_2d_torch",
    "fuse_grid_scans",
    "project_se2_cursor_torch",
    "rasterize_dynamic_vel_channels_torch",
    "sample_path_point_at_s_torch",
    "shift_ego_grid_torch",
    "shift_ref_path_torch",
    "slice_ref_path_5d_torch",
]
