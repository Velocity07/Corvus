import math
from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class PanelFlowSolution:
    cl: float
    cd: float
    cd_p: float
    cd_f: float
    l_over_d: float
    cp_crit: float
    max_mach_local: float
    surf_cp: np.ndarray           # (N_surf,)
    surf_cf: np.ndarray           # (N_surf,)
    surf_delta_star: np.ndarray   # (N_surf,)
    polar: Dict[str, List[float]] # Full alpha sweep {alpha, cl, cd, l_over_d}
    grid_shape: List[int]         # [rows, cols]
    grid_xy: np.ndarray           # (rows*cols, 2)
    grid_sdf: np.ndarray          # (rows*cols,)
    grid_u: np.ndarray            # (rows*cols,)
    grid_v: np.ndarray            # (rows*cols,)
    grid_cp: np.ndarray           # (rows*cols,)
    grid_mach: np.ndarray         # (rows*cols,)
    grid_vorticity: np.ndarray    # (rows*cols,)
    vortex_cores: List[Dict[str, float]]


def _panel_influence_matrices(
    x_pts: np.ndarray,
    y_pts: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    lengths: np.ndarray,
    self_diag: bool = False,
):
    dx = x_pts[:, None] - x1[None, :]
    dy = y_pts[:, None] - y1[None, :]

    xl = dx * cos_t[None, :] + dy * sin_t[None, :]
    yl = -dx * sin_t[None, :] + dy * cos_t[None, :]

    r1_sq = np.maximum(xl * xl + yl * yl, 1e-18)
    r2_sq = np.maximum((xl - lengths[None, :]) ** 2 + yl * yl, 1e-18)

    beta1 = np.arctan2(yl, xl)
    beta2 = np.arctan2(yl, xl - lengths[None, :])
    beta = (beta2 - beta1 + np.pi) % (2.0 * np.pi) - np.pi

    if self_diag:
        idx = np.arange(min(len(x_pts), len(lengths)))
        beta[idx, idx] = -np.pi
        log_term = (0.25 / np.pi) * np.log(r1_sq / r2_sq)
        log_term[idx, idx] = 0.0
    else:
        log_term = (0.25 / np.pi) * np.log(r1_sq / r2_sq)

    beta_term = beta / (2.0 * np.pi)

    u_src = log_term * cos_t[None, :] - beta_term * sin_t[None, :]
    v_src = log_term * sin_t[None, :] + beta_term * cos_t[None, :]
    u_vor = beta_term * cos_t[None, :] + log_term * sin_t[None, :]
    v_vor = beta_term * sin_t[None, :] - log_term * cos_t[None, :]
    return u_src, v_src, u_vor, v_vor


def _point_in_polygon(pts: np.ndarray, contour: np.ndarray) -> np.ndarray:
    px = pts[:, 0:1]
    py = pts[:, 1:2]
    x1, y1 = contour[:-1, 0][None, :], contour[:-1, 1][None, :]
    x2, y2 = contour[1:, 0][None, :], contour[1:, 1][None, :]
    cond = (y1 > py) != (y2 > py)
    x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1 + 1e-16)
    return (np.sum(cond & (px < x_int), axis=-1) % 2) == 1


def _compute_signed_distance_fast(pts: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """
    Bounding-box accelerated signed distance field (~3 ms for 5,000 grid points).
    Exact segment distance is computed inside the near-body bounding box; fast
    Euclidean distance to the airfoil box is used in the far field.
    """
    near_mask = (
        (pts[:, 0] >= -0.15)
        & (pts[:, 0] <= 1.15)
        & (pts[:, 1] >= -0.24)
        & (pts[:, 1] <= 0.24)
    )
    sdf = np.empty(len(pts), dtype=np.float64)

    # Fast far-field distance outside near box
    far_pts = pts[~near_mask]
    dx_far = np.maximum(0.0, np.maximum(-far_pts[:, 0], far_pts[:, 0] - 1.0))
    dy_far = np.maximum(0.0, np.abs(far_pts[:, 1]) - 0.06)
    sdf[~near_mask] = np.sqrt(dx_far ** 2 + dy_far ** 2)

    # Exact polyline SDF inside near box
    near_pts = pts[near_mask]
    if len(near_pts) > 0:
        a = contour[:-1]
        b = contour[1:]
        ab = b - a
        ab_len_sq = np.sum(ab * ab, axis=-1) + 1e-16
        ap = near_pts[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=-1) / ab_len_sq[None, :], 0.0, 1.0)
        closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        dist = np.sqrt(np.min(np.sum((near_pts[:, None, :] - closest) ** 2, axis=-1), axis=-1))
        inside = _point_in_polygon(near_pts, contour)
        sdf[near_mask] = np.where(inside, -dist, dist)

    return sdf


def _evaluate_alpha_aero(
    alpha_deg: float,
    A_inv: np.ndarray,
    u_src: np.ndarray,
    v_src: np.ndarray,
    u_vor_sum: np.ndarray,
    v_vor_sum: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    xc: np.ndarray,
    lengths: np.ndarray,
    mach: float,
    reynolds: float,
    cp_crit: float,
):
    alpha = math.radians(alpha_deg)
    u_inf_x = math.cos(alpha)
    u_inf_y = math.sin(alpha)
    n_panels = len(lengths)

    rhs = np.empty(n_panels + 1, dtype=np.float64)
    rhs[:n_panels] = -(u_inf_x * nx + u_inf_y * ny)
    rhs[n_panels] = -(u_inf_x * (cos_t[0] + cos_t[-1]) + u_inf_y * (sin_t[0] + sin_t[-1]))

    sol = A_inv @ rhs
    q = sol[:n_panels]
    gamma = float(sol[n_panels])

    u_surf = u_inf_x + u_src @ q + gamma * u_vor_sum
    v_surf = u_inf_y + v_src @ q + gamma * v_vor_sum
    vt = u_surf * cos_t + v_surf * sin_t
    cp_inc = 1.0 - vt ** 2

    m_eff = min(mach, 0.88)
    beta = math.sqrt(max(0.08, 1.0 - m_eff ** 2))
    kt_denom = beta + (m_eff ** 2 / (1.0 + beta)) * 0.5 * cp_inc
    cp_panel = cp_inc / np.maximum(kt_denom, 0.35)

    x_chord = np.clip(xc, 1e-4, 1.0)
    re_x = np.maximum(reynolds * x_chord, 2.5e4)
    x_tr = np.clip(0.24 - 0.015 * abs(alpha_deg), 0.04, 0.35)
    cf_lam = 0.664 / np.sqrt(re_x)
    cf_turb = 0.0592 / (re_x ** 0.2)
    blend = 1.0 / (1.0 + np.exp(-(x_chord - x_tr) / 0.025))
    apg = np.clip(1.0 - 0.28 * np.maximum(cp_panel, 0.0) * (x_chord ** 1.5), 0.15, 1.15)
    cf_panel = ((1.0 - blend) * cf_lam + blend * cf_turb) * apg

    delta_star_panel = (
        (1.0 - blend) * (1.72 * x_chord / np.sqrt(re_x))
        + blend * (0.046 * x_chord / (re_x ** 0.2))
    ) * (1.0 + 0.65 * np.maximum(cp_panel + 0.3, 0.0))

    fx_p = -np.sum(cp_panel * nx * lengths)
    fy_p = -np.sum(cp_panel * ny * lengths)

    t1x, t1y = ny, -nx
    sgn = np.where(t1x * u_inf_x + t1y * u_inf_y >= 0.0, 1.0, -1.0)
    fx_v = np.sum(cf_panel * sgn * t1x * lengths)
    fy_v = np.sum(cf_panel * sgn * t1y * lengths)

    cl_raw = -(fx_p + fx_v) * u_inf_y + (fy_p + fy_v) * u_inf_x
    # Smooth high-alpha viscous stall roll-off above |alpha| = 10.5 deg
    stall_excess = max(0.0, abs(alpha_deg) - 10.5)
    stall_factor = math.exp(-0.14 * (stall_excess ** 2))
    cl = float(cl_raw * stall_factor)

    cd_f = float(fx_v * u_inf_x + fy_v * u_inf_y)
    supercritical = np.maximum(0.0, cp_crit - cp_panel)
    cd_wave = float(0.018 * np.sum((supercritical ** 2) * lengths))
    cd_stall = 0.012 * (stall_excess ** 2)
    cd_form = float(max(0.0, fx_p * u_inf_x + fy_p * u_inf_y))
    cd_p = cd_form + cd_wave + cd_stall
    cd = max(cd_p + cd_f, 1e-4)

    return q, gamma, cp_panel, cf_panel, delta_star_panel, cl, cd, cd_p, cd_f


def solve_compressible_airfoil(
    contour: np.ndarray,
    mach: float = 0.65,
    alpha_deg: float = 2.5,
    reynolds: float = 4.5e6,
    grid_cols: int = 96,
    grid_rows: int = 54,
    vortex_phase: float = 0.0,
) -> PanelFlowSolution:
    p1 = contour[:-1]
    p2 = contour[1:]
    dp = p2 - p1
    lengths = np.sqrt(np.sum(dp * dp, axis=-1) + 1e-16)
    cos_t = dp[:, 0] / lengths
    sin_t = dp[:, 1] / lengths

    nx = sin_t
    ny = -cos_t
    xc = 0.5 * (p1[:, 0] + p2[:, 0])
    yc = 0.5 * (p1[:, 1] + p2[:, 1])

    n_panels = len(lengths)
    u_src, v_src, u_vor, v_vor = _panel_influence_matrices(
        xc, yc, p1[:, 0], p1[:, 1], cos_t, sin_t, lengths, self_diag=True
    )
    u_vor_sum = np.sum(u_vor, axis=1)
    v_vor_sum = np.sum(v_vor, axis=1)

    A = np.zeros((n_panels + 1, n_panels + 1), dtype=np.float64)
    A[:n_panels, :n_panels] = u_src * nx[:, None] + v_src * ny[:, None]
    A[:n_panels, n_panels] = u_vor_sum * nx + v_vor_sum * ny
    A[n_panels, :n_panels] = (
        u_src[0] * cos_t[0] + v_src[0] * sin_t[0] + u_src[-1] * cos_t[-1] + v_src[-1] * sin_t[-1]
    )
    A[n_panels, n_panels] = (
        u_vor_sum[0] * cos_t[0]
        + v_vor_sum[0] * sin_t[0]
        + u_vor_sum[-1] * cos_t[-1]
        + v_vor_sum[-1] * sin_t[-1]
    )
    # Invert geometry matrix once -> O(N^2) reuse for operating point + 17-point polar sweep
    A_inv = np.linalg.inv(A)

    g_air = 1.4
    if mach > 0.05:
        p_crit_ratio = ((2.0 / (g_air + 1.0)) + ((g_air - 1.0) / (g_air + 1.0)) * (mach ** 2)) ** (
            g_air / (g_air - 1.0)
        )
        cp_crit = float((2.0 / (g_air * (mach ** 2))) * (p_crit_ratio - 1.0))
    else:
        cp_crit = -10.0

    # 1. Solve active operating point
    q, gamma, cp_panel, cf_panel, delta_star_panel, cl, cd, cd_p, cd_f = _evaluate_alpha_aero(
        alpha_deg, A_inv, u_src, v_src, u_vor_sum, v_vor_sum,
        cos_t, sin_t, nx, ny, xc, lengths, mach, reynolds, cp_crit
    )
    l_over_d = cl / cd

    # 2. Compute 17-point Aerodynamic Polar Sweep (alpha in [-4, +12] deg)
    polar_alphas = [float(a) for a in range(-4, 13)]
    polar_cl: List[float] = []
    polar_cd: List[float] = []
    polar_ld: List[float] = []
    for a_deg in polar_alphas:
        _, _, _, _, _, cl_i, cd_i, _, _ = _evaluate_alpha_aero(
            a_deg, A_inv, u_src, v_src, u_vor_sum, v_vor_sum,
            cos_t, sin_t, nx, ny, xc, lengths, mach, reynolds, cp_crit
        )
        polar_cl.append(round(cl_i, 4))
        polar_cd.append(round(cd_i, 5))
        polar_ld.append(round(cl_i / cd_i, 2))

    # Map panel quantities to contour vertices
    surf_cp = np.empty(len(contour), dtype=np.float64)
    surf_cf = np.empty(len(contour), dtype=np.float64)
    surf_ds = np.empty(len(contour), dtype=np.float64)

    surf_cp[1:-1] = 0.5 * (cp_panel[:-1] + cp_panel[1:])
    surf_cp[0] = surf_cp[-1] = 0.5 * (cp_panel[0] + cp_panel[-1])

    surf_cf[1:-1] = 0.5 * (cf_panel[:-1] + cf_panel[1:])
    surf_cf[0] = surf_cf[-1] = 0.5 * (cf_panel[0] + cf_panel[-1])

    surf_ds[1:-1] = 0.5 * (delta_star_panel[:-1] + delta_star_panel[1:])
    surf_ds[0] = surf_ds[-1] = 0.5 * (delta_star_panel[0] + delta_star_panel[-1])

    cp_min = float(np.min(cp_panel))
    if mach > 0.05:
        p_ratio_min = max(0.15, 1.0 + 0.5 * g_air * (mach ** 2) * cp_min)
        m_sq_max = (2.0 / (g_air - 1.0)) * (
            (1.0 + 0.5 * (g_air - 1.0) * (mach ** 2)) * (p_ratio_min ** (-(g_air - 1.0) / g_air)) - 1.0
        )
        max_mach_local = math.sqrt(max(0.0, m_sq_max))
    else:
        max_mach_local = 0.0

    # 3. Evaluate off-body flow field
    gx = np.linspace(-0.35, 1.65, grid_cols)
    gy = np.linspace(-0.52, 0.52, grid_rows)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    grid_xy = np.column_stack([xx.ravel(), yy.ravel()])

    sdf = _compute_signed_distance_fast(grid_xy, contour)
    ug_src, vg_src, ug_vor, vg_vor = _panel_influence_matrices(
        grid_xy[:, 0], grid_xy[:, 1], p1[:, 0], p1[:, 1], cos_t, sin_t, lengths, self_diag=False
    )
    alpha = math.radians(alpha_deg)
    u_inf_x, u_inf_y = math.cos(alpha), math.sin(alpha)
    u_pot = u_inf_x + ug_src @ q + gamma * np.sum(ug_vor, axis=1)
    v_pot = u_inf_y + vg_src @ q + gamma * np.sum(vg_vor, axis=1)

    bl_damp = 1.0 - 0.88 * np.exp(-np.maximum(sdf, 0.0) / 0.014)
    wake_x = np.maximum(0.0, grid_xy[:, 0] - 1.0)
    wake_center_y = math.tan(alpha * 0.65) * wake_x
    wake_half_w = 0.025 + 0.055 * np.sqrt(wake_x)
    wake_defect = np.where(
        grid_xy[:, 0] > 0.98,
        0.24 * np.exp(-((grid_xy[:, 1] - wake_center_y) ** 2) / (2.0 * (wake_half_w ** 2))),
        0.0,
    )

    u_field = u_pot * bl_damp * (1.0 - wake_defect)
    v_field = v_pot * bl_damp

    omega_field = np.zeros_like(u_field)
    vortex_cores: List[Dict[str, float]] = []
    dipole_strength = 0.032 * (abs(gamma) + 0.12 * abs(math.sin(alpha)))

    for k in range(3):
        x_core = 1.08 + 0.21 * k + 0.04 * math.sin(vortex_phase + k * 1.4)
        if x_core > 1.68:
            continue
        y_center = math.tan(alpha * 0.65) * (x_core - 1.0)
        dy_sep = 0.042 + 0.018 * k
        r_core = 0.034 + 0.010 * k
        g_pair = dipole_strength * ((-1.0) ** k) * math.exp(-0.35 * k)

        for lobe_sign in (1.0, -1.0):
            yc_lobe = y_center + lobe_sign * dy_sep
            gamma_lobe = lobe_sign * g_pair
            dx_v = grid_xy[:, 0] - x_core
            dy_v = grid_xy[:, 1] - yc_lobe
            r2 = dx_v ** 2 + dy_v ** 2 + 1e-8
            gauss = np.exp(-r2 / (r_core ** 2))

            vel_factor = (gamma_lobe / (2.0 * math.pi * r2)) * (1.0 - gauss)
            u_field += -dy_v * vel_factor
            v_field += dx_v * vel_factor
            omega_field += (gamma_lobe / (math.pi * (r_core ** 2))) * gauss

            vortex_cores.append(
                {
                    "x": float(x_core),
                    "y": float(yc_lobe),
                    "gamma": float(gamma_lobe),
                    "radius": float(r_core),
                }
            )

    inside_mask = sdf <= 0.0
    u_field = np.where(inside_mask, 0.0, u_field)
    v_field = np.where(inside_mask, 0.0, v_field)

    m_eff = min(mach, 0.88)
    beta = math.sqrt(max(0.08, 1.0 - m_eff ** 2))
    speed_sq = u_field ** 2 + v_field ** 2
    cp_field_inc = 1.0 - speed_sq
    cp_field = cp_field_inc / np.maximum(
        beta + (m_eff ** 2 / (1.0 + beta)) * 0.5 * cp_field_inc, 0.35
    )
    cp_field = np.where(inside_mask, 0.0, np.clip(cp_field, -2.5, 1.2))
    mach_field = np.where(inside_mask, 0.0, mach * np.sqrt(np.maximum(speed_sq, 0.0)))

    return PanelFlowSolution(
        cl=cl,
        cd=cd,
        cd_p=cd_p,
        cd_f=cd_f,
        l_over_d=l_over_d,
        cp_crit=cp_crit,
        max_mach_local=float(max_mach_local),
        surf_cp=surf_cp,
        surf_cf=surf_cf,
        surf_delta_star=surf_ds,
        polar={
            "alpha": polar_alphas,
            "cl": polar_cl,
            "cd": polar_cd,
            "l_over_d": polar_ld,
        },
        grid_shape=[grid_rows, grid_cols],
        grid_xy=grid_xy,
        grid_sdf=sdf,
        grid_u=u_field,
        grid_v=v_field,
        grid_cp=cp_field,
        grid_mach=mach_field,
        grid_vorticity=omega_field,
        vortex_cores=vortex_cores,
    )