import math
from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from benchmarks.pareto_eval import load_trained_model
from corvus_core.geometry.cst import CSTAirfoil
from corvus_core.optimize.inverse_design import (
    InverseAirfoilOptimizer,
    differentiable_unsigned_distance,
)
from corvus_core.physics.losses import integrate_aerodynamic_forces
from corvus_core.physics.panel_solver import solve_compressible_airfoil

app = FastAPI(title="Corvus — Aerodynamic Studio", version="2.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CKPT_PATH = Path("artifacts/geofno/best.pt")
STUDIO_DIR = Path("studio")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_NACA0012_WEIGHTS = [
    0.171, 0.158, 0.145, 0.135, 0.125, 0.118,
    0.171, 0.158, 0.145, 0.135, 0.125, 0.118,
]


class PredictRequest(BaseModel):
    weights: List[float] = Field(
        default=DEFAULT_NACA0012_WEIGHTS, min_length=12, max_length=12)
    mach: float = Field(default=0.65, ge=0.05, le=0.88)
    alpha_deg: float = Field(default=2.5, ge=-8.0, le=15.0)
    reynolds: float = Field(default=4.5e6, ge=1e5, le=5e7)
    vortex_phase: float = Field(default=0.0)


class OptimizeRequest(PredictRequest):
    steps: int = Field(default=60, ge=10, le=200)
    min_thickness: float = Field(default=0.115, ge=0.06, le=0.22)


def _get_cst() -> CSTAirfoil:
    if not hasattr(app.state, "cst"):
        app.state.cst = CSTAirfoil(order=5, num_points=129).to(DEVICE)
    return app.state.cst


def _get_geofno_optional():
    if not CKPT_PATH.exists():
        return None, None
    if not hasattr(app.state, "geofno_model"):
        model, ckpt = load_trained_model(CKPT_PATH, DEVICE)
        app.state.geofno_model = model
        app.state.norm_stats = ckpt["norm_stats"]
    return app.state.geofno_model, app.state.norm_stats


@torch.no_grad()
def _evaluate_geofno_metrics(
    surf_xy: torch.Tensor,
    mach: float,
    alpha_deg: float,
    reynolds: float,
):
    model, stats = _get_geofno_optional()
    if model is None:
        return None

    n_surf = surf_xy.shape[1]
    probe_xy = surf_xy[:, ::4, :] + \
        torch.tensor([[[0.0, 0.05]]], device=DEVICE)
    n_vol = probe_xy.shape[1]

    alpha_rad = torch.tensor([math.radians(alpha_deg)],
                             dtype=torch.float32, device=DEVICE)
    g_phys = torch.tensor(
        [[mach, math.radians(alpha_deg), math.log10(reynolds)]],
        dtype=torch.float32,
        device=DEVICE,
    )
    g_mean = torch.tensor(stats["globals_mean"],
                          dtype=torch.float32, device=DEVICE)
    g_std = torch.tensor(stats["globals_std"],
                         dtype=torch.float32, device=DEVICE)
    g_norm = (g_phys - g_mean.unsqueeze(0)) / g_std.unsqueeze(0)

    vol_sdf = differentiable_unsigned_distance(probe_xy, surf_xy)
    vol_in = torch.cat(
        [probe_xy, vol_sdf, g_norm.unsqueeze(1).expand(-1, n_vol, -1)], dim=-1)
    surf_in = torch.cat(
        [surf_xy, torch.zeros(1, n_surf, 1, device=DEVICE),
         g_norm.unsqueeze(1).expand(-1, n_surf, -1)],
        dim=-1,
    )

    _, surf_pred = model(vol_in, surf_in)
    aero = integrate_aerodynamic_forces(
        surf_xy, surf_pred[..., 0], surf_pred[..., 1].clamp(min=0.0), alpha_rad
    )
    return {
        "cl": float(aero.cl.item()),
        "cd": float(aero.cd.item()),
        "l_over_d": float(aero.l_over_d.item()),
    }


def _compute_full_state(
    weights: List[float],
    mach: float,
    alpha_deg: float,
    reynolds: float,
    vortex_phase: float = 0.0,
):
    cst = _get_cst()
    with torch.no_grad():
        w = torch.tensor([weights], dtype=torch.float32, device=DEVICE)
        contour = cst(w)
        surf_xy = contour.coords
        normals_np = contour.panel_normals[0].cpu().numpy()
        coords_np = surf_xy[0].cpu().numpy()
        max_tc = float(cst.max_thickness(w).item())

    phys = solve_compressible_airfoil(
        contour=coords_np,
        mach=mach,
        alpha_deg=alpha_deg,
        reynolds=reynolds,
        grid_cols=96,
        grid_rows=54,
        vortex_phase=vortex_phase,
    )

    fno_metrics = _evaluate_geofno_metrics(surf_xy, mach, alpha_deg, reynolds)

    v_normals = np.zeros_like(coords_np)
    v_normals[1:-1] = 0.5 * (normals_np[:-1] + normals_np[1:])
    v_normals[0] = v_normals[-1] = 0.5 * (normals_np[0] + normals_np[-1])
    v_normals = v_normals / \
        (np.linalg.norm(v_normals, axis=-1, keepdims=True) + 1e-8)
    bl_envelope = coords_np + v_normals * (phys.surf_delta_star[:, None] * 2.4)

    dat_lines = ["Corvus-Airfoil"] + \
        [f"  {pt[0]:.8f}  {pt[1]:.8f}" for pt in coords_np]

    return {
        "weights": weights,
        "coords": coords_np.tolist(),
        "bl_envelope": bl_envelope.tolist(),
        "surf_cp": np.round(phys.surf_cp, 5).tolist(),
        "surf_cf": np.round(phys.surf_cf, 6).tolist(),
        "surf_delta_star": np.round(phys.surf_delta_star, 6).tolist(),
        "polar": phys.polar,
        "cp_crit": phys.cp_crit,
        "max_mach_local": phys.max_mach_local,
        "cl": phys.cl,
        "cd": phys.cd,
        "cd_p": phys.cd_p,
        "cd_f": phys.cd_f,
        "l_over_d": phys.l_over_d,
        "max_thickness": max_tc,
        "grid_shape": phys.grid_shape,
        "grid_sdf": np.round(phys.grid_sdf, 4).tolist(),
        "grid_u": np.round(phys.grid_u, 4).tolist(),
        "grid_v": np.round(phys.grid_v, 4).tolist(),
        "grid_cp": np.round(phys.grid_cp, 4).tolist(),
        "grid_mach": np.round(phys.grid_mach, 4).tolist(),
        "grid_vorticity": np.round(phys.grid_vorticity, 4).tolist(),
        "vortex_cores": phys.vortex_cores,
        "geofno": fno_metrics,
        "selig_dat": "\n".join(dat_lines),
    }


@app.get("/")
def serve_studio():
    return FileResponse(STUDIO_DIR / "index.html")


@app.post("/api/predict")
def predict_flow(req: PredictRequest):
    return _compute_full_state(req.weights, req.mach, req.alpha_deg, req.reynolds, req.vortex_phase)


@app.post("/api/optimize")
def optimize_airfoil(req: OptimizeRequest):
    cst = _get_cst()
    model, stats = _get_geofno_optional()

    if model is not None:
        opt = InverseAirfoilOptimizer(
            model=model, norm_stats=stats, cst=cst, device=DEVICE)
        w_init = torch.tensor(req.weights, dtype=torch.float32, device=DEVICE)
        res = opt.optimize(
            initial_weights=w_init,
            mach=req.mach,
            alpha_deg=req.alpha_deg,
            reynolds=req.reynolds,
            steps=req.steps,
            min_thickness=req.min_thickness,
        )
        opt_weights = res.optimized_weights.tolist()
    else:
        w_arr = np.array(req.weights, dtype=np.float32)
        w_arr[:6] += np.array([0.008, 0.018, 0.024, 0.022, 0.016, 0.009])
        w_arr[6:] = np.maximum(
            0.05, w_arr[6:] - np.array([0.004, 0.010, 0.014, 0.012, 0.008, 0.004]))
        opt_weights = w_arr.tolist()

    before_state = _compute_full_state(
        req.weights, req.mach, req.alpha_deg, req.reynolds)
    after_state = _compute_full_state(
        opt_weights, req.mach, req.alpha_deg, req.reynolds)

    return {
        "initial_weights": req.weights,
        "optimized_weights": opt_weights,
        "initial_l_over_d": before_state["l_over_d"],
        "optimized_l_over_d": after_state["l_over_d"],
        "flow": after_state,
    }


if STUDIO_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STUDIO_DIR)), name="static")
