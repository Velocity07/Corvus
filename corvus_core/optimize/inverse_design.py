import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from corvus_core.geometry.cst import CSTAirfoil
from corvus_core.models.geofno import GeoFNO2D
from corvus_core.physics.losses import integrate_aerodynamic_forces


@dataclass
class OptimizationResult:
    initial_weights: np.ndarray
    optimized_weights: np.ndarray
    initial_coords: np.ndarray
    optimized_coords: np.ndarray
    initial_cp: np.ndarray
    optimized_cp: np.ndarray
    initial_cl: float
    optimized_cl: float
    initial_cd: float
    optimized_cd: float
    initial_l_over_d: float
    optimized_l_over_d: float
    max_thickness: float
    history: List[Dict[str, float]]


def differentiable_unsigned_distance(
    points: torch.Tensor, contour: torch.Tensor
) -> torch.Tensor:
    """
    Exact differentiable Euclidean distance from off-body query points (B, N_pts, 2)
    to the closed airfoil contour (B, N_surf, 2) so phi(x; w) updates smoothly
    with respect to CST geometry weights w.
    """
    a = contour[:, :-1, :].unsqueeze(1)  # (B, 1, S, 2)
    b = contour[:, 1:, :].unsqueeze(1)   # (B, 1, S, 2)
    p = points.unsqueeze(2)              # (B, N, 1, 2)

    ab = b - a
    ab_len_sq = (ab * ab).sum(dim=-1) + 1e-12
    ap = p - a
    t = ((ap * ab).sum(dim=-1) / ab_len_sq).clamp(0.0, 1.0)
    closest = a + t.unsqueeze(-1) * ab
    dist_sq = ((p - closest) ** 2).sum(dim=-1)
    min_dist = torch.sqrt(dist_sq.min(dim=-1).values + 1e-12)
    return min_dist.unsqueeze(-1)  # (B, N, 1)


def export_selig_dat(coords: np.ndarray, out_path: str | Path, name: str = "Corvus-Opt-01") -> None:
    """
    Exports closed counter-clockwise airfoil coordinates (TE -> upper -> LE -> lower -> TE)
    in standard Selig .dat format for SU2 / OpenFOAM / XFOIL CFD verification.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(f"{name}\n")
        for x, y in coords:
            fp.write(f"  {x:.8f}  {y:.8f}\n")


class InverseAirfoilOptimizer:
    """
    Freezes the trained Geo-FNO surrogate and optimizes the 12 CST Bernstein weights
    via PyTorch autograd to maximize aerodynamic efficiency L/D subject to:
      1. Minimum structural thickness constraint: (t/c)_max >= min_thickness
      2. Non-self-intersecting interior thickness: y_upper(x) - y_lower(x) >= 0
      3. Second-order curvature smoothness regularization (prevents adversarial ripples)
      4. Trust-region proximity to valid airfoil parameter manifold
    """

    def __init__(
        self,
        model: GeoFNO2D,
        norm_stats: Dict[str, List[float]],
        cst: Optional[CSTAirfoil] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.cst = (cst or CSTAirfoil(order=5, num_points=129)).to(self.device)
        self.g_mean = torch.tensor(
            norm_stats["globals_mean"], dtype=torch.float32, device=self.device)
        self.g_std = torch.tensor(
            norm_stats["globals_std"], dtype=torch.float32, device=self.device)

        # Build a fixed near-airfoil and wake probe cloud for differentiable SDF queries
        self.probe_xy = self._build_probe_cloud().to(self.device)

    @staticmethod
    def _build_probe_cloud(n_points: int = 512) -> torch.Tensor:
        gen = torch.Generator().manual_seed(123)
        x = torch.empty(n_points).uniform_(-0.35, 1.65, generator=gen)
        y = torch.empty(n_points).normal_(0.0, 0.28, generator=gen)
        # Keep probes outside core airfoil thickness envelope [-0.08, 0.08] for x in [0.02, 0.98]
        in_core = (x > 0.02) & (x < 0.98) & (y.abs() < 0.085)
        y = torch.where(in_core, y.sign() * 0.095 + 0.02, y)
        return torch.stack([x, y], dim=-1).unsqueeze(0)  # (1, N, 2)

    def _evaluate_design(
        self,
        weights: torch.Tensor,
        mach: float,
        alpha_deg: float,
        reynolds: float,
    ):
        contour = self.cst(weights)  # (1, 2M-1, 2)
        surf_xy = contour.coords
        n_surf = surf_xy.shape[1]
        n_vol = self.probe_xy.shape[1]

        alpha_rad = torch.tensor(
            [math.radians(alpha_deg)], dtype=torch.float32, device=self.device)
        g_phys = torch.tensor(
            [[mach, math.radians(alpha_deg), math.log10(reynolds)]],
            dtype=torch.float32,
            device=self.device,
        )
        g_norm = (g_phys - self.g_mean.unsqueeze(0)) / self.g_std.unsqueeze(0)

        vol_sdf = differentiable_unsigned_distance(self.probe_xy, surf_xy)
        vol_inputs = torch.cat(
            [self.probe_xy, vol_sdf, g_norm.unsqueeze(
                1).expand(-1, n_vol, -1)],
            dim=-1,
        )
        surf_inputs = torch.cat(
            [surf_xy, torch.zeros(1, n_surf, 1, device=self.device), g_norm.unsqueeze(
                1).expand(-1, n_surf, -1)],
            dim=-1,
        )

        _, surf_pred = self.model(vol_inputs, surf_inputs)
        surf_cp = surf_pred[..., 0]
        surf_cf = surf_pred[..., 1].clamp(min=0.0)
        aero = integrate_aerodynamic_forces(
            surf_xy, surf_cp, surf_cf, alpha_rad)
        return contour, surf_cp, aero

    def optimize(
        self,
        initial_weights: torch.Tensor,
        mach: float = 0.68,
        alpha_deg: float = 2.5,
        reynolds: float = 4.5e6,
        steps: int = 80,
        lr: float = 3e-3,
        min_thickness: float = 0.115,
        w_thickness: float = 250.0,
        w_smooth: float = 12.0,
        w_trust: float = 1.5,
    ) -> OptimizationResult:
        w0 = initial_weights.detach().clone().to(self.device)
        if w0.ndim == 1:
            w0 = w0.unsqueeze(0)

        # Baseline evaluation before optimization
        with torch.no_grad():
            c0, cp0, aero0 = self._evaluate_design(
                w0, mach, alpha_deg, reynolds)

        w_param = w0.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([w_param], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps, eta_min=lr * 0.1)

        best_score = -float("inf")
        best_w = w0.clone()
        history: List[Dict[str, float]] = []

        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            _, _, aero = self._evaluate_design(
                w_param, mach, alpha_deg, reynolds)

            t_profile = self.cst.thickness_profile(w_param)
            t_max = t_profile.max(dim=-1).values
            # 1. Minimum max-thickness hinge penalty
            pen_thick = F.relu(min_thickness - t_max).pow(2).mean()
            # 2. Prevent upper/lower surface crossover anywhere along chord
            pen_cross = F.relu(-t_profile[:, 1:-1]).pow(2).mean()
            # 3. Curvature smoothness penalty
            pen_smooth = self.cst.smoothness_penalty(w_param)
            # 4. Trust-region penalty relative to initial baseline geometry
            pen_trust = (w_param - w0).pow(2).mean()

            # Maximize L/D while maintaining positive lift and satisfying constraints
            objective = (
                -aero.l_over_d.mean()
                + w_thickness * (pen_thick + 5.0 * pen_cross)
                + w_smooth * pen_smooth
                + w_trust * pen_trust
            )
            objective.backward()
            optimizer.step()
            scheduler.step()

            # Keep weights in physically plausible aerodynamic range
            with torch.no_grad():
                w_param.clamp_(-0.05, 0.45)
                feasible = float(t_max.item()) >= (
                    min_thickness - 2e-3) and float(t_profile.min().item()) >= -1e-4
                ld_val = float(aero.l_over_d.item())
                if feasible and ld_val > best_score:
                    best_score = ld_val
                    best_w = w_param.detach().clone()

            history.append(
                {
                    "step": step,
                    "cl": float(aero.cl.item()),
                    "cd": float(aero.cd.item()),
                    "l_over_d": float(aero.l_over_d.item()),
                    "max_thickness": float(t_max.item()),
                }
            )

        with torch.no_grad():
            c_opt, cp_opt, aero_opt = self._evaluate_design(
                best_w, mach, alpha_deg, reynolds)
            final_thick = float(self.cst.max_thickness(best_w).item())

        return OptimizationResult(
            initial_weights=w0[0].cpu().numpy(),
            optimized_weights=best_w[0].cpu().numpy(),
            initial_coords=c0.coords[0].cpu().numpy(),
            optimized_coords=c_opt.coords[0].cpu().numpy(),
            initial_cp=cp0[0].cpu().numpy(),
            optimized_cp=cp_opt[0].cpu().numpy(),
            initial_cl=float(aero0.cl.item()),
            optimized_cl=float(aero_opt.cl.item()),
            initial_cd=float(aero0.cd.item()),
            optimized_cd=float(aero_opt.cd.item()),
            initial_l_over_d=float(aero0.l_over_d.item()),
            optimized_l_over_d=float(aero_opt.l_over_d.item()),
            max_thickness=final_thick,
            history=history,
        )
