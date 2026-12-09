import math
from typing import Tuple
import torch
import torch.nn as nn


class FourierFeatureMLP(nn.Module):
    """
    Ablation Baseline 1: Pointwise Residual MLP with Gaussian Fourier Positional Encoding.
    Tests pointwise coordinate regression without spatial spectral operator learning.
    """

    def __init__(self, in_dim: int = 6, hidden_dim: int = 128, num_frequencies: int = 16) -> None:
        super().__init__()
        self.register_buffer(
            "b_mat", torch.randn(in_dim, num_frequencies) * 2.0 * math.pi
        )
        enc_dim = in_dim + 2 * num_frequencies

        self.trunk = nn.Sequential(
            nn.Linear(enc_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.vol_head = nn.Linear(hidden_dim, 4)
        self.surf_head = nn.Linear(hidden_dim, 2)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        proj = torch.matmul(x, self.b_mat)
        return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)

    def forward(
        self, vol_inputs: torch.Tensor, surf_inputs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_vol = self.trunk(self._encode(vol_inputs))
        h_surf = self.trunk(self._encode(surf_inputs))
        return self.vol_head(h_vol), self.surf_head(h_surf)


class PointNetAerodynamicBaseline(nn.Module):
    """
    Ablation Baseline 2: Classic PointNet Surrogate with global max/mean context pooling.
    Tests unstructured global pooling against Geo-FNO's spectral convolution layers.
    """

    def __init__(self, in_dim: int = 6, hidden_dim: int = 128) -> None:
        super().__init__()
        self.point_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.vol_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        self.surf_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self, vol_inputs: torch.Tensor, surf_inputs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f_vol = self.point_encoder(vol_inputs)
        f_surf = self.point_encoder(surf_inputs)

        all_feat = torch.cat([f_vol, f_surf], dim=1)
        g_max = all_feat.max(dim=1, keepdim=True).values
        g_mean = all_feat.mean(dim=1, keepdim=True)
        g_ctx = torch.cat([g_max, g_mean], dim=-1)

        vol_cat = torch.cat(
            [f_vol, g_ctx.expand(-1, f_vol.shape[1], -1)], dim=-1)
        surf_cat = torch.cat(
            [f_surf, g_ctx.expand(-1, f_surf.shape[1], -1)], dim=-1)
        return self.vol_head(vol_cat), self.surf_head(surf_cat)
