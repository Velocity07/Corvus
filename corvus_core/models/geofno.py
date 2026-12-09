from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """
    2D Fourier Spectral Convolution Layer.
    Transforms latent grid features into Fourier space via rfft2, applies learned
    complex-valued weights to the lowest (modes_y, modes_x) harmonics, and inverts.
    """

    def __init__(self, in_channels: int, out_channels: int, modes_y: int, modes_x: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_y = modes_y
        self.modes_x = modes_x

        scale = 1.0 / (in_channels * out_channels)
        # Store real and imaginary parts explicitly for clean optimizer & AMP compatibility
        self.weights_pos = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_y, modes_x, 2)
        )
        self.weights_neg = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_y, modes_x, 2)
        )

    @staticmethod
    def _compl_mul2d(inp: torch.Tensor, weights_ri: torch.Tensor) -> torch.Tensor:
        # inp: (B, C_in, My, Mx) complex; weights_ri: (C_in, C_out, My, Mx, 2) real
        w = torch.view_as_complex(weights_ri.contiguous())
        return torch.einsum("bixy,ioxy->boxy", inp, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_in, H, W) real tensor
        Returns:
            (B, C_out, H, W) real tensor
        """
        batch_size, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")

        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        my = min(self.modes_y, height // 2)
        mx = min(self.modes_x, width // 2 + 1)

        out_ft[:, :, :my, :mx] = self._compl_mul2d(
            x_ft[:, :, :my, :mx], self.weights_pos[:, :, :my, :mx]
        )
        out_ft[:, :, -my:, :mx] = self._compl_mul2d(
            x_ft[:, :, -my:, :mx], self.weights_neg[:, :, :my, :mx]
        )

        return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")


class FourierBlock2d(nn.Module):
    """Spectral convolution + pointwise 1x1 bypass convolution + LayerNorm + GELU."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(
            width, width, modes_y=modes, modes_x=modes)
        self.bypass = nn.Conv2d(width, width, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.spectral(x) + self.bypass(x)
        return F.gelu(self.norm(h))


class GeoFNO2D(nn.Module):
    """
    Geometry-Aware Fourier Neural Operator (Geo-FNO) for unstructured aerodynamic meshes.

    Inputs:
        vol_inputs:  (B, N_vol, 6)  -> [x, y, sdf, Mach_norm, alpha_norm, logRe_norm]
        surf_inputs: (B, N_surf, 6) -> [x, y, 0.0, Mach_norm, alpha_norm, logRe_norm]
    Outputs:
        vol_pred:    (B, N_vol, 4)  -> normalized [u, v, Cp, nu_t]
        surf_pred:   (B, N_surf, 2) -> physical [surf_Cp, surf_Cf]
    """

    def __init__(
        self,
        in_dim: int = 6,
        latent_channels: int = 64,
        grid_size: int = 32,
        modes: int = 12,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.grid_size = grid_size

        # 1. Diffeomorphic coordinate deformation network psi_theta: R^6 -> [0, 1]^2
        self.coord_deform = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

        # 2. Pointwise feature lifting encoder
        self.lifting = nn.Sequential(
            nn.Linear(in_dim, latent_channels),
            nn.GELU(),
            nn.Linear(latent_channels, latent_channels),
        )

        # 3. 2D Spectral Operator processor on uniform latent grid
        self.fno_blocks = nn.ModuleList(
            [FourierBlock2d(width=latent_channels, modes=modes)
             for _ in range(num_layers)]
        )

        # 4. Volume decoder (fuses global spectral features + local pointwise skip features)
        self.vol_decoder = nn.Sequential(
            nn.Linear(latent_channels * 2, latent_channels),
            nn.GELU(),
            nn.Linear(latent_channels, 4),
        )

        # 5. Surface decoder (queries spectral field at wall nodes for Cp & Cf)
        self.surf_decoder = nn.Sequential(
            nn.Linear(latent_channels * 2, latent_channels),
            nn.GELU(),
            nn.Linear(latent_channels, 2),
        )

    def _compute_latent_coords(self, inputs: torch.Tensor) -> torch.Tensor:
        """Maps physical coordinates smoothly into [0, 1]^2 via residual deformation."""
        # Normalized base physical box heuristic: x in [-1, 2.5], y in [-1.2, 1.2]
        base_x = (inputs[..., 0:1] + 1.0) / 3.5
        base_y = (inputs[..., 1:2] + 1.2) / 2.4
        base_xi = torch.cat([base_x, base_y], dim=-1)
        delta = 0.25 * torch.tanh(self.coord_deform(inputs))
        return torch.sigmoid((base_xi + delta - 0.5) * 3.0)

    def _splat_to_grid(self, xi: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Differentiable bilinear scatter from unstructured nodes (B, N, C)
        onto a uniform Cartesian latent grid (B, C, H, W).
        """
        batch_size, num_nodes, channels = features.shape
        h = w = self.grid_size
        device = features.device

        gx = xi[..., 0] * (w - 1)
        gy = xi[..., 1] * (h - 1)

        x0 = torch.floor(gx).long().clamp(0, w - 2)
        y0 = torch.floor(gy).long().clamp(0, h - 2)
        x1 = x0 + 1
        y1 = y0 + 1

        wx = gx - x0.float()
        wy = gy - y0.float()

        w00 = (1.0 - wx) * (1.0 - wy)
        w10 = wx * (1.0 - wy)
        w01 = (1.0 - wx) * wy
        w11 = wx * wy

        idx00 = y0 * w + x0
        idx10 = y0 * w + x1
        idx01 = y1 * w + x0
        idx11 = y1 * w + x1

        grid_flat = torch.zeros(
            batch_size, h * w, channels, device=device, dtype=features.dtype)
        weight_flat = torch.zeros(
            batch_size, h * w, 1, device=device, dtype=features.dtype)

        for idx, wt in ((idx00, w00), (idx10, w10), (idx01, w01), (idx11, w11)):
            wt_exp = wt.unsqueeze(-1)
            idx_feat = idx.unsqueeze(-1).expand(-1, -1, channels)
            grid_flat.scatter_add_(1, idx_feat, features * wt_exp)
            weight_flat.scatter_add_(1, idx.unsqueeze(-1), wt_exp)

        grid_flat = grid_flat / (weight_flat + 1e-4)
        return grid_flat.view(batch_size, h, w, channels).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _sample_from_grid(grid: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        """
        Queries latent spectral grid (B, C, H, W) at continuous latent coordinates
        xi in [0, 1]^2 of shape (B, N, 2) via bilinear interpolation.
        """
        # grid_sample expects coordinates in [-1, 1] with shape (B, 1, N, 2)
        norm_coords = (2.0 * xi - 1.0).unsqueeze(1)
        sampled = F.grid_sample(
            grid, norm_coords, mode="bilinear", padding_mode="border", align_corners=True
        )
        return sampled.squeeze(2).permute(0, 2, 1).contiguous()

    def forward(
        self, vol_inputs: torch.Tensor, surf_inputs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Lift both volume and surface nodes
        vol_local = self.lifting(vol_inputs)
        surf_local = self.lifting(surf_inputs)

        vol_xi = self._compute_latent_coords(vol_inputs)
        surf_xi = self._compute_latent_coords(surf_inputs)

        # Combine volume and surface nodes when populating the latent spectral grid
        all_xi = torch.cat([vol_xi, surf_xi], dim=1)
        all_feat = torch.cat([vol_local, surf_local], dim=1)

        latent_grid = self._splat_to_grid(all_xi, all_feat)
        for block in self.fno_blocks:
            latent_grid = latent_grid + block(latent_grid)

        vol_global = self._sample_from_grid(latent_grid, vol_xi)
        surf_global = self._sample_from_grid(latent_grid, surf_xi)

        vol_pred = self.vol_decoder(torch.cat([vol_local, vol_global], dim=-1))
        surf_pred = self.surf_decoder(
            torch.cat([surf_local, surf_global], dim=-1))
        return vol_pred, surf_pred
