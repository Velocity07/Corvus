import math
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class AirfoilContour:
    """Differentiable closed counter-clockwise airfoil surface representation."""
    coords: torch.Tensor       # (B, 2M-1, 2) closed CCW contour: TE -> upper -> LE -> lower -> TE
    x_upper: torch.Tensor      # (B, M) chordwise coordinates [0 -> 1]
    y_upper: torch.Tensor      # (B, M) upper surface y
    y_lower: torch.Tensor      # (B, M) lower surface y
    # (B, 2M-2, 2) outward unit normals (nx, ny) per panel
    panel_normals: torch.Tensor
    panel_lengths: torch.Tensor  # (B, 2M-2) Euclidean panel arc-lengths ds
    # (B, 2M-2, 2) panel midpoints for Cp/Cf integration
    panel_centers: torch.Tensor


class CSTAirfoil(nn.Module):
    """
    Kulfan Class-Shape Transformation (CST) parameterization in pure PyTorch.

    Maps Bernstein weights w in R^(B, 2*(order + 1)) to smooth, closed airfoil
    geometries with analytical autograd support for inverse shape optimization.
    """

    def __init__(
        self,
        order: int = 5,
        num_points: int = 129,
        n1: float = 0.5,
        n2: float = 1.0,
        te_thickness: float = 0.0,
    ) -> None:
        super().__init__()
        self.order = order
        self.num_points = num_points
        self.n1 = n1
        self.n2 = n2
        self.te_thickness = te_thickness

        # Cosine-clustered x in [0, 1] for dense leading-edge and trailing-edge resolution
        theta = torch.linspace(0.0, math.pi, num_points)
        x = 0.5 * (1.0 - torch.cos(theta))
        self.register_buffer("x", x)

        # Class function C(x) = x^N1 * (1 - x)^N2
        class_fn = (x.clamp(min=0.0) ** n1) * ((1.0 - x).clamp(min=0.0) ** n2)
        self.register_buffer("class_fn", class_fn)

        # Precompute Bernstein basis matrix B_{k,n}(x) of shape (order + 1, num_points)
        basis = []
        for k in range(order + 1):
            coeff = math.comb(order, k)
            b_k = coeff * (x ** k) * ((1.0 - x) ** (order - k))
            basis.append(b_k)
        self.register_buffer("bernstein_basis", torch.stack(basis, dim=0))

    @property
    def num_weights(self) -> int:
        return 2 * (self.order + 1)

    def forward(self, weights: torch.Tensor) -> AirfoilContour:
        """
        Args:
            weights: Tensor of shape (B, 2*(order+1)) or (2*(order+1),).
                     First half = upper surface weights; second half = lower surface weights.
        """
        single = weights.ndim == 1
        if single:
            weights = weights.unsqueeze(0)

        batch_size = weights.shape[0]
        half = self.order + 1
        w_upper = weights[:, :half]
        w_lower = weights[:, half:]

        # Shape functions S(x): (B, M)
        s_upper = torch.matmul(w_upper, self.bernstein_basis)
        s_lower = torch.matmul(w_lower, self.bernstein_basis)

        x_b = self.x.unsqueeze(0).expand(batch_size, -1)
        c_b = self.class_fn.unsqueeze(0).expand(batch_size, -1)

        half_te = 0.5 * self.te_thickness
        y_upper = c_b * s_upper + x_b * half_te
        y_lower = -c_b * s_lower - x_b * half_te

        # Build closed counter-clockwise contour:
        # Upper surface from TE (x=1) to LE (x=0), followed by lower surface from LE to TE (x=1)
        x_up_rev = torch.flip(x_b, dims=[1])
        y_up_rev = torch.flip(y_upper, dims=[1])

        x_closed = torch.cat([x_up_rev, x_b[:, 1:]], dim=1)
        y_closed = torch.cat([y_up_rev, y_lower[:, 1:]], dim=1)
        coords = torch.stack([x_closed, y_closed], dim=-1)  # (B, 2M-1, 2)

        # Panel vectors, arc-lengths, and outward unit normals for CCW contour
        # For a CCW tangent (dx, dy), outward normal is (dy, -dx) / ds
        tangents = coords[:, 1:, :] - coords[:, :-1, :]  # (B, 2M-2, 2)
        dx = tangents[..., 0]
        dy = tangents[..., 1]
        ds = torch.sqrt(dx ** 2 + dy ** 2 + 1e-16)

        nx = dy / ds
        ny = -dx / ds
        normals = torch.stack([nx, ny], dim=-1)
        centers = 0.5 * (coords[:, 1:, :] + coords[:, :-1, :])

        return AirfoilContour(
            coords=coords,
            x_upper=x_b,
            y_upper=y_upper,
            y_lower=y_lower,
            panel_normals=normals,
            panel_lengths=ds,
            panel_centers=centers,
        )

    def thickness_profile(self, weights: torch.Tensor) -> torch.Tensor:
        """Returns chordwise thickness distribution t(x) = y_upper(x) - y_lower(x)."""
        contour = self.forward(weights)
        return contour.y_upper - contour.y_lower

    def max_thickness(self, weights: torch.Tensor) -> torch.Tensor:
        """Returns differentiable max thickness-to-chord ratio (t/c)_max per batch item."""
        t = self.thickness_profile(weights)
        return t.max(dim=-1).values

    def smoothness_penalty(self, weights: torch.Tensor) -> torch.Tensor:
        """
        Second-order finite difference penalty ||D^2 w_u||^2 + ||D^2 w_l||^2.
        Prevents gradient-based optimizers from carving wavy adversarial ripples.
        """
        if weights.ndim == 1:
            weights = weights.unsqueeze(0)
        half = self.order + 1
        wu = weights[:, :half]
        wl = weights[:, half:]
        d2_u = wu[:, 2:] - 2.0 * wu[:, 1:-1] + wu[:, :-2]
        d2_l = wl[:, 2:] - 2.0 * wl[:, 1:-1] + wl[:, :-2]
        return (d2_u.pow(2).sum(dim=-1) + d2_l.pow(2).sum(dim=-1)).mean()

    @torch.no_grad()
    def fit_coordinates(
        self,
        x_target: torch.Tensor,
        y_upper_target: torch.Tensor,
        y_lower_target: torch.Tensor,
        ridge: float = 1e-6,
    ) -> torch.Tensor:
        """
        Fits CST weights to arbitrary target (x, y_upper, y_lower) airfoil coordinates
        via ridge-regularized linear least squares.
        """
        device = self.x.device
        xt = x_target.to(device=device, dtype=torch.float32)
        yu = y_upper_target.to(device=device, dtype=torch.float32)
        yl = y_lower_target.to(device=device, dtype=torch.float32)

        c_t = (xt.clamp(min=0.0) ** self.n1) * \
            ((1.0 - xt).clamp(min=0.0) ** self.n2)
        basis_t = []
        for k in range(self.order + 1):
            coeff = math.comb(self.order, k)
            basis_t.append(coeff * (xt ** k) *
                           ((1.0 - xt) ** (self.order - k)))
        # Design matrix A of shape (N_pts, order + 1)
        A = torch.stack(basis_t, dim=-1) * c_t.unsqueeze(-1)

        half_te = 0.5 * self.te_thickness
        rhs_u = yu - xt * half_te
        rhs_l = -yl - xt * half_te

        reg = ridge * torch.eye(self.order + 1, device=device)
        AtA = A.T @ A + reg
        wu = torch.linalg.solve(AtA, A.T @ rhs_u)
        wl = torch.linalg.solve(AtA, A.T @ rhs_l)
        return torch.cat([wu, wl], dim=0)
