

<div align="center">

<img src="cover1.png" alt="Corvus Aerodynamic Surrogate & Inverse Design Platform" width="100%" />

# CORVUS

**Differentiable Geometry-Aware Fourier Neural Operator (Geo-FNO) & Compressible Aerodynamic Studio**

[![Python](https://img.shields.io/badge/Python-3.11-0f172a?style=flat-square&logo=python&logoColor=38bdf8)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-0f172a?style=flat-square&logo=pytorch&logoColor=f59e0b)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-0f172a?style=flat-square&logo=fastapi&logoColor=10b981)](https://fastapi.tiangolo.com/)
[![WebGL](https://img.shields.io/badge/Three.js-WebGL_3D-0f172a?style=flat-square&logo=threedotjs&logoColor=a78bfa)](https://threejs.org/)
[![Solver](https://img.shields.io/badge/Physics-RANS_%7C_Hess--Smith_Panel-1e293b?style=flat-square)](#architecture)
[![License](https://img.shields.io/badge/License-MIT-1e293b?style=flat-square)](LICENSE)

</div>

---

### Overview

**Corvus** is a computational aerodynamics engine combining a **Geometry-Aware Fourier Neural Operator (Geo-FNO)**, a **Compressible Hess-Smith Panel & Integral Boundary-Layer Solver**, and a **Differentiable Kulfan CST Shape Optimizer**. The platform predicts full-field velocity $(u, v)$, pressure coefficient ($C_p$), skin friction ($C_f$), and turbulent viscosity ($\nu_t$) on unstructured airfoil meshes in milliseconds, then backpropagates lift-to-drag efficiency ($L/D$) directly into 12-DoF Bernstein geometry weights under structural thickness constraints.

---

### Aerodynamic Studio

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="app1.png" alt="2D Compressible Wind Tunnel & Surface Cp Polar" width="100%" />
      <br />
      <strong>2D Wind Tunnel & Direct CST Sculpting</strong><br />
      Sub-pixel bilinear scalar fields (<code>Cp</code>, <code>Mach</code>, <code>|U|/U∞</code>, <code>ωz</code>), 52 RK4 streamline ribbons, trailing-edge Lamb-Oseen vortex dipoles, draggable CST control handles, and synchronized chordwise <code>-Cp</code> polar inspection.
    </td>
    <td width="50%" valign="top">
      <img src="app2.png" alt="3D Swept Wing WebGL Telemetry & Drag Polar" width="100%" />
      <br />
      <strong>3D Swept Wing & Multi-Station Graphwork</strong><br />
      Spanwise tapered wing extrusion with elliptic loading, internal structural rib frames, 3D streamlines, wingtip vortex roll-up, 17-point <code>Cl/Cd</code> polar sweeps, and boundary-layer <code>Cf / δ*</code> profiles.
    </td>
  </tr>
</table>

---

### System Architecture & Specifications

| Module | Path | Implementation & Numerical Spec |
| :--- | :--- | :--- |
| **CST Geometry Engine** | `corvus_core/geometry/cst.py` | Order-5 Bernstein polynomials ($12$ design weights $\mathbf{w} \in \mathbb{R}^{12}$), $257$ cosine-clustered contour nodes, exact analytical outward normals $\mathbf{n} = (dy, -dx)/ds$, thickness & $\Delta^2 \mathbf{w}$ smoothness penalties. |
| **Mesh Preprocessor** | `corvus_core/data/preprocess.py` | Boundary-layer importance sampling ($70\%$ weighted via $P(\mathbf{x}) \propto (\vert{}\phi(\mathbf{x})\vert{} + \epsilon)^{-1.5}$, $30\%$ far-field), $4{,}096$ volume nodes + $257$ surface nodes packed into compressed `.npz` shards. |
| **Geo-FNO Surrogate** | `corvus_core/models/geofno.py` | Diffeomorphic coordinate deformation $\psi_\theta: \Omega_{\text{phys}} \to [0,1]^2$, bilinear grid splatting ($32 \times 32$), 4 Fourier spectral convolution blocks ($k_{\max}=12$, $64$ channels), dual volume/surface decoders. |
| **Physics Loss** | `corvus_core/physics/losses.py` | Relative $L_2$ field loss, Smooth-$L_1$ surface $C_p$/$C_f$, wind-axis integrated $C_l$/$C_d$ consistency, and autograd divergence residual $\Vert{}\nabla \cdot \mathbf{u}\Vert{}_2^2$. |
| **Compressible Solver** | `corvus_core/physics/panel_solver.py` | $(N+1)\times(N+1)$ Hess-Smith source-vortex linear system with Kutta condition, Karman-Tsien compressibility correction, Thwaites/turbulent boundary layer, wave drag above $C_p^*$, and 17-point $\alpha$ sweep. |
| **Inverse Optimizer** | `corvus_core/optimize/inverse_design.py` | Frozen-surrogate PyTorch autograd optimization of $\mathbf{w}$ maximizing $L/D$ subject to $(t/c)_{\max} \ge \tau_{\min}$ and curvature regularization; exports standard Selig `.dat` coordinates. |
| **Inference & Studio** | `api/main.py`, `studio/index.html` | FastAPI REST backend (`/api/predict`, `/api/optimize`) paired with a zero-dependency HTML5 Canvas + Three.js WebGL post-processor. |

---

### Benchmark & Ablation Protocol

Models are evaluated on held-out test geometries across volume relative $L_2$ error, surface $C_p$ relative $L_2$ error, lift MAE ($\vert{}\Delta C_l\vert{}$), drag error in aerodynamic drag counts ($1\text{ count} = 10^{-4}$ in $C_d$), and single-query inference latency vs. classical RANS CFD ($180\text{ s}$ baseline):

| Model Architecture | Parameters | Vol Rel $L_2$ (%) | Surf $C_p$ $L_2$ (%) | $\Vert{}\Delta C_l\Vert{}$ MAE | Drag Error (counts) | Latency (ms) | Speedup vs. RANS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fourier-Feature MLP** | 69K | — | — | — | — | — | — |
| **PointNet Surrogate** | 92K | — | — | — | — | — | — |
| **Geo-FNO2D (Corvus)** | 418K | — | — | — | — | **26.8 ms** | **6,703×** |

> Run `python scripts/train_airfrans_ablation.py --epochs 80 --batch-size 16` on GPU to populate the full 1,000-case OpenFOAM **AirfRANS** ablation rows and export `benchmarks/pareto_results_airfrans.json`.

---

### Quickstart

```bash
# 1. Clone and install editable package
git clone [https://github.com/Velocity07/Corvus.git](https://github.com/Velocity07/Corvus.git)
cd Corvus
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e .

# 2. Run physics, autograd, and data pipeline verification tests
pytest -v

# 3. Train local verification surrogate & launch Corvus Aerodynamic Studio
python -m corvus_core.train --model geofno --epochs 20 --auto-generate-demo
uvicorn api.main:app --reload

```

Open **`http://127.0.0.1:8000`** to access the interactive wind tunnel, 3D swept-wing viewport, and gradient-based airfoil optimizer.

---

### Full AirfRANS Training & SU2 RANS Verification

```bash
# Train 3-model ablation benchmark on OpenFOAM AirfRANS dataset
pip install airfrans
python scripts/train_airfrans_ablation.py --epochs 80 --batch-size 16

# Evaluate trained checkpoints
python benchmarks/pareto_eval.py --checkpoints artifacts/geofno/best.pt artifacts/mlp/best.pt artifacts/pointnet/best.pt

```

Optimized airfoil contours export directly to `benchmarks/su2_verify/corvus_opt_airfoil.dat` in Selig format for compressible Spalart-Allmaras RANS validation using `benchmarks/su2_verify/corvus_rans.cfg`.

---

### Repository Structure

Corvus/
├── api/
│   └── main.py                     
├── benchmarks/
│   ├── su2_verify/
│   │   └── corvus_rans.cfg        
│   └── pareto_eval.py              
├── corvus_core/
│   ├── data/
│   │   ├── dataset.py              
│   │   └── preprocess.py          
│   ├── geometry/
│   │   └── cst.py                 
│   ├── models/
│   │   ├── baselines.py           
│   │   └── geofno.py             
│   ├── optimize/
│   │   └── inverse_design.py       
│   ├── physics/
│   │   ├── losses.py              
│   │   └── panel_solver.py       
│   └── train.py                    
├── paper/
│   └── corvus_preprint.tex        
├── scripts/
│   └── train_airfrans_ablation.py 
├── studio/
│   └── index.html                 
├── tests/                         
├── cover1.png                     
├── app1.png                       
└── app2.png                        

### System & Autograd Dataflow

```mermaid
flowchart LR
    classDef input fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef geom fill:#0f172a,stroke:#f59e0b,stroke-width:1.5px,color:#f8fafc
    classDef neural fill:#0f172a,stroke:#a78bfa,stroke-width:1.5px,color:#f8fafc
    classDef physics fill:#0f172a,stroke:#10b981,stroke-width:1.5px,color:#f8fafc
    classDef opt fill:#1e1b4b,stroke:#f43f5e,stroke-width:1.5px,color:#f8fafc

    W["CST Weights w in R^12<br/>6 Upper + 6 Lower"]:::input
    BC["Freestream Regime<br/>Mach, Alpha, Reynolds"]:::input

    CST["Kulfan CST Engine<br/>257 Nodes + Normals n + SDF phi"]:::geom

    FNO["Geo-FNO2D Surrogate<br/>Diffeomorphic Grid + 4x Spectral FFT"]:::neural
    PANEL["Hess-Smith Panel Solver<br/>Kutta + Karman-Tsien + BL"]:::physics

    INT["Force Contour Integration<br/>Cl, Cd, L/D, Cp*, Polar"]:::physics
    OPT["Constrained Autograd Optimizer<br/>max L/D | t/c >= tau | Smoothness"]:::opt
    OUT["Selig .dat Export + WebGL Studio<br/>SU2 RANS Verification"]:::input

    W --> CST
    CST --> FNO
    CST --> PANEL
    BC --> FNO
    BC --> PANEL
    FNO --> INT
    PANEL --> INT
    INT --> OPT
    OPT -. "d(L/D)/dw" .-> W
    INT --> OUT
```

### Geo-FNO2D Tensor Architecture

```mermaid
flowchart TB
    classDef tensor fill:#090d16,stroke:#64748b,stroke-width:1px,color:#e2e8f0
    classDef layer fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef spec fill:#17153b,stroke:#a78bfa,stroke-width:1.5px,color:#f8fafc
    classDef out fill:#06281e,stroke:#10b981,stroke-width:1.5px,color:#f8fafc

    VIN["Volume Inputs (B, 4096, 6)<br/>[x, y, phi, M, alpha, logRe]"]:::tensor
    SIN["Surface Inputs (B, 257, 6)<br/>[x, y, 0, M, alpha, logRe]"]:::tensor

    LIFT["Pointwise Lifting MLP<br/>6 -> 64 Channels"]:::layer
    DEF["Coordinate Deformation psi_theta<br/>Physical Mesh -> Latent [0, 1]^2"]:::layer

    SPLAT["Differentiable Bilinear Splatting<br/>Unstructured Nodes -> (B, 64, 32, 32)"]:::spec
    FFT["4x Fourier Spectral Blocks<br/>rfft2 -> Complex Modes (12x12) -> irfft2<br/>+ 1x1 Bypass + GroupNorm + GELU"]:::spec
    SAMPLE["Bilinear Grid Sampling<br/>Latent Grid -> Query Nodes"]:::spec

    VDEC["Volume Decoder (128 -> 4)<br/>[u/U, v/U, Cp, nu_t/nu]"]:::out
    SDEC["Surface Decoder (128 -> 2)<br/>[Surface Cp, Skin Friction Cf]"]:::out

    VIN --> LIFT
    SIN --> LIFT
    VIN --> DEF
    SIN --> DEF
    LIFT --> SPLAT
    DEF --> SPLAT
    SPLAT --> FFT
    FFT --> SAMPLE
    DEF --> SAMPLE
    LIFT --> VDEC
    LIFT --> SDEC
    SAMPLE --> VDEC
    SAMPLE --> SDEC
```

### Data & Training Pipeline

```mermaid
flowchart LR
    classDef stage fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef data fill:#0f172a,stroke:#f59e0b,stroke-width:1.5px,color:#f8fafc
    classDef eval fill:#0f172a,stroke:#10b981,stroke-width:1.5px,color:#f8fafc

    RAW["AirfRANS OpenFOAM<br/>1,000 RANS Cases (~10 GB)"]:::data
    PREP["preprocess.py<br/>70% Inverse-SDF BL Sampling<br/>30% Far-Field + CST Fit"]:::stage
    SHARD["Compressed .npz Shards<br/>4,096 Vol + 257 Surf (<450 MB)"]:::data
    TRAIN["train.py (80 Epochs)<br/>Rel L2 + Surf Cp + Force + div(u)"]:::stage
    BENCH["pareto_eval.py<br/>MLP vs PointNet vs Geo-FNO2D<br/>Drag Counts + Latency"]:::eval

    RAW --> PREP --> SHARD --> TRAIN --> BENCH
```


---
For any license related information see the " LICENSE " section .