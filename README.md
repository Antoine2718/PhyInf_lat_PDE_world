# Physics-Informed Latent World Model on 2D Incompressible Navier–Stokes

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A scientific machine learning research repository investigating whether embedding **explicit 2D spatial differential operators**, a **PDE residual penalty**, and a **Leray–Hodge divergence-free projection** inside a structured latent world model improves multi-horizon forecasting, out-of-distribution (OOD) generalization, and Cross-Entropy Method (CEM) planning on **2D incompressible Navier–Stokes flows**.

> **Engineering & Scientific Philosophy:** Every claim in this repository is backed by deterministic unit/convergence tests (`pytest`), trajectory-disjoint evaluation splits, controlled baselines/ablations, and **unfiltered reporting of negative results**.

---

## Visual Diagnostics & Benchmark Figures

> **Git / Artifacts Note:** The plots below are referenced from `artifacts/` (e.g., `artifacts/benchmark_run/` and `artifacts/plots_3d/`). Ensure those image files are tracked in Git (or exempt from `.gitignore`) so GitHub renders them directly in this README.

### 1. Multi-Horizon Forecast Error & True-Solver CEM Planning
![Multi-Horizon Forecast Error & CEM Planning](artifacts/benchmark_run/fig1_horizon_and_planning.png)

- **What the figure shows:** On the left, multi-step relative $L^2$ rollout error across baselines and ablations; on the right, closed-loop planning objective costs evaluated directly inside the ground-truth pseudo-spectral Navier–Stokes solver.
- **Constructive & analytical insight:** On the initial single-seed run (`seed = 42`, `grid_size = 32`, `epochs = 10`), the trivial **persistence** baseline (`0.0632` final-horizon relative $L^2$ error) outperforms every learned latent and FNO model (`~1.09–1.12`), while true-solver planning costs cluster tightly near `-0.0495` across zero action, latent CEM, random shooting, and true-solver CEM. This immediately diagnoses two actionable bottlenecks rather than hiding them: (1) a range/activation mismatch between signed physical fields $(u, v, \omega)$ and the `[0, 1]` sigmoid decoder head, and (2) weak control authority relative to the quadratic effort penalty over a short horizon. Next step: replace the terminal sigmoid bottleneck with linear/affine channel scaling and test longer horizons ($T \ge 20$) with stronger forcing before drawing conclusions on PDE inductive bias.

### 2. Double Shear Layer — 3D Vorticity Sheet & Speed Field
![Double Shear Layer 3D Vorticity Sheet](artifacts/plots_3d/shear_layer_vorticity_3d.png)

- **What the figure shows:** A 3D surface plot of vorticity $\omega(x, y)$ colored by velocity magnitude $\Vert{}\mathbf{u}(x, y)\Vert{}$, paired with filled vorticity contours projected onto the bottom plane for the periodic double shear layer.
- **Constructive & analytical insight:** The opposing shear bands and projected contours confirm periodic boundary handling and roll-up modulation, while the jagged stair-stepping along steep vorticity fronts reveals coarse-grid discretization pressure (`delta = 0.06` on a coarse grid). For a latent world model, sharp shear gradients are precisely where finite-difference truncation error and Gibbs/aliasing ringing can enter the latent state—making a higher-resolution reference grid ($128 \times 128$) and divergence-free projection diagnostic essential when evaluating shear-layer OOD transfer.

### 3. Spatio-Temporal Kinetic Energy Cascade $\log_{10} E(k, t)$
![Spatio-Temporal Kinetic Energy Cascade](artifacts/plots_3d/turbulence_spectrum_spacetime_3d.jpg)

- **What the figure shows:** A 3D spatio-temporal surface mapping wavenumber $k$, simulation time $t$, and log-scaled shell-averaged kinetic energy $\log_{10} E(k, t)$ during decaying 2D turbulence.
- **Constructive & analytical insight:** The steep drop-off toward high wavenumbers and progressive attenuation over time demonstrate viscous damping and spectral energy localization without blow-up across the $2/3$ dealiasing range. Comparing a predicted rollout's $\log_{10} E(k, t)$ surface against this ground-truth sheet is far more informative than scalar $L^2$ error alone: a model can achieve moderate pixel/field $L^2$ error while over-smoothing high-$k$ eddies or under-dissipating small scales.

### 4. 3D Phase Trajectory of Physical Invariants $(E_c, \Omega, P)$
![3D Physical Invariants Phase Trajectory](artifacts/plots_3d/turbulence_invariants_3d.png)

- **What the figure shows:** A time-colored trajectory through the 3D invariant space formed by domain-averaged kinetic energy $E_c$, enstrophy $\Omega = \frac{1}{2\vert{}\Omega\vert{}}\int \omega^2\,d\mathbf{x}$, and palinstrophy $P = \frac{1}{2\vert{}\Omega\vert{}}\int \vert{}\nabla \omega\vert{}^2\,d\mathbf{x}$.
- **Constructive & analytical insight:** Tracking $(E_c, \Omega, P)$ together acts as a physical "lie detector" for learned fluid dynamics: while viscous 2D flow monotonically dissipates $E_c$ and $\Omega$ in the absence of forcing, palinstrophy $P$ reflects vorticity gradient intensification/stretching. Overlaying latent-decoded trajectories onto this 3D phase manifold provides a crisp diagnostic of whether a PDE-constrained transition preserves physical dissipation geometry or drifts into non-physical energy/gradient regimes.

## 1. Central Research Question

Standard latent world models (e.g., RSSM / Dreamer-style architectures) parameterize latent dynamics using unconstrained neural networks (`GRU`, `ConvNet`, or `Transformer` blocks). While expressive, unconstrained transitions can drift out-of-distribution over multi-step rollouts or learn arbitrary latent gauge symmetries with no physical structure.

This project asks a concrete, falsifiable question:

> **Does imposing a fluid-inspired latent state structure $z_t = (u, v, p, r)$ coupled with explicit 2D finite-difference PDE tendencies, a discrete PDE residual loss, and a spectral Helmholtz–Hodge divergence-free projection yield measurable gains in rollout accuracy, OOD robustness, and closed-loop CEM control—and in which physical regimes does this inductive bias succeed or fail?**

---

## 2. Ground-Truth Solver & Physical Regimes

All benchmark data are **synthetically generated** using a periodic 2D incompressible Navier–Stokes pseudo-spectral solver (`src/pde_world_model/spectral_ns2d.py`) in vorticity–streamfunction $(\omega, \psi)$ formulation on $\Omega = [0, 2\pi)^2$:

$$\frac{\partial \omega}{\partial t} + \mathbf{u} \cdot \nabla \omega = \nu \nabla^2 \omega + f_\omega(\mathbf{x}, t; a_t), \qquad -\nabla^2 \psi = \omega, \qquad \mathbf{u} = \left(\frac{\partial \psi}{\partial y}, -\frac{\partial \psi}{\partial x}\right)$$

### Numerical Verification & Guarantees
- **Spatial Discretization:** Fast Fourier Transform (`torch.fft`) with **Orszag's $2/3$ dealiasing rule** on nonlinear advection products, guaranteeing $\nabla \cdot \mathbf{u} = 0$ up to floating-point machine precision ($\sim 10^{-15}$ in `float64`).
- **Time Integration:** Classical 4th-order Runge–Kutta (**RK4**) with **adaptive CFL sub-stepping** enforcing both advective ($\Delta t \le C_{\text{adv}} \frac{\Delta x}{\max \vert{}\mathbf{u}\vert{}}$) and diffusive ($\Delta t \le C_{\text{diff}} \frac{\Delta x^2}{4\nu}$) stability limits.
- **Analytical & Conservation Tests (`tests/test_spectral_ns2d.py`):**
  - Verified 4th-order temporal convergence ($\sim 16\times$ error reduction per $\Delta t$ halving) and spectral spatial convergence against the exact analytical **Taylor–Green vortex** decay $\omega(x, y, t) = 2\cos(x)\cos(y)e^{-2\nu t}$.
  - Verified strict monotonic decay of kinetic energy $E_c(t) = \frac{1}{2\vert{}\Omega\vert{}}\int \vert{}\mathbf{u}\vert{}^2\,d\mathbf{x}$ and enstrophy $\Omega_{\text{ens}}(t) = \frac{1}{2\vert{}\Omega\vert{}}\int \omega^2\,d\mathbf{x}$ in unforced viscous flows ($\nu > 0$).

### Benchmark Regimes & Controllable Action Space
1. **Taylor–Green Vortex:** Exact decaying vortex array used for analytical solver verification.
2. **Double Shear Layer:** Periodic shear layers developing Kelvin–Helmholtz roll-up instabilities.
3. **Decaying 2D Turbulence:** Band-limited random vorticity fields exhibiting direct enstrophy cascade and viscous dissipation.
4. **Forced Kolmogorov Flow:** Sinusoidally sheared base flow perturbed with broadband noise.
5. **Controllable Physical Forcing ($a_t \in [-1, 1]^2$):** Actions modulate two orthogonal spatial forcing basis modes injected into the vorticity tendency:
   $$f_\omega(x, y; a_t) = \alpha_f \Big(a_{t,0}\cos(k_f y) + a_{t,1}\sin(k_f x)\cos(k_f y)\Big)$$
   where $a_t$ is strictly aligned to govern the transition from state $s_t$ to $s_{t+1}$.

---

## 3. Model Architecture, Baselines & Ablations

### Hybrid Latent World Model (`src/pde_world_model/world_model.py`)
1. **Spatial Encoder / Decoder (`networks.py`):** Encodes 3-channel flow observations $(u, v, \omega) \in \mathbb{R}^{3 \times H \times W}$ onto a coarser periodic latent grid $z_t \in \mathbb{R}^{4 \times H_z \times W_z}$ with channels $(u, v, p, r)$. Uses posterior sampling during training and deterministic posterior mean (`z = mean`) at evaluation/planning time.
2. **Explicit Discrete PDE Tendency (`pde_operators.py`):** Computes second-order centered periodic finite differences (`grad_x`, `grad_y`, `laplacian`, `divergence`) with learnable viscosity $\nu > 0$, scalar diffusivity $\kappa > 0$, damping $\gamma$, and action forcing projection.
3. **Residual Neural Operator (`NeuralTransitionOperator`):** Dilated convolutional residual blocks predicting $\Delta z_{\text{nn}}(z_t, a_t)$ to capture sub-grid closures and unresolved couplings.
4. **Optional Leray–Hodge Projection (`leray_projection`):** Spectral projection onto the discrete divergence-free subspace ($\nabla \cdot (u, v) = 0$) before and after each latent transition step.
5. **Training Objective:** Jointly optimizes observation reconstruction ($\mathcal{L}_{\text{rec}}$), one-step latent dynamics ($\mathcal{L}_{\text{dyn}}$), explicit discrete PDE residual ($\mathcal{L}_{\text{pde}} = \Vert{}\frac{z_{t+1}-z_t}{\Delta t} - F_{\text{PDE}}(z_t, a_t)\Vert{}$), multi-step open-loop rollout error ($\mathcal{L}_{\text{roll}}$), and KL variance regularization, using **trajectory-disjoint `train / val / test` splits** (zero sliding-window leakage).

### Controlled Comparisons (`src/pde_world_model/baselines_ablations.py`)
- **Baselines:**
  - *Persistence:* $\hat{x}_{t+k} = x_0$ (zero-parameter lower bound).
  - *Latent CNN (no PDE):* Same encoder/decoder and residual conv transition, without PDE tendencies or PDE loss.
  - *2D Fourier Neural Operator (FNO):* Action-conditioned spectral convolution layers (`rfft2` / `irfft2`) operating on the latent grid.
  - *Coarse-Grid Pseudo-Spectral Solver:* Classical numerical solver integrated on a coarse grid for speed-vs-accuracy comparison.
- **Ablations:**
  - *Ablation A (`abl_no_pde_loss`):* Hybrid transition with $w_{\text{pde}} = 0$.
  - *Ablation B (`abl_no_explicit_op`):* Explicit PDE tendency disabled ($F_{\text{PDE}} = 0$).
  - *Ablation C (`abl_no_neural_block`):* Pure explicit finite-difference PDE transition ($\Delta z_{\text{nn}} = 0$).
  - *Ablation D (`hybrid_pde` vs. `hybrid_pde_div_free`):* Isolates the exact effect of spectral Leray divergence-free projection.

---

## 4. Quantitative Benchmark Results & Critical Findings

### Initial Experimental Run (`seed = 42`, `grid_size = 32`, `latent_grid = 8`, `epochs = 10`)

> **Key Takeaway (Negative Result on Short-Horizon Forecast Accuracy):** Under the current training budget (`10` epochs on `64` trajectories, `dt_obs = 0.05`) and unconstrained linear observation scaling vs. a `[0, 1]` sigmoid decoder output, **none of the learned latent or FNO models outperform the trivial persistence baseline (`0.0632` relative $L^2$ error)**. All learned models cluster around `1.05–1.12` relative $L^2$ error on both in-distribution and OOD tests.

| Model / Variant | Final Horizon Rel. $L^2$ $\downarrow$ | OOD Viscosity ($\nu = 2\cdot 10^{-4}$) Rel. $L^2$ $\downarrow$ | OOD IC (Shear Layer) Rel. $L^2$ $\downarrow$ | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| **Persistence (Baseline)** | **`0.0632`** | — | — | `0.00` |
| **Hybrid PDE (no div-free proj.)** | `1.0877` | `1.0832` | `1.0637` | `0.26` |
| **Ablation: No Neural Block** | `1.0892` | `1.0874` | `1.0478` | `0.15` |
| **Ablation: No PDE Loss** | `1.0955` | `1.0938` | `1.0556` | `0.18` |
| **Latent CNN (no PDE)** | `1.0963` | `1.0969` | `1.0566` | `3.15` |
| **FNO (2D)** | `1.1136` | `1.1121` | `1.0510` | `0.20` |
| **Hybrid PDE + Leray Proj.** | `1.1158` | `1.1122` | `1.0819` | `0.26` |
| **Ablation: No Explicit Operator** | `1.1185` | `1.1204` | `1.0689` | `0.16` |

*(Note: Single-seed run `seed = 42` shown above; multi-seed runs across 5 seeds `[42, 101, 202, 303, 404]` are supported out-of-the-box via `--seeds` to compute mean ± std.)*

### Closed-Loop CEM Planning Evaluated in the True NS2D Solver

Action sequences optimized in latent space by `LatentPDEPlannerCEM` are executed and scored inside the **ground-truth pseudo-spectral NS2D solver** ($J = -E_c(T) + 0.02\,\overline{\Vert{}a\Vert{}_2^2}$, lower is better):

| Planning Strategy | True-Solver Objective Cost $\downarrow$ | Interpretation |
| :--- | :---: | :--- |
| **Zero Action ($a_t = 0$)** | `-0.04956` | Unforced baseline; quadratic effort penalty makes passive decay competitive |
| **Latent CEM (True-Solver Eval)** | `-0.04954` | Matches zero-action performance; limited by short horizon & model mismatch |
| **True-Solver CEM (Upper Ref.)** | `-0.04935` | Direct rollout optimization on ground-truth NS2D solver |
| **Random Shooting (Equal Budget)** | `-0.04926` | Sampled uniformly at equal trajectory evaluation budget |

### Root-Cause Diagnosis of the Negative Result
1. **Decoder Activation / Target Range Mismatch:** `SpatialDecoder` applies a final `torch.sigmoid` bounding predictions to $[0, 1]$, whereas physical velocity and vorticity fields $(u, v, \omega)$ are signed and zero-mean. Without affine rescaling or linear output heads, reconstruction error saturates near unit relative $L^2$.
2. **Short Training & Rollout Horizon:** At $\Delta t_{\text{obs}} = 0.05$ over short horizons, field changes are small ($\sim 6.3\%$ relative $L^2$ drift), making persistence a strong baseline while under-training a spatial autoencoder + hybrid dynamics model in 10 epochs.
3. **Weak Control Authority vs. Effort Regularization:** Under small forcing amplitudes and short horizons, kinetic energy changes are comparable to the quadratic action penalty, compressing the gap between active planners and zero action.

---

## 5. 3D Navier–Stokes Flow & Spectral Diagnostics

The test and benchmark suite generates 3D physical diagnostics (`src/pde_world_model/viz_3d.py`) to verify numerical fidelity beyond scalar loss curves:

| Diagnostic Figure | Physical Phenomenon Captured |
| :--- | :--- |
| **`artifacts/plots_3d/shear_layer_vorticity_3d.jpg`**<br>*(3D Vorticity Sheet & Speed Field)* | Visualizes the double shear layer at $t = 1.2$: two opposing vorticity sheets $\omega(x, y)$ colored by velocity magnitude $\Vert{}\mathbf{u}(x, y)\Vert{}$, with Kelvin–Helmholtz roll-up modulations and ground-plane contours. |
| **`artifacts/plots_3d/turbulence_spectrum_spacetime_3d.jpg`**<br>*(Spatio-Temporal Energy Cascade $\log_{10} E(k, t)$)* | Tracks the shell-averaged isotropic kinetic energy spectrum across wavenumbers $k$ and time $t \in [0, 0.8]$, illustrating rapid viscous dissipation at high wavenumbers and energy concentration at large scales. |
| **`artifacts/plots_3d/turbulence_invariants_3d.png`**<br>*(3D Invariants Phase Trajectory $(E_c, \Omega, P)$)* | Maps the viscous decay trajectory in the 3D phase space of kinetic energy $E_c$, enstrophy $\Omega$, and palinstrophy $P = \frac{1}{2\vert{}\Omega\vert{}}\int \vert{}\nabla \omega\vert{}^2\,d\mathbf{x}$, confirming monotonic dissipation of $E_c$ and $\Omega$ alongside transient palinstrophy growth during filamentation. |
| **`artifacts/benchmark_run/fig1_horizon_and_planning.png`**<br>*(Multi-Horizon Error & CEM Planning)* | Compares rollout relative $L^2$ error curves across baselines/ablations against true-solver planning costs. |

---

## 6. Reproducibility, Testing & CI

### Installation
```bash
git clone [https://github.com/Antoine2718/PhyInf_lat_PDE_world.git](https://github.com/Antoine2718/PhyInf_lat_PDE_world.git)
cd PhyInf_lat_PDE_world
pip install -e ".[dev]"
pip install matplotlib numpy pyyaml
```
### Single-Command Reproducible Benchmark
Run the full multi-seed comparison (baselines, ablations, OOD viscosity/IC tests, true-solver CEM evaluation, and 3D diagnostic plots) on CPU or a single GPU:
```bash
python scripts/run_experiment.py \
  --seeds 42 101 202 303 404 \
  --grid-size 32 \
  --img-size 32 \
  --latent-grid 8 \
  --num-traj 64 \
  --seq-len 10 \
  --epochs 10 \
  --output-dir artifacts/benchmark_run
```
All aggregated metrics are exported to artifacts/benchmark_run/results.json.
## 7. Repository Structure
```plaintext
PhyInf_lat_PDE_world/
├── .github/workflows/
│   └── ci.yml                       # Automated pytest CI pipeline
├── configs/
│   ├── navier_stockes_2d.yaml       # Legacy prototype configuration
│   └── ns2d_benchmark.yaml          # Multi-seed NS2D benchmark configuration
├── scripts/
│   ├── train_and_eval.py            # Minimal synthetic smoke-test script
│   └── run_experiment.py            # Unified multi-seed benchmark, OOD & CEM runner
├── src/pde_world_model/
│   ├── config.py                    # Dataclasses & YAML loader
│   ├── spectral_ns2d.py             # 2D periodic pseudo-spectral NS solver (RK4, 2/3 dealiasing, CFL)
│   ├── pde_operators.py             # Periodic finite differences, Leray projection & PDE residual
│   ├── networks.py                  # SpatialEncoder, SpatialDecoder & dilated residual blocks
│   ├── world_model.py               # PhysicsInformedLatentWorldModel
│   ├── baselines_ablations.py       # FNO, Latent CNN, Coarse Solver & Ablation variants
│   ├── planner.py                   # Latent Cross-Entropy Method (CEM) planner
│   ├── trainer.py                   # Trajectory-disjoint splits & training/validation loops
│   ├── synthetic_env.py             # Fast 2D advection-diffusion test environment
│   └── viz_3d.py                    # Spectral invariants & 3D Navier-Stokes visual diagnostics
└── tests/
    ├── test_operators_and_model.py  # 2nd-order FD convergence, Leray projection & split tests
    ├── test_spectral_ns2d.py        # Taylor-Green RK4 convergence & viscous dissipation tests
    └── test_ns2d_3d_diagnostics.py  # 3D vorticity, spectrum & invariants plot generation
```
### 8. Honest Scope, Limitations & Next Steps
- Synthetic Data Only: All training and evaluation trajectories come from numerical simulations (pseudo-spectral NS2D and synthetic advection-diffusion), not physical laboratory PIV measurements or real-world video.
- Latent Gauge Symmetries: Even with PDE residuals and Leray projection, encoder–decoder mappings admit channel scaling and mixing symmetries; learned $(\nu, \kappa, \gamma)$ represent effective latent parameters rather than guaranteed ground-truth physical constants.
- Technical Roadmap: Remove the [0, 1] sigmoid bottleneck in SpatialDecoder (use linear output projection + per-channel standardization) to resolve the ~1.09 reconstruction/rollout floor.Scale the 5-seed benchmark to $128 \times 128$ solver resolution with longer rollout horizons ($T = 25\text{–}50$) and stronger forcing authority to test where hybrid PDE + Leray projection beats unconstrained FNO/CNN baselines.
