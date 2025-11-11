# Chapter 9 Summary: Sophisticated Solvers for Fast Sampling

## Core Problem and Motivation

Diffusion model sampling is inherently slow because it requires solving either an SDE or ODE through many small integration steps. This chapter focuses on **training-free acceleration methods** that develop advanced numerical solvers to speed up sampling without additional training, as opposed to training-based approaches (covered in later chapters).

## Key Framework: The PF-ODE Perspective

The sampling process is formulated as solving the Probability Flow ODE (PF-ODE):

```
dx(t)/dt = f(x(t), t) - (1/2)g²(t)∇x log pt(x(t))
```

Most practical schedulers yield a **semilinear structure** where the drift is linear in x:

- Linear part: `f(t)x(t)`
- Nonlinear part: Score/noise prediction term

This structure motivates **exponential integrators** that treat the linear part exactly while approximating only the nonlinear integral, achieving better accuracy for large step sizes.

## Main Solver Families

### 1. **DDIM (Denoising Diffusion Implicit Models)**

- **Core insight**: Can be interpreted as exponential-Euler method applied to the PF-ODE
- **Key formula**: `x̃t = (αt/αs)x̃s - αt((σs/αs) - (σt/αt))ϵφ(x̃s, s)`
- **Characteristics**:
  - First-order accurate (O(h) error)
  - Deterministic sampling (when η=0)
  - Foundation for higher-order methods
- **Alternative view**: Marginal consistency through non-Markovian reverse process

### 2. **DEIS (Diffusion Exponential Integrator Sampler)**

- **Core insight**: Reuse history via polynomial interpolation
- **Method**:
  - Fits Lagrange polynomial through past model evaluations
  - Integrates the fitted polynomial exactly
  - Multistep approach (reuses n+1 past points for order n+1)
- **Advantages**: Higher-order accuracy without extra model calls per step
- **Special case**: DEIS-0 = DDIM

### 3. **DPM-Solver Family**

#### DPM-Solver (Original)

- **Key innovation**: Time reparameterization using half-log SNR
  ```
  λt = (1/2)log(αt²/σt²) = log(αt/σt)
  ```
- **Benefits of λ-parameterization**:
  - Smooths the integrand with exponential weighting
  - Enables efficient Taylor expansions
  - Better step allocation (finer near data, coarser near noise)
- **Implementation**: Taylor expansion in λ-time with closed-form coefficients

#### DPM-Solver++

- **Motivation**: Stability under classifier-free guidance (CFG)
- **Key modifications**:
  - Uses x-prediction instead of ϵ-prediction for stability
  - Thresholding to prevent out-of-distribution samples
- **Two variants**:
  - Single-step (2S): Similar to DPM-Solver but with x-prediction
  - Multistep (2M): Reuses two history points, one call per step

#### DPM-Solver-v3

- **Innovation**: Adaptive parameterization via optimization
- **Method**: Introduces free variables (ℓλ, aλ, bλ) to:
  - Adjust linear term for better stiffness handling
  - Minimize discretization error
- **Result**: Generalized parameterization that subsumes ϵ- and x-prediction as special cases

## Connections to Classical Numerical Methods

| PF-ODE Solver   | Classical Analogue                                  |
| --------------- | --------------------------------------------------- |
| DDIM            | Exponential Euler (or plain Euler for v-prediction) |
| DEIS            | Exponential Adams-Bashforth multistep               |
| DPM-Solver-n    | Exponential Runge-Kutta in log-SNR time             |
| DPM-Solver++ 2M | Exponential Adams-Bashforth (2nd order)             |

## Time-Parallel Methods: ParaDiGMs

- **Key idea**: Reformulate ODE solution as fixed-point problem via Picard iteration
- **Benefits**:
  - Parallel evaluation across time points
  - Compatible with any base solver (DDIM, DPM, etc.)
- **Method**: Sliding window approach with:
  - Parallel drift evaluation within windows
  - Cumulative updates via prefix-sum
  - Adaptive window progression based on convergence

## Practical Impact and Trade-offs

### Efficiency Metric: NFE (Number of Function Evaluations)

- True cost = m × N (evaluations per step × number of steps)
- First-order methods: m = 1
- Higher-order single-step: m ≥ k for order k
- Multistep methods: m ≈ 1 after warm-up
- CFG effectively doubles NFE

### Key Achievements

- Reduction from 50+ steps (DDIM) to 10-20 steps (DPM-Solver family)
- Maintained or improved sample quality
- Stability under guidance for conditional generation

## Parameterization Insights

Different parameterizations (ϵ, x, v, s-prediction) lead to different solver behaviors:

- **v-prediction**: Simplest form, plain Euler = DDIM
- **ϵ/x/s-prediction**: Require exponential integrators for stability
- **Choice impacts**: Numerical stability, especially as t→0 where score can blow up

## Conclusion and Future Directions

While these sophisticated solvers dramatically reduce sampling cost (from hundreds to ~10-20 NFEs), they remain fundamentally iterative. The next frontier explored in subsequent chapters involves:

1. **Distillation methods**: Training fast student models from slow teachers
2. **Direct fast generators**: Learning solution maps from scratch (e.g., Consistency Training)

This progression from improving the solver to learning the solution itself represents the cutting edge of efficient diffusion model deployment.
