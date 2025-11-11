# Comprehensive Summary: Differential Equations for Diffusion Models

## Overview

This appendix provides a mathematical foundation for understanding diffusion models through the lens of differential equations, progressing from deterministic ODEs to stochastic SDEs, and connecting them to probability density evolution and diffusion model theory.

## Part A: Differential Equations Foundations

### A.1 Ordinary Differential Equations (ODEs)

**Core Concept**: ODEs describe deterministic evolution where knowing the initial state uniquely determines the entire trajectory.

**Mathematical Form**:

```
dx(t)/dt = v(x(t), t)
```

**Key Results**:

- **Existence & Uniqueness Theorem**: Under Lipschitz conditions, ODEs have unique solutions given an initial condition
- **Non-intersection Property**: Different solution trajectories cannot cross (crucial for flow-based models)
- **Exponential Integration Factor**: For semilinear ODEs `dx/dt = L(t)x + N(x,t)`, solutions can be decomposed into linear and nonlinear components
- **Numerical Methods**: Euler, Heun, and Runge-Kutta methods provide practical approximations

### A.2 Stochastic Differential Equations (SDEs)

**Core Concept**: SDEs extend ODEs by incorporating randomness through Brownian motion.

**Mathematical Form**:

```
dx(t) = f(x(t), t)dt + g(t)dw(t)
```

**Key Components**:

- **Wiener Process**: Continuous-time random walk with Gaussian increments
- **Discretization**: `x_{t+Δt} = x_t + f(x_t,t)Δt + g(t)√Δt·ε_t` where ε_t ~ N(0,I)
- **Euler-Maruyama Method**: Primary numerical solver for SDEs

## Part B: Density Evolution

### B.1 Change-of-Variables Framework

A unified progression from discrete to continuous transformations:

1. **Single Bijection**: `p₁(x₁) = p₀(Ψ⁻¹(x₁))·|det(∂Ψ⁻¹/∂x₁)|`

2. **Multiple Bijections**: Log-density accumulates Jacobian determinants along the transformation chain (foundation of Normalizing Flows)

3. **Continuous-Time Limit → Continuity Equation**:

   ```
   ∂p_t/∂t + ∇·(p_t f) = 0
   ```

   - Describes probability conservation under deterministic flow
   - Continuous analogue of change-of-variables formula

4. **With Stochasticity → Fokker-Planck Equation**:
   ```
   ∂p_t/∂t = -∇·(fp_t) + (1/2)g²(t)Δp_t
   ```
   - Adds diffusion term for spreading due to noise

### B.2 Physical Interpretation

The continuity equation represents conservation of probability mass, analogous to fluid dynamics where density changes equal net flux through boundaries.

## Part C: Advanced Tools for Diffusion Models

### C.1 Itô's Formula (Stochastic Chain Rule)

**Why Needed**: Brownian paths are nowhere differentiable, invalidating classical calculus.

**Key Insight**: Second-order terms matter in stochastic calculus because `(dw_t)² = dt`

**1D Itô's Formula**: For h(x_t, t) where dx_t = f dt + g dw_t:

```
dh = (∂h/∂t + f·∂h/∂x + (1/2)g²·∂²h/∂x²)dt + g·∂h/∂x·dw_t
```

**Applications**:

- Deriving Fokker-Planck equation from SDEs
- Computing moments of stochastic processes
- Solving linear SDEs in closed form

### C.2 Girsanov's Theorem

**Core Question**: How does the likelihood of an observed path change when we change only the drift in an SDE?

**Likelihood Ratio Formula**: For two SDEs differing only in drift (f vs f̃):

```
p_f(x_{0:T})/p_{f̃}(x_{0:T}) = exp(∫δᵀg⁻¹dw_t - (1/2)∫||g⁻¹δ||²dt)
```

where δ = f - f̃

**Significance for Diffusion Models**:

1. **Bridges Two Objectives**:

   - Marginal distribution matching (snapshots at each time)
   - Joint path distribution matching (entire trajectory)

2. **Score Matching ↔ Path KL Divergence**:

   ```
   D_KL(P||P_φ) ∝ E[∫||s_φ(x_t,t) - ∇log p_t(x_t)||²dt]
   ```

3. **Implicit Likelihood Training**: Score matching implicitly maximizes data likelihood through the change-of-measure formula

## Key Takeaways for Diffusion Models

1. **Mathematical Foundation**: Diffusion models use SDEs to transform noise into data, with the forward process adding noise and the reverse process removing it

2. **Density Evolution**: The Fokker-Planck equation governs how probability densities evolve under both drift and diffusion

3. **Score Function**: Learning the score (∇log p_t) enables reversal of the diffusion process

4. **Theoretical Guarantees**: Existence/uniqueness theorems ensure well-defined flows, while Girsanov's theorem connects score matching to likelihood maximization

5. **Numerical Methods**: Specialized solvers (exponential integrators, DPM-solvers) exploit the semilinear structure of diffusion ODEs for efficient sampling

This mathematical framework provides the rigorous foundation for understanding how diffusion models generate high-quality samples by learning to reverse a noise-adding process.
