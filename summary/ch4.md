# Chapter 4 Summary: Diffusion Models Today - Score SDE Framework

## Overview

This chapter presents the continuous-time framework for diffusion models through Stochastic Differential Equations (SDEs), unifying the previously discrete DDPM and NCSN approaches into a single, elegant mathematical formulation.

## 1. Core Concepts

### 1.1 From Discrete to Continuous Time

The chapter begins by showing how both NCSN and DDPM can be viewed as discretizations of a common continuous-time process:

**Unified Pattern**: Both follow the structure

```
x_{t+Δt} ≈ x_t + f(x_t, t)Δt + g(t)√Δt·ε_t
```

where:

- NCSN: `f(x,t) = 0`, `g(t) = √(dσ²/dt)`
- DDPM: `f(x,t) = -½β(t)x`, `g(t) = √β(t)`

### 1.2 Forward SDE

The forward process is governed by:

```
dx(t) = f(x(t), t)dt + g(t)dw(t), x(0) ~ p_data
```

This gradually transforms data into noise, with:

- **Perturbation kernels**: `p_t(x_t|x_0)` - how clean data evolves to noisy versions
- **Marginal densities**: `p_t(x_t)` - distributions at each time point

## 2. Key Mathematical Results

### 2.1 Reverse-Time SDE

**Anderson's Theorem**: The time-reversed process follows:

```
dx̄(t) = [f(x̄(t),t) - g²(t)∇_x log p_t(x̄(t))]dt + g(t)dw̄(t)
```

**Key insight**: The score function `∇_x log p_t(x)` is the only unknown needed to reverse the forward process!

### 2.2 Probability Flow ODE (PF-ODE)

A deterministic alternative that preserves the same marginal distributions:

```
dx/dt = f(x(t),t) - ½g²(t)∇_x log p_t(x(t))
```

**Advantages**:

- Bidirectional (can be integrated forward or backward)
- Benefits from established ODE solvers
- Enables exact likelihood computation

### 2.3 Fokker-Planck Equation

Governs the evolution of marginal densities:

```
∂_t p_t(x) = -∇_x·[f(x,t)p_t(x)] + ½g²(t)Δ_x p_t(x)
```

This ensures that the forward SDE, reverse SDE, and PF-ODE all share the same marginal distributions `{p_t}`.

## 3. Training and Sampling

### 3.1 Training Objective

Learn a neural network `s_φ(x,t)` to approximate the score function via:

```
L_DSM(φ) = ½E_t E_{x_0} E_{p_t(x_t|x_0)} [ω(t)||s_φ(x_t,t) - ∇_{x_t}log p_t(x_t|x_0)||²]
```

### 3.2 Sampling Methods

**Via Reverse SDE** (Euler-Maruyama):

```
x_{t-Δt} ← x_t - [f(x_t,t) - g²(t)s_φ(x_t,t)]Δt + g(t)√Δt·ε
```

**Via PF-ODE** (Euler method):

```
x_{t-Δt} ← x_t - [f(x_t,t) - ½g²(t)s_φ(x_t,t)]Δt
```

## 4. SDE Instantiations

### 4.1 Variance Exploding (VE) SDE

- **Drift**: `f = 0`
- **Diffusion**: `g(t) = √(dσ²/dt)`
- **Example**: NCSN with geometric noise schedule
- **Prior**: `N(0, σ²(T)I)`

### 4.2 Variance Preserving (VP) SDE

- **Drift**: `f(x,t) = -½β(t)x`
- **Diffusion**: `g(t) = √β(t)`
- **Example**: DDPM with linear schedule
- **Prior**: `N(0, I)`

## 5. Key Insights

### 5.1 Generation as ODE/SDE Solving

**Central Insight**: Sampling from diffusion models = numerically solving differential equations

- This explains slow sampling (many integration steps needed)
- Opens door to acceleration via advanced ODE solvers

### 5.2 Score Function as Universal Component

The score `∇_x log p_t(x)` appears naturally in:

- Reverse-time SDE (with coefficient `g²(t)`)
- PF-ODE (with coefficient `½g²(t)`)
- Connection to Langevin dynamics and denoising

### 5.3 Flexibility in Process Design

Multiple processes can share the same marginal distributions:

- Stochastic (SDE) vs Deterministic (ODE)
- Different parameterizations (α_t, σ_t vs f(t), g(t))
- All unified through Fokker-Planck equation

## 6. Practical Implications

### 6.1 Advantages of Continuous Framework

- **Unified theory**: DDPM and NCSN as special cases
- **Mathematical rigor**: Well-established SDE theory
- **Flexibility**: Custom noise schedules and drift designs
- **Tools**: Leverage numerical ODE/SDE solvers

### 6.2 Applications Enabled

- **Exact likelihood**: Via PF-ODE and change of variables
- **Latent encoding**: Forward PF-ODE integration
- **Controllable generation**: Manipulate latent codes
- **Fast sampling**: Advanced numerical solvers

## 7. Mathematical Foundations

### 7.1 Key Mathematical Tools

- **Wiener process**: Models continuous random fluctuations
- **Itô calculus**: Handles stochastic differential equations
- **Fokker-Planck equation**: Describes density evolution
- **Change of variables**: Enables likelihood computation

### 7.2 Connection to Other Frameworks

- **Variational**: Continuous limit of ELBO optimization
- **Score-based**: Score matching at all noise levels
- **Flow-based**: PF-ODE as deterministic transport map

## Conclusion

The Score SDE framework represents a major theoretical advance, providing:

1. A **unified continuous-time perspective** on diffusion models
2. **Principled mathematical foundations** via SDEs
3. **Practical advantages** through ODE formulations
4. A **bridge to flow-based methods** via deterministic dynamics

This framework transforms generation from an ad-hoc iterative procedure into the well-studied problem of solving differential equations, opening new avenues for both theoretical analysis and practical improvements. The next chapter will explore how the deterministic PF-ODE connects to the flow-based perspective, completing the unified picture of modern diffusion models.
