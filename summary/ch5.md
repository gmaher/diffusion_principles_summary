# Chapter 5 Summary: Flow-Based Perspective - From Normalizing Flows to Flow Matching

## Core Concept

This chapter presents the **third fundamental perspective** on diffusion models through the lens of **deterministic flows**. It demonstrates how the change-of-variables formula, a cornerstone of probability theory, evolves from discrete Normalizing Flows to continuous Neural ODEs, ultimately culminating in the efficient Flow Matching framework.

## 1. Foundations: Normalizing Flows (NFs)

### Key Principle

NFs transform a simple prior distribution into complex data distribution via **invertible mappings**:

- **Change-of-Variables Formula**: For invertible f, if x = f(z) where z ~ p_prior:
  ```
  log p(x) = log p_prior(z) + log|det(∂f⁻¹(x)/∂x)|
  ```

### Practical Implementation

- **Sequential Composition**: Stack multiple simple invertible transforms f = f\_{L-1} ∘ ... ∘ f_0
- **Efficient Architectures**:
  - Planar flows: Simple transformations with tractable Jacobians
  - Residual flows: f(z) = z + v(z) with contractive v

## 2. Neural ODEs: Continuous-Time Extension

### Evolution from Discrete to Continuous

Neural ODEs generalize discrete NFs to continuous time via the ODE:

```
dx(t)/dt = v_φ(x(t), t)
```

### Instantaneous Change-of-Variables

The continuous analog of the discrete formula:

```
d/dt log p(x(t), t) = -∇_x · v_φ(x(t), t)
```

**Key Challenge**: Training requires solving ODEs within the optimization loop, making it computationally expensive.

## 3. Flow Matching Framework

### Core Innovation

Flow Matching provides **simulation-free training** by:

1. Pre-defining a probability path {p_t} connecting source and target distributions
2. Learning a velocity field that satisfies the continuity equation
3. Using a **conditioning trick** to make training tractable

### Three-Step Process

#### Step 1: Define Conditional Path

- Specify marginal densities via conditional distributions:
  ```
  p_t(x_t) = ∫ p_t(x_t|z)π(z)dz
  ```
- Boundary conditions: p_0 = p_src, p_1 = p_tgt

#### Step 2: Velocity Field

- Governed by the **continuity equation** (deterministic Fokker-Planck):
  ```
  ∂p_t/∂t + ∇·(v_t(x)p_t(x)) = 0
  ```
- Multiple velocity fields can induce the same density evolution

#### Step 3: Conditional Training Strategy

- **Intractable objective**: L*FM(φ) = E[||v*φ(x_t, t) - v_t(x_t)||²]
- **Tractable alternative** via conditioning:
  ```
  L_CFM(φ) = E[||v_φ(x_t, t) - v_t(x_t|z)||²]
  ```
- The minimizer recovers the marginal velocity: v\*(x_t, t) = E[v_t(x_t|z)|x_t]

## 4. Constructing Probability Paths

### Two Complementary Approaches

#### Probability-Path-First (Eulerian View)

- Start with conditional density p_t(·|z)
- Derive velocity field analytically
- Natural for Gaussian conditional paths

#### Flow-First (Lagrangian View)

- Specify conditional flow map Ψ\_{0→t}(·|z)
- Obtain velocity by differentiation: v*t = dΨ*{0→t}/dt ∘ Ψ\_{0→t}⁻¹
- Natural for geometry-structured spaces

### Common Conditioning Schemes

1. **Two-sided conditioning** (z = (x_0, x_1)):

   - Interpolates between arbitrary endpoints
   - Deterministic paths: x_t = (1-t)x_0 + tx_1

2. **One-sided conditioning** (z = x_0 or x_1):
   - Recovers diffusion-like setups
   - **Gaussian FM = Diffusion Models** when source is Gaussian

## 5. Canonical Affine Flow and Reflow

### Linear Interpolation

The canonical choice: x_t = (1-t)x_0 + tx_1 yields simple training:

```
L = E[||v_φ(x_t, t) - (x_1 - x_0)||²]
```

### Reflow: Iterative Path Straightening

**Problem**: Independent coupling creates meandering paths

**Solution**: Reflow procedure

1. Train initial flow with independent coupling
2. **Rectify**: Use trained model to create dependent coupling
3. Iterate to progressively straighten paths

**Key Properties**:

- Never increases transport cost
- Progressively reduces path curvature
- Improves numerical stability

## Key Insights and Connections

### Equivalence to Diffusion Models

- **Gaussian FM is equivalent to diffusion models** with velocity prediction
- Both use the same conditioning trick for tractable training
- Different parameterizations (score vs. velocity) of the same process

### Comparison Table

| Aspect           | Diffusion Models         | General FM                |
| ---------------- | ------------------------ | ------------------------- |
| Source           | Gaussian prior           | Arbitrary                 |
| Target           | Data distribution        | Arbitrary                 |
| Conditional path | Gaussian N(αt·x_0, σt²I) | Flexible                  |
| Training trick   | Denoising score matching | Conditional flow matching |
| Underlying PDE   | Fokker-Planck            | Continuity equation       |

### Advantages of Flow Matching

1. **Flexibility**: Transports between arbitrary distributions
2. **Efficiency**: Simulation-free training (unlike Neural ODEs)
3. **Simplicity**: Direct regression objective
4. **Generality**: Encompasses diffusion as special case

## Conclusion

This chapter completes the trilogy of perspectives on diffusion models. The flow-based view reveals that:

- All three frameworks (variational, score-based, flow-based) describe the same continuous-time generative process
- Each uses a conditioning strategy to enable tractable learning
- The Fokker-Planck/continuity equation serves as the universal governing principle

The next chapter will formally unify these perspectives, demonstrating their mathematical equivalence and revealing diffusion models as different lenses viewing the same fundamental generative principle.
