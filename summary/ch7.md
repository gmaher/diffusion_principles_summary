# Chapter 7 Summary: Diffusion Models and Optimal Transport

## Overview

This chapter explores the fundamental connections between diffusion models and optimal transport (OT) theory, addressing the central question: **To what extent do diffusion models realize optimal transports between distributions?**

## 1. Core Problem: Distribution-to-Distribution Translation

### The Fundamental Challenge

While standard diffusion models transform data to a Gaussian prior, many applications require **distribution-to-distribution translation** - transforming a source distribution `psrc` into a target `ptgt`. Examples include:

- Converting sketches to photorealistic images
- Translating between artistic styles
- General domain adaptation tasks

### Key Question

> **Given two probability distributions, what is the most efficient way to transform one into the other while minimizing total cost?**

## 2. Taxonomy of Optimal Transport Formulations

### 2.1 Classical Optimal Transport (OT)

#### Static (Monge-Kantorovich) Formulation

```
OT(psrc, ptgt) = inf_{γ∈Γ(psrc,ptgt)} ∫ c(x,y) dγ(x,y)
```

- **Coupling γ**: Joint distribution matching marginals
- **Wasserstein-2 distance**: Special case with quadratic cost c(x,y) = ||x-y||²
- **Brenier's theorem**: Guarantees existence of deterministic optimal map T\* for quadratic cost

#### Dynamic (Benamou-Brenier) Formulation

```
W²₂(psrc, ptgt) = min_{(pt,vt)} ∫₀¹ ∫_{ℝᴰ} ||vt(x)||² pt(x) dx dt
```

- Models transport as continuous-time flow
- Optimal path follows McCann's displacement interpolation (straight lines)
- Equivalent to static formulation under regularity conditions

### 2.2 Entropy-Regularized OT (EOT)

```
EOTε(psrc, ptgt) = min_{γ∈Γ} [∫ c dγ + ε D_KL(γ||psrc⊗ptgt)]
```

**Key Benefits:**

- **Unique solution** due to strict convexity
- **Computational efficiency** via Sinkhorn algorithm
- **Stability** and continuous dependence on inputs
- **Convergence**: EOTε → OT as ε → 0

### 2.3 Schrödinger Bridge (SB)

#### KL Formulation

```
SB(psrc, ptgt) = min_P D_KL(P||R) s.t. P₀=psrc, P_T=ptgt
```

- **P**: Path distribution to optimize
- **R**: Reference process (e.g., Brownian motion)
- Finds most likely deformation of reference matching endpoints

#### Stochastic Control View

```
SBε = min_{vt} (1/2ε) ∫₀ᵀ ∫ ||vt(x)||² pt(x) dx dt
```

- Minimizes control energy while steering dynamics between endpoints
- Solution characterized by coupled PDEs for potentials Ψ and Ψ̂

## 3. Key Relationships Between Formulations

The chapter establishes crucial equivalences:

1. **SB ⟷ EOT**: Schrödinger bridges with Brownian reference are equivalent to entropic OT
2. **EOTε → OT as ε→0**: Entropic regularization converges to classical OT
3. **SBε → OT as ε→0**: Schrödinger bridges converge to deterministic OT
4. **Dynamic ⟷ Static**: Benamou-Brenier and Monge-Kantorovich formulations are equivalent

## 4. Are Diffusion Models Optimal Transport?

### 4.1 Diffusion Models as Schrödinger Half-Bridges

**Key Finding**: Standard diffusion models are **NOT** full Schrödinger bridges, but rather **half-bridges**:

- Full bridge: Enforces both endpoint constraints exactly
- Half-bridge: Enforces only one endpoint (either psrc or ptgt)
- Diffusion models: Only approximate pT ≈ pprior as T→∞

**Diffusion Schrödinger Bridge (DSB)**:

- Iterative algorithm alternating forward/backward passes
- Converges to full bridge satisfying both endpoints exactly

### 4.2 PF-ODE is Generally NOT Optimal Transport

**Lavenant-Santambrogio Result (2022)**:

- The PF-ODE solution map does **not** generally yield the optimal transport map
- Proof by contradiction: Construct initial distributions where optimality fails
- Key insight: OT maps must be gradients of convex potentials (Brenier's theorem)

### 4.3 Flow Matching and Reflow

**Linear Interpolation Flow**:

- Minimizes upper bound on OT kinetic energy for fixed coupling
- Optimal within conditional flow family, but not globally optimal

**Reflow Iterations**:

- Iteratively refines coupling via velocity learning
- Cost-non-increasing but **does not** converge to OT in general
- Counterexamples exist even with gradient velocity constraints

## 5. Key Takeaways

### What Diffusion Models Are:

- Special cases of Schrödinger half-bridges
- Efficient generative models with tractable training
- Provide deterministic (PF-ODE) and stochastic (SDE) transport

### What Diffusion Models Are NOT:

- Generally not optimal transport maps (W₂ sense)
- Not full Schrödinger bridges without additional constraints
- Not guaranteed to minimize transport cost

### Open Questions:

1. Under what conditions can diffusion models be regarded as solving an OT problem?
2. Can modified training objectives bridge the gap to true OT?
3. What is the practical importance of OT optimality for generative modeling?

## 6. Practical Implications

- **For practitioners**: Transport cost may not correlate with downstream performance
- **For theorists**: Gap between generative modeling and OT theory remains significant
- **For researchers**: Intersection of diffusion models and OT offers rich research opportunities

This chapter establishes that while diffusion models share mathematical structures with optimal transport, they generally do not solve OT problems in the classical sense. This distinction is crucial for understanding both the capabilities and limitations of diffusion-based generative models.
