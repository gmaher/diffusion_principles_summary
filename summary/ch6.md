# Chapter 6 Summary: A Unified and Systematic Lens on Diffusion Models

## Core Thesis

This chapter demonstrates that the three main perspectives on diffusion models—**variational**, **score-based**, and **flow-based**—are not distinct approaches but different facets of the same underlying principle. All methods define a forward corruption process that traces a path of marginal distributions, then learn a time-varying vector field to transport a simple prior to the data distribution.

## 1. The Conditioning Trick: Making the Intractable Tractable (§6.1)

The key insight unifying all approaches is the **conditioning on x₀**, which transforms intractable objectives into tractable ones:

### Original (Intractable) Objectives:

- **Variational**: Learn p*φ(x*{t-Δt}|x*t) to approximate the unknown p(x*{t-Δt}|x_t)
- **Score-Based**: Learn s_φ(x_t,t) to approximate the unknown ∇_x log p_t(x_t)
- **Flow-Based**: Learn v_φ(x_t,t) to match the unknown oracle velocity v_t(x_t)

### Transformed (Tractable) Objectives:

By conditioning on the clean data x₀, each objective becomes a simple regression problem with known targets:

- **Variational**: Use the known Gaussian p(x\_{t-Δt}|x_t,x₀)
- **Score-Based**: Use the known conditional score ∇\_{x_t} log p_t(x_t|x₀) = -ε/σ_t
- **Flow-Based**: Use the known conditional velocity v_t(x_t|x₀) = α'\_t x₀ + σ'\_t ε

## 2. Four Equivalent Parameterizations (§6.2)

The chapter identifies four standard parameterizations that are **mathematically equivalent**:

1. **ε-Prediction (Noise)**: Predicts E[ε|x_t]
2. **x-Prediction (Clean)**: Predicts E[x₀|x_t]
3. **Score Prediction**: Predicts ∇\_{x_t} log p_t(x_t)
4. **Velocity Prediction**: Predicts E[dx_t/dt|x_t]

### Key Equivalence Relations:

```
ε* = -σ_t s*
x* = (1/α_t)x_t + (σ²_t/α_t)s*
v* = α'_t x* + σ'_t ε*
```

All four can be converted between each other through simple algebraic transformations.

## 3. Universal Training Objective Structure (§6.2.2)

All diffusion model training objectives follow a template:

```
L(φ) = E_{x₀,ε} E_{t~p_time(t)} [ ω(t) ||NN_φ(x_t,t) - (A_t x₀ + B_t ε)||²₂ ]
```

With four key design choices:

- **(A)** Noise schedule via α_t and σ_t
- **(B)** Prediction type and regression targets
- **(C)** Time-weighting function ω(t)
- **(D)** Time distribution p_time(t)

## 4. All Affine Flows Are Equivalent (§6.3.3)

A crucial insight: **any affine interpolation** x_t = α_t x₀ + σ_t ε can be transformed into the canonical linear schedule:

```
x_t^FM = (1-t)x₀ + tε
```

Through time reparameterization τ(t) = σ_t/(α_t + σ_t) and spatial rescaling c(t) = α_t + σ_t:

```
x_t = c(t) · x_τ(t)^FM
```

This means the choice of noise schedule is essentially a choice of time and space parameterization, not fundamentally different modeling.

## 5. The Fokker-Planck Equation: Universal Governing Principle (§6.4)

The chapter culminates in showing that all three perspectives respect the same **Fokker-Planck equation** governing density evolution:

### Unified Framework:

- **Forward Process**: All methods construct a path from p_data to p_prior
- **Reverse Process**: All methods learn to reverse this path
- **Common Constraint**: The marginal densities evolve according to the continuity equation

### Key Result:

Both the deterministic PF-ODE and stochastic reverse-SDEs produce the same marginal density path {p_t}:

```
dx̄(t) = [v*(x̄,t) - ½γ²(t)s*(x̄,t)]dt + γ(t)dw̄(t)
```

Where γ(t) is a free parameter controlling stochasticity:

- γ(t) = 0: Pure ODE (deterministic)
- γ(t) = g(t): Original reverse-SDE
- Other choices: Different levels of stochasticity with same marginals

## 6. Practical Implications

### Equivalence at Gradient Level (§6.3.6):

All parameterizations produce equivalent gradients up to time-dependent weights:

```
||s_φ - s*||² = (1/σ²_t)||ε_φ - ε*||² = (α²_t/σ⁴_t)||x_φ - x*||²
```

### Advantages of v-Prediction with Linear Schedule (§6.3.4):

- **Constant target magnitude**: E[||v_t||²] remains stable across time
- **No schedule curvature**: With α_t = 1-t, σ_t = t, second derivatives vanish
- **Simpler numerical integration**: No separate linear term to handle

## Key Takeaway

Despite their diverse origins and motivations, **all modern diffusion methods implement the same fundamental mechanism**: they learn a time-dependent vector field that transports probability mass from a simple prior to the data distribution, with the evolution governed by the Fokker-Planck equation. The differences lie only in parameterization and implementation details, not in the underlying generative principle.

This unification provides:

1. **Theoretical clarity**: Understanding that different methods are equivalent
2. **Practical flexibility**: Freedom to choose parameterizations based on computational convenience
3. **Foundation for improvements**: A principled basis for developing faster sampling and training methods

The chapter establishes that generation in diffusion models is fundamentally about **solving differential equations**, setting the stage for Part C (improving sampling through better solvers) and Part D (learning fast generators).
