# Principles of Diffusion Models Summary

This is an AI generated chapter-by-chapter summary of the recent text [Principles of Diffusion Models](https://www.arxiv.org/abs/2510.21890) by Chieh-Hsin Lai, Yang Song, Dongjun Kim, Yuki Mitsufuji and Stefano Ermon.

# Part A (ch1): Deep Generative Modeling

## Overview

Deep Generative Models (DGMs) are neural networks that learn to generate new samples by approximating the probability distribution of training data (pϕ ≈ pdata).

## Core Challenge

The **normalization problem**: Ensuring valid probability densities requires computing intractable partition functions Z(ϕ) = ∫exp(Eϕ(x'))dx' in high dimensions.

## Model Categories

### Explicit Models (directly parameterize pϕ(x))

1. **Autoregressive Models**: Factorize p(x) = ∏p(xi|x<i) for exact likelihood
2. **VAEs**: Use latent variables with encoder-decoder structure, optimize ELBO bound
3. **Normalizing Flows**: Bijective mappings with change-of-variables formula
4. **Energy-Based Models**: Define p(x) ∝ exp(-E(x)), require special training techniques

### Implicit Models

**GANs**: Generator-discriminator framework, no explicit density but high-quality samples

## Training Objectives

- **Forward KL divergence**: Standard choice, equivalent to Maximum Likelihood
- **Fisher divergence**: Measures score function differences, enables score-based methods
- Other divergences (f-divergences, Wasserstein) induce different learning behaviors

## Key Trade-offs

Each approach balances:

- Tractability vs. expressiveness
- Training efficiency vs. sample quality
- Explicit likelihood vs. implicit generation

## Connection to Diffusion Models

Diffusion models combine insights from:

- VAEs → Hierarchical structure (DDPMs)
- EBMs → Score matching (Score SDEs)
- Flows → Continuous transformations (Flow Matching)

## Summary

Different generative modeling approaches address the fundamental normalization challenge through various computational strategies, providing the conceptual foundation for modern diffusion models.

# B (ch2-7): Origins and Foundations of Diffusion Models

## Part I: The Evolution of Generative Modeling to Diffusion Models

### The Variational Foundation (Chapter 2)

The journey toward modern diffusion models begins with **Variational Autoencoders (VAEs)**, which established the fundamental principle of optimizing likelihood through variational bounds. VAEs introduced the encoder-decoder architecture with a crucial innovation: maximizing the Evidence Lower Bound (ELBO), which decomposes into reconstruction and regularization terms. However, VAEs suffered from a critical limitation—they produced blurry outputs due to the decoder averaging over overlapping latent regions.

**Hierarchical VAEs (HVAEs)** attempted to address this by stacking multiple latent layers to capture structure at multiple scales through progressive generation. While conceptually powerful, HVAEs faced significant training challenges including instability and weak gradient signals to deeper layers.

The breakthrough came with **Denoising Diffusion Probabilistic Models (DDPMs)**, which revolutionized the approach by **fixing the encoding process** as a simple forward noising procedure and only learning the reverse denoising process. This elegant solution eliminated HVAE's training instabilities while maintaining the hierarchical structure. DDPMs transform data through a fixed forward process that gradually adds Gaussian noise:

```
x_i = √(ᾱ_i)x_0 + √(1-ᾱ_i²)ε
```

The model then learns to reverse this process through either noise prediction (ε-parameterization) or clean data prediction (x-parameterization). Despite superior sample quality, DDPMs required hundreds to thousands of sequential denoising steps, making sampling computationally expensive.

### The Score-Based Revolution (Chapter 3)

Simultaneously, a different lineage emerged from **Energy-Based Models (EBMs)**. The key insight was that generation requires only the **score function** (gradient of log-density) rather than the normalized probability itself:

```
s(x) = ∇_x log p(x)
```

This eliminated the intractable partition function problem that plagued classical EBMs. However, standard score matching required expensive second-order derivatives.

**Denoising Score Matching (DSM)** solved this by adding noise to data and learning to predict the score of the noisy distribution. The connection to denoising was formalized through **Tweedie's formula**:

```
E[x|x̃] = x̃ + σ²∇_x̃ log p_σ(x̃)
```

This revealed that following the score with appropriate step size recovers the denoised estimate.

**Noise Conditional Score Networks (NCSN)** extended this to multiple noise levels, training a single network to learn scores across a noise schedule. The sampling process used **annealed Langevin dynamics**, starting from high noise and progressively reducing it.

Remarkably, the chapter revealed that score and noise prediction are mathematically equivalent:

```
s*(x_σ, σ) = -(1/σ)ε*(x_σ, σ)
```

This established that NCSN and DDPM, despite different origins, were solving the same fundamental problem.

## Part II: Modern Unification Through Continuous-Time Frameworks

### The Score SDE Framework (Chapter 4)

The discrete perspectives converged into a unified continuous-time framework through **Stochastic Differential Equations (SDEs)**. Both NCSN and DDPM could be viewed as discretizations of continuous processes governed by:

```
dx(t) = f(x(t), t)dt + g(t)dw(t)
```

**Anderson's theorem** provided the crucial reverse-time SDE:

```
dx̄(t) = [f(x̄(t),t) - g²(t)∇_x log p_t(x̄(t))]dt + g(t)dw̄(t)
```

This showed that reversing any forward diffusion process requires only the score function. Additionally, the framework revealed a **Probability Flow ODE (PF-ODE)**—a deterministic alternative preserving the same marginal distributions:

```
dx/dt = f(x(t),t) - ½g²(t)∇_x log p_t(x(t))
```

The continuous framework provided:

- Unified theory encompassing DDPM (Variance Preserving) and NCSN (Variance Exploding) as special cases
- Mathematical rigor through established SDE theory
- Practical advantages via ODE formulations for exact likelihood computation
- A bridge to flow-based methods through deterministic dynamics

### The Flow-Based Perspective (Chapter 5)

The third fundamental perspective emerged from **Normalizing Flows**, which use invertible mappings and the change-of-variables formula for exact likelihood computation. **Neural ODEs** extended this to continuous time:

```
dx(t)/dt = v_φ(x(t), t)
```

However, training Neural ODEs required expensive ODE solving within the optimization loop.

**Flow Matching** provided the breakthrough with simulation-free training through three key innovations:

1. Pre-defining a probability path connecting distributions
2. Learning a velocity field satisfying the continuity equation
3. Using a **conditioning trick** for tractable training

The crucial insight was transforming the intractable objective:

```
L_FM(φ) = E[||v_φ(x_t, t) - v_t(x_t)||²]
```

Into a tractable conditional version:

```
L_CFM(φ) = E[||v_φ(x_t, t) - v_t(x_t|z)||²]
```

Remarkably, **Gaussian Flow Matching is mathematically equivalent to diffusion models** with velocity parameterization, revealing another deep connection between seemingly different approaches.

## Part III: The Unified Theory

### Complete Unification (Chapter 6)

Chapter 6 demonstrates that all three perspectives—variational, score-based, and flow-based—are **different facets of the same underlying principle**. The unifying insight is the **conditioning trick** that transforms intractable objectives into tractable regression problems:

- **Variational**: Condition on x₀ to use known Gaussian posteriors
- **Score-Based**: Condition on x₀ to obtain known conditional scores
- **Flow-Based**: Condition on x₀ for known conditional velocities

The chapter establishes **four mathematically equivalent parameterizations**:

1. ε-prediction (noise)
2. x-prediction (clean data)
3. Score prediction
4. Velocity prediction

All connected through simple algebraic transformations:

```
ε* = -σ_t s*
v* = α'_t x* + σ'_t ε*
```

Furthermore, all training objectives follow a universal template:

```
L(φ) = E_{x₀,ε} E_t [ω(t)||NN_φ(x_t,t) - (A_t x₀ + B_t ε)||²]
```

The **Fokker-Planck equation** emerges as the universal governing principle, with all methods respecting the same density evolution constraints. This reveals that generation in diffusion models fundamentally involves **solving differential equations**.

### Connections to Optimal Transport (Chapter 7)

The final chapter explores whether diffusion models realize optimal transport between distributions. Key findings include:

1. **Diffusion models are Schrödinger half-bridges**, not full bridges—they only enforce one endpoint constraint exactly

2. **The PF-ODE does NOT generally yield optimal transport maps**, as proven by Lavenant and Santambrogio (2022)

3. **Flow Matching with linear interpolation** minimizes an upper bound on transport cost but isn't globally optimal

4. **Reflow iterations** progressively straighten paths but don't converge to true optimal transport

This establishes that while diffusion models share mathematical structures with optimal transport theory, they generally **do not solve classical OT problems**. This distinction is crucial for understanding both capabilities and limitations.

## Key Takeaways

The evolution from VAEs to modern diffusion models represents a profound theoretical journey:

1. **All modern diffusion methods implement the same mechanism**: learning a time-dependent vector field that transports probability from a simple prior to data

2. **The conditioning trick is universal**: Making intractable objectives tractable by conditioning on clean data

3. **Multiple equivalent perspectives exist**: Variational, score-based, and flow-based views are mathematically equivalent

4. **Generation equals differential equation solving**: This insight opens doors for acceleration through advanced numerical methods

5. **Diffusion models are not optimal transport**: Despite structural similarities, they solve a different (and often more practical) problem

This unified understanding provides both theoretical clarity and practical flexibility, establishing a principled foundation for future improvements in training efficiency, sampling speed, and application domains.

# C (ch8-9): Sampling of Diffusion Models

## Part I: Controllable Generation Through Guidance (Chapter 8)

### Theoretical Foundation

The cornerstone of controllable diffusion generation lies in the **Bayesian decomposition of conditional scores**:

```
∇xt log pt(xt|c) = ∇xt log pt(xt) + ∇xt log pt(c|xt)
```

This elegant decomposition reveals that conditional sampling can be achieved by augmenting an unconditional score with a guidance term, enabling precise control while maintaining generation quality.

### Three Paradigms of Guidance

**1. Classifier Guidance (CG)**

- Trains a separate classifier on noisy data across all timesteps
- Adds weighted classifier gradients to guide generation
- Offers flexibility with pre-trained models but requires expensive auxiliary training

**2. Classifier-Free Guidance (CFG)**

- Single model learns both conditional and unconditional distributions
- Randomly drops conditions during training (~10% null token rate)
- Became the dominant approach due to superior efficiency and stability
- Guidance weight ω controls the fidelity-diversity trade-off

**3. Training-Free Guidance**

- Leverages arbitrary loss functions as surrogate likelihoods
- Enables zero-shot control (e.g., CLIP guidance for style transfer)
- Particularly powerful for inverse problems (denoising, inpainting)

### From Control to Alignment: DPO Revolution

The chapter bridges from simple conditioning to **preference alignment**, addressing how to make outputs align with human values beyond just matching conditions.

**Direct Preference Optimization (DPO)** eliminates the traditional RLHF pipeline's complexity by:

- Deriving an implicit reward function directly from the policy
- Converting preference learning into a simple classification problem
- Adapting to diffusion models through path-level optimization (Diffusion-DPO)

This innovation dramatically simplifies the alignment process while maintaining effectiveness.

## Part II: Accelerated Sampling Through Advanced Solvers (Chapter 9)

### The Acceleration Challenge

Standard diffusion sampling requires hundreds of neural network evaluations, making generation prohibitively slow. Chapter 9 tackles this through **training-free numerical methods** that exploit the mathematical structure of the sampling ODE.

### Mathematical Framework

Sampling is reformulated as solving the Probability Flow ODE:

```
dx(t)/dt = f(x(t), t) - (1/2)g²(t)∇x log pt(x(t))
```

The **semilinear structure** (linear drift + nonlinear score) motivates exponential integrators that handle the stiff linear part exactly while approximating only the smooth nonlinear component.

### Evolution of Solvers

**DDIM**: The foundation

- First-order exponential Euler method
- Enables deterministic sampling
- Reduces steps from 1000 to ~50

**DEIS**: Leveraging history

- Polynomial interpolation through past evaluations
- Achieves higher-order accuracy without extra model calls
- Multistep approach maximizes information reuse

**DPM-Solver Family**: The state-of-the-art progression

- **DPM-Solver**: Introduces half-log SNR reparameterization (λt) for smoother integration
- **DPM-Solver++**: Stabilizes under classifier-free guidance via x-prediction
- **DPM-Solver-v3**: Adaptive parameterization through optimization

### Breakthrough: Time-Parallel Methods (ParaDiGMs)

A paradigm shift from sequential to parallel computation:

- Reformulates ODE solving as fixed-point iteration
- Enables parallel evaluation across multiple time points
- Compatible with any base solver
- Particularly valuable for hardware with parallel processing capabilities

### Practical Impact

These advances achieve:

- **10-100x speedup**: From 1000+ steps to 10-20 NFEs
- **Maintained quality**: Often improving sample fidelity
- **Guidance stability**: Robust under conditional generation
- **Hardware efficiency**: Better utilization of modern accelerators

## Synthesis: The Complete Control-to-Deployment Pipeline

Together, these chapters present a comprehensive framework for practical diffusion models:

1. **Control What to Generate** (Ch. 8):

   - Conditional generation through score decomposition
   - Flexible guidance without model retraining
   - Human preference alignment via DPO

2. **Control How Fast to Generate** (Ch. 9):
   - Sophisticated numerical solvers
   - Optimal time parameterizations
   - Parallel computation strategies

## Key Insights and Future Directions

### Critical Observations

1. **Unified Mathematical Framework**: Both guidance and acceleration derive from principled analysis of the score-based formulation

2. **Trade-off Management**:

   - Guidance weight ω balances fidelity vs. diversity
   - Solver order balances speed vs. accuracy
   - Both can be adjusted at inference time

3. **Composability**: Methods combine synergistically (e.g., DPM-Solver++ with CFG)

### Looking Ahead

While these methods dramatically improve diffusion models' practicality, the chapters hint at the next frontier:

- **Distillation approaches**: Training fast student models from slow teachers
- **Direct generation**: Learning to map noise to data in fewer steps
- **Consistency models**: Bypassing iterative sampling entirely

These advances transform diffusion models from theoretical curiosities to production-ready systems, enabling applications from creative AI to scientific simulation at unprecedented scales.

# D (ch10-11): Toward Learning Fast Diffusion-Based Generators

## Executive Summary

These chapters present the evolution of techniques for accelerating diffusion models, progressing from **distillation-based approaches** that compress multi-step sampling using teacher models (Chapter 10) to **standalone methods** that train fast generators directly from scratch (Chapter 11). Together, they represent a fundamental shift in generative AI: from optimizing existing slow models to designing inherently efficient generators.

## The Central Challenge

Standard diffusion models produce high-quality samples but require hundreds of iterative denoising steps, making them computationally expensive. The challenge is to reduce sampling to just 1-4 steps while maintaining generation quality.

## Part I: Distillation-Based Acceleration (Chapter 10)

### Core Concept

Train "student" models to mimic pre-trained "teacher" diffusion models, compressing many steps into few.

### Two Main Approaches

#### 1. **Variational Score Distillation (VSD)**

- **Goal**: Match probability distributions between student and teacher at all noise levels
- **Key Innovation**: Uses score functions (gradients of log-probability) instead of intractable densities
- **Training**: Bi-level optimization alternating between:
  - Training auxiliary score network
  - Updating generator using score differences
- **Application**: Enables 3D generation using only 2D diffusion supervision

#### 2. **Progressive Distillation (PD)**

- **Goal**: Iteratively halve sampling steps by teaching students to perform "two-steps-in-one"
- **Process**:
  - Start with N-step teacher
  - Train student for N/2 steps
  - Repeat until reaching target (1-4 steps)
- **Mathematical Foundation**: Enforces ODE flow semigroup property locally
- **Extension**: Supports classifier-free guidance through two-stage distillation

### Advantages & Limitations

✅ Achieves 1-4 step generation with minimal quality loss  
✅ Stable, non-adversarial training  
❌ Requires pre-trained teacher models  
❌ Student quality bounded by teacher performance

## Part II: Learning Fast Generators from Scratch (Chapter 11)

### Paradigm Shift

Instead of distilling existing models, directly learn the **flow map** Ψs→t that transports probability distributions between time points.

### Unified Framework

All methods optimize variations of:

```
L(θ) = E[distance(G_θ(xs, s, t), Ψs→t(xs))]
```

The key challenge: Ψs→t has no closed form but satisfies the **semigroup property**:

```
Ψu→t ∘ Ψs→u = Ψs→t
```

This enables self-supervised training without teachers.

### Three Main Methods

#### 1. **Consistency Models (CM)**

- **Innovation**: Learn special flow map Ψs→0 mapping any noisy state to clean origin
- **Property**: All points on a trajectory map to the same endpoint
- **Variants**:
  - Discrete-time (original)
  - Continuous-time (sCM) with differential constraints
- **Sampling**: 1-step direct or multi-step with refinement

#### 2. **Consistency Trajectory Models (CTM)**

- **Innovation**: Learn general flow map Ψs→t for arbitrary time pairs
- **Key Feature**: Euler-inspired parametrization that naturally satisfies boundaries
- **Unification**: Combines consistency models and diffusion models in one framework
- **γ-Sampling**: Controllable interpolation between deterministic and stochastic sampling

#### 3. **Mean Flow (MF)**

- **Innovation**: Models average drift over time intervals
- **Mathematical Insight**: Equivalent to CTM with different parametrization
- **Training**: Uses Jacobian-vector products for efficient gradient computation

### Practical Considerations

- **Stabilization**: Trigonometric schedules, tangent normalization, adaptive weighting
- **Network Design**: EDM-style architectures with proper boundary conditions
- **Time Sampling**: Log-normal distributions for better coverage

## Key Insights & Implications

### Evolution of Approaches

1. **Solver optimization** (Chapter 9) → Better numerical integration
2. **Distillation** (Chapter 10) → Compress existing models
3. **Direct training** (Chapter 11) → Design efficient generators from scratch

### Fundamental Achievements

- **Speed**: Reduced sampling from 100-1000 steps to 1-10 steps
- **Quality**: Maintained or improved generation fidelity
- **Flexibility**: Support for various sampling strategies and control methods
- **Independence**: No longer require pre-trained teachers

### Future Directions

- Alternative parametrizations of flow maps
- Integration with other generative frameworks
- Applications to video, 3D, and multi-modal generation
- Theoretical understanding of quality-speed trade-offs

## Conclusion

These chapters document a critical transition in generative AI: from retrofitting slow models for speed to designing inherently efficient generators. The progression from distillation to direct training represents not just technical improvement but a fundamental rethinking of how we approach fast, high-quality generation. The unified flow map framework provides both theoretical grounding and practical tools for the next generation of efficient generative models.

# Appendix (A-C)

## A. Foundations

### ODEs (Deterministic)

- **Form**: `dx/dt = v(x,t)`
- **Key Properties**: Unique solutions under Lipschitz conditions, trajectories cannot intersect
- **Numerical**: Euler, Runge-Kutta methods

### SDEs (Stochastic)

- **Form**: `dx = f(x,t)dt + g(t)dw`
- **Adds**: Brownian motion randomness
- **Discretization**: `x_{t+Δt} = x_t + f·Δt + g·√Δt·ε` where ε~N(0,I)

## B. Density Evolution

### Progression

1. **Single Transform**: `p₁(x₁) = p₀(Ψ⁻¹(x₁))·|det(J)|`
2. **Chain of Transforms**: Log-density accumulates Jacobians (Normalizing Flows)
3. **Continuous Limit**:
   - **Deterministic** → Continuity Equation: `∂p/∂t + ∇·(pf) = 0`
   - **Stochastic** → Fokker-Planck: `∂p/∂t = -∇·(fp) + ½g²Δp`

## C. Advanced Tools

### Itô's Formula

- **Why**: Brownian paths non-differentiable; `(dw)² = dt` matters
- **Formula**: `dh = (∂h/∂t + f·∂h/∂x + ½g²·∂²h/∂x²)dt + g·∂h/∂x·dw`
- **Use**: Derive Fokker-Planck, compute moments

### Girsanov's Theorem

- **Likelihood Ratio**: `p_f/p_{f̃} = exp(∫δᵀg⁻¹dw - ½∫||g⁻¹δ||²dt)`
- **Key Result**: Score matching ≡ Path KL minimization
- **Formula**: `D_KL(P||P_φ) ∝ E[∫||s_φ - ∇log p_t||²dt]`

## Key Insights for Diffusion Models

1. **Framework**: SDEs transform noise↔data via forward (add noise) and reverse (remove noise) processes
2. **Score Function**: Learning `∇log p_t` enables process reversal
3. **Training**: Score matching implicitly maximizes likelihood via change-of-measure
4. **Sampling**: Semilinear structure enables efficient solvers (exponential integrators, DPM-solvers)

**Core Idea**: Diffusion models learn to reverse a noise-adding process by estimating score functions, with rigorous mathematical foundations ensuring well-defined flows and optimal training objectives.
