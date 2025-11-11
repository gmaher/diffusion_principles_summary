# Chapter 1 Summary: Deep Generative Modeling

## Overview

Deep Generative Models (DGMs) are neural networks that learn probability distributions over high-dimensional data (images, text, audio) to generate new, realistic samples resembling the training dataset. The model distribution pϕ approximates the data distribution pdata through parameter optimization.

## Core Concepts

### 1.1 Mathematical Framework

#### Fundamental Goal

- Learn a tractable probability distribution from finite data samples
- Approximate unknown data distribution: pϕ\*(x) ≈ pdata(x)
- Enable generation of new samples and probability evaluation

#### Training Objective

Minimize discrepancy between distributions:

```

ϕ\* ∈ arg min D(pdata, pϕ)
ϕ

```

#### Key Divergence Measures

1. **Forward KL Divergence**

   - Standard choice: DKL(pdata∥pϕ)
   - Encourages mode covering (model assigns probability wherever data has support)
   - Equivalent to Maximum Likelihood Estimation (MLE)
   - Practical optimization via empirical MLE on minibatches

2. **Fisher Divergence**

   - Measures discrepancy between score functions (gradients of log-densities)
   - Invariant to normalization constants
   - Foundation for score-based models

3. **Other Divergences**
   - f-divergences family (includes KL, Jensen-Shannon, Total Variation)
   - Wasserstein distance (optimal transport perspective)
   - Each induces different learning behaviors

### 1.2 Central Challenge: The Normalization Problem

To create valid probability densities, models must satisfy:

1. Non-negativity: pϕ(x) ≥ 0
2. Normalization: ∫pϕ(x)dx = 1

The partition function Z(ϕ) = ∫exp(Eϕ(x'))dx' is typically intractable in high dimensions, motivating different modeling strategies.

## Model Taxonomy

### Explicit Models

Directly parameterize pϕ(x) with tractable or approximately tractable density.

#### 1. Autoregressive Models (ARs)

- Factorize joint distribution via chain rule: p(x) = ∏p(xi|x<i)
- Each conditional normalized by design
- Exact likelihood but sequential sampling limitations

#### 2. Variational Autoencoders (VAEs)

- Introduce latent variables z
- Encoder qθ(z|x) and decoder pϕ(x|z)
- Maximize ELBO (tractable lower bound):

```

LELBO = Eqθ(z|x)[log pϕ(x|z)] - DKL(qθ(z|x)∥pprior(z))

```

- Challenges: sample sharpness, posterior collapse

#### 3. Normalizing Flows (NFs)

- Learn bijective mapping fϕ between simple and complex distributions
- Use change-of-variables formula for exact likelihood
- Architectural constraints for bijectivity

#### 4. Energy-Based Models (EBMs)

- Define probability via energy function: pϕ(x) = (1/Z(ϕ))exp(-Eϕ(x))
- Lower energy = higher probability
- Partition function intractability requires special techniques

### Implicit Models

Define distribution only through sampling procedure.

#### Generative Adversarial Networks (GANs)

- Generator Gϕ creates samples from noise
- Discriminator Dζ distinguishes real from fake
- Min-max objective implicitly minimizes Jensen-Shannon divergence
- No explicit density; focuses on sample quality
- Training instability but high-quality generation

## Connections to Diffusion Models

Diffusion models synthesize ideas from multiple paradigms:

1. **VAE Connection**: Hierarchical latent variable structure → Denoising Diffusion Probabilistic Models (DDPMs)

2. **EBM Connection**: Score matching and gradient-based generation → Noise Conditional Score Networks (NCSN) and Score SDEs

3. **Flow Connection**: Continuous transformations → Flow Matching frameworks

## Key Insights

1. **Trade-offs**: Each model family makes different compromises between:

- Tractability vs. expressiveness
- Training efficiency vs. sample quality
- Explicit likelihood vs. implicit generation

2. **Normalization Challenge**: The intractable partition function is a central problem that each approach addresses differently:

- ARs: Sequential factorization
- VAEs: Variational bounds
- NFs: Invertible transformations
- EBMs: Score-based methods (gradient of log-density)
- GANs: Bypass entirely via adversarial training

3. **Unified Framework**: Despite surface differences, most approaches can be understood as minimizing divergences between model and data distributions, just with different computational strategies.

## Summary

This chapter establishes deep generative modeling as the task of approximating complex data distributions with tractable neural network models. The fundamental challenge of normalization has led to diverse modeling strategies, each with unique strengths and limitations. These classical approaches provide the conceptual foundations for modern diffusion models, which combine insights from VAEs, EBMs, and Flows to achieve state-of-the-art performance in generative modeling.
