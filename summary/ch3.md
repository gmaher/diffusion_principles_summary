# Chapter 3 Summary: Score-Based Perspective - From EBMs to NCSN

## Core Concept

This chapter presents diffusion models from the **score-based perspective**, tracing their origins to Energy-Based Models (EBMs). The central insight is that generation requires only the **score function** (gradient of log-density), not the full normalized probability, leading to more tractable training and sampling methods.

## 1. Energy-Based Models (EBMs)

### Key Ideas

- **Energy Function**: EBMs define probability via energy landscape: $p_\phi(x) = \frac{\exp(-E_\phi(x))}{Z_\phi}$
  - Lower energy = higher probability
  - $Z_\phi$ is the intractable partition function
- **Core Challenge**: Computing $Z_\phi$ is intractable in high dimensions
- **Score Function**: $s(x) := \nabla_x \log p(x)$ - gradient of log-density
  - Points toward regions of higher probability
  - Independent of partition function: $\nabla_x \log p(x) = \nabla_x \log \tilde{p}(x)$ (where $\tilde{p}$ is unnormalized)

### Score Matching

- **Objective**: Train model to match true score without computing $Z_\phi$
- **Tractable Form** (Hyvärinen):
  $$\tilde{L}_{SM}(\phi) = \mathbb{E}_{x \sim p_{data}}[\text{Tr}(\nabla_x s_\phi(x)) + \frac{1}{2}\|s_\phi(x)\|_2^2]$$
- **Limitation**: Requires expensive second-order derivatives

### Langevin Sampling

- **Discrete Update**: $x_{n+1} = x_n + \eta \nabla_x \log p_\phi(x_n) + \sqrt{2\eta}\epsilon_n$
- **Continuous SDE**: $dx(t) = \nabla_x \log p_\phi(x(t))dt + \sqrt{2}dw(t)$
- **Purpose**: Generate samples by following score toward high-density regions
- **Challenge**: Poor mixing in high dimensions, slow convergence

## 2. Denoising Score Matching (DSM)

### Motivation

- Avoids expensive Jacobian computations in standard score matching
- Makes score well-defined by perturbing data off low-dimensional manifolds

### Core Technique

- **Add Gaussian Noise**: $\tilde{x} = x + \sigma\epsilon$, where $\epsilon \sim \mathcal{N}(0, I)$
- **Conditional Distribution**: $p_\sigma(\tilde{x}|x) = \mathcal{N}(\tilde{x}; x, \sigma^2 I)$
- **Tractable Score**: $\nabla_{\tilde{x}} \log p_\sigma(\tilde{x}|x) = \frac{x - \tilde{x}}{\sigma^2}$

### DSM Objective

$$L_{DSM}(\phi; \sigma) = \frac{1}{2}\mathbb{E}_{x,\epsilon}[\|s_\phi(x + \sigma\epsilon; \sigma) + \frac{\epsilon}{\sigma}\|_2^2]$$

### Key Connections

#### Tweedie's Formula

Links score to denoising:
$$\mathbb{E}[x|\tilde{x}] = \tilde{x} + \sigma^2 \nabla_{\tilde{x}} \log p_\sigma(\tilde{x})$$

- Shows that following the score with step size $\sigma^2$ gives the denoised estimate
- Establishes score prediction ≈ denoising

#### SURE (Stein's Unbiased Risk Estimator)

- Provides unbiased estimate of denoiser MSE using only noisy data
- Optimal SURE denoiser = Bayes estimator = Tweedie denoiser

## 3. Noise Conditional Score Networks (NCSN)

### Motivation

Single noise level limitations:

- Low noise: poor mode traversal
- High noise: loss of fine details
- Solution: Train across multiple noise scales

### Multi-Scale Training

- **Noise Schedule**: $0 < \sigma_1 < \sigma_2 < ... < \sigma_L$
- **Objective**:
  $$L_{NCSN}(\phi) = \sum_{i=1}^L \lambda(\sigma_i) L_{DSM}(\phi; \sigma_i)$$
- **Result**: Single network $s_\phi(x, \sigma)$ learns scores at all noise levels

### Annealed Langevin Dynamics

Sampling procedure:

1. Start from high noise: $x_{\sigma_L} \sim \mathcal{N}(0, I)$
2. For each noise level $\sigma_\ell$ (high to low):
   - Run Langevin dynamics: $\tilde{x}_{n+1} = \tilde{x}_n + \eta_\ell s_{\phi^*}(\tilde{x}_n, \sigma_\ell) + \sqrt{2\eta_\ell}\epsilon_n$
   - Use output to initialize next level
3. Output final sample at lowest noise level

## 4. Connection to DDPM

### Equivalence of Parameterizations

Score and noise prediction are equivalent:
$$s^*(x_\sigma, \sigma) = -\frac{1}{\sigma}\epsilon^*(x_\sigma, \sigma)$$

Where:

- $s^*$ is optimal score from NCSN
- $\epsilon^*$ is optimal noise predictor from DDPM

### Shared Structure

| Aspect   | NCSN                                | DDPM                                                         |
| -------- | ----------------------------------- | ------------------------------------------------------------ |
| Forward  | $x_i = x + \sigma_i\epsilon$        | $x_i = \bar{\alpha}_i x + \sqrt{1-\bar{\alpha}_i^2}\epsilon$ |
| Training | Learn score $s_\phi(x_i, \sigma_i)$ | Learn noise $\epsilon_\phi(x_i, i)$                          |
| Sampling | Annealed Langevin                   | Reverse Markov chain                                         |

## 5. Key Takeaways

### Unified Principles

1. **Score as Foundation**: Generation needs only gradient information, not normalized densities
2. **Conditioning Technique**: Transform intractable objectives into tractable regression problems
3. **Denoising = Score Following**: Tweedie's formula reveals deep connection
4. **Multi-Scale Necessity**: Single noise level insufficient for complex distributions

### Critical Limitation

Both NCSN and DDPM require **hundreds of sequential iterations** for sampling, making generation computationally expensive.

### Looking Forward

This shared bottleneck motivates the next chapter's continuous-time perspective, which will:

- Unify NCSN and DDPM as discretizations of a single SDE
- Enable advanced numerical methods for faster sampling
- Provide deeper theoretical understanding of diffusion processes

## Mathematical Insight

The chapter reveals that diffusion models fundamentally learn a **time-dependent vector field** that guides noisy samples back to the data manifold. Whether parameterized as scores (NCSN) or noise predictions (DDPM), the underlying geometry is the same: a carefully constructed flow that reverses the diffusion of data into noise.
