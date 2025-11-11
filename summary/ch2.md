# Chapter 2 Summary: Variational Perspective - From VAEs to DDPMs

## Overview

This chapter explores diffusion models through a variational lens, tracing their evolution from Variational Autoencoders (VAEs) through Hierarchical VAEs to Denoising Diffusion Probabilistic Models (DDPMs). All these models share a common foundation: optimizing a likelihood surrogate through variational bounds.

## 2.1 Variational Autoencoders (VAEs)

### Core Architecture

- **Encoder**: A stochastic network $q_\theta(z|x)$ that maps data to latent variables
- **Decoder**: A probabilistic generator $p_\phi(x|z)$ that reconstructs data from latents
- **Prior**: Typically a standard Gaussian $p(z) = \mathcal{N}(0, I)$

### Training via ELBO

VAEs maximize the Evidence Lower Bound (ELBO):

$$\mathcal{L}_{ELBO} = \mathbb{E}_{z \sim q_\theta(z|x)}[\log p_\phi(x|z)] - D_{KL}(q_\theta(z|x) \| p(z))$$

This decomposes into:

- **Reconstruction term**: Ensures accurate recovery of data
- **KL regularization**: Shapes the latent space for meaningful generation

### Key Limitation

VAEs produce **blurry outputs** because the optimal decoder averages over multiple inputs that map to overlapping latent regions, leading to non-distinct reconstructions.

## 2.2 Hierarchical VAEs (HVAEs)

### Innovation

HVAEs stack multiple latent layers $(z_1, z_2, ..., z_L)$ to capture structure at multiple scales:

$$p_\phi(x, z_{1:L}) = p_\phi(x|z_1) \prod_{i=2}^{L} p_\phi(z_{i-1}|z_i)p(z_L)$$

### Key Insight

**Progressive generation**: Starting with coarse details and adding finer ones at each step makes it easier to capture complex high-dimensional data structure.

### Challenges

- Training instability due to joint encoder-decoder optimization
- Weak gradient signals to deeper layers
- Balancing capacity across layers

## 2.3 Denoising Diffusion Probabilistic Models (DDPMs)

### Revolutionary Approach

DDPMs fix the encoding process and only learn the decoding/denoising process, elegantly solving HVAE's training instabilities.

### Two-Process Framework

#### Forward Process (Fixed Encoder)

Gradually corrupts data through Gaussian transitions:
$$p(x_i|x_{i-1}) = \mathcal{N}(x_i; \sqrt{1-\beta_i^2}x_{i-1}, \beta_i^2I)$$

Direct sampling from any timestep:
$$x_i = \bar{\alpha}_i x_0 + \sqrt{1-\bar{\alpha}_i^2}\epsilon, \quad \epsilon \sim \mathcal{N}(0,I)$$

#### Reverse Process (Learnable Decoder)

Learns to reverse the noising through:
$$p_\phi(x_{i-1}|x_i) = \mathcal{N}(x_{i-1}; \mu_\phi(x_i, i), \sigma^2(i)I)$$

### Training Objective

#### Key Theoretical Result

The intractable marginal KL divergence equals a tractable conditional objective:
$$\mathbb{E}_{p_i(x_i)}[D_{KL}(p(x_{i-1}|x_i) \| p_\phi(x_{i-1}|x_i))] = \mathbb{E}_{p_{data}(x_0), p(x_i|x_0)}[D_{KL}(p(x_{i-1}|x_i, x_0) \| p_\phi(x_{i-1}|x_i))] + C$$

#### Practical Implementations

**ε-prediction (noise prediction)**:
$$\mathcal{L}_{simple} = \mathbb{E}_i \mathbb{E}_{x_0, \epsilon}[\|\epsilon_\phi(x_i, i) - \epsilon\|_2^2]$$

**x-prediction (clean prediction)**:
$$\mathbb{E}_i \mathbb{E}_{x_0, \epsilon}[\omega_i \|x_\phi(x_i, i) - x_0\|_2^2]$$

Both parameterizations are mathematically equivalent.

### DDPM's ELBO

Like VAEs, DDPMs maximize a variational bound:
$$-\log p_\phi(x_0) \leq \mathcal{L}_{prior}(x_0) + \mathcal{L}_{recon}(x_0; \phi) + \mathcal{L}_{diffusion}(x_0; \phi)$$

### Sampling Process

Starting from noise $x_L \sim \mathcal{N}(0, I)$, iteratively denoise:
$$x_{i-1} \leftarrow \frac{1}{\alpha_i}\left(x_i - \frac{1-\alpha_i^2}{\sqrt{1-\bar{\alpha}_i^2}}\epsilon_\phi(x_i, i)\right) + \sigma(i)\epsilon_i$$

### Key Limitation

Sampling is slow (typically 1000 steps) because:

- Each step requires a neural network evaluation
- Steps must be sequential (non-parallelizable)
- Small noise increments needed for Gaussian approximation validity

## Key Takeaways

1. **Unified Framework**: VAEs, HVAEs, and DDPMs all optimize likelihood surrogates via variational bounds

2. **Progressive Refinement**: The hierarchical/progressive generation paradigm is fundamental to modern generative models

3. **Fixed vs. Learned Encoding**: DDPMs' innovation of fixing the encoder as a simple noising process dramatically improves training stability

4. **Conditioning Strategy**: Transforming intractable marginal objectives into tractable conditional ones is a recurring powerful technique

5. **Trade-offs**: DDPMs achieve superior sample quality at the cost of slow sequential sampling

## Looking Ahead

The chapter sets the stage for alternative perspectives on diffusion models, particularly the score-based view from energy-based modeling, which will reveal deep connections between noise prediction and score functions.
