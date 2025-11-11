# Chapter 8: Guidance and Controllable Generation - Summary

## Core Concept: Conditional Score Decomposition

The chapter establishes a principled foundation for controllable generation through the **Bayesian decomposition of the conditional score**:

```
∇xt log pt(xt|c) = ∇xt log pt(xt) + ∇xt log pt(c|xt)
                    [unconditional]    [guidance direction]
```

This fundamental equation shows that conditional sampling can be achieved by adding a guidance term to an unconditional score, enabling control over the generation process while preserving sample quality.

## Key Guidance Methods

### 1. **Classifier Guidance (CG)**

- **Approach**: Trains a separate time-dependent classifier pψ(c|xt, t) on noisy data
- **Implementation**: Adds classifier gradient to unconditional score with weight ω
- **Formula**: `sCG = sϕ(xt, t) + ω∇xt log pψ(c|xt, t)`
- **Trade-offs**:
  - ✅ Works with any pre-trained unconditional model
  - ❌ Requires expensive classifier training across all noise levels
  - ❌ Classifier must handle severely corrupted inputs

### 2. **Classifier-Free Guidance (CFG)**

- **Approach**: Single model learns both conditional and unconditional scores
- **Training**: Randomly replaces condition with null token (typically 10% of time)
- **Formula**: `∇xt log pt(xt|c, ω) = ω∇xt log pt(xt|c) + (1-ω)∇xt log pt(xt)`
- **Advantages**:
  - ✅ No separate classifier needed
  - ✅ More efficient and stable than CG
  - ✅ Guidance strength ω controls fidelity-diversity trade-off

### 3. **Training-Free Guidance**

- **Approach**: Uses surrogate likelihood based on arbitrary loss functions
- **Key idea**: Define `p̃t(c|xt) ∝ exp(-τℓ(xt, c; t))` where ℓ is any alignment loss
- **Applications**:
  - Artistic style control
  - Inverse problem solving
  - Perceptual similarity guidance (e.g., CLIP)
- **Advantage**: ✅ No model retraining required

## Inverse Problems Framework

The chapter shows how diffusion models can solve inverse problems (e.g., denoising, inpainting) using the same guidance framework:

**Given**: Corrupted observation `y = A(x0) + σyz`  
**Goal**: Sample from posterior `p0(x0|y)`

Methods approximate the measurement alignment term `∇xt log pt(y|xt)` using different strategies:

- **Score SDE**: Linear operators with noise-matched observations
- **DPS**: One-point approximation using Tweedie's formula
- **General form**: `∇xt log pt(y|xt) ≈ -PtMt/γt`

## From Control to Alignment: Direct Preference Optimization

### The Alignment Challenge

Control ensures outputs match conditions, but may not align with human preferences. The goal is to sample from:

```
p̃0(x0|c) ∝ p0(x0|c) exp(βr(x0, c))
```

where r(x0, c) is a preference/reward score.

### Traditional RLHF Pipeline

1. **Supervised Fine-Tuning (SFT)**: Train base model
2. **Reward Modeling**: Learn r(c, x) from preference pairs
3. **RL Fine-tuning**: Optimize policy with KL regularization

**Problems**: Complex, unstable, computationally expensive

### Direct Preference Optimization (DPO)

**Key Innovation**: Eliminate reward model by deriving implicit reward from policy:

```
rπ(c, x) = β log[π(x|c)/πref(x|c)] + β log Z(c)
```

**DPO Loss** (for language models):

```
LDPO = -E[log σ(β(log πθ(xw|c)/πref(xw|c) - log πθ(xl|c)/πref(xl|c)))]
```

### Diffusion-DPO

Adapts DPO to diffusion models by:

1. Working at the **path level** rather than sample level
2. Using **Jensen's inequality** to create tractable upper bound
3. Reducing to **per-timestep MSE differences**:

**Practical Loss**:

```
L̃Diff-DPO = E[w(t)(ΔMSE(xwt) - ΔMSE(xlt))]
```

where ΔMSE measures prediction accuracy relative to reference model.

## Key Insights and Takeaways

1. **Unified Framework**: All guidance methods can be viewed as approximations of the conditional score decomposition

2. **Flexibility vs. Efficiency Trade-off**:

   - Training-free methods offer maximum flexibility
   - CFG provides best balance of quality and efficiency
   - CG useful when classifier already exists

3. **Guidance Weight ω Controls**:

   - ω = 1: True conditional distribution
   - ω > 1: Higher fidelity, lower diversity
   - ω < 1: Higher diversity, weaker conditioning

4. **Important Note**: Guided sampling generally does **not** sample from the tilted distribution except in special cases

5. **DPO Innovation**: Preference alignment can be achieved without explicit reward models, simplifying the alignment pipeline significantly

## Looking Forward

The chapter concludes by noting that while we now have powerful tools for controlling **what** to generate, the next challenge is **how fast** we can generate it, setting up the discussion of accelerated sampling methods (DDIM, DEIS, DPM-Solver) in the following chapter.
