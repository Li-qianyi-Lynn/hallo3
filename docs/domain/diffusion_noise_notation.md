# Diffusion Model Noise Notation: z_T ~ N(0, I)

> Date: 2026-11-20

---

## What it means

`z_T ~ N(0, I)` reads as: **"z_T is sampled from a standard normal (Gaussian) distribution."**

| Symbol | Meaning |
|--------|---------|
| `z_T` | The latent variable at timestep T (the final/noisiest step) |
| `~` | "is sampled from" or "follows the distribution" |
| `N(0, I)` | Normal distribution with mean = 0 and covariance = identity matrix I |
| `0` | Zero mean — the noise is centered around zero, no bias in any direction |
| `I` | Identity matrix — each dimension is independent with variance = 1 |

In plain English: **z_T is pure random noise where every element is independently drawn from a standard normal distribution (mean 0, standard deviation 1).**

---

## In code

This corresponds to `diffusion_video.py:309`:

```python
randn = torch.randn(batch_size, *shape)  # z_T ~ N(0, I)
```

`torch.randn` generates a tensor where each element is independently sampled from N(0, 1). The result is pure noise — visually it looks like TV static.

---

## Role in the diffusion process

### Training (forward process: add noise)

The forward process gradually adds noise to a clean latent `x` over T timesteps:

```
x (clean GT latent) → x_1 (slightly noisy) → x_2 → ... → x_T ≈ z_T ~ N(0, I)
```

At each step: `x_t = α_t · x + √(1 - α_t²) · ε`, where `ε ~ N(0, I)`

When t = T (maximum noise), the signal is almost entirely destroyed and `x_T` is approximately pure Gaussian noise.

The model learns to predict the clean latent from the noisy version: given `x_t`, predict `x`.

### Inference (reverse process: remove noise)

```
z_T ~ N(0, I)  (start from pure noise)
    ↓  DiT denoising step 50
z_{T-1}  (slightly less noisy)
    ↓  DiT denoising step 49
z_{T-2}
    ↓  ...
    ↓  DiT denoising step 1
z_0  (clean latent → VAE Decoder → output video)
```

The model starts from pure random noise and iteratively removes noise over 50 steps (DDPM++ sampler), conditioned on audio + face + reference image, until it arrives at a clean video latent.

---

## Why N(0, I) specifically

- **Zero mean**: No directional bias — noise is symmetric, the model doesn't need to learn to compensate for any offset.
- **Unit variance (I)**: Standardized scale — all dimensions of the latent space are treated equally. The latent space is already normalized by the VAE, so unit variance noise matches its scale.
- **Independence (I = identity, not arbitrary covariance)**: Each latent dimension receives independent noise. No correlations between dimensions need to be modeled in the noise itself — correlations in the data are learned by the DiT.

This is a design choice, not a mathematical necessity. It is the simplest and most widely used noise distribution for diffusion models.
