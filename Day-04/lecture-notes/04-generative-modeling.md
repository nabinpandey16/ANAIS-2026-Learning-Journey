# Day 4 — Generative Modeling

**31 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Session 4: Alexander Tong (AITHYRA, Vienna) — *Generative Modeling*, based on slides prepared by Antonio Franca.

## 1. What does a generative model learn? (slides 1–10)

Suppose a dataset contains images, molecular structures or weather states. Each sample comes from an unknown probability distribution $p_{\mathrm{data}}(x)$. A generative model tries to learn this distribution.

There are two main tasks.

**Density estimation:** find how likely a particular sample is under the learned distribution $p_\theta(x)$. Maximum likelihood training tries to maximize

$$
\mathbb{E}_{x\sim p_{\mathrm{data}}}\left[\log p_\theta(x)\right].
$$

**Sampling:** generate new samples that follow the distribution. A common starting point is Gaussian noise:

$$
\epsilon\sim\mathcal{N}(0,I),\qquad x=G_\theta(\epsilon).
$$

A model can also learn a conditional distribution $p_\theta(x\mid c)$, where $c$ is additional information. For example, a text description can condition an image generator, or the present atmospheric state can condition a weather prediction. A conditional model can generate several possible outputs rather than just one fixed answer.

Density and sampling are different problems. A model may generate realistic images without being able to calculate their exact probability density.

## 2. Autoregressive models (slides 11–16)

An autoregressive model generates a sequence one element at a time. Each element depends on the earlier elements.

For a sequence of length $L$, the chain rule of probability gives

$$
p_\theta(x_1,\ldots,x_L)
=\prod_{i=1}^{L}p_\theta(x_i\mid x_{1:i-1}).
$$

Here $x_{1:i-1}$ means all the tokens before token $i$. For example, after the words "the cell divides", the model gives probabilities for the next possible token.

If $\ell_v$ is the logit for token $v$, the softmax converts the logits to probabilities:

$$
p_\theta(v\mid x_{1:i-1})=
\frac{e^{\ell_v}}{\sum_{u\in V}e^{\ell_u}},
$$

where $V$ is the vocabulary. The probabilities sum to 1.

The training loss is the negative log-likelihood (cross-entropy):

$$
\mathcal{L}=-\sum_{i=1}^{L}\log p_\theta(x_i\mid x_{1:i-1}).
$$

If the model gives probability 0.8 to the correct token, its loss is $-\log 0.8\approx0.223$ nats. If the probability is 0.1, the loss becomes 2.303 nats. A wrong prediction made with high confidence gets a much larger penalty.

For the expected conditional cross-entropy, the gradient with respect to a logit is

$$
\frac{\partial \mathcal{L}}{\partial \ell_v}
=p_\theta(v\mid x_{1:i-1})-p_{\mathrm{data}}(v\mid x_{1:i-1}).
$$

This pushes the model probabilities towards the data probabilities.

Autoregressive models give a tractable sequence likelihood, but generating $L$ tokens normally requires $L$ sequential steps. Masked discrete diffusion takes a different approach: randomly mask tokens and predict the missing ones from the visible context. Multiple positions can be filled in one step, rather than always going left to right.

## 3. From noise to data (slides 17–19)

In one dimension, a simple way to sample from a distribution is inverse CDF sampling:

$$
u\sim\mathcal{U}(0,1),\qquad x=F^{-1}(u).
$$

Here $F$ is the cumulative distribution function. An interval with a large probability gets more samples.

In higher dimensions, a standard normal distribution is a convenient source of noise. Its coordinates are independent, and its distribution is symmetric under rotations. Applying a learned function to the noise changes its distribution. This is called a **pushforward**.

For example, if $\epsilon\sim\mathcal{N}(0,1)$ and $x=2\epsilon+3$, then $x\sim\mathcal{N}(3,4)$. A neural network can learn much more complicated transformations than this linear example.

## 4. Generative adversarial networks (GANs) (slides 20–24)

GANs use two networks:

- Generator $G_\theta$: converts random noise into a sample.
- Discriminator $D_\psi$: estimates whether a sample is real or generated.

Their original objective is

$$
\min_\theta\max_\psi
\left[
\mathbb{E}_{x\sim p_{\mathrm{data}}}\log D_\psi(x)
+
\mathbb{E}_{\epsilon}\log(1-D_\psi(G_\theta(\epsilon)))
\right].
$$

The discriminator learns to separate real and generated samples. The generator learns to fool it.

For a fixed generator, the ideal discriminator is

$$
D^*(x)=\frac{p_{\mathrm{data}}(x)}
{p_{\mathrm{data}}(x)+p_\theta(x)}.
$$

Where the two distributions match, $D^*(x)=1/2$ (where their combined density is nonzero).

GANs can generate sharp images in one pass, but training can be unstable. A common problem is **mode collapse**. Imagine a dataset with three kinds of handwritten digits. The generator may repeatedly produce convincing examples of only one digit and miss the others. Looking realistic is not enough; the samples should also cover the variety in the data.

The generator usually does not provide an explicit probability density.

## 5. Variational autoencoders (VAEs) (slides 25–33)

A VAE represents data using a smaller or more organized latent space.

The encoder $q_\phi(z\mid x)$ gives an approximate distribution over latent variables $z$. The decoder $p_\theta(x\mid z)$ describes how data are generated from a latent variable. A common prior is $p(z)=\mathcal{N}(0,I)$.

The marginal likelihood is

$$
p_\theta(x)=\int p_\theta(x\mid z)p(z)\,dz.
$$

Evaluating this integral is usually difficult. Instead, the VAE maximizes the evidence lower bound (ELBO):

$$
\log p_\theta(x)\geq \mathbb{E}_{z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\Vert p(z)).
$$

The reconstruction term encourages the decoder to recover useful details. The KL term encourages the latent distribution to stay close to the prior. KL divergence is a measure of how different two probability distributions are. The gap between the log-likelihood and the ELBO is the KL divergence between the approximate posterior and the true posterior.

A narrow bottleneck can prevent an autoencoder from simply copying its input. A circle, for example, has two Cartesian coordinates but only one intrinsic degree of freedom. A latent code can represent the angular position, although the angle wraps around at $2\pi$. The VAE KL term also controls information in the latent code, not just the number of latent dimensions.

For generation, sample $z$ from the Gaussian prior and then sample $x$ from the decoder. VAEs are useful for compression and generation, but a simple reconstruction loss can produce blurry images.

## 6. Normalizing flows (slides 34–49)

A normalizing flow uses an **invertible** transformation to convert a simple distribution into a more complex one.

$$
x=G_\theta(\epsilon),\qquad
\epsilon=G_\theta^{-1}(x).
$$

The probability in a small interval must be preserved by this change of coordinates. Stretching an interval spreads the same probability over a wider region, reducing its density.

In one dimension,

$$
p_\theta(x)=\frac{p_0(\epsilon)}{\lvert G_\theta'(\epsilon)\rvert}.
$$

Example: if $x=2\epsilon$, then $dx=2d\epsilon$ and $p_\theta(x)=p_0(x/2)/2$. The probability density is halved at corresponding points.

For a multidimensional transformation, define the Jacobian matrix

$$
J_{ij}=\frac{\partial x_i}{\partial\epsilon_j}.
$$

The determinant gives the local change in volume:

$$
\log p_\theta(x)=\log p_0(\epsilon)-\log\lvert\det J\rvert.
$$

This connects with the Jacobians used in change of variables in multivariable calculus.

### Coupling layers and autoregressive flows

A general dense Jacobian determinant can be expensive to calculate. Triangular matrices are easier because their determinant is just the product of the diagonal elements.

A coupling layer splits the input into $x_a$ and $x_b$:

$$
y_a=x_a,\qquad
y_b=x_b\odot e^{s(x_a)}+t(x_a).
$$

The symbol $\odot$ means element-wise multiplication. One part stays unchanged while the other part is scaled and shifted. Since $y_a=x_a$, the inverse can be calculated directly. The log-determinant is the sum of the scale outputs:

$$
\log\lvert\det J\rvert=\sum_j s_j(x_a).
$$

Autoregressive flows use the earlier coordinates to transform each coordinate, giving a triangular Jacobian. Depending on the direction of the transformation, sampling or density evaluation can be sequential.

Several invertible layers can be composed. Their log-Jacobian determinants add. This makes it possible to learn a complex distribution while keeping track of its density.

## 7. Continuous normalizing flows (slides 50–53)

Instead of several discrete transformations, a continuous model moves each point along a velocity field:

$$
\frac{dx_t}{dt}=v_\theta(t,x_t),\qquad 0\leq t\leq 1.
$$

Here $t=0$ is noise and $t=1$ is data. This is an ordinary differential equation (ODE). If the flow has a unique solution, we can reverse it by integrating backwards.

The continuous change-of-variables formula along a trajectory is

$$
\frac{d}{dt}\log p_t(x_t)
=-\nabla\cdot v_\theta(t,x_t).
$$

The divergence measures expansion of the velocity field. Positive divergence spreads the points apart and reduces the density, just like stretching an interval in a normalizing flow.

Integrating gives

$$
\log p_1(x_1)=\log p_0(x_0)
-\int_0^1\nabla\cdot v_\theta(t,x_t)\,dt.
$$

The divergence is the trace of the velocity Jacobian. The Hutchinson estimator can estimate this trace using random vectors $\xi$ with $\mathbb{E}[\xi\xi^T]=I$:

$$
\mathrm{tr}(J)=\mathbb{E}[\xi^TJ\xi].
$$

This gives a way to estimate the trace without calculating the whole Jacobian matrix. The formula gives the exact likelihood in theory; numerical integration and trace estimation introduce error.

The main problem is speed: likelihood training needs ODE integration and differentiation through the solver. Flow matching avoids solving the learned ODE during ordinary training.

## 8. Diffusion and flow matching (slides 54–67)

A path between Gaussian noise and data can be defined directly:

$$
x_t=\alpha_t x_1+\sigma_t x_0,
$$

where $x_0\sim\mathcal{N}(0,I)$ and $x_1\sim p_{\mathrm{data}}$ are sampled independently. For paths with $\alpha_0=0,\sigma_0=1$ and $\alpha_1=1,\sigma_1=0$, the process starts from pure noise and ends at the data.

The lecture uses the noise-to-data time convention. Adding noise to data goes in the opposite direction.

### Four prediction targets

At an intermediate time $t$, there is uncertainty about both the original clean sample and the noise. A mean squared error model learns a conditional mean.

- Denoiser: $\hat{x}_1=\mathbb{E}[x_1\mid x_t]$.
- Noise predictor: $\hat{x}_0=\mathbb{E}[x_0\mid x_t]$.
- Score: $s_t(x_t)=\nabla\log p_t(x_t)$.
- Velocity: $u_t(x_t)$, the average rate of change of points at the current position.

For the Gaussian interpolation,

$$
s_t(x_t)=-\frac{\hat{x}_0}{\sigma_t}.
$$

This is related to Tweedie's formula. The score points towards regions of increasing log-probability density, not necessarily the nearest individual clean sample.

The velocity is

$$
u_t(x_t)=\dot{\alpha}_t\hat{x}_1+\dot{\sigma}_t\hat{x}_0,
$$

where the dots mean derivatives with respect to time.

The conditional means also satisfy

$$
x_t=\alpha_t\hat{x}_1+\sigma_t\hat{x}_0.
$$

At intermediate times where the conversions are well defined, these equations connect the four targets. Ideally they express the same information about the noisy sample, but training can behave differently depending on the loss and noise schedule.

### Flow matching loss

For straight interpolation, $\alpha_t=t$ and $\sigma_t=1-t$:

$$
x_t=(1-t)x_0+tx_1.
$$

Differentiating with respect to $t$ gives

$$
\frac{dx_t}{dt}=x_1-x_0.
$$

A network can learn the velocity using regression:

$$
\mathcal{L}=
\mathbb{E}_{t,x_0,x_1}
\left[\lVert v_\theta(t,x_t)-(x_1-x_0)\rVert^2\right].
$$

The training pairs are made directly from noise, data and a random time $t$. No ODE solver is needed to calculate these training targets.

Example: for one sampled pair $x_0=-2$ and $x_1=4$, the point at $t=0.5$ is 1 and the target velocity is 6. Different pairs can pass through the same point, so the learned velocity is their conditional average.

## 9. Noise schedules (slides 68–71)

The coefficients $\alpha_t$ and $\sigma_t$ control how much signal and noise are present at each time.

| Schedule | Signal coefficient | Noise coefficient |
|---|---|---|
| Straight | $t$ | $1-t$ |
| Variance preserving (VP) | $\sin(\pi t/2)$ | $\cos(\pi t/2)$ |
| Variance exploding (VE) | $1$ | Decreases from $\sigma_{\max}$ to $\sigma_{\min}$ |

The VP schedule satisfies $\alpha_t^2+\sigma_t^2=1$. The VE schedule leaves the data term unscaled and uses a large initial noise level, so the starting distribution is approximately Gaussian when the noise dominates the data.

Dividing the interpolated state by $\alpha_t$ (where nonzero) gives

$$
\frac{x_t}{\alpha_t}=x_1+
\frac{\sigma_t}{\alpha_t}x_0.
$$

The ratio $\sigma_t/\alpha_t$ tells how large the noise is relative to the signal. Different schedules can correspond to the same relative noise levels after rescaling and changing time, but they do not have exactly the same sampling paths or numerical behavior.

## 10. ODE versus SDE sampling (slides 72–80)

The probability-flow ODE uses a deterministic velocity:

$$
dx_t=u_t(x_t)\,dt.
$$

For the same initial noise, the exact ODE solution is the same every time.

A stochastic differential equation (SDE) adds Brownian motion $W_t$:

$$
dx_t=
\left[u_t(x_t)+\frac{g_t^2}{2}s_t(x_t)\right]dt+
g_t\,dW_t.
$$

This uses the noise-to-data direction from the lecture. The score-dependent drift compensates for the added diffusion, so with the exact fields and suitable regularity both dynamics can have the same distributions at each time. Individual trajectories can be very different. When $g_t=0$, the SDE reduces to the probability-flow ODE.

This is similar to the distinction between deterministic motion and random motion in physics. The diffusion term spreads probability, while the drift changes how it moves.

The lecture organized common methods by three choices: the path, the quantity predicted by the network, and the sampling dynamics.

| Method | Path | Prediction | Sampling |
|---|---|---|---|
| DDPM | VP | Noise | Stochastic reverse steps |
| DDIM | VP | Noise (can reuse DDPM model) | Deterministic option |
| Score SDE (VE example) | VE | Score | SDE |
| EDM (common deterministic sampler) | VE | Clean data | ODE |
| Flow matching | Straight | Velocity | ODE |

These are useful representative choices, not the only combinations possible.

## 11. Few-step generation (slides 81–83)

Even if training is fast, a velocity model still needs numerical integration to generate a sample:

$$
x_1=x_0+\int_0^1v_\theta(t,x_t)\,dt.
$$

An Euler solver takes small steps along the velocity field. Higher-order solvers can improve accuracy at a given step size.

The flow map $X_{s,t}(x_s)$ gives the point at time $t$ directly from its position at time $s$. Learning this map can reduce the number of model calls. Consistency models, flow-map matching, shortcut models and mean flows are related approaches to faster generation. They aim to generate a sample in one or a few steps rather than integrating many small steps.

Fewer steps are useful only if the generated samples retain their quality and diversity.

## 12. How the models compare (slide 84)

| Family | Density evaluation | Sampling | Training idea |
|---|---|---|---|
| Autoregressive | Tractable likelihood | Sequential | Maximum likelihood |
| GAN | No explicit density in general | One generator pass | Adversarial game |
| VAE | ELBO lower bound | Sample latent, decode | Maximize ELBO |
| Normalizing flow | Change of variables | Invertible transform | Maximum likelihood |
| Diffusion / flow matching | Possible via suitable ODE likelihood calculation | Iterative or few-step | Regression |
| Energy-based | Unnormalized density | Usually MCMC | Likelihood or contrastive divergence |

The last model family is explained in the extra slides after the video example.

## 13. Wan 2.1 video generation (slides 85–90)

The lecture uses Wan 2.1 as an example of how different generative models can work together.

A video with 81 frames, resolution 720 × 1280 and 3 color channels has about 224 million pixel values. Generating this directly is expensive.

The model uses a 3D causal VAE to compress the video in time and space. With 4× temporal compression, 8×8 spatial compression and 16 latent channels, the nominal reduction in the number of values is

$$
\frac{4\times8\times8\times3}{16}=48.
$$

The exact tensor size also depends on boundary handling.

The VAE loss combines pixel reconstruction, perceptual reconstruction, KL regularization and an adversarial loss. The GAN component helps with fine texture.

A diffusion transformer (DiT) learns flow matching in the compressed space. Given a text prompt $c$, the objective has the form

$$
\mathcal{L}=\mathbb{E}\left[
\lVert v_\theta(t,z_t,c)-(z_1-z_0)\rVert^2
\right].
$$

A text encoder and cross-attention condition the generation on the prompt. The model starts with latent noise, integrates the learned velocity and decodes the resulting latent into a video. Classifier-free guidance can steer generation towards text conditioning. Few-step methods may reduce the number of solver calls.

Other examples in the lecture include autoregressive models for code and protein sequences, normalizing flows for molecular configurations, diffusion models for weather and protein structures, and GANs for image generation. Each task has different needs; a model that gives sharp images is not automatically good for probability estimation.

## 14. Energy-based models (extra slides 93–98)

This part connects directly with statistical mechanics.

An energy-based model assigns a learned energy $E_\theta(x)$ to each state:

$$
p_\theta(x)=\frac{e^{-E_\theta(x)}}{Z_\theta},
\qquad
Z_\theta=\int e^{-E_\theta(x)}\,dx.
$$

$Z_\theta$ is the partition function. Lower energy means higher probability density. In the model, energy is dimensionless. For a physical system at temperature $T$, the Boltzmann weight instead contains $E/(k_BT)$:

$$
p_i=\frac{e^{-E_i/(k_BT)}}{\sum_j e^{-E_j/(k_BT)}}.
$$

For two nondegenerate states with an energy difference $k_BT$, the ratio of the higher-energy to lower-energy probability is $e^{-1}\approx0.368$.

The negative log-likelihood for the EBM is

$$
\mathcal{L}(\theta)=
\mathbb{E}_{p_{\mathrm{data}}}[E_\theta(x)]+\log Z_\theta.
$$

Its gradient is

$$
\nabla_\theta\mathcal{L}=
\mathbb{E}_{p_{\mathrm{data}}}[\nabla_\theta E_\theta(x)]
-\mathbb{E}_{p_\theta}[\nabla_\theta E_\theta(x)].
$$

Training lowers energy on real examples relative to samples from the model. Contrastive divergence approximates the second term using a short Markov chain.

One way to sample is Langevin dynamics:

$$
x_{k+1}=x_k-\eta\nabla_xE_\theta(x_k)
+\sqrt{2\eta}\,\xi_k,\qquad
\xi_k\sim\mathcal{N}(0,I).
$$

The gradient moves towards lower energy, while the noise allows the system to explore other states. This discrete update approximates continuous Langevin dynamics.

A major difficulty is moving between separate energy valleys. The chain can remain in one valley for a long time (slow mixing). Calculating the partition function is also usually difficult in high dimensions. Unlike the softmax over a finite vocabulary, it involves an integral over the full space.

## 15. Possible physics example

A generative model could learn the equilibrium distribution of positions in a one-dimensional harmonic potential:

$$
U(x)=\frac{1}{2}kx^2,\qquad
p(x)\propto e^{-kx^2/(2k_BT)}.
$$

This is a Gaussian with variance $k_BT/k$. Synthetic training data could be drawn directly from this distribution and a flow or an energy-based model fitted to them. Compare the generated histogram, mean, variance and tails with the known Gaussian and a simple fitted normal distribution, using a separate test sample.

I find the harmonic oscillator a useful starting point because the exact distribution is known. A claim about more complicated physical systems would need a separate test. This example is an additional idea, not an experiment performed during the session.

## Source

Alexander Tong, *Generative Modeling*, ANAIS 2026, 31 December 2026 (slides 1–100; slides prepared by Antonio Franca). The lecture's further reading includes *Flow Matching for Generative Modeling* (Lipman et al., 2023), *Score-Based Generative Modeling through Stochastic Differential Equations* (Song et al., 2021), and *Elucidating the Design Space of Diffusion-Based Generative Models* (Karras et al., 2022).
