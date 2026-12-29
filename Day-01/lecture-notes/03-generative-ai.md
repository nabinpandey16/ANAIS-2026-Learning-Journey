# Day 1 — Generative AI: How It Works and How to Govern It

**28 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Lecture by Dr. Zhang Jiehuang.

These notes explain the basic mathematics of generative models and some issues with using AI. I connect the concepts to scientific data using hypothetical examples.

## 1. What is a generative model?

A discriminative model predicts an output from an input, e.g. $p(y\mid x)$. A generative model tries to learn how data are distributed, e.g. $p_\theta(x)$ or $p_\theta(x\mid c)$ where $c$ is a condition or prompt.

For example, suppose I know the mean and standard deviation of an idealized set of temperature measurements. I could generate more values by sampling from a Gaussian distribution. However, that does not mean the generated temperatures are real measurements or even follow real atmospheric dynamics.

For independent observations, one way to learn a distribution is maximum likelihood:

$$\theta^*=\arg\max_\theta\sum_{i=1}^n\log p_\theta(x_i).$$

Not every generative model has a likelihood that can be directly calculated.

## 2. Main types

| Model | Basic idea | Limitation |
| --- | --- | --- |
| VAE | Learn a latent distribution and decode it | May give smooth outputs |
| GAN | Generator and discriminator compete | Can miss some patterns |
| Diffusion | Add noise, then learn to reverse it | Sampling may take many steps |
| Autoregressive | Predict the next element | Sequential generation can be slow |

## 3. Variational autoencoders (VAE)

A normal autoencoder maps data to a code. A VAE uses a latent variable with a probability distribution.

Usually the prior is $p(z)=\mathcal N(0,I)$. The decoder gives $p_\theta(x\mid z)$ and the encoder gives an approximation to the posterior, $q_\phi(z\mid x)$.

The data likelihood is

$$p_\theta(x)=\int p_\theta(x\mid z)p(z)\,dz.$$

This integral can be difficult to calculate directly. Using Jensen's inequality gives a lower bound (ELBO), under suitable support conditions:

$$\log p_\theta(x)\geq \mathbb E_q[\log p_\theta(x\mid z)]-D_{KL}(q_\phi(z\mid x)\Vert p(z)).$$

The first term is about reconstructing the data. The second term keeps the learned distribution close to the prior.

For a Gaussian $\mathcal N(\mu,\sigma^2)$ and standard normal prior, the KL divergence is

$$D_{KL}=\frac12(\mu^2+\sigma^2-1-\log\sigma^2).$$

If $\mu=0$ and $\sigma=1$, KL is zero. For $\mu=1$ and $\sigma=1$, it is 0.5 nats.

To make sampling differentiable through the encoder parameters, use

$$z=\mu+\sigma\epsilon,\quad \epsilon\sim\mathcal N(0,1).$$

This is the reparameterization trick. For generation, sample from the prior and use the decoder.

## 4. Generative adversarial networks (GANs)

There are two networks:

- Generator $G$: takes random input $z$ and generates a sample.
- Discriminator $D$: tries to decide whether a sample is real or generated.

The original objective is

$$\min_G\max_D\left[\mathbb E_{x\sim p_{data}}\log D(x)+\mathbb E_{z\sim p_z}\log(1-D(G(z)))\right].$$

The discriminator tries to maximize the objective. The generator tries to fool the discriminator; in practice it often minimizes $-\mathbb E_z\log D(G(z))$.

A GAN may generate very realistic-looking samples but only a few types of them. This is called mode collapse. For example, synthetic weather data might show only common conditions and miss extremes.

## 5. Diffusion models

The forward process slowly adds random noise:

$$x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\epsilon_t,$$

where $\alpha_t=1-\beta_t$ and $\epsilon_t\sim\mathcal N(0,I)$ independently at each step.

Let $\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$. Then

$$x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon.$$

So if $\bar\alpha_t$ becomes close to 0, the original structure mostly disappears.

A common training objective is to predict the added noise:

$$L=\mathbb E_{x_0,t,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2.$$

During generation, the learned reverse process starts with noise and gradually creates a sample.

This has a connection to stochastic processes in physics, but the noise added in an AI diffusion model is not the same thing as heat physically diffusing through material. In the notebook I only simulate forward noising, not the learned reverse process.

![Forward noising of a synthetic field](../figures/generative_diffusion.png)

## 6. Autoregressive models and LLMs

Using the chain rule of probability,

$$p(x_1,\ldots,x_T)=\prod_{t=1}^Tp(x_t\mid x_1,\ldots,x_{t-1}).$$

An autoregressive language model predicts the next token from earlier tokens. Tokens can be pieces of words, not just full words.

For three conditional probabilities $0.5,0.4,0.2$, the joint probability is $0.5\times0.4\times0.2=0.04$. A model produces logits and uses softmax to obtain token probabilities. During inference it can pick the most probable token or sample from the distribution.

### Attention

Attention allows one token to use information from other tokens. Start with embeddings $X$:

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V.$$

The attention equation is

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V.$$

$Q$, $K$ and $V$ are query, key and value matrices, $d_k$ is the key dimension, and $M$ is a mask. A causal mask prevents a token from looking at future tokens.

If two scores are 2 and 0, softmax gives weights about $0.881$ and $0.119$. For values 3 and 7, the result is about $3.48$.

This is just a small example. A transformer also includes positional information, feed-forward layers, multiple heads, residual connections and normalization. Attention weights alone do not explain all of a model's decisions.

### Training an AI assistant

The lecture discussed three common stages:

1. Pretraining: learn next-token prediction.
2. Instruction tuning: learn to respond to instructions.
3. Preference alignment: use feedback to improve responses, for example RLHF.

Different systems may use different methods. A likely answer is not necessarily a correct one.

## 7. Ethics and governance

The same model that can generate useful text or data can give wrong information. Some problems and possible safeguards are:

| Problem | What can we do? |
| --- | --- |
| Bias | Check data representation and performance across groups |
| Hallucination | Verify statements and references against sources |
| Privacy | Avoid unnecessary sensitive data and restrict access |
| Opacity | Document, test and examine model behavior |
| Misuse | Apply appropriate access controls, monitoring and provenance |

None of these steps guarantees that a system is safe or correct.

The lecture compared laws and policy approaches in the EU, Singapore and Nepal. These are examples from the deck, not an updated legal review. Exact laws and policies need to be checked using official sources.

### Connection to scientific research

If I use AI in my thesis, I should check the equations, citations and calculations myself. A generated rainfall field could look real but violate physical constraints, such as non-negativity or a water balance. Similarly, a generated reference could have a convincing title without actually existing.

Synthetic data can help me test code, but I cannot use it as a replacement for missing observations and call it a scientific result.

## Python practice

[Notebook 03](../notebooks/03-generative-ai.ipynb)

I fit one Gaussian to a synthetic two-peak distribution, calculate VAE KL divergence, simulate adding Gaussian noise and compute attention on small matrices. No VAE, GAN, diffusion model or language model is trained.

Questions to try:
- Why can't one Gaussian represent every distribution?
- What happens to the forward process as $\bar\alpha_t$ approaches zero?
- What changes if I remove the causal attention mask?
- How could I test whether generated climate data obey physical constraints?

**Lecture reference:** Dr. Zhang Jiehuang, *Generative AI: How It Works and How to Govern It*, ANAIS 2026, 28 December 2026. See [further reading](../../references/README.md).

Independent notes and Python examples prepared with AI assistance. Original slides are not included.
