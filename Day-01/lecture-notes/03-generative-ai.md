# Lecture 3 — Generative AI: how it works and how to govern it

**28 December 2026 | Dr. Zhang Jiehuang**

*Notes by Nabin Pandey, based on my handwritten notes and lecture deck. Equations, examples and experiments are independent study extensions.*

## 1. Model a distribution, not just a label

A discriminative model learns a decision boundary or conditional probability $p(y\mid x)$. A generative model learns a data distribution, such as $p_\theta(x)$ or $p_\theta(x\mid c)$ conditional on a prompt or class $c$ (generative classifiers can model $p(x,y)$). Sampling yields new examples.

Imagine an idealized dataset of temperatures with a Gaussian distribution. Estimate its mean and variance and draw new values: a basic generative model. However, a single Gaussian cannot represent every distribution or complex dependence.

For independent data, one fitting objective is maximum likelihood:

$$\theta^*=\arg\max_\theta\sum_{i=1}^n\log p_\theta(x_i).$$

This requires a tractable likelihood or approximation; GANs do not train by directly evaluating this expression.

Generation often involves trade-offs between sample quality, diversity and speed. They are tendencies, not fixed laws.

## 2. Four families

| Family | Idea | Possible limitation |
| --- | --- | --- |
| VAE | Encode latent distributions and decode sampled codes | Smooth reconstructions with simple likelihoods |
| GAN | Generator competes with discriminator | Mode collapse and unstable training |
| Diffusion | Learn to reverse gradual corruption | Many sampling iterations |
| Autoregressive | Predict the next element conditioned on previous elements | Sequential sampling can be slow; likelihood is not truth |

## 3. Variational autoencoders

A VAE models a latent variable $z$ drawn from a prior, usually $p(z)=\mathcal N(0,I)$. Decoder defines $p_\theta(x\mid z)$; encoder approximates posterior $q_\phi(z\mid x)$. Marginal $p_\theta(x)=\int p_\theta(x\mid z)p(z)\,dz$ is often intractable.

The evidence lower bound (ELBO) follows from Jensen's inequality (for an appropriate approximate posterior with support covering the model):

$$\log p_\theta(x)=\log\mathbb E_{q_\phi(z\mid x)}\left[\frac{p_\theta(x\mid z)p(z)}{q_\phi(z\mid x)}\right]$$

$$\ge\mathbb E_q[\log p_\theta(x\mid z)]-D_{\rm KL}(q_\phi(z\mid x)\Vert p(z)).$$

Maximize the bound or minimize its negative. The reconstruction term rewards explaining observations, while Kullback–Leibler divergence encourages the approximate posterior to resemble the prior.

For posterior $\mathcal N(\mu,\sigma^2)$ and standard normal prior,

$$D_{\rm KL}=\frac12(\mu^2+\sigma^2-1-\log\sigma^2).$$

For $\mu=1,\sigma^2=1$, KL is 0.5 nats; for $\mu=0,\sigma^2=1$ it is zero. The reparameterization $z=\mu+\sigma\epsilon$, $\epsilon\sim\mathcal N(0,1)$ supports gradients through encoder parameters. For generation, draw from prior and decode.

## 4. GANs

Generator $G$ maps random latent vector $z$ into a sample. Discriminator $D$ estimates whether its input is real rather than generated. In the original GAN formulation,

$$\min_G\max_D\; \mathbb E_{x\sim p_{\rm data}}[\log D(x)]
+\mathbb E_{z\sim p_z}[\log(1-D(G(z)))].$$

The discriminator maximizes this expression; the generator tries to fool it. Practical training often uses non-saturating generator loss $-\mathbb E_z\log D(G(z))$. A GAN can produce realistic samples while missing modes; visual quality does not prove diversity.

## 5. Diffusion models

A forward process deliberately corrupts data. A model learns a reverse process.

$$x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t,$$

where $\alpha_t=1-\beta_t$, $0<\beta_t<1$, and independent $\epsilon_t\sim\mathcal N(0,I)$. Write $\bar\alpha_t=\prod_{s=1}^t\alpha_s$. Combining successive independent Gaussian noise terms yields

$$x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon.$$

For $x_0=2,\bar\alpha_t=0.25,\epsilon=-1$, $x_t=1-\sqrt{0.75}\approx0.134$.

A common objective trains a network $\epsilon_\theta$ to predict noise:

$$L=\mathbb E_{x_0,t,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2.$$

Generation starts from noise and progressively produces a sample using learned predictions and a sampling schedule. The reverse process is generally stochastic. A forward-noising demonstration alone does not train a diffusion model.

The name relates to stochastic processes, but AI diffusion is not literally the heat equation for every image. Physical diffusion describes physical quantities with units; generative diffusion has a deliberately designed corruption process.

![Gradual Gaussian corruption of synthetic data](../figures/generative_diffusion.png)

## 6. Autoregressive models and LLMs

The probability chain rule gives

$$p(x_1,\ldots,x_T)=\prod_{t=1}^T p(x_t\mid x_1,\ldots,x_{t-1}).$$

Elements may be tokens, including subwords or punctuation rather than complete words. If three successive conditional token probabilities are $0.5,0.4,0.2$, joint probability is 0.04.

Autoregressive LLMs calculate vocabulary logits, apply softmax and train to minimize negative log-probability of correct next tokens. At inference they may select the highest-probability token or sample; temperature alters the distribution.

### Attention

Given token embeddings $X$, learn projection matrices $W_Q,W_K,W_V$. Then $Q=XW_Q,K=XW_K,V=XW_V$. Scaled dot-product attention is

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V.$$

$d_k$ is query/key dimension. Mask $M$ is zero for allowed positions and negative infinity for forbidden positions; causal masking blocks future tokens. Softmax is across keys for each query. Scaling helps control dot-product magnitudes.

If two allowed scores are $[2,0]$, weights are about $[0.881,0.119]$. Values 3 and 7 give weighted output about 3.477. This is a toy calculation, not explanation of a trained model.

Attention is not the full transformer: positional information, feed-forward layers, residual paths, normalization and multiple heads also matter. Attention weights are not a complete or necessarily faithful explanation of decisions.

### From pretrained model to assistant

The lecture describes a common three-stage workflow:
1. Pretraining learns next-token prediction from large data collections.
2. Instruction tuning trains on prompts and desired responses.
3. Preference alignment uses feedback, e.g. reinforcement learning from human feedback (RLHF), or other preference optimization.

Not every system follows exactly these stages. Predicting probable tokens does not guarantee factual reasoning or valid citations.

## 7. Ethics and governance

A model designed to produce plausible data can reflect biased patterns, generate unsupported claims or memorize sensitive information. None is solved by one technique.

| Risk | Mechanism | Safeguard | Limit |
| --- | --- | --- | --- |
| Bias | Unequal representation or biased objectives | Subgroup audits, dataset review | Fairness definitions differ |
| Hallucination | Plausibility is not truth | Retrieval, verify sources, uncertainty-aware design | Retrieved material or interpretation can be wrong |
| Privacy | Training examples can be memorized | Minimize data, access control, privacy testing | Utility/privacy trade-offs |
| Opacity | Distributed learned parameters | Interpretability, documentation, behavioral tests | Explanations may mislead |
| Misuse | Cheap content generation | Access controls, provenance and monitoring | Controls can fail |

The lecture compares binding laws (EU), voluntary frameworks (Singapore) and national policies (Nepal). These are categories discussed in the deck, not an independently updated legal survey. Exact legal duties, dates and policy status change and should be checked against official texts.

Risk assessment, documentation, evaluation, human review and incident reporting should be part of a system's design, not afterthoughts.

**Study extension:** In scientific research I would verify references, reproduce computations and test physical constraints. Generated rainfall may look realistic but violate non-negativity, continuity or conservation requirements. A citation may have a plausible title but not exist. In this repository all numerical demonstrations are explicitly synthetic and the code is checked.

## 8. Computational extension

[Notebook 03](../notebooks/03-generative-ai.ipynb) fits and samples a Gaussian model and compares it to a bimodal toy distribution, evaluates VAE KL, visualizes forward diffusion and calculates masked attention. No VAE, GAN, diffusion model or LLM is trained.

## Key takeaways and practice

- Generative models approximate data distributions; samples need not be correct.
- Different families use different training and sampling mechanisms.
- LLM generation uses conditional token probabilities; attention provides context.
- Responsible AI requires evaluation and oversight beyond predictive accuracy.

1. Why is a single Gaussian insufficient for some bimodal distributions?
2. Calculate VAE KL divergence for $\mu=2,\sigma=1$.
3. What happens as $\bar\alpha_t\to0$?
4. Why is causal masking necessary for autoregressive training?
5. How would you scientifically test a generated climate field?

Further reading: [original papers and textbooks](../../references/README.md). Lecture acknowledgment: Dr. Zhang Jiehuang.
