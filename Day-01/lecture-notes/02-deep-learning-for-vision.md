# Lecture 2 — Deep Learning for Computer Vision

**28 December 2026 | Anirban Ray**

*Notes by Nabin Pandey, based on my handwritten notes and the lecture deck. The emphasis is on mathematical and computational ideas useful beyond computer vision. Supplementary deck topics are marked.*

## 1. From pixels to features

An image is an array $X\in\mathbb R^{H\times W\times C}$, where $H,W$ are height and width, and $C$ is the number of channels. RGB images typically have three channels. A linear classifier can flatten the image into a vector and calculate scores $W\mathbf x+\mathbf b$, but a one-pixel translation changes which weights interact with an object. Local patterns matter.

Classification gives image-level labels; detection predicts object locations and classes; segmentation predicts regions or classes per pixel. Before deep learning, edge detection and handcrafted features were widely used. Modern CNNs learn filters from examples, but a simple threshold or physical feature can still be a useful baseline.

## 2. A network and the chain rule

Consider one hidden layer for scalar regression:

$$z=W\mathbf x+\mathbf b,\quad \mathbf h=\phi(z),\quad
\hat y=\mathbf v^T\mathbf h+c.$$

With $d$ input features and $m$ hidden units, $W$ is $m\times d$, $\mathbf b,\mathbf v,\mathbf h$ are length $m$, and $c$ is scalar. $\phi$ is activation, e.g. ReLU or tanh. Regression here has a linear output; classification may instead use logits and cross-entropy.

Let $L=\tfrac12(\hat y-y)^2$, $\delta=\hat y-y$. Then

$$\frac{\partial L}{\partial\mathbf v}=\delta\mathbf h,\quad
\frac{\partial L}{\partial c}=\delta.$$

By the chain rule,

$$\mathbf d=\delta\mathbf v\odot\phi'(z),$$
$$\frac{\partial L}{\partial W}=\mathbf d\mathbf x^T,\quad
\frac{\partial L}{\partial\mathbf b}=\mathbf d.$$

$\odot$ means elementwise multiplication; the outer product matches the shape of $W$. ReLU has derivative 1 for positive inputs, 0 for negative, with a convention at zero.

**Worked example:** Take one ReLU unit, $x=2,w=0.5,b=0,v=3,c=0,y=5$. Then $h=1,\hat y=3,L=2$. Derivatives are $\partial L/\partial v=-2$, $\partial L/\partial c=-2$, $\partial L/\partial w=-12$, and $\partial L/\partial b=-6$. The notebook compares analytic gradients to finite differences.

## 3. Convolution: reuse a small filter

Imagine moving a small stencil across an image. Multiply the stencil numbers by nearby pixel intensities and sum. Deep learning libraries often implement cross-correlation (no kernel reversal), commonly called convolution:

$$Y_{ij}=b+\sum_{a=0}^{K_h-1}\sum_{r=0}^{K_w-1}\sum_{c=1}^{C_{\rm in}}
K_{a,r,c}X_{iS+a-P,jS+r-P,c}.$$

$S$ is stride, $P$ padding, $K_h,K_w$ kernel height and width, $b$ bias; indices outside the image refer to padding. Multiple filters give multiple output channels.

For dilation 1,

$$H_{\rm out}=\left\lfloor\frac{H+2P-K_h}{S}\right\rfloor+1.$$

Width follows similarly. A $32\times32$ input, $3\times3$ kernel, $S=1,P=1$ gives the same spatial size; without padding it becomes $30\times30$. A layer with 16 such filters and three input channels has $16(3\cdot3\cdot3+1)=448$ parameters.

The row filter $[-1,0,1]$ acting on $[1,1,4]$ gives 3. On a constant region it gives zero. This is related to finite differences in numerical physics. A learned kernel need not represent a physical derivative.

A CNN combines convolutions and activations, often with downsampling. A $2\times2$ max-pooling window keeps the largest response in a region. A receptive field is the region of the original input that can affect a particular output. Two stride-one $3\times3$ convolutions give a $5\times5$ receptive field.

![Edges extracted from a synthetic image](../figures/vision_edges.png)

## 4. Batch normalization

For one feature and a mini-batch of $m$ activations,

$$\mu_B=\frac1m\sum_i x_i,\quad s_B^2=\frac1m\sum_i(x_i-\mu_B)^2,$$
$$\tilde x_i=\frac{x_i-\mu_B}{\sqrt{s_B^2+\varepsilon}},\quad y_i=\gamma\tilde x_i+\beta.$$

$\gamma,\beta$ are learned scale and shift; $\varepsilon$ is a small stabilizer. For $[1,3]$ mean is 2, variance 1, normalized values approximately $[-1,1]$. CNN batch normalization commonly aggregates over batch and spatial dimensions per channel; inference typically uses running statistics.

Normalization does not make a distribution Gaussian. It can stabilize training but may be unreliable with small or unrepresentative batches.

**Additional deck context:** AlexNet and VGG illustrate stacking convolution layers. ResNet adds residual connections $y=x+F(x)$, with a suitable projection if required, making an identity function easier to represent and providing a direct gradient path.

## 5. Symmetry

For transformation $T$, a map $f$ is invariant if $f(Tx)=f(x)$, and equivariant if $f(Tx)=T'f(x)$ for the corresponding output transformation $T'$.

For classification, moving an object should often preserve the class; for segmentation, it should move the predicted mask. Stride-one convolution on infinite or periodically padded grids is translation equivariant; boundaries, stride and pooling can break exact equivariance.

**Study extension:** A physical scalar energy may be invariant under rotation, while a force vector rotates along with the system. Imposing correct transformation properties can be useful in scientific ML. Not every transformation is a symmetry of every physical system.

## 6. Latent representations

An autoencoder learns encoder $z=e_\phi(x)$ and decoder $\hat x=d_\theta(z)$ to reconstruct an input from a representation, often lower-dimensional. A denoising autoencoder reconstructs clean data from corrupted inputs.

A variational autoencoder models a distribution such as $q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x)))$. Sampling via $z=\mu+\sigma\odot\epsilon$, $\epsilon\sim\mathcal N(0,I)$ supports differentiation through $\mu,\sigma$. The ELBO objective is explained in [lecture 3](03-generative-ai.md#3-variational-autoencoders).

VQ-VAE uses a discrete codebook: encoder output $z_e$ maps to the nearest code vector

$$k=\arg\min_j\|z_e-e_j\|^2_2,\quad z_q=e_k.$$

A decoder reconstructs from that code. Training must handle non-differentiable nearest-code selection and encourage useful codes. Reconstruction alone does not guarantee a meaningful discrete representation. Learning a prior over codes enables generation.

## 7. Self-supervised learning

Self-supervised learning derives training signals from the data itself, e.g. predicting a masked region or recognizing two views of the same underlying sample.

Joint-embedding methods encode two views into $h_1,h_2$. Minimizing only $\|h_1-h_2\|^2$ allows a trivial constant representation (collapse). Additional design is needed.

### Contrastive learning

A positive pair contains two related views; negatives are typically unrelated examples. For query $q$, positive key $k^+$ and candidate keys including negatives,

$$L=-\log\frac{\exp(s(q,k^+)/\tau)}
{\sum_j\exp(s(q,k_j)/\tau)},$$

where $s$ is commonly cosine similarity and $\tau>0$ is temperature. If similarities are $[0.8,0.2,0]$, the positive first, and $\tau=0.5$, the loss is about 0.408. SimCLR uses other mini-batch examples as negatives; MoCo maintains a queue and a momentum-updated key encoder. False negatives may be related examples.

### BYOL and JEPA

BYOL (Bootstrap Your Own Latent) uses an online encoder and predictor and a slowly updated target encoder. A regression loss aligns normalized embeddings. Stop-gradient and an exponential moving average create asymmetry without explicit negatives, but do not guarantee every arbitrary implementation avoids collapse.

JEPA (Joint-Embedding Predictive Architecture) predicts a target representation from context, rather than exact pixels. I-JEPA uses context and target image blocks. Predicting embeddings can reduce emphasis on irrelevant pixel detail. Objective and architecture are designed to avoid trivial solutions.

**Additional deck context:** World models predict future states or representations. One abstraction is $z_{t+1}=g_\theta(z_t,a_t)$, with latent state $z_t$ and action or forcing $a_t$. A scientific analogue may forecast fields from current state and external forcing. Short-term accuracy does not guarantee long-term stability or conservation. The deck also includes molecular generation research; its results are not reproduced here.

## 8. Computational extension

[Notebook 02](../notebooks/02-vision-foundations.ipynb) uses synthetic arrays to explore edge filtering, translation equivariance with periodic boundaries, batch normalization, backpropagation gradient checks and toy InfoNCE. No large CNN is trained. A possible research extension is comparing numerical derivatives of synthetic temperature fields with convolution filters. Real remote sensing requires coordinate spacing, masking, units and geospatial baselines.

## Key takeaways and practice

- Convolution uses local structure and shared weights.
- Backpropagation combines derivatives.
- Invariance and equivariance express different transformation properties.
- Self-supervision can learn without manual labels, but collapse and inappropriate transformations remain concerns.

1. Calculate output size for a $16\times16$ input, kernel 5, stride 2 and padding 1.
2. Count parameters for 8 filters, 2 input channels, kernels $3\times3$.
3. Why does a constant field give zero response to a zero-sum filter?
4. Why is classification often invariant, while segmentation should be equivariant?
5. Explain positive and negative pairs in InfoNCE.

Further reading: [CS231n](https://cs231n.stanford.edu/2021/), [Understanding Deep Learning](https://udlbook.github.io/udlbook/) and [primary papers](../../references/README.md). Lecture acknowledgment: Anirban Ray.
