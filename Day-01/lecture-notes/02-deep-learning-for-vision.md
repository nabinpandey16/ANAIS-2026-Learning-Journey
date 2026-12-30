# Day 1 — Deep Learning for Computer Vision

**28 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Lecture by Anirban Ray.

Computer vision uses local patterns, symmetry and learned representations. The examples also show connections with numerical physics and scientific computing.

## 1. An image is an array

A grayscale image is a matrix of pixel intensities. A color image can have shape $(H,W,C)$, where $H$ is height, $W$ is width and $C$ is the number of channels (usually 3 for RGB).

- Classification: give a label to the whole image.
- Detection: find the location and class of objects.
- Segmentation: assign a label to each pixel.

For atmospheric science, a satellite field is also an array on a grid. Local patterns can contain useful information. For example, a temperature gradient is related to how neighboring grid points change. Flattening the data into a vector removes the explicit grid structure.

## 2. Neural networks and the chain rule

A simple network with one hidden layer can be written as

$$
z=Wx+b,\qquad h=\phi(z),\qquad \hat y=v^Th+c.
$$

Here $\phi$ is the activation function. If there are $d$ inputs and $m$ hidden units, $W$ has shape $(m,d)$.

For a squared-error loss $L=\frac12(\hat y-y)^2$, define $\delta=\hat y-y$. Then

$$
\frac{\partial L}{\partial v}=\delta h,\qquad \frac{\partial L}{\partial c}=\delta.
$$

Using the chain rule again,

$$
d=\delta v\odot\phi'(z),\qquad
\frac{\partial L}{\partial W}=dx^T,\qquad
\frac{\partial L}{\partial b}=d.
$$

Here $\odot$ means elementwise multiplication.

Take one ReLU unit with $x=2$, $w=0.5$, $b=0$, $v=3$, $c=0$ and target $y=5$. The hidden value is 1, prediction 3 and loss 2. The gradients with respect to $(w,b,v,c)$ are $(-12,-6,-2,-2)$. The notebook checks these with finite differences.

## 3. Convolution

A small matrix (kernel) moves across a larger matrix. At each location, multiply the overlapping values and add the products. A filter can highlight an edge even if it appears somewhere else in the image.

The operation usually called convolution in deep learning is actually cross-correlation, because the kernel is not reversed.

$$
Y_{ij}=b+\sum_{a,r,c}K_{a,r,c}X_{iS+a-P,jS+r-P,c}.
$$

$S$ is the stride (step size), $P$ is padding and $K$ is the kernel. Multiple kernels produce multiple output channels.

For a kernel of height $K_h$ with dilation 1,

$$
H_{out}=\left\lfloor\frac{H+2P-K_h}{S}\right\rfloor+1.
$$

Example: a $32\times32$ image, $3\times3$ kernel, stride 1 and padding 1 gives a $32\times32$ output. Without padding the output is $30\times30$.

If there are 16 filters with 3 input channels, the number of parameters is $16(3\times3\times3+1)=448$ including biases.

### Connection to numerical physics

For a function on a grid,

$$
\frac{df}{dx}\approx\frac{f(x+\Delta x)-f(x-\Delta x)}{2\Delta x}.
$$

This is similar to moving the filter $[-1,0,1]/(2\Delta x)$ over the field. A constant field gives zero. A learned CNN filter does not necessarily represent a physical derivative.

![Synthetic local filtering](../figures/vision_edges.png)

Max pooling keeps the largest value in a small region, e.g. $2\times2$. It reduces the spatial resolution. The receptive field is the area of the input that affects one output; two stride-one $3\times3$ layers have a $5\times5$ receptive field.

## 4. Batch normalization

The idea is to normalize activations using the mean and variance from the current batch.

$$
\mu_B=\frac1m\sum_i x_i,\qquad s_B^2=\frac1m\sum_i(x_i-\mu_B)^2,
$$

$$
\tilde x_i=\frac{x_i-\mu_B}{\sqrt{s_B^2+\varepsilon}},\qquad y_i=\gamma\tilde x_i+\beta.
$$

$\gamma$ and $\beta$ are learned scale and shift. $\varepsilon$ prevents division by zero. For $[1,3]$, the normalized values are approximately $[-1,1]$.

In a CNN, this is usually done per channel over batch and spatial dimensions. During inference, running statistics are generally used. Normalization does not make every distribution Gaussian.

The deck also introduced AlexNet and VGG as examples of stacked convolution layers. ResNet introduces a shortcut:

$$
y=x+F(x).
$$

This gives a direct path for information and gradients (a projection is needed if shapes differ).

## 5. Invariance and equivariance

For a transformation $T$ of the input, there are two useful ideas:

- Invariance: $f(Tx)=f(x)$.
- Equivariance: $f(Tx)=T'f(x)$.

For an image classifier, moving an object should often not change its class. For segmentation, the mask should move with the object.

In physics, a scalar energy may stay the same after rotating a system, while a vector force rotates along with it. This is a helpful way to understand the difference. Whether a transformation is a symmetry depends on the system.

Stride-one convolution on an infinite or periodic grid is translation equivariant. Boundaries and pooling can change this property. The notebook tests the periodic case.

## 6. Autoencoders and latent representations

An autoencoder has two parts:

$$
z=e_\phi(x),\qquad \hat x=d_\theta(z).
$$

The encoder creates a representation $z$ and the decoder tries to reconstruct the input. A denoising autoencoder tries to reconstruct a clean input from a corrupted version.

A VAE learns a distribution of latent values instead of one fixed code, for example

$$
q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\mathrm{diag}(\sigma_\phi^2(x))).
$$

Sampling uses $z=\mu+\sigma\odot\epsilon$ with $\epsilon\sim\mathcal N(0,I)$. See [lecture 3](03-generative-ai.md#3-variational-autoencoders-vae) for the loss.

VQ-VAE instead uses a codebook of discrete vectors. Choose the closest one:

$$
k=\arg\min_j\|z_e-e_j\|^2,\qquad z_q=e_k.
$$

The decoder reconstructs using this code. Training needs a way to handle the nondifferentiable selection. A learned code is not automatically a meaningful physical variable.

## 7. Self-supervised learning

Self-supervised learning creates a task from the data itself, such as predicting a missing region or comparing two views of the same sample. It does not require manual labels for that task.

If both representations always become the same constant, they contain no useful information. This is called collapse.

### Contrastive learning

A positive pair represents two related views. Negative pairs are usually unrelated. One contrastive loss is InfoNCE:

$$
L=-\log\frac{\exp(s(q,k^+)/\tau)}{\sum_j\exp(s(q,k_j)/\tau)}.
$$

$s$ is similarity (often cosine similarity), and $\tau$ is the temperature. Lower temperature gives more emphasis to the largest similarities.

SimCLR uses examples from a mini-batch as negatives. MoCo maintains a queue and a slowly changing key encoder. In climate data, two samples assumed to be negatives may actually describe the same atmospheric pattern.

### BYOL and JEPA

BYOL uses two networks: an online network and a slowly updated target network, with no explicit negative pairs. A stop-gradient and asymmetric design help avoid collapse, but not every implementation is guaranteed to work.

JEPA predicts a representation of a target from a context instead of predicting every pixel. For I-JEPA, the context and target are image blocks.

World models were another topic in the deck. A simple way to express a learned state transition is

$$
z_{t+1}=g_\theta(z_t,a_t),
$$

where $z_t$ is the state and $a_t$ is an action or external forcing. A possible application is modelling soil-water storage as rainfall and evapotranspiration change. This is a project idea, not a demonstrated result from the lecture. A useful world model needs more than good short-term prediction; physical consistency and longer-term stability matter.

The deck also discussed molecular generation. That topic is not covered in detail here.

## Python practice

[Notebook 02](../notebooks/02-vision-foundations.ipynb)

Synthetic shapes illustrate local filters, periodic translation equivariance, normalization, gradients and a toy contrastive loss. No CNN is trained. For atmospheric fields, a useful test is to compare convolution-based derivatives against numerical derivatives with the correct grid spacing and units.

**Lecture reference:** Anirban Ray, *Deep Learning for Computer Vision*, ANAIS 2026, 28 December 2026. Further reading: [CS231n](https://cs231n.stanford.edu/2021/), [Understanding Deep Learning](https://udlbook.github.io/udlbook/) and [primary papers](../../references/README.md).
