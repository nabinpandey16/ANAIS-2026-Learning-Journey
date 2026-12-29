# Day 2 — CNNs, Autoencoders and VAEs

**29 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Lab 1: Aritra Ambudh Dutta — *The Crooked Scanner*  
Lab 2: Megh Jesalpura — *Autoencoders and Variational Autoencoders*

## Lab 1 — The crooked scanner

### 1. The scanner problem (slides 1–2, 13)

A model trained on upright Nepali handwritten characters may not work well on rotated or noisy images. The aim of this lab is to see how we can solve this problem.

The lab uses the Devanagari Handwritten Character Dataset (DHCD) [2].

- 92,000 images of 36 letters and 10 digits.
- Each image is grayscale and 32 × 32 pixels.
- 78,200 training images.
- The 13,800 test images are divided into separate groups for the lab tasks.

There are three tasks in the lab:

1. Train a CNN to read characters. Test it on upright and rotated images.
2. Train another CNN to find the angle and rotate the image back.
3. Add damage to the training images and train a new classifier.

### 2. Convolutional neural network (CNN) (slides 2–5)

An image is a matrix of pixel values. A CNN uses small filters to find patterns in the image.

For a filter $K$ moving over an image $X$,

$$
Y_{ij}=\sum_{u,v}K_{uv}X_{i+u,j+v}+b
$$

$Y$ is the feature map and $b$ is the bias. We multiply the overlapping values and add them. In most CNNs the filter is not flipped, so this operation is actually cross-correlation.

Example of a filter:

$$
K=\begin{pmatrix}
-1&-1&-1\\
2&2&2\\
-1&-1&-1
\end{pmatrix}
$$

For a 3 × 3 image patch with ones in the middle row and zeros elsewhere, the output is $2+2+2=6$. With ones in the middle column instead, the output is $-1+2-1=0$.

The filter responds to horizontal lines but not vertical lines. CNN filters are learned during training.

The first layers can find simple strokes. Later layers combine them to identify a character.

### 3. Padding, stride and pooling (slides 4–5, 8)

- **Padding:** Add extra pixels around the boundary.
- **Stride:** How many pixels the filter moves at a time.
- **Channel:** A feature map. A convolution with 32 filters gives 32 output channels.
- **ReLU:** Keep positive values and change negative values to zero.
- **Max pooling:** Take the largest number from a small block. This reduces the size of the image.

$$
\mathrm{ReLU}(x)=\max(0,x)
$$

Output size:

$$
n_{\mathrm{out}}=\left\lfloor\frac{n+2p-k}{s}\right\rfloor+1
$$

$n$ is the input size, $p$ is padding, $k$ is filter size and $s$ is stride.

For a 32 × 32 image with a 3 × 3 filter, padding 1 and stride 1,

$$
n_{\mathrm{out}}=\frac{32+2-3}{1}+1=32
$$

With 2 × 2 max pooling and stride 2, the size becomes 16 × 16.

### 4. Exercise 1 — Complete the residual block (slides 6–8)

In the lab each stage has two paths:

- Main: 3 × 3 convolution → batch normalization → ReLU → 3 × 3 convolution → batch normalization.
- Shortcut: 1 × 1 convolution → batch normalization.

The shortcut gives the input another path to the output. This also helps gradients pass through the network during training.

Both outputs must have the same shape before addition.

$$
y=\mathrm{MaxPool}(\mathrm{ReLU}(F(x)+S(x)))
$$

$F(x)$ is the main path and $S(x)$ is the shortcut.

Exercise 1: complete the missing layers in the main path and add the shortcut in the forward pass. In the full network the first stage changes the shape from (1, 32, 32) to (32, 16, 16) for one image.

#### Batch normalization

Batch normalization uses the mean and variance of a batch to normalize the values during training.

$$
y=\gamma\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}+\beta
$$

$\mu_B$ is the batch mean, $\sigma_B^2$ is the variance, $\gamma$ and $\beta$ are learned parameters. $\epsilon$ is a small number to avoid division by zero. During testing we normally use the stored running mean and variance.

#### Network used in the lab (slides 7–11)

| Layer | Output shape | Parameters |
| --- | --- | ---: |
| Input | 1 × 32 × 32 | 0 |
| Stage 1 | 32 × 16 × 16 | 9,728 |
| Stage 2 | 64 × 8 × 8 | 57,728 |
| Stage 3 | 128 × 4 × 4 | 230,144 |
| Flatten, dropout, linear | 46 scores | 94,254 |
| Total | | 391,854 |

For a convolution with no bias,

$$
N=k^2 C_{\mathrm{in}}C_{\mathrm{out}}
$$

For stage 1, the first convolution has $3^2\times1\times32=288$ weights. The second has 9,216, the shortcut has 32, and the three batch normalization layers have 192 trainable values.

$$
288+9216+32+192=9728
$$

The final stage gives $128\times4\times4=2048$ values. Flatten converts them into a vector. During training dropout randomly switches off 20% of the values.

The linear layer gives one score for each of the 46 characters. It has $2048\times46+46=94254$ parameters.

For angle prediction, we keep the same type of feature extractor but use a different head: 2048 → 128 → 2. The full angle network has 560,130 parameters.

### 5. Receptive field (slide 9)

The receptive field is the part of the original image that affects a particular feature-map value.

$$
r_{\mathrm{new}}=r_{\mathrm{old}}+(k-1)j,
\qquad j_{\mathrm{new}}=sj
$$

$r$ is the receptive field size and $j$ is the spacing between adjacent features in input pixels. Start with $r=j=1$.

After two 3 × 3 convolutions and 2 × 2 pooling, the receptive field in stage 1 becomes 6. The next two stages give 16 and 36 pixels.

The input image is only 32 × 32, so the last stage can see the whole width of the image. Some of the receptive field can be outside the image because of zero padding.

### 6. Training the CNN (slide 12)

The network gives 46 raw scores, called logits. Softmax converts them into probabilities.

$$
p_i=\frac{e^{a_i}}{\sum_j e^{a_j}}
$$

Here $a_i$ is the logit for class $i$. If the correct class is $y$, the cross-entropy loss is

$$
L=-\log p_y
$$

If the network gives a small probability to the correct character, the loss will be high.

The training process is:

1. Give a batch of images to the CNN.
2. Calculate the loss.
3. Calculate gradients using backpropagation.
4. Update weights using Adam.

The lab uses batch size 128, giving 611 batches in one epoch for 78,200 training images. The learning rate reaches 0.003 during training. We use 5, 10 and 15 epochs for tasks 1, 2 and 3 respectively.

### 7. Distribution shift (slide 13)

The model is trained only on upright characters. A rotated character has the same label but looks different to the network.

This change in input distribution is called **distribution shift**. Accuracy on upright and rotated test images should be checked separately.

$$
\mathrm{Accuracy}=\frac{\mathrm{correct\ predictions}}{\mathrm{total\ predictions}}
$$

### 8. Exercises 2 and 3 — Fix the image (slides 14–15)

The second CNN predicts the angle of rotation. The training images are rotated by known angles, so no additional angle labels are needed. This is self-supervised learning.

The difference between 179° and −179° is 358° numerically, but only 2° on a circle. To avoid this problem, an angle is represented using two values:

$$
t=(\cos\theta,\sin\theta)
$$

This is similar to writing a unit vector in two dimensions. Convert degrees to radians before using sine and cosine.

Exercise 2: rotate the training input and calculate the sine and cosine of the known angle. The angle CNN normalizes its outputs to unit length and uses squared distance as the loss.

$$
L=\frac{1}{N}\sum_{i=1}^{N}\lVert\hat t_i-t_i\rVert^2
$$

$N$ is the number of examples. For two unit vectors, the squared distance is $2-2\cos(\hat\theta-\theta)$.

Predicted angle:

$$
\hat\theta=\mathrm{atan2}(\hat t_y,\hat t_x)
$$

Exercise 3: rotate the test image by $-\hat\theta$ and pass the corrected image to the first CNN. The weights of the first CNN remain unchanged.

Angular error should be measured along the shorter direction around the circle.

Some characters may look similar after rotation, so it can be hard to tell the correct angle. Rotating twice can also blur or crop some pixels.

### 9. Exercises 4 and 5 — Fix the model (slides 16–19)

Some scanner damage, such as missing pixels, cannot be reversed. Another approach is to train the CNN on damaged images. This is data augmentation.

Pixels have values between 0 and 1. Exercise 4 uses three operations:

**Invert:**

$$
x_{\mathrm{invert}}=1-x
$$

**Noise:**

$$
x_{\mathrm{noise}}=\mathrm{clip}(x+s\epsilon,0,1),
\qquad\epsilon\sim\mathcal{N}(0,1)
$$

$s$ controls the noise. Clip keeps all values between 0 and 1.

**Fade:**

$$
x_{\mathrm{fade}}=ax,\qquad a\in[m,1]
$$

$a$ is a random brightness factor for each image. If $a=0.4$, the brightness becomes 40% of the original. $m$ is the minimum factor.

Exercise 5: choose suitable operations and strengths by comparing augmented images with the 460 practice scans. The eight possible operations are tilt, zoom, fade, noise, add a line, erase a patch, blur and invert. The lab scanner uses six of these, with two applied only to some images. Noise is added last.

A pixel histogram helps compare brightness. Two different images can have the same histogram, so the images also need to be compared.

The augmented training set keeps about 25% of images clean. This is to help the model still recognize undamaged characters. Compare both models on clean images and the 6,440 final scans. The final test set should be used only after choosing the settings, not to tune the augmentation.

### 10. Applications

- Reading handwritten Nepali documents or old scanned records.
- Recognizing features in microscope images when cameras or lighting are different.
- Satellite image classification with noisy or missing pixels. Rotation is not always suitable because north, slope and wind direction can be important.

Distribution shift also applies to my air pollution research. A model trained on one PM2.5 station may give different results at another station or in a different year. Errors can be compared by station and year. This does not necessarily require a CNN.

## Lab 2 — Autoencoders and Variational Autoencoders

### 1. Autoencoder (slides 2–3)

An autoencoder (AE) learns a representation of the input and tries to reconstruct it. A smaller code can be used for compression. A 32 × 32 image contains 1024 pixel values.

Input → encoder → latent code → decoder → reconstructed input.

$$
z=f_\phi(x),\qquad\hat x=g_\theta(z)
$$

$x$ is the original input, $z$ is the latent code and $\hat x$ is the reconstructed input. $f_\phi$ and $g_\theta$ are the encoder and decoder.

A latent code with 16 values contains 64 times fewer values than the 1024-pixel input. The decoder weights also need to be stored.

Reconstruction error is measured by comparing the original and reconstructed pixels. Mean squared error (MSE) is one common loss.

$$
L_{\mathrm{rec}}=\frac{1}{D}\sum_{i=1}^{D}(x_i-\hat x_i)^2
$$

$D$ is the number of pixels or features. Binary cross-entropy can also be used for binary data or a Bernoulli observation model.

The lab AE uses linear layers, ReLU, a sigmoid output, MSE and Adam. Sigmoid keeps the output between 0 and 1. Different layer sizes and latent dimensions can be compared using reconstruction error.

### 2. Undercomplete vs overcomplete AE (lab notebook)

An undercomplete AE uses a smaller latent code than the input. An overcomplete AE has more latent values than inputs. In the lab the overcomplete model has a 2048-value code for a 1024-pixel image.

An overcomplete AE may simply learn to copy the input. Constraints like sparsity or noise can help it learn useful features.

A normal AE gives the same latent code for the same input (deterministic encoding). Random points in this space may not produce useful images because the decoder may not have seen nearby codes during training.

### 3. Variational autoencoder (slides 4–5)

A VAE encodes an image into a probability distribution instead of a fixed latent point.

$$
q_\phi(z\mid x)=\mathcal{N}(\mu_\phi(x),\mathrm{diag}(\sigma_\phi^2(x)))
$$

The encoder gives a mean $\mu$ and variance $\sigma^2$ for each latent dimension. We usually take the prior as $p(z)=\mathcal{N}(0,I)$. Given a sampled latent value $z$, the decoder gives the image distribution $p_\theta(x\mid z)$.

$$
p_\theta(x,z)=p(z)p_\theta(x\mid z)
$$

To find the probability of an image, integrate over possible latent values.

$$
p_\theta(x)=\int p_\theta(x\mid z)p(z)\,dz
$$

Using Bayes' rule,

$$
p_\theta(z\mid x)=\frac{p_\theta(x\mid z)p(z)}{p_\theta(x)}
$$

The integral is difficult to calculate for a neural network. The encoder distribution $q_\phi(z\mid x)$ is used to approximate the posterior $p_\theta(z\mid x)$.

A VAE can be useful for generating images, filling missing regions, removing noise, anomaly detection and learning features. It does not guarantee that each generated image will be realistic.

### 4. ELBO and KL divergence (slide 6)

A VAE has two objectives:

1. Reconstruct the input properly.
2. Keep the latent distribution close to the prior.

The evidence lower bound (ELBO) combines these two terms.

$$
\mathcal{L}=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z))
$$

The first term measures how well the decoder explains the input. KL divergence tells us how different the encoder distribution is from the prior.

Relation to the marginal log-likelihood:

$$
\log p_\theta(x)=\mathcal{L}+D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p_\theta(z\mid x))
$$

KL divergence is always non-negative. Therefore $\mathcal{L}\leq\log p_\theta(x)$. We maximize the ELBO because calculating the exact probability is difficult.

If the posterior is a diagonal Gaussian and the prior is standard normal, the KL term is

$$
D_{\mathrm{KL}}=\frac{1}{2}\sum_j(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2)
$$

If $\mu_j=0$ and $\sigma_j=1$ for every dimension, KL becomes zero.

In code we predict $v=\log\sigma^2$. This means $\sigma^2=e^v$ is always positive.

For a Gaussian decoder with fixed variance, minimizing the negative ELBO gives a weighted squared reconstruction error plus KL. The lab uses the sum of squared errors plus KL. Using a mean instead of a sum changes the balance between the terms unless the weights are adjusted.

### 5. Reparameterization trick (slides 7–8)

The reparameterization trick allows gradients to pass through the parameters of the latent distribution. Normal noise is sampled first:

$$
\epsilon\sim\mathcal{N}(0,I),\qquad z=\mu+\sigma\odot\epsilon
$$

Here $\odot$ means element-wise multiplication. The randomness comes from $\epsilon$. We can now differentiate $z$ with respect to $\mu$ and $\sigma$.

Small example: if $\mu=2$, $\sigma=0.5$ and $\epsilon=-1$,

$$
z=2+0.5(-1)=1.5
$$

The stochastic gradient variational Bayes (SGVB) estimate of ELBO for $L$ samples is

$$
\hat{\mathcal{L}}=\frac{1}{L}\sum_{l=1}^{L}\log p_\theta(x\mid z^{(l)})-D_{\mathrm{KL}}
$$

In the auto-encoding variational Bayes (AEVB) training loop we encode a batch, sample $z$, decode it, calculate the loss and update the parameters. We can use one sample per image when training, as in the lab notebook.

### 6. Generate an image using the latent space (slides 4, 10)

After training, new images can be generated by sampling $z$ from a standard normal distribution and passing it to the decoder. Interpolation between two latent points shows how the images change.

KL helps keep the codes near the prior, but it doesn't mean every random point will produce a good image.

Sometimes VAEs give blurry images, particularly if the decoder is averaging several possible outputs. Other generative methods mentioned in the session include flows, VAE-GANs and diffusion models.

### 7. Classification from latent values (slide 9 and lab notebook)

The latent code can also be used as input to a classifier.

$$
p(y\mid z)=\mathrm{softmax}(h_\psi(z))
$$

$h_\psi$ is a classifier head and $y$ is the class label.

The supplied lab notebook first trains a deterministic AE, freezes its encoder and trains a classifier head using the latent values. It uses Devanagari images with an 80/20 split of the training dataset for training and validation. To keep this comparison fair, the encoder should be trained only on the training split.

For a VAE, the classifier can use the mean $\mu$ or a sample $z$. The mean gives the same features each time.

A possible joint loss for training both together is

$$
L=L_{\mathrm{VAE}}+\lambda L_{\mathrm{class}}
$$

$\lambda$ is the weight of the classification loss. The lecture introduces this idea and the lab suggests trying different classifier heads. The accuracy can be compared with a CNN or a classifier using raw pixels.

A good reconstructed image does not always mean the latent values are useful for classification.

### 8. A few applications in research

**ERA5:** An AE could be used to compress specific humidity grids (latitude × longitude) at a fixed pressure level. For my research, I could compare it with PCA using the same number of latent values. The data should be split by time and standardized using training data only. Reconstruction error in kg/kg and changes in spatial patterns are useful checks.

**Missing PM2.5:** A denoising AE could take a window of hourly concentrations and a mask showing available hours. Known observations, including consecutive hours, can be hidden to test the reconstruction against interpolation or a station-hour average. MAE or RMSE should be calculated only for the hidden known values. The reconstructed values are estimates, not measurements.

A VAE can generate possible fields, but they may not satisfy conservation laws. The physics needs to be checked separately. Autoencoders also have applications in medical imaging, denoising and material science.

## Small Python examples

The class lab uses real DHCD characters and PyTorch. The companion notebook uses artificial 16 × 16 shapes and smaller NumPy models to test the same ideas without downloading the dataset. It does not give the accuracy of the class models.

- CNN accuracy on upright artificial shapes: 100%. After rotation: 51.2%. After correcting the angle: 100% (median angle error 6.1°).
- Augmentation improves damaged-image accuracy from 43.8% to 50.0%. Half of the test shapes are still wrong, so the problem is not fully solved.
- Mean-image baseline MSE: 0.00403. With a two-value AE: 0.00263. With an overcomplete AE: 0.00077.
- The first VAE gives mean-code MSE 0.00404 and KL 0.0005. It reconstructs almost the same average image, suggesting posterior collapse. After giving reconstruction ten times more weight, MSE becomes 0.00247 and KL becomes 1.1262. Both terms are worth checking.
- Using a simple classifier, raw pixels and the two-value AE code both give 100% accuracy on these shapes. The first VAE mean gives 61.3%.

These are results from 240 artificial test images only. No actual Nepali handwriting, atmospheric fields or PM2.5 observations were used.

## References

1. Aritra Ambudh Dutta, *Convolutional Neural Networks — The Crooked Scanner*, ANAIS tutorial, 29 December 2026, slides 1–19 and student lab exercises 1–5.
2. S. Acharya, A. K. Pant and P. K. Gyawali (2015), *Deep learning based large scale handwritten Devanagari character recognition*, SKIMA. [DHCD dataset](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset).
3. L. Tuggener et al. (2023), [Efficient Rotation Invariance in Deep Neural Networks through Artificial Mental Rotation](https://arxiv.org/abs/2311.08525).
4. Megh Jesalpura, *Autoencoders and Variational Autoencoders*, ANAIS tutorial, 29 December 2026, slides 1–10 and VAE lab notebook.
5. D. P. Kingma and M. Welling (2013), [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).
