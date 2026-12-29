# Day 1 — From Math to Machine Learning

**28 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Lecture by Sushant Gautam.

These are my notes on the mathematics behind machine learning. I use small examples from physics and atmospheric science to understand the concepts. All numerical examples are hypothetical or simulated.

## 1. How can we represent data?

A feature is simply a quantity we give to a model. For example, to predict air temperature, I could use humidity, wind speed and pressure. I can write the input as a vector:

$$\mathbf x=(x_1,x_2,\ldots,x_d)^T$$

A simple linear model gives

$$\hat y=\mathbf w^T\mathbf x+b=\sum_{j=1}^dw_jx_j+b.$$

Here $w_j$ is the weight of each feature and $b$ is the bias. Suppose a toy heating model has $x=(3,10)$, $w=(2,0.5)$ and $b=12$. The predicted temperature is $2(3)+0.5(10)+12=23$ °C. This is only an invented example.

If I have $n$ samples with $d$ features, I can store them in a matrix $X$ of shape $(n,d)$. Then

$$\hat{\mathbf y}=X\mathbf w+b\mathbf 1_n.$$

```python
import numpy as np

X = np.array([[3, 10], [2, 14], [0, 20]])
w = np.array([2., 0.5])
print(X @ w + 12)
```

The result is a prediction for every row. For images, we can also use arrays, but flattening removes the explicit spatial dimensions.

## 2. Probability and uncertainty

In physics, measurements are rarely exactly equal to the theoretical values. I can write an observation as

$$Y=f(\mathbf x)+\epsilon$$

where $\epsilon$ represents the unexplained part. A common assumption is Gaussian noise, $\epsilon\sim\mathcal N(0,\sigma^2)$:

$$p(\epsilon)=\frac1{\sqrt{2\pi}\sigma}\exp\left(-\frac{\epsilon^2}{2\sigma^2}\right).$$

This assumption is useful but not always correct.

If I repeat an independent measurement $n$ times, each with variance $\sigma^2$,

$$\operatorname{Var}(\bar Y)=\frac{\sigma^2}{n},\qquad SE=\frac\sigma{\sqrt n}.$$

For example, random uncertainty with SD 2 °C becomes a standard error of 0.2 °C for 100 independent readings. Averaging does not remove a systematic instrument error. This is also why thousands of correlated weather values should not automatically be treated as independent.

### Conditional probability and Bayes' rule

$$P(A\mid B)=\frac{P(A\cap B)}{P(B)}$$

Using this relation for both $A$ and $B$ gives

$$P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}.$$

$P(A)$ is the prior and $P(A\mid B)$ is the posterior.

Imagine a hypothetical event occurs on 10% of days. A sensor gives an alarm on 80% of event days and 20% of non-event days. Then

$$P(A\mid\text{alarm})=\frac{0.8(0.1)}{0.8(0.1)+0.2(0.9)}\approx0.308.$$

So an alarm does not mean there is an 80% chance of the event. The original frequency of the event matters.

## 3. How does a model learn?

Regression predicts a number, e.g. tomorrow's temperature. Classification predicts a category, e.g. drought or non-drought.

Training means finding the parameters $\theta$ that reduce prediction error:

$$\theta^*=\arg\min_\theta\frac1n\sum_{i=1}^n\ell(f_\theta(x_i),y_i).$$

Two common losses for regression are

$$MSE=\frac1n\sum_i(y_i-\hat y_i)^2,\qquad MAE=\frac1n\sum_i|y_i-\hat y_i|.$$

If actual values are $[5,8,10]$ and predictions are $[4,9,13]$, the errors are $[1,-1,-3]$. MAE is $5/3$ and MSE is $11/3$. MSE gives more weight to large errors. RMSE is the square root of MSE and has the same units as the original quantity.

For independent Gaussian errors with constant variance, maximizing the likelihood is equivalent to minimizing squared error. This is one reason least squares appears so often in physics and ML.

## 4. Gradient descent

Suppose I fit a line $\hat y=wx+b$. I can calculate the loss and its derivatives:

$$L=\frac1n\sum_i(wx_i+b-y_i)^2,$$

$$\frac{\partial L}{\partial w}=\frac2n\sum_i(wx_i+b-y_i)x_i,$$

$$\frac{\partial L}{\partial b}=\frac2n\sum_i(wx_i+b-y_i).$$

Gradient descent updates the parameters in the direction that reduces the loss:

$$\theta_{t+1}=\theta_t-\eta\nabla_\theta L.$$

Here $\eta$ is the learning rate. If it is too large, the parameters may jump past the minimum. If it is very small, training may be slow.

Example: $L(w)=(w-4)^2$. Start at $w=1$. The slope is $-6$. With $\eta=0.1$, the next value is $1-0.1(-6)=1.6$.

This reminds me of $F=-dU/dx$ in mechanics: both use a negative gradient, although gradient descent is not Newton's equation of motion.

### Mini-batches and optimizers

Rather than calculate the gradient using every sample, I can use a batch $B$:

$$g_B=\frac1{|B|}\sum_{i\in B}\nabla_\theta\ell_i.$$

An epoch is normally one pass through all training samples. SGD uses individual samples in its strict meaning; mini-batch SGD is also commonly called SGD.

- Momentum uses recent gradients: $v_t=\beta v_{t-1}+g_t$, then updates $\theta$ using $v_t$.
- RMSProp uses a running average of squared gradients to adjust the step.
- Adam combines running averages of gradients and squared gradients:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,$$
$$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.$$

After bias correction, $\hat m_t=m_t/(1-\beta_1^t)$ and $\hat v_t=v_t/(1-\beta_2^t)$:

$$\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}.$$

The small $\varepsilon$ avoids division by zero. These operations are elementwise. No optimizer is always the best.

## 5. Logistic regression and classification

A linear value $z=w^Tx+b$ can be any real number. The sigmoid maps it to a probability:

$$p=\frac1{1+e^{-z}}.$$

For $z=2$, $p\approx0.881$. With a threshold of 0.5 this would be classified as positive.

For a binary label $y$, the probability of the observed label is $p^y(1-p)^{1-y}$. Taking the negative logarithm gives binary cross-entropy:

$$L=-[y\log p+(1-y)\log(1-p)].$$

If $y=1$, a prediction of 0.9 has a much smaller loss than 0.1.

For multiple mutually exclusive classes, use softmax:

$$p_k=\frac{e^{z_k}}{\sum_j e^{z_j}},\qquad L=-\sum_k y_k\log p_k.$$

For logits $[2,1,0]$, the three probabilities are about $[0.665,0.245,0.090]$. Subtracting the largest logit before exponentiating avoids large numbers.

## 6. Overfitting and generalization

If a model learns every small fluctuation in the training data, it may not work on new data. That is overfitting. Underfitting is when the model is too simple or not trained enough to capture the pattern.

I need three separate parts of the data:

- Training: fit the parameters.
- Validation: select model settings.
- Test: check the selected model on unseen data.

For my air-quality or climate research, I should normally use older observations for training and later observations for testing if the goal is forecasting. Random splitting can mix very similar days.

Regularization adds a penalty to the loss:

$$L_{reg}=L+\lambda R(\theta).$$

L2 uses $R=\sum_jw_j^2$ to shrink weights, while L1 uses $R=\sum_j|w_j|$ and can make some weights zero. Select $\lambda$ with validation, not the test data. Preprocessing should also be fitted on training data.

## 7. Why do we need nonlinear activation?

Two linear (affine) layers together are still one linear model:

$$W_2(W_1x+b_1)+b_2=(W_2W_1)x+W_2b_1+b_2.$$

So we need a nonlinear activation between layers.

| Activation | Equation |
| --- | --- |
| Sigmoid | $1/(1+e^{-z})$ |
| Tanh | $\tanh z$ |
| ReLU | $\max(0,z)$ |
| Leaky ReLU | $\max(\alpha z,z)$, $0<\alpha<1$ |

XOR is a small example of why nonlinearity matters. The labels are 1 for $(0,1)$ and $(1,0)$, and 0 for $(0,0)$ and $(1,1)$. There is no single straight line that separates the two classes.

A simple constructed solution is

$$\hat y=\operatorname{ReLU}(x_1+x_2)-2\operatorname{ReLU}(x_1+x_2-1).$$

I can check all four inputs. In a learned network, backpropagation calculates derivatives and the optimizer uses them to update parameters.

## Python practice

[Notebook 01](../notebooks/01-ml-foundations.ipynb)

In the spring example I use Hooke's law, $F=kx$, with artificial noise and an offset to see whether gradient descent can estimate $k$.

![Synthetic Hooke-law fit and gradient descent](../figures/ml_training.png)

Other examples show how averaging affects noise, how the learning rate changes convergence, why a very complex polynomial may overfit, and how sigmoid, softmax and XOR work. No actual spring or atmospheric observations are used.

Questions to try:
- How does the fitted spring constant change if I increase the measurement noise?
- Why should I not select the model using the test set?
- What happens when I make the learning rate too large?

**Lecture reference:** Sushant Gautam, *From Math to Machine Learning*, ANAIS 2026, 28 December 2026. Based on the lecture and my supplied notes. Further reading: [Mathematics for Machine Learning](https://mml-book.github.io/) and [Understanding Deep Learning](https://udlbook.github.io/udlbook/).

Independent notes and Python examples prepared with AI assistance. Original slides are not included.
