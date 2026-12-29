# Lecture 1 — From Math to Machine Learning

**28 December 2026 | Sushant Gautam**

*Notes by Nabin Pandey, based on my handwritten notes and the lecture deck. Calculations and scientific examples are independent study extensions.*

Machine learning looks complicated when we start with names of algorithms. A useful starting point is three familiar mathematical ideas: representing a system, estimating unknown parameters, and measuring error.

## 1. Representing data

A feature is a numerical quantity supplied to a model. A collection of $d$ features is a vector $\mathbf{x}=(x_1,\ldots,x_d)^T$. For example, a weather observation might contain temperature, relative humidity and wind speed. Units matter; features need not have comparable numerical scales.

A linear prediction with a bias is

$$\hat y=\mathbf{w}^T\mathbf{x}+b=\sum_{j=1}^d w_jx_j+b.$$

Here, $w_j$ is the coefficient for feature $j$, $b$ the intercept and $\hat y$ the predicted quantity. Suppose a hypothetical heating model uses heater setting $x_1$ and outdoor temperature $x_2$. With $\mathbf{x}=(3,10)^T$, $\mathbf{w}=(2,0.5)^T$ and $b=12$, the prediction is $6+5+12=23$ °C. This is invented, not an observed relationship.

For $n$ observations stored as rows of a matrix $X\in\mathbb R^{n\times d}$,

$$\hat{\mathbf y}=X\mathbf w+b\mathbf 1_n.$$

The output is a vector of length $n$. Matrix multiplication gives many predictions in one operation. Images can also be represented numerically: a grayscale image of size $H\times W$ has $HW$ intensity values. Flattening is possible but loses explicit spatial organization; this motivates convolution.

## 2. Measurements, noise and probability

An observation may differ from a prediction because of imperfect instruments, unobserved variables or random variation:

$$Y=f(\mathbf x)+\epsilon.$$

The function $f$ describes the systematic relationship; $\epsilon$ is the unexplained part. Gaussian noise is useful in many problems but not universal. For $\epsilon\sim\mathcal N(0,\sigma^2)$,

$$p(\epsilon)=\frac{1}{\sqrt{2\pi}\sigma}\exp\left(-\frac{\epsilon^2}{2\sigma^2}\right).$$

Standard deviation $\sigma$ has the same units as $Y$. If independent repeated measurements have variance $\sigma^2$, their mean has variance

$$\operatorname{Var}(\bar Y)=\frac{1}{n^2}\sum_{i=1}^n\operatorname{Var}(Y_i)=\frac{\sigma^2}{n}.$$

The standard error is $\sigma/\sqrt n$. The law of large numbers says the sample mean approaches the population mean under suitable assumptions; this particular variance formula additionally assumes independence (or zero covariance) and equal finite variance. If a thermometer has random SD 2 °C, averaging 100 independent measurements at fixed temperature gives a standard error of 0.2 °C. A systematic calibration error will not disappear. Nearby weather observations are not necessarily independent.

### Conditional probability and Bayes' rule

For $P(B)>0$, conditional probability is

$$P(A\mid B)=\frac{P(A\cap B)}{P(B)}.$$

Since $P(A\mid B)P(B)=P(B\mid A)P(A)$,

$$P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}.$$

$P(A)$ is the prior, $P(B\mid A)$ the likelihood and $P(A\mid B)$ the posterior. Suppose 10% of days have a target event; an alarm sounds on 80% of event days and 20% of other days. Then $P(\text{alarm})=0.8(0.1)+0.2(0.9)=0.26$. The event probability given an alarm is $0.08/0.26\approx0.308$, not 80%. A rare event can produce many false alarms. These probabilities are hypothetical.

## 3. Learning from labeled examples

Regression predicts a numerical quantity; classification assigns probabilities or labels to categories. Predicting tomorrow's temperature is regression; classifying an image as containing a cloud or not is binary classification.

A model $f_\theta$ has parameters $\theta$. Given labeled examples $(\mathbf x_i,y_i)$, training minimizes empirical risk:

$$\theta^*=\arg\min_\theta\frac1n\sum_{i=1}^n\ell(f_\theta(\mathbf x_i),y_i).$$

$\ell$ is a loss for one prediction. Two common regression losses are

$$\mathrm{MSE}=\frac1n\sum_i(y_i-\hat y_i)^2,\qquad
\mathrm{MAE}=\frac1n\sum_i|y_i-\hat y_i|.$$

With actual values $[5,8,10]$ and predictions $[4,9,13]$, residuals are $[1,-1,-3]$, MAE is $5/3$ and MSE is $11/3$. MSE penalizes larger residuals more strongly; MAE and RMSE (square root of MSE) have target units.

If independent observations have Gaussian errors of fixed variance, negative log-likelihood is a constant plus $\sum_i(y_i-f_\theta(\mathbf x_i))^2/(2\sigma^2)$. Thus maximum likelihood and least squares have the same optimum under those assumptions. MSE is not universally best.

## 4. Gradients and optimization

For a line $\hat y_i=wx_i+b$,

$$L(w,b)=\frac1n\sum_i(wx_i+b-y_i)^2.$$

By the chain rule,

$$\frac{\partial L}{\partial w}=\frac2n\sum_i(wx_i+b-y_i)x_i,\quad
\frac{\partial L}{\partial b}=\frac2n\sum_i(wx_i+b-y_i).$$

Gradient descent takes a step opposite to the gradient:

$$\theta_{t+1}=\theta_t-\eta\nabla_\theta L(\theta_t).$$

Learning rate $\eta$ determines step size. For $L(w)=(w-4)^2$, start at $w=1$. Gradient is $-6$. With $\eta=0.1$, $w$ becomes 1.6 and loss decreases from 9 to 5.76. Too large a learning rate can cause oscillation or divergence.

A physics analogy: the slope of a potential gives force $F=-dU/dx$. An optimization step follows a negative gradient too, but network training is not generally Newtonian motion.

A full gradient averages over all training data. A mini-batch $B$ estimates it from a subset:

$$g_B=\frac1{|B|}\sum_{i\in B}\nabla_\theta\ell_i.$$

Strictly, stochastic gradient descent uses one observation; in practice SGD often refers to mini-batch updates too. One epoch normally means one pass over training data.

Momentum accumulates recent gradients: $v_t=\beta v_{t-1}+g_t$, then $\theta_{t+1}=\theta_t-\eta v_t$. Another convention includes $(1-\beta)$ in the gradient term. RMSProp scales updates by a running estimate of squared gradients. Adam keeps moving averages of gradients and squared gradients:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$

$$\hat m_t=\frac{m_t}{1-\beta_1^t},\quad \hat v_t=\frac{v_t}{1-\beta_2^t},\quad
\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}.$$

Operations are elementwise, with $m_0=v_0=0$; $\varepsilon>0$ prevents division by zero. No optimizer is universally best.

## 5. Probabilities for classification

Binary logistic regression calculates logit $z=\mathbf w^T\mathbf x+b$ and maps it to a probability:

$$p=\sigma(z)=\frac1{1+e^{-z}}.$$

A logit of 2 gives $p\approx0.881$. A threshold of 0.5 yields a positive prediction; threshold choice depends on costs and application.

For label $y\in\{0,1\}$ the likelihood of the observed label is $p^y(1-p)^{1-y}$. Negative logarithm gives binary cross-entropy:

$$\ell=-[y\log p+(1-y)\log(1-p)].$$

For $y=1$, predictions $p=0.9$ and $p=0.1$ have losses about 0.105 and 2.303. Confident mistakes are penalized heavily.

For $K$ mutually exclusive classes,

$$p_k=\frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}},\qquad
\ell=-\sum_{k=1}^K y_k\log p_k,$$

where $z_k$ is a class logit and $y_k$ a one-hot label. Logits $[2,1,0]$ give probabilities $[0.665,0.245,0.090]$. Subtracting the maximum logit before exponentiation improves numerical stability. Softmax is not suitable for independent multi-label categories.

## 6. Generalization matters

A training set fits parameters, a validation set selects a model and settings, and a test set estimates performance on unseen data. The test set must not determine model choice.

Underfitting can occur when a model is too simple or inadequately trained; overfitting occurs when it fits idiosyncrasies of training data but performs poorly on new examples. Regularization changes the objective:

$$L_{\mathrm{reg}}(\theta)=L(\theta)+\lambda R(\theta).$$

- L2 (ridge) uses $R=\sum_j w_j^2$ and tends to shrink weights.
- L1 (lasso) uses $R=\sum_j|w_j|$ and can create exact zeros.
- $\lambda\ge0$ controls the penalty and is usually selected using validation. Bias is often excluded.

For climate or air-quality time series, chronological splits make sense for future prediction, and spatial or group splits for generalizing to new sites. Randomly splitting correlated observations can exaggerate performance. Fit scaling on training data only.

## 7. Nonlinearity and XOR

XOR has output 1 for $(0,1),(1,0)$ and 0 for $(0,0),(1,1)$. A single straight boundary cannot separate them because both class segments share the same midpoint.

A hidden layer gives $\mathbf h=\phi(W\mathbf x+\mathbf b)$, with elementwise activation $\phi$. Two affine layers alone collapse into one, since $W_2(W_1\mathbf x+\mathbf b_1)+\mathbf b_2=(W_2W_1)\mathbf x+W_2\mathbf b_1+\mathbf b_2$.

| Function | Equation | Note |
| --- | --- | --- |
| Sigmoid | $\sigma(z)=1/(1+e^{-z})$ | bounded; can saturate |
| tanh | $\tanh z$ | centered at zero; can saturate |
| ReLU | $\max(0,z)$ | nonlinear globally |
| Leaky ReLU | $\max(\alpha z,z)$, $0<\alpha<1$ | small negative-side slope |

A deep network repeats transformations. Training performs a forward pass, calculates loss, computes gradients by backpropagation and updates weights. Backpropagation computes derivatives; an optimizer uses them.

An exact two-unit XOR solution for binary inputs is $\hat y=\operatorname{ReLU}(x_1+x_2)-2\operatorname{ReLU}(x_1+x_2-1)$. Check all four pairs. This is constructed rather than trained.

## 8. Computational extension

[Notebook 01](../notebooks/01-ml-foundations.ipynb) explores noise averaging, vectorized predictions, gradient descent on a synthetic spring experiment, logistic/XOR predictions and polynomial generalization.

![Gradient descent and a synthetic spring fit](../figures/ml_training.png)

Hooke's law $F=kx$ characterizes an ideal spring in the linear regime. Artificial measurement noise and an unknown offset illustrate parameter estimation, not an actual measurement.

## Key takeaways and practice

- Data representation determines what information a model can use.
- Learning is optimization, and noise makes prediction uncertain.
- Classification probabilities need validation.
- Nonlinear activations let networks represent nonlinear functions.

1. Compute $\hat y$ for $\mathbf x=(1,4)$, $\mathbf w=(2,-1)$ and $b=3$.
2. Derive the MSE gradient for three observations.
3. If event prevalence in the Bayes example decreases, what happens to the posterior?
4. Why does a low training error alone not indicate generalization?
5. Change the learning rate in the notebook and describe what happens.

Further reading: [Mathematics for Machine Learning](https://mml-book.github.io/) and [Understanding Deep Learning](https://udlbook.github.io/udlbook/). Lecture acknowledgment: Sushant Gautam. The lecture used ride fares; these notes use independent numerical examples.
