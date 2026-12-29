# Day 1 — Verification of rewritten notes

Author approved the original Day 1 notes and the revised writing style on 29 December 2026. This revision is approved for publication.

Sources: Current Day 1 notes and notebooks from the existing repository, which were based on the private lecture decks and handwritten notes. The lecture topics and computational methods have been retained; the writing and code comments have been rewritten in simpler language.

Environment: Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8, IPython 9.19.1. Seed: 20261228. All three notebooks were executed cell by cell in separate fresh IPython processes. Jupyter-kernel execution was not available. Figure display is optional when running in plain Python; the files are still saved. The saved notebooks include actual text and plot outputs, and their notebook schemas were validated.

Checks include independent-noise standard error, gradient descent against least squares, probability normalization and XOR, constant-field derivatives and periodic equivariance, batch normalization, gradient finite differences, toy contrastive loss, normal-distribution KL checks, Gaussian forward process checks, and causal masking. All passed. The test data in the polynomial and spring experiments are synthetic; no real-world validation was attempted.

## Execution results

### 01-ml-foundations

```text
Cell 1 passed. NumPy: 2.3.5
Cell 2 passed. Vectorized predictions: [23. 23. 22.]
Cell 3 passed. Estimated stiffness: 18.046 N/m, offset 0.213 N
Held-out RMSE: 0.109 N
Cell 4 passed. 
Cell 5 passed. Degree  1: train MSE=0.2322; validation MSE=0.2420
Degree  3: train MSE=0.0239; validation MSE=0.0438
Degree 15: train MSE=0.0159; validation MSE=0.7494
Selected degree: 3 test MSE: 0.04180182011342151
Cell 6 passed. Sigmoid(2): 0.8807970779778823 
Softmax: [0.66524096 0.24472847 0.09003057] 
XOR: [0 1 1 0]
Total executed: 6
```

### 02-vision-foundations

```text
Cell 1 passed. NumPy: 2.3.5
Cell 2 passed. 
Cell 3 passed. Equivariance error: 0.0
Cell 4 passed. Normalized batch:
 [[-1.22473569 -1.2247443 ]
 [ 0.          0.        ]
 [ 1.22473569  1.2247443 ]]
Cell 5 passed. Analytic: [-12.  -6.  -2.  -2.] Numerical: [-12.  -6.  -2.  -2.]
Cell 6 passed. InfoNCE: 0.4075234748217174 Collapsed: 1.0986122886681098
Total executed: 6
```

### 03-generative-ai

```text
Cell 1 passed. NumPy: 2.3.5
Cell 2 passed. Fitted mean=0.018; SD=2.043
Cell 3 passed. KL=0.602 nats; sampled mean=1.005; SD=0.697
Cell 4 passed. Empirical mean 0.784 vs 0.791; variance 0.851 vs 0.844
Cell 5 passed. Attention weights:
 [[1.    0.    0.   ]
 [0.456 0.544 0.   ]
 [0.324 0.302 0.374]] 
Output:
 [[1.    0.   ]
 [0.456 1.088]
 [1.071 0.978]]
Total executed: 5
```
