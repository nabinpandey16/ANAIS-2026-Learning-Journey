# Day 2 — Tensor Computing for Machine Learning

**29 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Lecture by Prof. Yipeng Liu (UESTC).

Tensor computing with examples from physics and atmospheric science. Python examples use synthetic data, not actual observations.

## 1. What is a tensor?

In machine learning, a tensor is basically an array with different dimensions.

| Order | Example from physics |
| --- | --- |
| 0 (scalar) | Temperature at a point |
| 1 (vector) | Velocity $\vec v=(v_x,v_y,v_z)$ |
| 2 (matrix) | Temperature at different grid points |
| 3 | Temperature at different grid points and times |
| 4 | Humidity at different times, pressure levels and grid points |

In physics, a tensor also has a particular transformation rule under a change of coordinates. The lecture mainly uses the word tensor for multidimensional arrays.

ERA5 specific humidity is a function of four variables:

$$
q=q(t,p,\phi,\lambda)
$$

where $t$ is time, $p$ is pressure, $\phi$ is latitude and $\lambda$ is longitude.

An example with 48 hours, 8 pressure levels, 10 latitudes and 12 longitudes:

```python
import numpy as np

q = np.zeros((48, 8, 10, 12))
print(q.shape)
```

This is just a toy array to show the shape. Real ERA5 humidity is not zero everywhere.

## 2. Modes, fibers and slices

- **Mode:** one dimension of a tensor, e.g. time.
- **Fiber:** change one index and fix the others.
- **Slice:** change two indices and fix the others.

Using the same humidity array:

```python
q[:, 0, 3, 4]  # Humidity vs time at one point
q[0, :, 3, 4]  # Vertical humidity profile
q[0, 0, :, :]  # Humidity map
```

### Unfolding

Unfolding rearranges a tensor into a matrix. Unfold the humidity array along time:

```python
X = q.reshape(48, -1)
print(X.shape)  # (48, 960)
```

The number of elements stays the same. The matrix can now be used for methods such as PCA.

## 3. Some tensor operations

Let $a_i$ and $b_i$ be two vectors.

**Inner product:** multiply the corresponding elements and sum them.

$$
a\cdot b=\sum_i a_i b_i
$$

**Outer product:** multiply every element of one vector by every element of the other.

$$
C_{ij}=a_i b_j
$$

```python
a = np.array([1, 2])
b = np.array([3, 4])
print(a @ b)           # 11
print(np.outer(a, b))  # [[3, 4], [6, 8]]
```

**Contraction:** sum over common indices, like matrix multiplication.

$$
C_{il}=\sum_{j,k} A_{ijk}B_{jkl}
$$

In NumPy:

```python
A = np.ones((2, 3, 4))
B = np.ones((3, 4, 2))
C = np.einsum("ijk,jkl->il", A, B)
print(C.shape)  # (2, 2)
```

Here A and B would be arrays with compatible dimensions.

**Physics example — PWV**

Precipitable water vapor can be calculated from specific humidity. Under hydrostatic balance:

$$
PWV=\frac{1}{g}\int_{p_{top}}^{p_s}q\,dp
$$

Here $q$ is in kg/kg, pressure is in Pa, and $g$ is gravitational acceleration. The result is in kg/m², which is numerically equal to mm of liquid water.

Integration removes the pressure dimension, leaving PWV at every location and time. In the Himalayas, actual surface pressure matters because some pressure levels may be below the terrain.

## 4. Tensorization and centering

A long climate time series can be arranged as (year, month, latitude, longitude). This makes seasonal patterns easier to study.

Centering means subtracting the mean:

$$
X'=X-\bar X
$$

For temperature anomalies, subtract the climatological mean of the same month, not the mean of all seasons. For a prediction model, calculate that mean from the training period only.

## 5. Why tensor decomposition?

ERA5 files can be large. Nearby points and pressure levels may contain similar values. Low-rank decomposition represents the data using fewer numbers while trying to keep important information.

### SVD (Singular Value Decomposition)

For a matrix:

$$
X=U\Sigma V^T
$$

- $U$ and $V$ contain singular vectors.
- $\Sigma$ contains singular values.

Keeping only the first $r$ singular values gives a rank-$r$ approximation:

$$
X\approx U_r\Sigma_r V_r^T
$$

```python
X = np.array([[1., 2., 3.], [2., 4., 6.]])
U, s, Vt = np.linalg.svd(X, full_matrices=False)
r = 1
X_hat = (U[:, :r] * s[:r]) @ Vt[:r, :]
```

The relative error is

$$
e=\frac{\Vert X-\hat X\Vert _F}{\Vert X\Vert _F}
$$

A lower error means the reconstructed values are closer to the original values.

### Tucker decomposition

Tucker is a way to do something similar for a tensor instead of a matrix.

$$
\mathcal X\approx\mathcal G\times_1 U_1\times_2 U_2\cdots\times_N U_N
$$

$\mathcal G$ is a small core tensor. Each $U_i$ is a matrix for one dimension, and $\times_i$ means multiplication along that dimension.

For ERA5 humidity, four factor matrices represent time, pressure, latitude and longitude.

A tensor of shape $(48,8,10,12)$ has 46,080 entries. With Tucker ranks $(3,3,3,3)$:

$$
3^4+3(48+8+10+12)=315
$$

Only 315 entries are needed for that representation — about 146 times fewer numbers! This is a theoretical ratio, not the actual file compression ratio. Accuracy still matters.

**HOSVD:** unfold the tensor one mode at a time, use SVD on each matrix and construct the small core. **HOOI:** update the factors repeatedly to improve the approximation. HOSVD is not always the best approximation for a given rank.

### CP (Canonical Polyadic) decomposition

CP decomposition expresses a tensor as the sum of simple rank-one tensors.

$$
\mathcal X\approx\sum_{r=1}^{R}a_r\circ b_r\circ c_r
$$

For humidity it becomes

$$
q(t,p,\phi,\lambda)\approx\sum_{r=1}^R a_r(t)b_r(p)c_r(\phi)d_r(\lambda)
$$

Each component is a product of four simpler functions. Increasing $R$ allows more complicated patterns. A component is not automatically a physical process.

### Block term decomposition

This combines CP and Tucker. The tensor is represented as a sum of small Tucker blocks instead of rank-one tensors.

| Method | Basic idea |
| --- | --- |
| SVD | Decompose a matrix |
| Tucker | One core and separate matrices |
| CP | Add rank-one tensors |
| Block term | Add Tucker-like blocks |

## 6. Tensor networks

A tensor network is a collection of small tensors connected by common indices. The connections show which indices are summed over.

- Tensor train: tensors are connected in a line.
- Tensor ring: the first and last tensors are also connected.
- Tree tensor network: a branching structure.

For a tensor train:

$$
X(i_1,\ldots,i_N)=G_1(i_1)G_2(i_2)\cdots G_N(i_N)
$$

The inner dimensions of the cores are called bond dimensions.

**Connection with quantum mechanics**

For $N$ qubits, a general state has $2^N$ complex amplitudes. For just 30 qubits, that is over one billion amplitudes.

A Matrix Product State (MPS) represents those amplitudes with smaller connected tensors. It can be efficient for some states with limited entanglement, but not for all quantum states.

The lecture also covered the t-product and t-SVD for third-order tensors. The t-product uses circular convolution along the third dimension. A Fourier transform allows the computation to be done with matrix products on transformed slices.

## 7. Tensor completion

**Missing PM2.5 data in Kathmandu Valley:** Monitoring stations may have gaps when an instrument is unavailable.

Arrange the data as (station, day, hour). Repeating patterns may help estimate missing entries.

If $\Omega$ is the set of available measurements, the basic idea is to minimize

$$
\Vert P_\Omega(\hat X-X)\Vert _F^2
$$

within a low-rank model. $P_\Omega$ selects only the known entries.

The notebook hides some synthetic measurements and reconstructs them, using the average for each station and hour as a baseline.

Missing values are not zeros. Estimated PM2.5 is not measured PM2.5. Real data tests should include both random gaps and long station outages.

## 8. PCA and robust PCA

PCA finds directions with the largest variance. SVD on centered data gives the principal components.

Robust PCA has a different idea: separate the data into a low-rank part and a sparse part.

$$
X=L+E
$$

$L$ is the repeating or low-rank structure; $E$ contains sparse deviations. One common optimization is

$$
\min_{L,E}\Vert L\Vert _*+\lambda\Vert E\Vert _1,\qquad X=L+E.
$$

The nuclear norm encourages low rank, and the L1 norm encourages sparse values. The tensor version depends on the chosen definition of tensor rank.

For forest fires and PM2.5, this could help find unusual pollution events compared with recurring patterns. Other emission sources or weather may also cause high PM2.5. An anomaly alone cannot prove that a forest fire caused it.

## 9. Clustering

Clustering means placing similar observations into groups without already knowing their labels.

In subspace clustering, different groups may have different low-dimensional structures. A simple self-representation model is

$$
X=XZ+E
$$

where $Z$ describes relationships between the samples and its diagonal is zero to avoid each sample representing itself.

Days could be grouped using humidity, winds and rainfall. Compare the groups with known atmospheric conditions to check whether they make physical sense.

## 10. Tensor regression and classification

A normal linear regression model looks like

$$
\hat y=b+\sum_i w_ix_i
$$

For a tensor input the idea is the same:

$$
\hat y=b+\langle\mathcal W,\mathcal X\rangle
$$

Here $\mathcal W$ is a coefficient tensor of the same shape as $\mathcal X$. A low-rank assumption on the coefficients reduces the number of parameters.

For rainfall prediction using past humidity and winds, compare the tensor model with a simpler model on later, unseen dates.

For binary classification, the output is a probability:

$$
s=b+\langle\mathcal W,\mathcal X\rangle,\qquad P(y=1)=\frac{1}{1+e^{-s}}
$$

For drought classification, $y=1$ could mean drought and $y=0$ non-drought. A scientific definition of drought is needed before assigning labels.

## 11. Tensors in deep learning

Neural networks use tensors for both the data and the weights. For atmospheric data, a batch could have the dimensions (batch, time, variable, latitude, longitude).

Tensor decomposition can reduce the number of weights. Whether this actually makes the model faster or better is something to test.

## 12. Soil-water balance and drought

The soil-water balance can provide a physical constraint:

$$
S_{t+1}=S_t+\Delta t(P-ET-R-D)
$$

Here $S$ is soil-water storage (mm), and $P,ET,R,D$ are precipitation, evapotranspiration, runoff and drainage rates (mm/day if time is in days).

Tensors can store environmental data, while the water balance can constrain how soil moisture changes with time. This is a possible project idea, not a world model on its own.

## Python practice

The [companion notebook](../notebooks/01-tensor-computing.ipynb) includes small examples of tensor operations, humidity integration, Tucker decomposition, missing PM2.5, PCA and quantum states. All data are synthetic or analytical.

Questions to check with real data:

- Does compression change the calculated PWV and moisture flux convergence?
- Can tensor completion work during long station outages?
- Do the dominant atmospheric components have a physical explanation?

## Lecture reference

Liu, Y. (29 December 2026). *Tensor Computing for Machine Learning*. Seventh Annual Nepal AI School, Bhaktapur, Nepal, 125 slides. Topics: operations (3–15), preparation (16–20), decomposition (21–40), networks (41–59), completion (60–68), PCA (69–80), clustering (81–86), regression (87–105), classification (106–116), deep learning (117–125).
