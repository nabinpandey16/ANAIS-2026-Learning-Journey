# Day 3 — Diffusion Geometry

**30 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Session 3: Iolo Jones (University of Oxford & AITHYRA) — *Diffusion geometry: finding and using the structure of data*.

## 1. Geometry of a dataset (slides 3–14)

In the morning sessions, the geometry of an object was important. An image has a grid, a molecule has atoms and bonds, and a graph has nodes and edges. Here the question is different: what is the geometry of the collection of all such objects?

A grayscale image of size 28 × 28 contains 784 pixel values. Each image becomes one point in a 784-dimensional space:

$$
x\in\mathbb{R}^{784}.
$$

A completely random choice of 784 numbers probably does not look like a handwritten digit. Actual images occupy a much smaller part of this space. For example, shifting, tilting or changing the thickness of a handwritten 1 creates different images, but these changes follow some patterns.

The **manifold hypothesis** says that high-dimensional data often lie on or near a much lower-dimensional curved space $M$. Its dimension is called the intrinsic dimension, while the number of coordinates used to store a point is the ambient dimension.

A circle in a plane is a simple example:

$$
x(\theta)=(\cos\theta,\sin\theta).
$$

Two coordinates are stored, but only one angle is needed to describe the point. The circle has intrinsic dimension 1 and ambient dimension 2. Real datasets may have noise, intersections or several separate pieces, so the manifold hypothesis is an approximation, not a rule for every dataset.

Examples from the lecture:

- Cell differentiation: a cell changes from one biological state to another.
- Weather: temperature, pressure, winds and humidity evolve together in patterns.
- Proteins: atoms move, but their bonds and physical interactions restrict the possible shapes.

## 2. Linear and intrinsic interpolation (slides 15–30)

Given two points $x_0$ and $x_1$, linear interpolation is

$$
\gamma(s)=(1-s)x_0+sx_1,\qquad 0\leq s\leq1.
$$

For data on a flat plane this works well. On a curved surface, the straight line can leave the surface.

For example, consider two points on a unit circle, $(1,0)$ and $(0,1)$. Their arithmetic midpoint is $(0.5,0.5)$, whose distance from the centre is $1/\sqrt{2}$, not 1. The midpoint along the circular arc is $(1/\sqrt{2},1/\sqrt{2})$. Both have the same direction from the centre, but only the second is on the circle.

The straight line has length $\sqrt{2}$; the arc has length $\pi/2$. A shorter path in the surrounding space is not always a valid path on the data.

This matters in images. Averaging two images of an object in different positions can give two faint objects rather than a single object moving between the positions. Similarly, averaging two protein conformations may produce unrealistic bond lengths. An intrinsic path tries to stay within the possible states of the data.

A geodesic is a locally shortest path on a manifold with a chosen metric. Not every path that stays on a manifold is a geodesic. The lecture mostly constructs paths by moving towards a target while remaining near the data geometry.

## 3. Calculus in a flat space (slides 32–48)

### Local linear approximation

A curved function looks approximately like a straight line if the region is small enough. For a differentiable function,

$$
f(p+h)\approx f(p)+f'(p)h.
$$

For a scalar function of several variables,

$$
\nabla f(p)=\begin{pmatrix}
\frac{\partial f}{\partial x_1}(p)\\
\vdots\\
\frac{\partial f}{\partial x_n}(p)
\end{pmatrix}.
$$

A small displacement $v$ gives

$$
f(p+v)\approx f(p)+\nabla f(p)^Tv.
$$

The gradient points in the direction of fastest increase. For $f(x,y)=x^2+y^2$, the gradient at $(1,2)$ is $(2,4)$.

### Vector fields and flows

A vector field assigns a vector $X(p)$ to each point. A path following these vectors satisfies

$$
\frac{d\gamma}{d\tau}=X(\gamma(\tau)),\qquad
\gamma(0)=x_0.
$$

This is an ordinary differential equation (ODE). Euler's method approximates it by small steps:

$$
\gamma_{k+1}=\gamma_k+\Delta\tau X(\gamma_k).
$$

A physical example is a particle moving with a known velocity field. A path follows the velocity at its current position, not just the arrow at the starting point.

### Flow towards a target

Take half the squared distance to $x_1$:

$$
f(x)=\frac12\|x-x_1\|^2,\qquad
\nabla f(x)=x-x_1.
$$

The negative gradient points towards the target, giving

$$
\frac{d\gamma}{d\tau}=x_1-\gamma.
$$

Its solution is

$$
\gamma(\tau)=x_1+(x_0-x_1)e^{-\tau}.
$$

The path is a straight line towards the target. It reaches $x_1$ in the limit of large $\tau$. This differs from constant-speed linear interpolation, though both follow the same line.

## 4. Calculus on curved surfaces (slides 49–72)

### Tangent space

A smooth manifold locally looks flat. A small part of a circle looks like a line, and a small part of a sphere looks like a plane.

The tangent space at a point $p$ is written $T_pM$. On a $d$-dimensional manifold it has $d$ dimensions. If $M$ is embedded in $\mathbb{R}^n$, an orthonormal basis of the tangent space can be stored in a matrix:

$$
U_p=[u_1,u_2,\ldots,u_d],\qquad U_p^TU_p=I_d.
$$

The orthogonal projection onto the tangent space is

$$
P_p=U_pU_p^T=\sum_{i=1}^d u_i u_i^T.
$$

Its useful properties are

$$
P_p^T=P_p,\qquad P_p^2=P_p.
$$

For a unit sphere in 3D, the position vector $p$ is also the unit normal. The projection is

$$
P_p=I-pp^T,\qquad \|p\|=1.
$$

At the north pole $(0,0,1)$, this removes the vertical component and keeps the horizontal components. An arrow tangent to the surface cannot point directly out of the sphere.

### Intrinsic gradient

An ordinary gradient in the surrounding space may point away from a manifold. The gradient along the manifold keeps only the tangent component:

$$
\nabla_M f(p)=P_p\nabla f(p).
$$

For a tangent vector $v\in T_pM$,

$$
\nabla f(p)^Tv=(P_p\nabla f(p))^Tv.
$$

Only the projected gradient contributes to the change of the function along the surface.

The lecture used the height of a torus as an example. Height increases vertically in 3D, but the direction of increasing height *along the torus* depends on the location. The same idea occurs for a particle constrained to a curved surface: the allowed motion is tangent to that surface.

### Intrinsic flow

A vector field tangent to $M$ gives an ODE whose continuous solution stays on the surface, provided the field is smooth and the solution exists. For a target $x_1$,

$$
\frac{d\gamma}{d\tau}=P_{\gamma}(x_1-\gamma).
$$

The projection changes as the path moves. A finite Euler step can still move slightly away from a curved surface; a small time step or a suitable projection/retraction can help. Also, projected gradient flow can get stuck at stationary points, so it is not guaranteed to find a globally shortest path.

### Divergence on a manifold

In a flat 3D space, a vector field $X=(X_1,X_2,X_3)$ has divergence

$$
\nabla\cdot X=\frac{\partial X_1}{\partial x_1}+\frac{\partial X_2}{\partial x_2}+\frac{\partial X_3}{\partial x_3}.
$$

Positive divergence means a local spreading-out flow, while negative divergence means a converging flow. On an embedded manifold, only the tangent directions contribute:

$$
\mathrm{div}_M X(p)=\sum_{i=1}^d u_i^T(DX(p))u_i.
$$

Here $DX$ is the derivative of the tangent vector field (using a smooth local extension if needed). This is the trace of its derivative along the tangent space.

The gradient, paths and divergence depend on the geometry through the projection $P_p$. If this matrix is available at each point, much of the local calculus can be done without explicitly writing an equation for the manifold.

## 5. Heat flow and the carré du champ (slides 74–82)

A mathematical surface can have a known tangent space. A dataset usually contains only separated points. Zoom in too much and there may not be enough points to tell which way the surface goes.

The idea from the lecture is to find the local directions using diffusion.

### Brownian motion

In ordinary diffusion, random motion spreads particles from their starting point. For isotropic Brownian motion in $n$ dimensions, with diffusivity $D$,

$$
\mathbb{E}[X_t-X_0]=0,\qquad
\mathrm{Cov}(X_t)=2DtI_n.
$$

The corresponding heat equation is

$$
\frac{\partial u}{\partial t}=D\Delta u.
$$

The lecture uses the convention $D=1$, with generator $\Delta$. Under that convention the covariance is $2tI$.

If the random motion is restricted to a smooth surface, particles spread mainly along the tangent directions at very small times. The shape of the cloud reveals which directions are available.

The covariance of a random vector $X$ is

$$
\mathrm{Cov}(X)=\mathbb E[(X-\mathbb E X)(X-\mathbb E X)^T].
$$

The **carré du champ** (CDC), applied to coordinate functions, is the short-time diffusion covariance:

$$
\Gamma(p)=\lim_{t\to0}\frac{\mathrm{Cov}(X_t\mid X_0=p)}{2t}.
$$

For the heat flow with $D=1$:

- In $\mathbb{R}^n$, $\Gamma(p)=I_n$.
- On a smooth embedded manifold with its induced metric, $\Gamma(p)=P_p$.

This is a useful connection with physics: the covariance of a short random walk tells which directions the state can move.

There is also a scalar version for functions $f$ and $g$. For the Laplace–Beltrami generator $L=\Delta_M$ (ordinary Laplacian in a flat space),

$$
\Gamma(f,g)=\frac12[L(fg)-fLg-gLf].
$$

The product rule for the Laplacian gives

$$
\Gamma(f,g)=\nabla_M f\cdot\nabla_M g.
$$

The coordinate matrix has entries $\Gamma_{ij}=\Gamma(x_i,x_j)$.

## 6. Finding the geometry from data (slides 83–91)

Suppose the dataset contains points $x_1,\ldots,x_N$ in $\mathbb{R}^n$. The Gaussian heat kernel assigns large weights to points near a query $y$:

$$
w_j(y)=\exp\left(-\frac{\|y-x_j\|^2}{4t}\right).
$$

Normalize the weights to get one-step transition probabilities:

$$
p_j(y)=\frac{w_j(y)}{\sum_{k=1}^Nw_k(y)},\qquad
\sum_jp_j(y)=1.
$$

This is a local random walk. At a data point the next point is sampled according to these probabilities. At a new query location, the same formula describes a transition from that location into the dataset.

The lecture estimates the CDC matrix from the displacement of one step:

$$
\widehat\Gamma_t(y)=\frac{1}{2t}\sum_{j=1}^N p_j(y)(x_j-y)(x_j-y)^T.
$$

This is a second moment about the starting point, not exactly a covariance centred at the weighted mean. The difference becomes small to leading order in the smooth, small-time setting. A finite dataset and finite bandwidth give an approximation, not necessarily an exact projection.

Each outer product is positive semidefinite, so $\widehat\Gamma_t$ is also positive semidefinite.

### Eigenvalues and tangent directions

Calculate

$$
\widehat\Gamma_t(y)u_i=\lambda_i u_i.
$$

For points densely sampled from a smooth manifold and a suitable small bandwidth, the largest eigenvalues should correspond to tangent directions. An ideal projection has $d$ eigenvalues equal to 1 and the rest zero. At finite bandwidth the eigenvalues are generally not exactly 0 or 1. Noise, uneven sampling and curvature affect them.

For a circle near $(1,0)$, the large eigenvalue should be in the vertical direction and the small one in the horizontal direction. The data describe the local line, even though the circle equation is not given to the estimator.

Two choices of bandwidth illustrate the problem:

- Very small $t$: almost no neighbours contribute, so the estimate may be unreliable.
- Very large $t$: points from far away contribute, so curved parts or separate branches get mixed together.

The intrinsic gradient and flow can now be approximated using the matrix:

$$
\nabla_M f(y)\approx\widehat\Gamma_t(y)\nabla f(y),
$$

$$
\frac{d\gamma}{d\tau}=\widehat\Gamma_t(\gamma)(x_1-\gamma).
$$

The lecture also illustrated estimating divergence from data using local geometry. Estimating derivatives from sampled points requires enough neighbours and is sensitive to noise. The diffusion version of the flow need not remain exactly on the data manifold.

Diffusion geometry is more general than smooth manifold geometry. On a branching dataset, for example, local random motion at the junction can have different directions from motion on a single branch. A CDC can still be calculated from the chosen transitions even when there is no unique tangent space at the junction.

## 7. Learning the CDC with a neural network (slides 93–102)

For a dataset with many points, repeatedly calculating all distances and outer products is expensive. A neural network can learn a function that takes a point $y$ and returns a matrix $\Gamma_\theta(y)$.

Take a data point $X$, add Gaussian noise of covariance $2tI$ to make $Y$, and use the loss from the lecture:

$$
\mathcal L(\theta)=\mathbb E\left\|
\Gamma_\theta(Y)-\frac{(Y-X)(Y-X)^T}{2t}
\right\|_F^2.
$$

Here $\|A\|_F^2=\sum_{i,j}A_{ij}^2$.

For squared error, the best unrestricted prediction is the conditional mean:

$$
\Gamma^*(y)=\mathbb E\left[\left.
\frac{(y-X)(y-X)^T}{2t}
\right|Y=y\right].
$$

For a fixed noise scale and a uniform empirical distribution over the training points, the probability of each original point conditional on $Y=y$ is proportional to the Gaussian heat kernel. The expression therefore matches the local second moment of the kernel method. This is why the network can learn local geometry from noisy examples.

A matrix prediction can be constrained to be positive semidefinite, for example by predicting a matrix $A_\theta$ and using $A_\theta A_\theta^T$. This is one possible design, not a description of every architecture in the lecture.

The top eigenvectors of the learned matrix indicate directions in which the input can change while staying near the learned data. The lecture showed changes to handwritten digits and also letters outside the training distribution. Outside the training distribution these directions may be unreliable.

The learned flow towards a target is

$$
\frac{d\gamma}{d\tau}=\Gamma_\theta(\gamma)(x_1-\gamma).
$$

The lecture compared linear and intrinsic paths between images and during protein opening, with simulation as a comparison for the protein. The intrinsic path can stay closer to the data geometry. A valid-looking path is not necessarily a physically timed molecular trajectory; force, energy and kinetic constraints are separate checks.

## 8. Geometry for world models (slides 103–117)

A world model predicts what happens next in an environment. If the agent observes an image $x_k$ and takes action $a_k$,

$$
\hat x_{k+1}=F_\theta(x_k,a_k).
$$

A model can also learn a compact state $z_k=E(x_k)$ and predict its evolution.

For planning, the goal is to choose a sequence of actions that takes the current state to a desired state. A distance based on image differences may not measure how difficult the journey is.

Imagine a person on one side of a wall. A goal directly across the wall may be 2 m away in straight-line distance but much farther by walking around the wall. A more distant-looking goal down the same corridor may actually be closer to reach.

A useful learned representation should capture the geometry of reachable states. For example, a shortest-path distance can be written

$$
d_{\mathrm{path}}(s,g)=\min_{a_0,\ldots,a_{T-1}}\sum_{k=0}^{T-1}c(s_k,a_k),
$$

where the actions lead from $s$ to $g$ and $c$ is the step cost. This is an illustration of travel distance for a simple environment. Real systems may have irreversible actions, so travel cost can even be asymmetric.

An isometric representation aims to preserve the relevant distances (with the appropriate distance in the representation). This does not mean that every maze can be embedded in low-dimensional Euclidean space with all distances preserved exactly.

The lecture introduced IsoWM (isometric world models) and compared it with other models on navigation (Two-Room, PointMaze, Reacher) and object manipulation (Push-T, Cube, Scene). The learned space represented how far an agent had to travel along corridors, rather than just its pixel similarity to the goal. The slide showed better scores for IsoWM on most listed tasks, with an exception on Reacher. Those are lecture-reported comparisons, not experiments reproduced here.

## 9. Research connections

### Atmospheric states

A weather snapshot can be represented by a vector of variables. For example, a small grid of temperature (K), specific humidity (kg/kg) and wind components (m/s) can be flattened into one standardized feature vector. A collection of snapshots may have lower-dimensional structure because circulation, topography and seasonal cycles affect many grid points together.

Local CDC eigenvectors could show directions of variation in similar weather states. A comparison with PCA would help distinguish local changes from global linear modes. The bandwidth, input scaling and sampling density matter. For ERA5 data, use a chronological held-out period, separate seasons if appropriate, and fit scaling only on the training period. Compare the reconstruction of specific humidity, winds or PWV against an appropriate baseline in physical units.

This is diffusion in **data space**, not a model of physical moisture transport. Local covariance does not identify wind-driven advection, moisture flux convergence or causal atmospheric dynamics. Those require physical variables, appropriate spatial coordinates and conservation equations.

### Drought world model

For agricultural drought in Palpa, possible state variables include soil moisture, rainfall, evapotranspiration and temperature. The reachable states should be consistent with soil-water balance. Two states with similar soil moisture may evolve differently under different rainfall or atmospheric demand.

A learned representation could be tested against persistence and a water-balance baseline on later, unseen periods. Interpolating between states is not the same as predicting the next observation. Time-dependent forcing and physical constraints are important.

## Python examples

The companion notebook uses artificial data and ordinary NumPy calculations:

- Straight interpolation gives a midpoint radius of 0.707; the known circular arc has radius 1.
- Brownian covariance in a plane and along a line.
- The circle CDC has eigenvalues 0.003 and 0.998 at bandwidth 0.002. The sampled-geometry flow has maximum radial error 0.0047, compared with 0.293 for the straight line.
- The branching point has two comparable CDC eigenvalues, 0.508 and 0.508; on a single branch they are approximately 0 and 1.
- A Monte Carlo check of the conditional-mean target used by a neural CDC.
- A grid navigation example: a goal 2 units away requires 16 travel steps, while a goal 5 units away needs only 5 steps.

No real weather, molecular measurements or trained world models are used.

## References

1. Iolo Jones, *Diffusion geometry: finding and using the structure of data*, ANAIS 2026, 30 December 2026, slides 1–118.
2. Belkin and Niyogi (2003), *Laplacian Eigenmaps for Dimensionality Reduction and Data Representation*.
3. Coifman and Lafon (2006), *Diffusion Maps*.
4. Bakry, Gentil and Ledoux, *Analysis and Geometry of Markov Diffusion Operators* (cited as 2013 in the lecture).
5. Jones (2024), *Diffusion Geometry* and *Manifold Diffusion Geometry: Curvature, Tangent Spaces, and Dimension*, as cited in the lecture.
6. Jones and Lanners (2026), *Computing Diffusion Geometry*, as cited in the lecture.
7. Bamberger, Gosztolai, Vandergheynst, Bronstein and Jones (2026), *Riemannian Metric Matching for Scalable Geometric Modeling of Distributions*, as cited in the lecture.
8. Lecha, Bronstein and Jones; Lecha, Li, Bronstein and Jones, work on intrinsic geometry matching and isometric world models (listed as 2027 in the lecture's references).
