# Day 3 — Geometric Deep Learning

**30 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Sessions 1 and 2: Michael Bronstein (Oxford & AITHYRA) — *Geometric Deep Learning* [1].

## Session 1 — Symmetry, sets and graph neural networks

### 1. Why geometric deep learning? (slides 6–37)

Early neural networks started with the perceptron. It takes input values, multiplies them by weights, adds a bias and applies an activation function.

$$
y=\sigma(w^Tx+b)
$$

An MLP (multi-layer perceptron) has several layers. Under suitable conditions, it can approximate a continuous function on a closed and bounded domain as closely as required. Finding the right weights from limited data is a different problem.

Consider a function on a $d$-dimensional cube. With 10 points along each direction, the total number of points is

$$
N=10^d
$$

For $d=2$, the grid has 100 points. For $d=10$, it has ten billion points! More generally, a grid spacing $\epsilon$ gives a sample count of order $\epsilon^{-d}$. This is one example of the **curse of dimensionality**.

There are two kinds of error in learning:

- Approximation error: the chosen model cannot represent the desired function exactly.
- Estimation error: the model can represent it, but the training data are not enough to find it.

A smooth function can still be hard to learn in many dimensions. A Lipschitz bound controls how quickly the function can change. It helps, but there can still be many possible functions. Too strong an assumption about smoothness may also rule out the function of interest.

Geometric deep learning uses symmetry and locality to reduce the number of possible functions the network has to consider.

The lecture started with the history of AI, from the Dartmouth conference (1956) and Rosenblatt's perceptron to modern deep learning. The main idea is to design the network around the structure of its data, not just make it bigger.

### 2. Symmetry and transformation groups (slides 14–26, 38–58)

Felix Klein's Erlangen programme (1872) describes geometry using a space and the transformations that preserve its structure. For Euclidean geometry these include translations, rotations and reflections. A triangle can move or rotate without changing its side lengths.

A group $G$ is a set of transformations with composition as an operation. It has closure, associativity, an identity and an inverse for every element.

Some examples:

| Group | Transformation |
| --- | --- |
| $T(2)$ | Translations in a plane |
| $SO(2)$ | Rotations in a plane |
| $SO(3)$ | Proper rotations in three dimensions |
| $O(3)$ | Rotations and reflections in 3D |
| $SE(3)$ | Proper rotations and translations in 3D |
| $S_n$ | Permutations of $n$ objects |

For a 2D vector, a rotation by an angle $\theta$ can be written as

$$
R(\theta)=\begin{pmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{pmatrix}
$$

$$
R^TR=I,\qquad \det R=1
$$

The vector components change, but its length remains the same.

This connects directly with symmetry in physics. A coordinate rotation does not change the length of an object. Noether's theorem connects continuous symmetries of the action with conserved quantities, for example time translation with energy and spatial translation with momentum. The symmetry of an ML model is not itself a conservation law; it is a constraint on how predictions transform.

External symmetry acts on physical space or spacetime. Internal symmetry acts on other degrees of freedom, such as internal states. Which group is appropriate depends on the problem.

#### Group action and representation

A signal $x$ may be defined on a domain $\Omega$, such as an image grid, a set of points or a graph. A transformation $g\in G$ acts on that signal through a representation $\rho(g)$.

$$
\rho(g_1g_2)=\rho(g_1)\rho(g_2)
$$

For example, $\rho(g)$ may be a rotation matrix or a permutation matrix.

#### Invariance

A function is invariant if its output stays the same after transforming its input.

$$
f(\rho(g)x)=f(x)
$$

Example: the mass of a molecule does not depend on the order in which its atoms are listed. A scalar prediction such as potential energy should remain unchanged if an isolated molecule is rotated.

#### Equivariance

A function is equivariant if transforming the input produces the corresponding transformation of the output.

$$
F(\rho_{\mathrm{in}}(g)x)=\rho_{\mathrm{out}}(g)F(x)
$$

Example: rotating a molecule should rotate its predicted force vectors by the same amount. The energy stays the same, but forces should not stay fixed in the old directions.

A simple case from mechanics is Hooke's law:

$$
F(r)=-kr
$$

$$
F(Rr)=-kRr=RF(r)
$$

The force is rotation-equivariant and the spring potential $U(r)=kr^Tr/2$ is rotation-invariant.

Invariance is a special case of equivariance: the output transformation does nothing. An equivariant feature extractor can be followed by an invariant readout, such as sum pooling.

#### Orbits and canonicalization

The orbit of $x$ contains all the transformed versions of $x$:

$$
\mathcal{O}(x)=\{\rho(g)x:g\in G\}
$$

An invariant function is constant on each orbit. One approach is to choose a standard representative from each orbit (canonicalization), then use an ordinary model. For example, rotating an image back to an upright position before classification. This connects with yesterday's crooked-scanner lab. Canonicalization can fail if there is no unique direction. For example, a perfect circle has no obvious upright position.

Equivariance builds the transformation rule into the model itself. Data augmentation can help learn this behaviour, but does not guarantee exact equivariance outside the training examples.

### 3. From MLPs to CNNs and geometric models (slides 59–112)

Early work on local visual fields and shared filters led to convolutional neural networks. AlexNet's ImageNet result in 2012 combined a large labelled dataset, GPU computation and a CNN. The lecture also discussed scaling, the importance of data and the 2018 Turing Award associated with deep learning.

A fully connected layer on $n$ scalar inputs and $n$ outputs has $n^2$ weights. A circular convolution has $n$ possible kernel weights; if the kernel is restricted to a fixed small neighbourhood, the number does not grow with $n$.

The two main ideas of a CNN are:

- Locality: nearby pixels usually contain related information.
- Weight sharing: the same filter is used in different parts of the image.

For a 1D signal of length 100, a dense layer with 100 outputs needs 10,000 weights. A local convolution with a three-point filter needs only 3 (excluding biases).

A shift of the image shifts the convolution output, provided the boundary conditions and stride allow it. This is translation equivariance, not necessarily invariance of the whole network. Pooling or global readout can help make a classification output invariant.

Software 1.0 uses explicitly written rules. In Software 2.0, the desired behaviour is learned from examples. Both the data and the architecture matter.

#### Hardware lottery and scaling

A method can become popular because it runs well on available computers, not only because of its mathematics. Dense matrix multiplication uses GPUs well. Irregular graph aggregation may spend more time moving data.

Arithmetic intensity is the number of floating-point operations per byte moved:

$$
I=\frac{\mathrm{FLOPs}}{\mathrm{bytes}}
$$

If peak compute rate is $P$ and memory bandwidth is $B$, the roofline model gives an approximate upper bound:

$$
P_{\mathrm{effective}}\leq\min(P,BI)
$$

A lower estimate of runtime is

$$
t\gtrsim\max\left(\frac{\mathrm{FLOPs}}{P},
\frac{\mathrm{bytes}}{B}\right)
$$

This is only an estimate; actual runtime also depends on overheads and waiting for earlier operations. LSTMs have sequential dependencies between tokens. Transformers use larger matrix operations that can be processed in parallel during training, even though dense attention has quadratic cost. More FLOPs do not always mean more runtime.

The lecture connected this to Sutton's *Bitter Lesson*: methods that benefit from increasing computation can outperform more manually designed systems. A useful network should respect the data structure and also run efficiently on the available hardware.

#### Geometric deep learning blueprint

| Domain | Main transformation | Example model |
| --- | --- | --- |
| Grid | Translation | CNN |
| Set | Permutation | DeepSets |
| Graph | Node permutation | GNN |
| Mesh or surface | Local geometric transformations | Geometric CNN |
| Molecule with coordinates | Node permutation and spatial rotation | Geometric GNN |

Ordinary CNNs work on flat grids. A curved surface is different. Two points may be close in 3D space but far apart along the surface. An intrinsic convolution uses the geometry along that surface. Protein surface methods such as MaSIF use surface shape and chemical features to study interactions [1].

AlphaFold2 was discussed as an example of using geometric information in structural biology. Its invariant point attention uses local frames for protein structure prediction. The 2024 Nobel Prize in Chemistry was used in the lecture to illustrate progress in protein structure prediction and design. The details of equivariant geometric graphs are covered in Session 2.

### 4. Sets and DeepSets (slides 113–124)

A set has no fixed order. A point cloud is an example: changing the order of the points in an array should not change the object.

For $n$ points with $d$ features, write $X\in\mathbb{R}^{n\times d}$. A permutation matrix $P$ has exactly one 1 in each row and column.

$$
P^TP=PP^T=I
$$

There are $n!$ possible permutations.

For a set-level prediction,

$$
f(PX)=f(X)
$$

For a feature vector at each point,

$$
F(PX)=PF(X)
$$

#### Linear permutation-equivariant layers

For a linear map $Mx$ to be equivariant to every permutation, it must satisfy

$$
MP=PM
$$

or equivalently $PMP^T=M$. Since all diagonal entries can be permuted into one another, they must be equal. The same applies to off-diagonal entries.

$$
M=\alpha I+\beta\mathbf{1}\mathbf{1}^T
$$

$$
(Mx)_i=\alpha x_i+\beta\sum_j x_j
$$

Only two parameters are needed for scalar inputs, instead of $n^2$. For multiple channels,

$$
F(X)=XW_1+\mathbf{1}\mathbf{1}^TXW_2
$$

Each point combines its own features with the sum of features of all points.

#### DeepSets

A common invariant network applies the same function to each element, sums the outputs, and then applies another function [3].

$$
f(X)=\phi\left(\sum_{i=1}^{n}\psi(x_i)\right)
$$

$\psi$ encodes each point and $\phi$ maps the pooled features to the answer. The sum does not depend on the order of the inputs. Point-wise operations are equivariant; the sum makes the output invariant.

Example: for the set $X=\{2,3,5\}$, choosing $\psi(x)=(x,x^2)$ gives pooled features $(10,38)$. Reordering the values gives the same result.

Sum, mean and max can all be permutation-invariant. They keep different information: mean does not preserve the number of copies of identical elements, while sum can preserve it. Under suitable assumptions, DeepSets can represent a wide range of invariant functions. But too few pooled features may lose useful information.

These operations also work well with batched matrix multiplication, without irregular graph memory access.

### 5. Graph representation (slides 125–140)

A graph $G=(V,E)$ has nodes $V$ and edges $E$. Examples are atoms connected by chemical bonds, weather stations connected by proximity and people connected in a social network.

The adjacency matrix is

$$
A_{ij}=\begin{cases}
1 & \text{if nodes }i,j\text{ are connected}\\
0 & \text{otherwise}
\end{cases}
$$

Weighted graphs can use values other than 0 and 1. For an undirected graph, $A=A^T$. A matrix $X$ contains the node features.

When the node labels are shuffled,

$$
X'=PX,\qquad A'=PAP^T
$$

Both the features and adjacency matrix must be reordered consistently.

A graph prediction, such as molecular solubility, is invariant:

$$
f(PX,PAP^T)=f(X,A)
$$

A node prediction, such as whether an account is spam, is equivariant:

$$
F(PX,PAP^T)=PF(X,A)
$$

Node classification, graph classification and link prediction are different tasks. Global pooling is useful for a graph-level prediction.

### 6. Graph neural networks and message passing (slides 141–156)

Each node receives information from its neighbours. The order of its neighbours is arbitrary, so the aggregation function should be permutation-invariant.

$$
m_i=\sum_{j\in\mathcal{N}(i)}\psi(h_i,h_j,e_{ij})
$$

$$
h_i'=\phi(h_i,m_i)
$$

$h_i$ is a node feature vector, $e_{ij}$ is an edge feature and $\mathcal{N}(i)$ is the neighbourhood of node $i$. The functions $\psi$ and $\phi$ are shared across nodes. After one layer, a node has information from its immediate neighbours. After two layers, it can also receive information from neighbours of neighbours. For example, on a chain A–B–C, information from C can reach A in two steps.

#### Graph convolutional network (GCN)

A simple convolutional GNN uses a weighted sum of the neighbour features and a trainable channel-mixing matrix $W$:

$$
H'=\sigma(\hat AHW)
$$

A common normalized adjacency from Kipf and Welling [4] is

$$
\tilde A=A+I,\qquad
\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}
$$

$\tilde D$ is the degree matrix of $\tilde A$. Self-loops let each node use its own features. Normalization prevents high-degree nodes from automatically having very large sums.

#### Graph attention network (GAT)

Different neighbours may have different importance. Attention learns their weights:

$$
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal{N}(i)}\exp(e_{ik})}
$$

$$
h_i'=\sigma\left(\sum_{j\in\mathcal{N}(i)}\alpha_{ij}Wh_j\right)
$$

Here $e_{ij}$ is an attention score, not necessarily a given physical edge value. A self-loop can be included in $\mathcal{N}(i)$.

#### Message-passing neural network (MPNN)

In a general MPNN, the message can depend on the sender, receiver and edge, such as the type of bond or distance. GCNs and GATs can be viewed as special cases of message passing. A simple sum is more informative than a mean in some cases; the choice of aggregation affects which graphs can be distinguished.

For missing air pollution data, a graph could connect monitoring stations using distance or a physical transport relation. The node features could include PM2.5 concentration ($\mu\mathrm{g/m^3}$), wind and humidity. The graph and any scaling must be constructed without using held-out measurements. A simple distance-weighted estimate is a useful baseline.

## Session 2 — Expressive power, geometric graphs, diffusion and Fourier methods

### 7. Graph isomorphism and Weisfeiler–Lehman test (slides 157–186)

Two graphs are isomorphic if they have the same connections after relabelling the nodes. If $P$ is the corresponding permutation matrix,

$$
A'=PAP^T
$$

For graphs with node features, the features must also match under the same relabelling. An automorphism is an isomorphism from a graph to itself.

A graph-level model should give the same prediction for isomorphic graphs. But the reverse is not guaranteed: a model may give the same prediction for two graphs that are different.

Expressive power is about what patterns a model can tell apart. On suitable finite graph domains, a model that can tell non-isomorphic graphs apart has a key property needed to approximate arbitrary invariant graph functions.

#### 1-WL (colour refinement)

This test was motivated partly by molecular structure comparison in chemistry. The procedure is:

1. Give each node an initial colour (for unlabelled graphs, the same colour).
2. For each node, record its own colour and the multiset of its neighbours' colours.
3. Assign a new colour to each distinct combination.
4. Repeat until the partition stabilizes.

$$
c_i^{(t+1)}=\mathrm{hash}\left(c_i^{(t)},
\{\!\{c_j^{(t)}:j\in\mathcal{N}(i)\}\!\}\right)
$$

When comparing two graphs, use the same colour mapping in both. If their colour histograms differ at any iteration, the graphs are not isomorphic. If the histograms are identical, they might be isomorphic, but the test cannot prove it.

Example: a six-node cycle $C_6$ and two separate triangles both have six nodes with degree 2. With identical starting features, every node sees two neighbours of the same colour. Even after repeating the update, every node still sees the same pattern. 1-WL cannot distinguish the graphs even though one is connected and the other is not.

Ordinary message-passing GNNs with the usual permutation-invariant aggregation have expressive power bounded by 1-WL under standard assumptions. With sufficiently expressive injective updates and aggregation they can match its discriminatory power [7].

Higher-order tests (the $k$-WL hierarchy) consider tuples of nodes and can distinguish more patterns, at higher computational cost. Other approaches add positional features, higher-order structures (subgraphs, cells), geometric features or change the computational graph using rewiring. Rewiring can help messages travel farther but may remove or change useful physical structure if used without care.

### 8. Transformers as graph neural networks (slides 187–197)

Self-attention can be understood as message passing on a complete graph. Each token is a node and can receive information from all the other tokens.

For token feature matrix $X$,

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

$$
Z=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Softmax is applied across each row. Each entry gives an attention weight from one token to another. Multi-head attention uses several sets of weights in parallel. Residual connections, normalization and feed-forward layers update the token features.

Without positional information or a mask, self-attention is permutation-equivariant:

$$
\mathrm{Attention}(PX)=P\mathrm{Attention}(X)
$$

So a bare attention layer cannot distinguish different orders of the same tokens except through a corresponding output rearrangement.

For language, order matters. “A pushes B” and “B pushes A” contain the same tokens but describe different actions. There are two ways to change this symmetry:

- Add positional encodings to the input features.
- Change the graph using a causal mask, so token $i$ cannot attend to future token $j>i$.

For sinusoidal positional encodings,

$$
p_{i,2k}=\sin(i\omega_k),\qquad
p_{i,2k+1}=\cos(i\omega_k)
$$

$$
\omega_k=10000^{-2k/d}
$$

$d$ is the even embedding width. Shifting the position rotates each sine-cosine pair. This is related to the Fourier basis.

Dense attention requires $O(n^2)$ pair interactions for $n$ tokens, but the major operations are dense matrix multiplications. Sparse GNNs can scale with the number of edges instead. FlashAttention reduces memory transfers and avoids storing the full attention matrix explicitly. Full attention still has quadratic arithmetic cost.

### 9. Geometric graphs and physical quantities (slides 198–215)

A geometric graph has coordinates as well as connections and node features. For example, each atom in a molecule has a type, position and possibly velocity or force.

Let $r_i$ be a position vector, $v_i$ a physical vector and $s_i$ a scalar feature. Under a global rotation $R$ and translation $t$,

$$
r_i'=Rr_i+t,\qquad v_i'=Rv_i,\qquad s_i'=s_i
$$

A network should respect both node relabelling (domain symmetry) and the transformations of geometric data (data symmetry).

If rows of $X$ contain coordinates, the same transformation is $X'=XR^T+\mathbf{1}t^T$. Under node relabelling $P$, it becomes $PX'$. Scalar outputs, vector outputs and tensor outputs need different transformation rules.

Reflections are not always a physical symmetry. A chiral molecule and its mirror image can interact differently with another chiral system. A model should use the appropriate symmetry group, not impose all transformations automatically.

### 10. Invariant and equivariant geometric message passing (slides 216–232)

#### Distance-based features — SchNet

The distance between atoms is

$$
d_{ij}=\lVert r_i-r_j\rVert
$$

A rotation or translation does not change $d_{ij}$. SchNet uses distances to form invariant messages together with scalar atom features.

$$
s_i'=s_i+\sum_{j\in\mathcal{N}(i)}\psi(s_j,d_{ij})
$$

The representation of a bond distance is the same regardless of the molecule’s orientation.

#### Angle-based features — DimeNet

Distances alone do not always contain enough local information. Bond angles provide additional geometry:

$$
\cos\theta_{jik}=
\frac{(r_j-r_i)^T(r_k-r_i)}
{\lVert r_j-r_i\rVert\lVert r_k-r_i\rVert}
$$

DimeNet uses distances and angles to describe interactions between three atoms. Angles are invariant under rigid rotations and translations. Unordered collections of local distances and angles can still lose information about which directions belong together.

#### Scalar and vector features — PaiNN

A vector message can retain direction using relative displacement. A simple equivariant example is

$$
m_i=\sum_{j\in\mathcal{N}(i)}a_{ij}(r_j-r_i)
$$

If $a_{ij}$ depends only on invariant quantities, then $m_i'=Rm_i$ after rotation.

PaiNN maintains separate scalar and vector channels. Vector features can be multiplied by invariant scalars and combined by sums. Applying ReLU independently to the coordinates of a vector is generally not rotation-equivariant. A scalar gate depending on invariant quantities is one alternative.

Even when the final output is a scalar, directional information in the intermediate features can be useful. Two molecular shapes may have similar local statistics but different spatial arrangements.

#### Tensor features

Physical quantities do not all transform in the same way:

$$
s'=s,\qquad v'=Rv,\qquad T'=RTR^T
$$

For a rank-two tensor formed from two vectors,

$$
T=v\otimes w,\qquad T_{ij}=v_iw_j
$$

Then

$$
(Rv)\otimes(Rw)=R(v\otimes w)R^T
$$

Examples include a temperature field (scalar), velocity field (vector) and stress or diffusion tensor (rank two). A multidimensional array in Python is not automatically a physical tensor: its transformation rule matters.

Tensor Field Networks use spherical harmonics of relative directions and tensor products to exchange features with prescribed rotation rules. MACE uses products of aggregated messages to represent many-body interactions. For example, squaring a sum includes terms involving pairs of different neighbours, not just individual neighbour terms.

The main idea in these advanced models is to keep the right transformation rule for each feature while allowing atoms to interact.

### 11. GNN layers as diffusion equations (slides 233–257)

A network with residual updates can be viewed as a time-discretized dynamical system.

$$
\frac{dX}{dt}=F_\theta(X,G)
$$

Forward Euler with step size $\tau$ gives

$$
X^{(k+1)}=X^{(k)}+\tau F_\theta(X^{(k)},G)
$$

A new layer is like another time step, but this is an artificial time variable, not necessarily time in seconds.

#### Heat diffusion on a graph

For an undirected graph with symmetric non-negative weights, define the degree matrix and graph Laplacian:

$$
D_{ii}=\sum_j A_{ij},\qquad L=D-A
$$

With equal node heat capacities and diffusion coefficient $\kappa$,

$$
\frac{dx_i}{dt}=\kappa\sum_j A_{ij}(x_j-x_i)
$$

$$
\frac{dx}{dt}=-\kappa Lx
$$

If each edge represents a thermal connection, hotter nodes lose heat and colder nodes gain it. The total of $x$ is conserved since $\mathbf{1}^TL=0$. If heat capacities differ, the conserved physical quantity would instead be the capacity-weighted temperature sum.

The lecture also uses degree-normalized diffusion. For non-isolated nodes,

$$
\frac{dx}{dt}=-\kappa D^{-1}Lx
$$

This relaxes each value towards its neighbour average and conserves a degree-weighted sum for an undirected graph, not usually the unweighted sum.

#### Dirichlet energy and oversmoothing

Using the positive semidefinite Laplacian $L=D-A$,

$$
E(x)=\frac{1}{2}x^TLx
=\frac{1}{2}\sum_{(i,j)\in E}A_{ij}(x_i-x_j)^2
$$

Here each undirected edge is counted once. Large differences between connected nodes give large energy.

$$
\nabla_x E=Lx
$$

$$
\frac{dE}{dt}=\nabla E^T\frac{dx}{dt}
=-\kappa\lVert Lx\rVert^2\leq0
$$

The heat equation is a gradient flow: the energy decreases with time. For a connected graph, the values approach a common constant. This explains oversmoothing in simple GNNs when too much neighbour averaging removes useful differences.

The same idea appears in heat transfer: connected objects tend towards a common temperature when there is no external heating or cooling.

#### Homophily and heterophily

- Homophily: connected nodes are usually similar.
- Heterophily: connected nodes can be different.

A simple smoothing model works well when neighbours should be similar. It can be unsuitable when their differences contain important information.

GRAFF models the evolution as a gradient flow of a learnable energy. In the lecture, a symmetric channel-mixing matrix can create attractive and repulsive behaviour along different eigenvectors. Negative eigenvalues can help avoid oversmoothing with appropriate design, but repulsive processes also need stability control. The time step and the model still affect stability.

#### Non-homogeneous diffusion

Diffusion can remove noise from an image, but it can also blur useful edges. For example, smoothing the boundary of a cell too much can make the cell harder to identify. A diffusivity depending on the gradient can reduce smoothing across important boundaries:

$$
\frac{\partial x}{\partial t}=\nabla\cdot(c\nabla x)
$$

The graph version can use weights that depend on current features:

$$
\frac{dx_i}{dt}=\sum_j a_{ij}(x)(x_j-x_i)
$$

$$
x_i^{(k+1)}=x_i^{(k)}
+\tau\sum_j a_{ij}(x^{(k)})(x_j^{(k)}-x_i^{(k)})
$$

For non-negative weights normalized to sum to 1 and $\tau=1$, the next value is a weighted average of neighbours. This is similar to attention-based message passing. A full GAT also contains learned feature transformations and nonlinearities.

### 12. Grids and convolution from symmetry (slides 258–277)

A periodic one-dimensional grid can be treated as a ring graph. Unlike a general graph, it has a fixed left and right neighbour.

A local linear rule with shared weights is

$$
y_i=ax_{i-1}+bx_i+cx_{i+1}
$$

For example, a filter with weights 0.25, 0.5 and 0.25 gives 5 for three successive values 2, 4 and 10.

The same rule at every position gives a circulant matrix $C$. At the boundaries, indices wrap around.

If $S$ shifts the input by one position,

$$
CS=SC
$$

A linear map equivariant to all circular shifts is a circular convolution. Locality restricts the convolution kernel to a small part of the grid.

On a general graph, there is no obvious left or right neighbour. Neighbour pooling therefore needs to respect permutations. The grid has more structure, allowing separate weights for left and right.

This is why CNNs, DeepSets and GNNs can be derived from related symmetry principles but have different weight-sharing rules.

### 13. Fourier transform from translation symmetry (slides 278–280)

All circulant matrices share the Fourier basis, because they commute with the circular shift. For a signal of length $n$, a complex Fourier mode is

$$
u_k(j)=\frac{1}{\sqrt{n}}e^{2\pi i kj/n}
$$

These modes are eigenvectors of the shift operator. A circulant convolution matrix can be diagonalized in this basis:

$$
C=U\Lambda U^*
$$

$U$ contains the Fourier basis vectors and $U^*$ is the conjugate transpose.

Using the standard DFT convention,

$$
\hat x_k=\sum_{j=0}^{n-1}x_j e^{-2\pi i kj/n}
$$

$$
x_j=\frac{1}{n}\sum_{k=0}^{n-1}\hat x_k e^{2\pi i kj/n}
$$

Circular convolution becomes multiplication in Fourier space:

$$
\widehat{k*x}=\hat k\odot\hat x
$$

The FFT is an efficient algorithm for calculating the DFT, typically with $O(n\log n)$ operations instead of the $O(n^2)$ direct transform. For non-periodic linear convolution, zero padding is needed to avoid wraparound.

A connection with mathematical physics: Fourier modes simplify linear differential equations. For the heat equation on a periodic grid, each Fourier mode decays at a different rate. The graph Laplacian also has an eigenbasis, giving a graph analogue of Fourier modes. For an irregular graph, these modes are not ordinary plane waves.

### 14. Geometry, biological world models and scientific data (slides 281–323)

AlphaFold2 and AlphaFold3 use different approaches to predict molecular structures. AlphaFold2 uses explicit geometric frames and invariant point attention. AlphaFold3 uses a diffusion-based structure prediction approach and the lecture discussed the role of rotation augmentation. Geometry can be included in the architecture, data, loss or training procedure; the choice also depends on hardware.

A protein is not always in a single fixed shape. A biological world model would try to predict how its state changes, for example how its shape changes or how it interacts with other molecules. A compact representation of states and transition data could be useful for prediction, but real biological processes need suitable measurements and validation.

AI can help search for mathematical solutions that a formal proof system can check. The lecture also discussed post-theory science: using large datasets and ML to find patterns that can lead to new hypotheses. A predicted relation still needs experimental or mathematical validation.

The **data lottery** is similar to the hardware lottery: available measurement methods can determine which questions are easiest to study. Good training data, including negative results, can be more limiting than the algorithm.

Cross-link mass spectrometry provides experimental distance restraints that can help narrow the search for protein docking poses. In an experimental loop, a model could suggest measurements, a laboratory could collect them and the model could update its predictions. The scientist still chooses useful questions and checks the evidence.

## Applications in physics and research

### Atmospheric data on a graph

ERA5 data are on a latitude–longitude grid. For a station network or irregular Himalayan valleys, a graph may be more natural than a regular CNN.

- Nodes: weather or air-quality stations, or grid cells.
- Features: PM2.5 ($\mu\mathrm{g/m^3}$), humidity (kg/kg), winds (m/s), pressure or elevation.
- Edges: distance, terrain connectivity or a physically justified transport relation.

For missing PM2.5 observations, a simple graph-based estimate could be compared with temporal interpolation or a station-hour climatology. The test should hide known station hours, including consecutive gaps, and calculate MAE or RMSE only on those hidden observations. A filled value is an estimate, not a new measurement.

Graph diffusion is a useful analogy for exchange between neighbouring cells, but it is not automatically atmospheric transport. Wind creates directional advection, terrain affects flow and mass conservation needs appropriate cell area, volume and boundary conditions. A global rotation of a geographical field is not necessarily a valid symmetry because gravity, terrain and latitude are physically important.

### Force and energy predictions

For an isolated molecular system, a model can predict a scalar energy $U$ from internal geometry. A force derived from the energy is

$$
F_i=-\nabla_{r_i}U
$$

If the energy is invariant under a global rotation and differentiable, the forces are rotation-equivariant. This is a useful connection between symmetry and mechanics.

## Small Python examples

The notebook contains small analytical and synthetic examples based on these lecture topics.

- The DeepSets sum gives the same features, (10, 38), after permuting the three inputs.
- 1-WL distinguishes the cycle from a path, but not from two triangles.
- The artificial spring system has energy 0.384598 J before and after a rigid transformation. Its force transformation error is about $2.22\times10^{-16}$ N.
- Graph heat diffusion keeps the mean temperature at 301.667 K and reduces the Dirichlet energy.
- For a noisy artificial step signal, the RMSE is 0.120 before smoothing, 0.110 with uniform diffusion and 0.056 with feature-dependent diffusion. The adaptive weights also preserve the boundary better in this example.
- Direct periodic convolution and FFT convolution agree to numerical precision.

No real atmospheric observations or molecular simulation data are used.

## References

1. Michael Bronstein, *Geometric Deep Learning*, ANAIS 2026, 30 December 2026, slides 1–323 (morning slots A and B).
2. Bronstein, Bruna, Cohen and Veličković (2021), *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges*.
3. Zaheer et al. (2017), *Deep Sets*.
4. Kipf and Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*.
5. Veličković et al. (2018), *Graph Attention Networks*.
6. Gilmer et al. (2017), *Neural Message Passing for Quantum Chemistry*.
7. Xu et al. (2019), *How Powerful are Graph Neural Networks?*; Morris et al. (2019), *Weisfeiler and Leman Go Neural*.
8. Vaswani et al. (2017), *Attention Is All You Need*.
9. Schütt et al. (2018), SchNet; Gasteiger et al. (2020), DimeNet; Schütt et al. (2021), PaiNN; Thomas et al. (2018), Tensor Field Networks; Batatia et al. (2022), MACE (models cited in the lecture).
10. Di Giovanni, Rowbottom et al. (2022), gradient flow framework (GRAFF); Perona and Malik (1990), anisotropic diffusion (as cited in the lecture).
11. Sutton (2019), *The Bitter Lesson*; Hooker (2020), *The Hardware Lottery*; Williams, Waterman and Patterson (2009), Roofline model (as cited in the lecture).
12. Jumper et al. (2021), AlphaFold2; Abramson et al. (2024), AlphaFold3; Gainza et al. (2020), MaSIF (as cited in the lecture).
