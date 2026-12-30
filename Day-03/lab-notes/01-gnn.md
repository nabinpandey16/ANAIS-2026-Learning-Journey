# Day 3 Lab — Graph Neural Networks

**ANAIS 2026 | 30 December 2026**  
**Nabin Pandey | B.Sc. Physics**

Lab: Francesco Ruscio and Manuel Lecha — GNN Tutorial.

A graph neural network (GNN) learns from data where the connections between objects are important. Think of atoms connected by chemical bonds, papers connected by citations or sensors connected by distance.

The main question: can a GNN tell a ring of six nodes from two separate triangles?

## 1. Sets, graphs and their symmetries

A set is a collection of objects without any particular order. A graph has additional information about how the objects are connected.

$$
G=(V,E)
$$

- $V$: set of nodes.
- $E$: set of edges.
- $\mathcal{N}_i$: neighbours of node $i$.

An undirected edge connects two nodes in both directions. A directed edge has a direction, like a citation or a possible flow from one place to another.

### Isomorphism

Two graphs can look different on paper but still have the same connections. A graph isomorphism is a bijection $\sigma$ between their nodes that preserves adjacency:

$$
i\sim j \iff \sigma(i)\sim\sigma(j)
$$

A bijection means each node has exactly one partner and no node is left out. Moving a node in a drawing is not the same as changing its connections.

### Automorphism

An automorphism is an isomorphism of a graph with itself. A hexagonal ring has six possible rotations and six reflections. So it has 12 automorphisms, although there are $6!=720$ possible permutations of its nodes.

Automorphisms form a group: they have an identity, inverse and closure under composition, and composition is associative. A set of $n$ elements has the symmetric group $S_n$ as its automorphism group.

This is similar to the symmetry of a regular arrangement of atoms in solid state physics. Rotating or reflecting a symmetric structure can leave the arrangement unchanged.

### Graph invariants

An invariant gives the same answer for isomorphic graphs.

$$
G_1\cong G_2 \Rightarrow f(G_1)=f(G_2)
$$

Examples are the number of nodes, edges, connected components and triangles. The number of crossings in a drawing is not a graph invariant because changing the layout can change the crossings.

Different invariant values prove that two graphs are not isomorphic. Equal values do not necessarily prove that they are.

A finer invariant $f$ contains at least as much distinguishing information as $g$:

$$
f(G_1)=f(G_2)\Rightarrow g(G_1)=g(G_2)
$$

For example, a degree histogram gives more information than the number of nodes alone.

## 2. Weisfeiler–Leman (WL) test

Suppose there are six nodes in a ring and six nodes arranged as two separate triangles. Both graphs have six edges and every node has degree 2. Can a method that only checks the immediate neighbours see the difference?

The 1-WL test starts by assigning a common colour to every node. At each step:

1. Keep the current colour of the node.
2. Collect the colours of its neighbours, including repeated colours.
3. Give the same new colour to nodes with the same answer.
4. Repeat, and count how many nodes have each colour.

$$
c_i^{(t+1)}=\phi\left(c_i^{(t)},\;\{\!\{c_j^{(t)}:j\in\mathcal{N}_i\}\!\}\right)
$$

The double braces represent a multiset. Unlike a set, it retains repeated elements. The function $\phi$ gives a new colour to each different combination.

The count of the colours at graph level is called a **readout**. It does not depend on the order of nodes. A group of nodes with the same colour can split in the next round, but cannot merge with another colour group, because the previous colour is part of the new signature. The colour classes eventually stop splitting.

### Exercise 1: implement WL

The signature is the old colour together with the sorted list of neighbouring colours. Both graphs use the same colour dictionary so that equal signatures get equal colour IDs.

WL cannot separate the ring and two triangles at any round: all nodes have two neighbours of the same colour. A ring with an extra edge across opposite nodes and a ring with an extra edge joining nodes two steps apart have the same degree counts, but WL separates them after further rounds.

The lab also shows the molecular graphs of decalin and bicyclopentyl. Their atom-colour counts can remain equal under 1-WL even though the bonding structures differ. WL is useful, but not a complete test of graph isomorphism.

## 3. Representing a graph using matrices

For $n$ nodes with $d$ features per node, the feature matrix has shape

$$
X\in\mathbb{R}^{n\times d}.
$$

The adjacency matrix has shape $n\times n$. In an undirected unweighted graph, $A_{ij}=1$ when nodes $i$ and $j$ are connected and zero otherwise. The matrix is symmetric. The degree is

$$
d_i=\sum_j A_{ij}.
$$

The neighbourhood sum of all node features is simply $AX$.

### Permutation matrix

A permutation matrix $P$ has one 1 in each row and column and zeros elsewhere. Renaming the nodes gives

$$
X'=PX,\qquad A'=PAP^T.
$$

The adjacency matrix needs both row and column permutations. Otherwise the edge information becomes inconsistent with the node ordering.

A graph-level function is **invariant** if

$$
f(PX,PAP^T)=f(X,A).
$$

A node-level function is **equivariant** if

$$
F(PX,PAP^T)=PF(X,A).
$$

For instance, summing all the features is invariant. Neighbour aggregation is equivariant:

$$
(PAP^T)(PX)=PAX
$$

because $P^TP=I$. Cumulative sum over matrix rows generally has neither property. A graph model should not depend on arbitrary node numbering.

## 4. Message passing

A GNN layer updates each node using its own information and the information from its neighbours. An ordinary neural network changes feature vectors; a GNN also lets those vectors exchange information through the graph.

$$
m_{ij}=\psi(h_i,h_j)
$$

$$
h_i'=\phi\left(h_i,\sum_{j\in\mathcal{N}_i}m_{ij}\right)
$$

The same functions are applied to every node. The sum can also be replaced by another order-independent aggregation such as mean or maximum. After one layer a node receives information from its immediate neighbours. After two layers it can receive information from two hops away.

In the convolutional case the message uses graph-dependent weights. In the attentional case the weights also depend on features. General message passing allows the entire message vector to depend on both sender and receiver.

### Exercise 2: sparse propagation

Most large graphs contain far fewer edges than entries in a dense adjacency matrix. PyTorch Geometric (PyG) stores the edges in `edge_index`, an array of shape $2\times m$, where each column gives the sender and receiver. Undirected edges appear in both directions.

The three steps are collect features from the sender, compute the message and sum the messages at each receiver. With features 1, 2 and 3 on a triangle, the sums are 5, 4 and 3. This is the same calculation as $AX$.

### Exercise 3: Graph Isomorphism Network (GIN)

GIN uses the sum of neighbouring features, then adds the node's own features and passes the result through a multilayer perceptron (MLP).

$$
h_i'=\text{MLP}\left((1+\epsilon)h_i+\sum_{j\in\mathcal{N}_i}h_j\right).
$$

The lab sets $\epsilon=0$ and uses a two-layer MLP with a ReLU and 64 hidden units. The sum retains information about the number of neighbours. It may grow when the node degree increases.

### Exercise 4: Graph Convolutional Network (GCN)

GCN first adds self-loops so each node also keeps some of its own information. Then it normalizes the messages using the degrees at both ends.

$$
\tilde A=A+I,\qquad \tilde d_i=\sum_j\tilde A_{ij}
$$

$$
S=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}
$$

$$
H'=SHW
$$

Here $W$ contains trainable weights and $\tilde D$ is the diagonal degree matrix. Each neighbour has weight $1/\sqrt{\tilde d_i\tilde d_j}$. This reduces the effect of very high-degree nodes. On a regular graph, it acts like averaging self and neighbouring features before the linear transformation.

### Exercise 5: Graph Attention Network (GAT)

Not all neighbouring nodes are equally useful. GAT learns how strongly to weight each of them.

$$
z_i=Wh_i
$$

$$
e_{ij}=\text{LeakyReLU}\left(a^T[z_i\Vert z_j]\right)
$$

$$
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal{N}_i\cup\{i\}}\exp(e_{ik})}
$$

$$
h_i'=\sum_{j\in\mathcal{N}_i\cup\{i\}}\alpha_{ij}z_j.
$$

The softmax is calculated separately for every receiving node, not over the whole graph. Its weights are positive and add up to 1. The lab uses a single attention head and LeakyReLU with negative slope 0.2.

| Layer | Neighbour aggregation |
| --- | --- |
| GIN | Sum, followed by MLP |
| GCN | Degree-normalized weighted sum |
| GAT | Feature-dependent weighted sum |

Attention weights are learned from the task. They are not automatically a measure of physical importance or causality.

## 5. What can a GNN predict?

- **Node classification:** topic of a paper or type of atom in a molecular graph.
- **Edge prediction:** whether two objects are likely to have a connection.
- **Graph classification:** whether a molecule has a particular property.

If the nodes are renamed, the node and edge outputs should move with them. Graph outputs require an invariant readout, for example $z_G=\sum_i h_i$.

In **transductive learning**, the model trains and tests on different nodes of the same graph. Their features and connections may be visible but test labels are not used in training. In **inductive learning**, the model is applied to new nodes or unseen graphs.

### Exercise 6: Cora node classification

Cora is a real citation graph used in the lab. It has 2,708 papers and seven topic classes. Each node has word features; edges represent citations. The tutorial loads the PyG Planetoid dataset, normalizes the node features, and uses its standard masks. The training mask contains 140 labelled papers (20 per class), and the test mask contains 1,000 papers.

Most citations connect papers with similar topics. This is called **homophily**. It is one reason why neighbour aggregation can help to classify the papers.

The lab compares two-layer GIN, GCN and GAT networks against a two-layer model without graph connections. The first layer has 64 hidden units and a ReLU, and the second produces seven class scores. It trains with Adam, learning rate 0.01, weight decay 0.0005, for 40 steps.

The whole graph goes through the model, but the loss is calculated only on the training mask.

$$
p_{ic}=\frac{\exp(z_{ic})}{\sum_k\exp(z_{ik})}
$$

$$
\mathcal{L}=-\frac{1}{|T|}\sum_{i\in T}\log p_{i,y_i}
$$

where $T$ is the set of labelled training nodes and $y_i$ is the correct topic. Test accuracy is the fraction of test nodes classified correctly.

The tutorial discusses why GCN and GAT often do well on this task. The result depends on the graph, features, split and random seed. GIN being more expressive in theory does not mean it will give higher accuracy in every task.

The notebook has a small artificial graph with two groups. A GCN and a model without graph connections classify the nodes using the same training labels. These are synthetic results, not results from Cora.

## 6. What a GNN cannot see

With identical initial node features, consider two GNN layers with a sum readout on the ring and the two triangles. Every node has the same number of neighbours with the same features. After each message-passing step, all six nodes still have the same representation in both graphs. The readouts are equal.

Changing weights or adding more ordinary message-passing layers cannot solve this particular problem. Standard message-passing GNNs with permutation-invariant aggregation are at most as expressive as 1-WL under these assumptions. GIN can match 1-WL with suitable injective aggregation and update functions. A mean or attention-weighted average of identical features can lose the count of neighbours.

Giving the nodes their degrees does not help here. They are all degree 2.

### Exercise 7: random-walk positional encoding

A walker randomly chooses one neighbour at every step. For an unweighted graph without isolated nodes,

$$
R=D^{-1}A,\qquad R_{ij}=\frac{A_{ij}}{d_i}.
$$

The rows add up to 1. The entry $(R^k)_{ij}$ gives the probability of starting at $i$ and reaching $j$ after $k$ steps.

The diagonal gives the probability of returning to the starting node. A random-walk positional encoding (RWPE) uses these probabilities as node features:

$$
r_i=\left((R)_{ii},(R^2)_{ii},\ldots,(R^K)_{ii}\right).
$$

Start with the identity matrix, multiply by $R$ one step at a time, then keep the diagonal.

For the ring and two triangles, the two-step return probability is $1/2$ in both cases. The three-step return probability is different.

| Graph | Three-step return probability |
| --- | ---: |
| Ring of six | 0 |
| Two triangles | 1/4 |

In a ring of six, each step switches between even and odd positions, so a return after three steps is impossible. In a triangle there are two paths of length three back to the starting node, each with probability $(1/2)^3$.

Now the GNN has different initial features. The lab trains a small graph classifier (two GIN layers with 16 hidden features, sum readout, binary cross-entropy) on the two graphs for 200 steps. The encoding makes separation possible; constant features do not. This is a demonstration on two graphs, not a generalization test.

Graph Laplacian eigenvectors are another way to give nodes structural information. An eigenvector can have either sign, and a repeated eigenvalue can have more than one choice of basis. RWPE is not a complete graph invariant either.

## 7. Graph diffusion and oversmoothing

The last part of the lab connects GNNs with diffusion. Imagine a few objects connected by conducting links. The difference in temperature drives the heat exchange.

For graph features $x$, the random-walk Laplacian is

$$
L_{rw}=I-R.
$$

The normalized graph heat equation is

$$
\frac{dx}{dt}=-L_{rw}x.
$$

### Exercise 8: one diffusion step

Using an explicit time step $\eta$,

$$
x^{(t+1)}=x^{(t)}+\eta(Rx^{(t)}-x^{(t)}).
$$

For $0\leq\eta\leq1$, each node moves toward the average of its neighbours. Start with one unit of heat on one of the six nodes and zero on the others. In the ring, the heat spreads throughout all six nodes, approaching $1/6$ each. In the disconnected triangles it stays in its starting component, approaching $1/3$ in those three nodes.

Unlike the WL example, the initial node features are not identical here.

For a physical diffusion model with equal heat capacities and symmetric conductances, the unnormalized Laplacian $L=D-A$ conserves the total heat. The random-walk Laplacian conserves a degree-weighted sum on an undirected graph. Both graphs in this example are regular, so their unweighted total is also conserved by the normalized update.

### Oversmoothing

Passing information through neighbours can remove noise. But after many averaging steps, features of nearby nodes become almost identical. This is called oversmoothing. Node classification then becomes difficult.

In the extra Cora exercise, a linear classifier uses features after 0 to 512 rounds of averaging (including self-loops). The notebook shows the loss of variation on an artificial graph.

## 8. Where this may be useful

A graph is useful when the connections carry information, not simply because the data has many columns.

- **Solid state physics:** atoms or lattice sites can be nodes, with edges defined by bonds or neighbouring sites. Symmetry, local environments and vibrations are natural graph concepts.
- **Chemistry:** molecular graph representations for predicting properties, provided that the model can distinguish relevant structures.
- **Atmospheric science:** weather stations can be nodes and edges can be based on spatial proximity. For missing PM2.5 observations, a GNN could use nearby stations and meteorological features. Known PM2.5 values can be hidden to test reconstruction without giving those values to the model. MAE or RMSE against the hidden observations gives the error in concentration. Distance alone does not represent wind or terrain; directed, time-dependent edges may be more appropriate for transport. A simple interpolation baseline is important.
- **Heat transfer:** a discretized diffusion equation is a direct example of exchanging information between connected sites.

## Main points

- Node numbering should not change a graph prediction.
- WL and GNN message passing share a neighbourhood aggregation idea.
- Graph structure can help prediction, but not all graphs are distinguishable with ordinary message passing.
- Random walks give additional structural information.
- Too much diffusion can erase the differences needed for classification.

## Reference

Francesco Ruscio and Manuel Lecha, *GNN Tutorial*, ANAIS 2026 Day 3 lab, 30 December 2026, accompanying Michael Bronstein's geometric deep learning lectures. Further reading from the tutorial is listed in the companion notebook.
