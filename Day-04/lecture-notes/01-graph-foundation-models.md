# Day 4 — Graph Foundation Models through the Lens of Symmetries

**31 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Session 1: İsmail İlkan Ceylan — *Graph Foundation Models through the Lens of Symmetries*.

## 1. Graph foundation models (slides 1–14)

A foundation model is trained on a large and varied dataset. The same model can then be adapted to different tasks. Language has tokens, images have pixels, and audio has numerical waveforms. Graphs are a bit different. There is no single fixed ordering of the nodes and different graphs may have different features, labels and types of relations.

A graph with node features can be written as

$$
G=(V,E,X).
$$

- $V$: nodes.
- $E$: connections or edges.
- $X$: feature matrix with one row per node.

A molecular graph may have atoms as nodes and bonds as edges. A citation network has papers as nodes and citations as edges. Even if both are graphs, they do not necessarily share feature dimensions or prediction tasks.

The lecture describes the possible changes with a change signature:

$$
\Delta=(\text{structure},\text{features},\text{labels},
\text{relations},\text{graph type},\text{task}).
$$

A usual GNN can share weights across different graph structures. A more general model would also need to deal with different feature and label spaces, relation types and possibly different tasks. Symmetry helps decide which changes should leave a prediction unchanged and which should change it in a predictable way. This is an inductive bias built into the model. It does not guarantee that the model will work on a completely different dataset.

## 2. GNNs and message passing (slides 15–28)

A node collects information from its neighbors instead of learning from its own features alone.

$$
m_{j\to i}^{(l)}=f_{\mathrm{msg}}(h_j^{(l)},h_i^{(l)}),
$$

$$
h_i^{(l+1)}=f_{\mathrm{update}}\left(
h_i^{(l)},f_{\mathrm{agg}}(\{m_{j\to i}^{(l)}:j\in N(i)\})
\right).
$$

Here $h_i^{(l)}$ is the representation of node $i$ at layer $l$ and $N(i)$ is its neighborhood. Sum and mean are simple ways to combine the messages without depending on their order.

A simple example: if three neighboring nodes have values of 20, 30 and 40, their mean is 30. Changing the order does not change the mean.

### Invariance and equivariance

A graph-level prediction, such as the mean, should not depend on the numbering of the nodes. A node-level prediction should move with the corresponding node after reordering.

Let $P_N$ be a node permutation matrix. For a graph with adjacency $A$ and features $X$,

$$
f(P_NAP_N^T,P_NX)=f(A,X)
$$

is invariance of a graph-level output, while

$$
f(P_NAP_N^T,P_NX)=P_Nf(A,X)
$$

is equivariance of a node-level output.

For example, consider three temperature predictions of 25, 30 and 20 °C for Palpa, Pokhara and Kathmandu. If I put Kathmandu first, followed by Palpa and Pokhara, the predictions become [20, 25, 30]. The values still belong to the same places and their average remains 25 °C.

A typical GNN expects a fixed number of input features and output labels. A model trained with three meteorological variables may not directly accept five, and a classifier trained with two labels may not support a third label without changes.

## 3. Triple symmetry GNNs (slides 29–53)

For homogeneous graphs (graphs with the same type of node and edge), there are three symmetries:

- Node equivariance: reordering nodes reorders the predictions.
- Feature invariance: globally reordering feature columns does not change predictions.
- Label equivariance: reordering label coordinates reorders the predicted class scores.

Let $A\in\{0,1\}^{n\times n}$, $X\in\mathbb{R}^{n\times d}$ and $Y\in\{0,1\}^{n\times c}$, with partially observed labels. The predictor should satisfy

$$
f_\theta(P_NAP_N^T,P_NXP_F^T,P_NYP_L^T)
=P_N f_\theta(A,X,Y)P_L^T.
$$

$P_N$, $P_F$ and $P_L$ reorder nodes, features and labels respectively.

TS-GNN uses shared functions to turn individual feature and label values into vectors. Feature columns stay aligned across the nodes. Instead of using a fixed output layer with one neuron per class, the model compares node and label representations to calculate the scores. Deep Sets uses a similar idea: apply a shared function to each item and combine the results without depending on their order.

Simply taking the unordered set of features separately at every node would remove too much information. For instance, swapping temperature and soil moisture for one grid cell but not the others breaks the meaning of a feature column. A global column permutation is different from independent per-node permutations.

Feature permutation invariance also does not mean temperature and humidity are interchangeable physical quantities. Any feature metadata or physical meaning used by a model has to remain consistent with the permutation.

This structure makes it possible to accept graphs with different numbers of nodes, features and classes. Whether predictions are useful on a new dataset still depends on training and the information available. For node classification, a possible test is to train on several citation networks and hold out one network with a different number of features and classes. Compare against a standard GNN adapted to the new graph.

## 4. Knowledge graphs (slides 54–66)

A knowledge graph contains entities and typed relationships. An edge can be written as a triple:

$$
(h,r,t),
$$

where $h$ is the head entity, $r$ is the relation and $t$ is the tail entity.

Examples:

- (Kathmandu, capitalOf, Nepal)
- (Precipitation, replenishes, Soil moisture)

A link prediction task may ask if there is a particular relation $q$ from entity $u$ to entity $v$.

A relational GNN aggregates messages according to the types of relations. Two nodes with similar neighborhoods can have the same embedding, even if their relationships to a particular source node are different.

A conditional GNN represents a node relative to a source and a query relation, such as $h_{v\mid u,q}$. This is useful for link prediction because the score depends on the pair and the requested relation, not just the individual node representations.

For transfer to new knowledge graphs, the number of entities and the relation vocabulary may both change. Renaming entities or relations should change only the corresponding order of the predictions, not their meaning.

## 5. ULTRA (slides 67–76)

The main idea is to represent relations through their interactions with other relations.

A relation meta-graph contains relation types as nodes. Its edges describe the ways in which two relation types share entities in the original knowledge graph:

| Motif | Shared entity |
|---|---|
| Head–head | Head of both relations |
| Tail–tail | Tail of both relations |
| Head–tail | Head of the first and tail of the second |
| Tail–head | Tail of the first and head of the second |

For example, precipitation replenishes soil moisture and soil moisture supports plant growth. The first relation's tail and the second relation's head are the same entity, so their relation types are linked through a tail–head pattern.

The architecture has two main encoding steps:

1. Build the relation meta-graph and encode its relations conditioned on the query relation.
2. Use these relation representations in the entity encoder, conditioned on the source entity and query, to predict links.

Pairwise patterns can help the model work with new relation types, but they can also miss some information. Two relation types may look identical in the meta-graph even though a more complex pattern in the original graph distinguishes them.

## 6. MOTIF (slides 77–79)

MOTIF extends relation interactions to higher-order patterns. A motif is a particular pattern of connections. A relational hypergraph can connect more than two relation types through a hyperedge.

The lecture illustrates how a three-relation path can distinguish relations that the pairwise meta-graph of ULTRA cannot. Longer paths and wider star patterns can distinguish more types of graph structures. This is what the lecture calls an expressiveness hierarchy. It does not guarantee better accuracy on every dataset.

As an additional example, a knowledge graph could connect materials, crystal structures and physical properties. Looking at several relations together might be more useful than looking at each pair separately.

## 7. Flock and random walks (slides 80–85)

If two relations are structurally symmetric, a deterministic equivariant encoder must give them the same representation. Flock has a different approach: **equivariance in probability**.

The process is:

1. Sample random walks on a knowledge graph.
2. Record each walk as a graph-agnostic sequence.
3. Process the sequences using a neural sequence processor.
4. Combine features from the walks to update entity and relation representations.

Individual sampled walks can differ. The distribution of the result should transform consistently under renaming the nodes and relations.

In physics, random walks describe processes such as Brownian motion. The usual diffusion relation in $d$ dimensions is

$$
\langle r^2\rangle=2dDt.
$$

Flock uses walks to explore the structure of a knowledge graph; it is not simulating diffusion of a physical particle. The learned features are used for entity and link prediction. For example, some known links in a knowledge graph can be hidden during evaluation and used to test whether the model ranks the correct entity highly.

## 8. Additional practical: moisture transport with a GNN

For this separate practical, I use synthetic precipitable water vapor (PWV) and horizontal winds on a 5 × 5 periodic grid. No ERA5 data are used. Each grid cell is a node with three features: PWV (mm), $u$ (m/s) and $v$ (m/s).

A simple finite-volume style calculation moves moisture from each node to its neighbors in the wind direction. The edge fraction is

$$
c_{ij}=\frac{\Delta t}{\Delta x}\max(0,\mathbf{V}_i\cdot\hat{\mathbf{e}}_{ij}).
$$

For 4 m/s eastward wind, 10 km grid spacing and a 600 s time step, this gives $c_{ij}=0.24$. If the sender contains 30 mm of PWV, its eastward transfer is 7.2 mm-equivalent.

The synthetic target follows

$$
S_i^{t+1}=S_i^t+I_i-O_i,
$$

where $I_i$ and $O_i$ are the incoming and outgoing PWV sums. The GNN uses a shared linear readout to learn the update after message aggregation. A simple persistence forecast is the baseline.

Training, validation and testing use separate synthetic cases (256, 64 and 64). The numerical results from the example run are:

| Model | Test MAE (mm) | Test RMSE (mm) |
|---|---:|---:|
| Persistence | 1.0990 | 1.5812 |
| Graph GNN | 0.0457 | 0.0630 |
| Known upwind rule | 0.0000 | 0.0000 |

The upwind rule gives zero error to the shown precision because it is the rule used to generate the targets. The GNN already receives wind-weighted messages, so it has most of the physics needed for this task. This does not show that the GNN is better than the transport equation.

Reordering all nodes and updating the edge indices gives the same node predictions in the new order (zero maximum permutation error). On a 7 × 7 synthetic grid with the same physical rule, the unchanged GNN weights give RMSE of about 0.0411 mm.

The GNN does not conserve moisture exactly. The average absolute change in domain-mean PWV is about 0.0148 mm across the test cases. It also has a small change in the zero-wind case. A conservative edge-message model could subtract the same amount from the sender and add it to the receiver. The total over internal edges would then cancel.

### Possible extension to ERA5

For a real atmospheric problem, specific humidity and wind vary with height. In pressure coordinates, the vertically integrated horizontal moisture flux is

$$
\mathbf{Q}=\frac{1}{g}\int_{p_{\mathrm{top}}}^{p_s}q\mathbf{V}\,dp,
$$

Here $q$ is specific humidity, $\mathbf{V}$ is horizontal wind, $g$ is gravitational acceleration, $p_s$ is surface pressure and $p_{\mathrm{top}}$ is the upper pressure limit. The units are kg m$^{-1}$ s$^{-1}$. The integration limits and terrain masking matter over the Himalayas. Flux convergence is $-\nabla\cdot\mathbf{Q}$. Precipitation, evaporation, changes in storage and boundary transports also matter.

A future GNN experiment could use ERA5 grid locations as nodes, meteorological quantities as features, and distance plus direction-dependent flux as edge attributes. Chronological held-out weather periods, a persistence baseline and a physically based numerical baseline would be needed. The synthetic notebook is only a learning example.

## Source

İsmail İlkan Ceylan, *Graph Foundation Models through the Lens of Symmetries*, ANAIS 2026, 31 December 2026 (slides 1–85). The lecture names TS-GNN, ULTRA, MOTIF and Flock. The atmospheric transport example is a separate synthetic study extension.
