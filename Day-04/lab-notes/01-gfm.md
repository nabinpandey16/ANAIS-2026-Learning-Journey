# Day 4 Lab — Graph Foundation Models

**ANAIS 2026 | 31 December 2026**  
**Nabin Pandey | B.Sc. Physics**

Lab: Louis Tichelman — *Graph Foundation Models — Learning Across Graphs*.

The lab uses a simple graph foundation model (Mini-GFM) for node classification. The nodes have no features. The only information available to the model is the graph structure and the labels of a few nodes. The aim is to predict the remaining labels.

There are two important parts: the architecture and the training prior.

## 1. Why does the prior matter?

Imagine a node connected to a few other nodes with known labels. Are the connected nodes likely to have the same label? It depends on how the graph was generated.

In a stochastic block model (SBM), the probability of an edge depends on the class of the two nodes.

- $p_{\mathrm{same}}$: probability of connecting nodes from the same class.
- $p_{\mathrm{diff}}$: probability of connecting nodes from different classes.

Homophily means similar nodes are more likely to connect. Heterophily means different nodes are more likely to connect. If the probabilities are equal, a connection gives no information about whether the labels are the same.

### Exact Bayesian prediction

Let $y_q$ be the unknown label of a query node and $y_j$ the known label of context node $j$. The observed edge is $a_j=1$ when the nodes are connected and $a_j=0$ otherwise.

For a candidate class $c$, let $p_j(c)$ be $p_{\mathrm{same}}$ if $y_j=c$, or $p_{\mathrm{diff}}$ otherwise. Since the edges are independent given the classes in the SBM, the likelihood is

$$
L_c=\prod_j p_j(c)^{a_j}(1-p_j(c))^{1-a_j}.
$$

For a uniform prior on the query label, Bayes' theorem gives

$$
P(y_q=c\mid a,y)=\frac{L_c}{\sum_k L_k}.
$$

The first task in the lab is to implement this equation. Both the presence and absence of an edge matter.

For example, consider context labels [0, 1, 1] and query connections [1, 1, 0]. With $p_{\mathrm{same}}=0.30$ and $p_{\mathrm{diff}}=0.01$,

$$
L_0=0.30\times0.01\times0.99=0.00297,
$$

$$
L_1=0.01\times0.30\times0.70=0.00210.
$$

After normalization, the probabilities are about 0.586 and 0.414.

| Prior | Probability of class 0 | Probability of class 1 |
|---|---:|---:|
| Homophilic | 0.586 | 0.414 |
| Heterophilic (probabilities reversed) | 0.414 | 0.586 |
| Equal edge probabilities | 0.500 | 0.500 |

The observed graph is exactly the same in all three cases, but changing the prior changes the prediction.

## 2. Mini graph foundation model

A normal classifier has a fixed number of output classes. This becomes a problem if a model trained with three classes is expected to work on a graph with five classes.

In the Mini-GFM, each candidate class gets a separate channel, but the same GNN weights are used for all the class channels.

For each node and candidate class, the two inputs are:

1. Is this node observed and does it have the candidate label?
2. Is the label of this node observed at all?

The second input is needed because a zero in the first input can mean a different observed class or an unknown label.

| Tensor | Shape |
|---|---|
| Edge index | 2 × E |
| Context mask and observed labels | N |
| Input | N × C × 2 |
| Hidden representation | N × C × H |
| Class scores | N × C |

Here $N$ is the number of nodes, $C$ is the number of classes, $H$ is the hidden dimension, and $E$ counts both directions of the edges.

### Mean aggregation

Each node collects the mean of the hidden states of its neighbors:

$$
m_i^{(l)}=\frac{1}{d_i}\sum_{j\in N(i)}h_j^{(l)}.
$$

The update rule is

$$
h_i^{(l+1)}=\mathrm{ReLU}(W_s^{(l)}h_i^{(l)}+W_n^{(l)}m_i^{(l)}+b^{(l)}).
$$

$d_i$ is the degree of the node. For an isolated node the neighbor message is zero. $W_s$ and $W_n$ are separate weights for the node itself and its neighbors. They allow a neighbor with a particular label to become positive or negative evidence.

The notebook uses two graph layers and 32 hidden values per node-class pair. A shared linear layer returns one score for each candidate class. Softmax can convert these scores to probabilities.

### Symmetry

- Node permutation equivariance: renaming the nodes only reorders the output rows.
- Label permutation equivariance: renaming the classes only reorders the output columns.

The mean of a group of numbers does not change when the numbers are reordered. The weights are also shared across all nodes and classes.

The notebook checks both permutations on a small graph. Both maximum score errors are zero at the shown precision. The same weights also produce a 4 × 3 score matrix for four nodes and three candidate classes.

Two layers mainly use information within two hops, so the model may miss evidence from a distant labeled node. The candidate class channels are also processed separately until their scores are compared.

## 3. Sampling artificial graphs

For each graph:

1. Assign balanced class labels and shuffle them.
2. Create a matrix of edge probabilities using the two SBM probabilities.
3. Sample the upper triangle, excluding the diagonal.
4. Add the reverse of each sampled edge.
5. Reveal around 20% of each class as context and hide the rest from the model.

The edge list must include both directions of every undirected edge. The hidden labels are used for the training loss but are not passed into the GNN.

The lab trains on new artificial graphs at every step instead of repeatedly training on one fixed graph.

## 4. Training priors

The three models have the same architecture. The training graphs have 84 nodes and between 2 and 7 classes.

| Prior | Same-class probability | Different-class probability |
|---|---|---|
| Homophilic | 0.30–0.45 | 0.03–0.06 |
| Heterophilic | 0.03–0.06 | 0.12–0.17 |
| Mixed | Sample one of the two regimes with equal probability | From the chosen regime |

The loss is calculated only on the query nodes:

$$
\mathcal{L}=-\frac{1}{N_q}\sum_{i\in Q}\log P_\theta(y_i\mid G_{\mathrm{obs}}).
$$

$Q$ is the set of query nodes and $N_q$ is the number of query nodes. Adam updates the weights based on this loss. Each model is trained for 2,000 steps. The same learning rate of 0.0003 is used for all three models here, instead of the smaller learning rate for the heterophilic model in the original lab, so the comparison changes mainly the prior.

## 5. Test with different priors

For testing, each graph has 84 nodes and four classes. There are 50 new test graphs for each regime, shared by all three models.

| Test regime | Same-class probability | Different-class probability |
|---|---:|---:|
| Homophilic | 0.40 | 0.05 |
| Heterophilic | 0.05 | 0.15 |

Accuracy measures the fraction of correct predictions. Negative log-likelihood (NLL) measures how much probability the model assigns to the correct class. For four equally likely classes, uniform random predictions give expected accuracy 0.25 and NLL $\log 4\approx1.386$.

Results from the corrected notebook (mean over 50 graphs per regime):

| Training prior | Homophilic accuracy | Heterophilic accuracy | Homophilic NLL | Heterophilic NLL |
|---|---:|---:|---:|---:|
| Homophilic | 0.978 | 0.209 | 0.084 | 2.221 |
| Heterophilic | 0.251 | 0.446 | 1.758 | 1.213 |
| Mixed | 0.971 | 0.339 | 0.234 | 1.437 |

The homophilic model predicts nearly all query nodes correctly on matching synthetic graphs but performs poorly on heterophilic graphs. The heterophilic model does better on its matching prior but the task is harder. The mixed model works reasonably well on both tasks compared with the wrong specialist, although its heterophilic NLL is worse than uniform predictions.

A mixed prior does not know in advance which regime produced a new graph. It has to use the observed graph and labels to decide which pattern is more likely. When the observed labels are limited, this can be difficult. A broader prior is not necessarily easier to learn.

## 6. Transfer to real graphs

The trained models are also tested on public node classification datasets, without the original node features.

| Dataset | Nodes represent | Labels represent |
|---|---|---|
| Cora, CiteSeer | Scientific papers | Research topics |
| Texas, Cornell, Wisconsin | University webpages | Page categories |

The fraction of edges with the same label at both ends is called edge homophily:

$$
H=\frac{1}{\lvert E\rvert}\sum_{(i,j)\in E}\mathbf{1}[y_i=y_j].
$$

Around 20% of the labels from each class are revealed. Five different context masks are used, with the same masks for all three models. The query nodes are tested without updating the model weights. This is a different evaluation protocol from the standard benchmark splits.

Results from the five real graphs:

| Dataset | Edge homophily | Uniform chance | Homophilic prior | Heterophilic prior | Mixed prior |
|---|---:|---:|---:|---:|---:|
| Cora | 0.810 | 0.143 | 0.721 | 0.399 | 0.711 |
| CiteSeer | 0.736 | 0.167 | 0.517 | 0.296 | 0.516 |
| Texas | 0.061 | 0.200 | 0.486 | 0.647 | 0.603 |
| Cornell | 0.123 | 0.200 | 0.388 | 0.473 | 0.434 |
| Wisconsin | 0.178 | 0.200 | 0.389 | 0.478 | 0.480 |
| Mean accuracy | — | — | 0.500 | 0.458 | 0.549 |

The homophilic model does better on the citation graphs; the heterophilic model does better on Texas and Cornell. The mixed prior gives the best average accuracy (54.9%) across these five datasets in this run. The notebook also reports the variation over the five context masks. The graphs are treated as undirected and self-loops are removed before evaluating homophily.

Real graphs have more complicated structures than SBMs. Node degrees, hubs, community sizes, links between particular classes and long-range connections can also affect a prediction. Edge homophily alone cannot explain every result.

## Main points

- A graph connection needs a prior to be useful for prediction.
- The mean aggregation and shared class weights preserve node and label permutation equivariance.
- The same Mini-GFM can handle varying graph sizes and numbers of classes.
- A model trained on different artificial graphs learns a prediction rule shaped by the training prior.
- A broader prior can help with transfer, but it can also make the prediction problem harder.

[Lab notebook](../notebooks/05-gfm-lab.ipynb) · [Open in Colab](https://colab.research.google.com/github/nabinpandey16/ANAIS-2026-Learning-Journey/blob/main/Day-04/notebooks/05-gfm-lab.ipynb)

Source: Louis Tichelman, [Graph Foundation Models — Learning Across Graphs](https://github.com/louistichelman/anais-gfm-practical), ANAIS 2026 practical, 31 December 2026.
