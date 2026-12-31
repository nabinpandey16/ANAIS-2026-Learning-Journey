# Day 4 — Graph Foundation Models through the Lens of Priors

**31 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Session 2: Louis Tichelman — *Graph Foundation Models through the Lens of Priors*.

## 1. Foundation models for structured data (slides 2–10)

Structured data can be represented in several ways.

| Data type | Example | Main structure |
|---|---|---|
| Table | Laboratory measurements | Rows and features |
| Relational database | Customers, orders and products | Tables connected by IDs |
| Simple graph | Atoms and chemical bonds | Nodes and edges |
| Knowledge graph | Entities and their relationships | Nodes and typed edges |

A graph can have node features, labels and different types of connections. A relational database also contains relationships, but these are stored across several tables.

There are two parts to designing a foundation model for structured data:

- **Architecture:** Which symmetries should the model respect? How much information can it represent?
- **Objective:** What should it predict? What should it learn from, and how should the training task be defined?

Session 1 focused mostly on symmetry and architecture. This session focuses on priors and the learning objective.

## 2. In-context learning and Bayesian inference (slides 11–17)

A graph may have some known node labels and some missing labels. The task is to predict the missing labels from the graph structure, node features and the observed labels. The observed examples are the context.

In-context learning means using these examples during prediction without updating the model weights. It is different from fine-tuning a model on a new dataset.

For example, if three neighbors of an unknown node are red and one is blue, red may be more likely. But that depends on the graph. In a homophilous graph, similar nodes tend to connect. In a heterophilous graph, dissimilar nodes tend to connect.

### Prior and posterior

A prior describes which data-generating processes or complete graphs are considered plausible before seeing the observed graph.

Bayes' theorem:

$$
p(H\mid D)=\frac{p(D\mid H)p(H)}{p(D)}.
$$

- $H$: hypothesis.
- $D$: observed data.
- $p(H)$: prior.
- $p(D\mid H)$: likelihood.
- $p(H\mid D)$: posterior.

Suppose $G_{\mathrm{obs}}$ is a partially observed graph and $G$ is a possible complete graph. The aim in the lecture is to predict a posterior expectation:

$$
\hat y=\mathbb{E}_{G\sim p(\cdot\mid G_{\mathrm{obs}})}[f(G)].
$$

Here $f(G)$ could be a missing label or an indicator of a particular edge. For a binary edge, its expected indicator is the probability that the edge exists. For a node with several possible classes, one-hot labels give a vector of posterior class probabilities.

For tabular data the same idea applies to an unknown cell:

$$
\hat y=\mathbb{E}[Y\mid T_{\mathrm{obs}}].
$$

For a numerical target the posterior mean minimizes expected squared error. For classification, choosing the class with the highest posterior probability minimizes the expected error when every wrong prediction counts as one error.

The expectation values in statistical mechanics and quantum mechanics also involve probability-weighted outcomes. The probability distributions used in these subjects have different interpretations, but the averaging idea is similar.

## 3. Prior Data Fitted Networks (PFNs) (slides 18–31)

Traditional supervised learning fits a model using observations from one dataset. PFN pretraining uses entire datasets as training tasks. In other words, a training example at this level is a dataset, not just one row.

A simple prior over functions could contain linear, quadratic, periodic and exponential relationships. Each function with sampled parameters and noise gives a different dataset.

~~~mermaid
flowchart TD
    A[Sample a data-generating process] --> B[Generate a synthetic dataset]
    B --> C[Split into context and query targets]
    C --> D[Predict hidden targets with PFN]
    D --> E[Calculate training loss]
    E --> F[Update shared model weights]
    F --> A
    F --> G[Pretrained PFN]
    H[New dataset with observed labels] --> G
    G --> I[Predict new targets]
~~~

*PFN training and inference, simplified from the lecture.*

The training task is to hide part of a dataset and predict it from the rest. Let $D_{\mathrm{obs}}$ be the context and $x$ a query input. The network aims to approximate the posterior predictive distribution:

$$
q_\theta(y\mid x,D_{\mathrm{obs}})
\approx p(y\mid x,D_{\mathrm{obs}}).
$$

For example, a negative log-likelihood loss is

$$
\mathcal{L}(\theta)=-\mathbb{E}
[\log q_\theta(y\mid x,D_{\mathrm{obs}})].
$$

The expectation is over training tasks sampled from the prior and their hidden targets. After pretraining, the model can make a prediction on a new dataset through a forward pass. Most of the expensive learning happens during pretraining, so predictions on new datasets can be quicker. This is called amortized inference.

The Bayesian prediction is relative to the assumed prior. If a model only sees linear functions during pretraining, it may approximate a small part of a sine curve, but it has little reason to learn periodicity. A wide and useful prior is important.

## 4. Synthetic data and structural causal models (slides 32–46)

There are many types of real-world graphs, but available benchmark datasets cover only a small part of them. Synthetic datasets provide a way to pretrain on more varied tasks.

A structural causal model (SCM) generates variables using their parent variables and external noise:

$$
X_i=f_i(\mathrm{Pa}_i,\epsilon_i).
$$

Here $\mathrm{Pa}_i$ is the set of direct parents of variable $X_i$ and $\epsilon_i$ is external noise.

As an extra physics example, consider the time period of a pendulum:

$$
T=2\pi\sqrt{\frac{L}{g}}+\epsilon_T.
$$

The equation assumes a small oscillation angle and adds measurement noise $\epsilon_T$ in seconds.

~~~mermaid
flowchart LR
    L["Length L (m)"] --> T["Period T (s)"]
    g["Gravity g (m/s²)"] --> T
    N["Measurement noise"] --> T
~~~

For $L=1$ m, the ideal period on Earth is about 2.01 s. With $g=1.62$ m/s² on the Moon, it is about 4.94 s. Sampling different lengths, gravitational accelerations and noise levels produces related but different observations.

A synthetic training prior can sample entire SCMs, not just values from a fixed equation. For general tabular data, the functions could be linear, nonlinear or mixtures of several dependencies.

### Synthetic graph priors

For graphs, both the connectivity and the relationships between features and labels need to be generated. A useful example is the stochastic block model (SBM). Nodes are assigned to groups and edges are sampled with probabilities that depend on the two groups:

$$
\Pr(A_{ij}=1\mid z_i,z_j)=B_{z_i z_j}.
$$

$z_i$ is the group of node $i$ and $B$ is the matrix of connection probabilities. If the groups also represent the node labels, a higher within-group probability tends to give homophily (similar nodes connect). Higher between-group probabilities can give heterophily. A preferential-attachment process can also generate networks with nodes of very different degrees.

The lecture discusses GraphPFN and NodePFN as examples of synthetic graph priors. SCMs can generate feature-label relationships while graph generators create varied structures. The lecture also notes that synthetic priors for knowledge graph foundation models are an open direction.

A synthetic prior can encode useful assumptions, but it does not establish the causes of variables in real datasets. Performance still has to be tested on unseen real graphs.

## 5. TabPFN and attention (slides 47–59)

TabPFN is a prior-data fitted network for tabular prediction. The original TabPFN was pretrained entirely on synthetic datasets. The lecture discusses the architecture of TabPFN v2.

A basic multilayer perceptron (MLP) has a fixed input size. For example, if it takes four features, it cannot directly receive seven features. A tabular foundation model needs to process datasets with varying numbers of features and observations.

TabPFN uses attention to process representations of the table. The lecture emphasizes attention across features and in-context attention across observations.

~~~mermaid
flowchart TD
    A[Table of features and observed targets] --> B[Cell or feature embeddings]
    B --> C[Feature self-attention]
    C --> D[In-context attention across observations]
    D --> E[Further attention layers]
    E --> F[Prediction for unknown target]
~~~

Feature attention can capture relationships among columns, while in-context attention uses labeled examples to help predict new observations.

For input representations $X$:

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.
$$

The scaled dot-product attention equation is

$$
\mathrm{Attention}(Q,K,V)=
\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V.
$$

The query $Q$ describes what information is being requested, the key $K$ helps match it, and the value $V$ contains information to combine. $d_k$ is the key dimension. The matrices $W_Q$, $W_K$ and $W_V$ are learned weights.

For attention scores $s_i$, the softmax weights are

$$
w_i=\frac{e^{s_i}}{\sum_j e^{s_j}}.
$$

Scores of 2, 1 and 0 give weights of approximately 66.5%, 24.5% and 9.0%. A small change in the scores can make a big difference to how much each observation contributes.

Softmax has a similar mathematical form to the Boltzmann distribution $p_i=e^{-E_i/(k_BT)}/Z$ in statistical mechanics. Attention scores are learned numbers, not physical energies.

One possible example outside the lecture is predicting material properties from a small table of composition, temperature and measurements. A test could hold out an entire material family, compare against linear regression and a tree-based model, and calculate MAE and RMSE for a numerical target. The held-out family should not be used for tuning.

## 6. GraphPFN (slides 60–66)

GraphPFN extends the tabular PFN idea with graph message passing. It has to use the connectivity as well as the node features and observed node labels.

The lecture illustrates three kinds of attention:

| Attention | Information used |
|---|---|
| Feature self-attention | Relations between features |
| In-context attention | Observed examples and query nodes |
| Neighbor attention | Nodes connected by graph edges |

A generic attention-based message-passing layer can be written as

$$
h_i^{(l+1)}=f_{\mathrm{update}}\left(
h_i^{(l)},\sum_{j\in N(i)}\alpha_{ij}Wh_j^{(l)}
\right).
$$

Here $h_i^{(l)}$ is the node representation at layer $l$, $N(i)$ is the neighborhood, $\alpha_{ij}$ is an attention weight and $W$ is a learnable transformation. This is a general message-passing equation, not the exact GraphPFN layer.

Consider a chain of five atoms:

~~~mermaid
graph LR
    A((A)) --- B((B)) --- C((C)) --- D((D)) --- E((E))
~~~

With only immediate-neighbor message passing, information from E requires four layers to reach A. This is because the shortest path contains four edges. With global in-context attention, there are other ways for information to flow.

For molecular graphs, atom types can form node features and bonds can be edges. A node classification task could predict a missing atom property from known labels and neighborhood information. A held-out set of molecules and a nearest-neighbor or ordinary GNN baseline would help evaluate transfer.

## 7. Wander: towards unified graph foundation models (slides 67–78)

Instead of separating simple graph and knowledge graph models, Wander explores a common model for node classification and link prediction. A combined prior would include both types of graphs and both tasks.

Random walks provide a common way to explore a graph. For an unweighted graph with adjacency matrix $A$ and node degree $d_i$, a uniform random-walk transition is

$$
P_{ij}=\frac{A_{ij}}{d_i},\qquad d_i>0.
$$

The probability of selecting any particular neighbor is $1/d_i$. The walk can be recorded as a sequence that describes the visited nodes, edges or relations.

Learning several tasks together can help when the tasks share useful patterns (positive transfer). It can also hurt when the patterns are different (negative transfer), so each task needs to be tested separately.

The lecture shows generalist performance, combining capabilities and adaptation during inference. More or longer walks can help reach useful evidence that short local walks miss. This is a change in information gathering, not necessarily a change in model weights.

One experiment in the lecture combines node features and typed edges even though the model saw them separately during pretraining (slide 73). This illustrates how a unified interface could combine capabilities across graph types.

Slide 78 shows a synthetic grid test with five 25 × 25 grids, one per class and only two labeled nodes per grid. Test nodes are on average 11 hops from a label. The same pretrained Wander model is used, changing only the walk strategy at inference.

| Walk strategy | Test accuracy reported on this synthetic task |
|---|---:|
| Length 4 | 56.6% |
| Length 8 | 81.3% |
| Length 64 | 96.6% |
| Length 64, keeping walks that reach a label | 100% |

Longer walks are able to reach distant labeled nodes. These numbers are from the lecture's particular synthetic setup, not a guarantee of accuracy on real graphs.

## 8. RelAgent: agentic search over interpretable solutions (slides 79–83)

RelAgent uses an LLM agent to explore a relational database and find a useful prediction pipeline.

For customer churn, the database may contain three tables: customers, orders and products. Customer ID connects customers with orders. Product ID connects orders with products. A useful feature may require information from more than one table, such as total spending or time since the last order.

~~~mermaid
flowchart TD
    A[Relational database] --> B[LLM agent explores database]
    B --> C[Propose feature queries and predictive model]
    C --> D[Fit and validate]
    D --> E[Store validation results]
    E --> B
    D --> F[Select feature program and model]
    F --> G[Execute on new entities]
    G --> H[Predictions without an LLM]
~~~

The search phase uses database exploration queries, feature programs, a predictive model and validation feedback. After selecting a useful program and fitting the model, the inference phase runs the feature program for each target entity and applies the fitted predictor. No LLM is required in this final phase.

The explicit feature program can be inspected. This is useful in research because it is possible to check which variables and transformations contributed to the model. It does not mean every output of the predictive model is fully explainable.

An important issue is data leakage. In a churn prediction task, purchases after the prediction date must not be included as input features. Repeated searches can also overfit the validation data, so a separate test set is needed.

## 9. Main points (slide 84)

- In-context learning can approximate Bayesian inference when trained with a suitable prior and objective.
- PFNs learn from many datasets rather than one fixed dataset.
- SCMs and graph generators provide a way to construct synthetic priors.
- TabPFN and GraphPFN use attention to learn across structured data.
- A unified model could support different graph tasks.
- Random walks and agents offer ways to adapt the information used for prediction.

The lecture focuses on how to use a prior and a suitable architecture together. A large amount of synthetic data is useful only if the data-generating assumptions cover enough of the problems encountered later.

## Additional practical notebooks

These are my own small learning examples based on the lecture ideas, not reproductions of the full lecture models.

- [Mini PFN](../notebooks/02a-mini-pfn.ipynb) — synthetic pendulum data, Bayesian prediction and a small fixed-context MLP. [Open in Colab](https://colab.research.google.com/github/nabinpandey16/ANAIS-2026-Learning-Journey/blob/main/Day-04/notebooks/02a-mini-pfn.ipynb).
- [Graph priors and relational data](../notebooks/02b-graph-priors-and-relational-data.ipynb) — synthetic graphs, random walks, link prediction and a small relational feature search. [Open in Colab](https://colab.research.google.com/github/nabinpandey16/ANAIS-2026-Learning-Journey/blob/main/Day-04/notebooks/02b-graph-priors-and-relational-data.ipynb).
