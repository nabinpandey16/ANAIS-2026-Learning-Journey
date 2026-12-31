# Day 4 — Discrete Methods for Graph Generation

**31 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Session 3: Kacper Wyrwal — *Discrete Methods for Graph Generation*.

## 1. Why graph generation is difficult (slides 2–4)

Graph generation is the task of producing new graphs that follow the structure of the training data. For example, a molecular graph represents atoms as nodes and bonds as edges.

There are three main challenges:

- **Discrete structure:** an edge either exists or does not exist. In a simple graph, the adjacency matrix contains 0s and 1s.
- **Validity:** the generated graph must follow certain rules. A tree cannot contain a cycle, and a molecular bond must respect the valence of the atoms.
- **No fixed node order:** changing the numbering of the nodes does not change the graph itself.

For a permutation matrix $P$, relabeling the nodes changes the adjacency matrix $A$ to

$$
A'=PAP^{T}.
$$

The number of possible labeled, undirected graphs with $n$ nodes and no self-loops is

$$
2^{n(n-1)/2}.
$$

Even with just five nodes, there are 1,024 possibilities before applying any constraints.

The lecture compares discrete methods (autoregression and denoising) with continuous methods, where continuous representations are used to generate a graph. GraphVAE, EDP-GNN, GDSS and CatFlow are examples of the latter.

For discrete generation, the main design questions are where to start, which action to take next, when to stop, and which construction paths and loss function to use during training.

## 2. Autoregressive methods (slides 5–12)

An autoregressive model builds a graph one step at a time. It starts from an empty state and predicts the next action based on its construction history. It also learns when to stop.

For a sequence of actions $a_1,\ldots,a_T$ followed by a stop action, its probability is

$$
p(\omega)=\left[\prod_{t=1}^{T}p(a_t\mid a_1,\ldots,a_{t-1})\right]p(\mathrm{stop}\mid a_1,\ldots,a_T).
$$

Training uses cross-entropy to predict the next action in the target sequence, including the stop action.

Some examples from the lecture:

| Model | Basic idea |
|---|---|
| GraphRNN | Adds nodes and then connects them to earlier nodes |
| DeepGMG | Uses a graph network to add nodes and edges or stop |
| G2PT | Represents the graph as a sequence of tokens |

Invalid actions can be masked. For example, GCPN rejects bonds that violate atom valence, while GraphAF resamples invalid bonds. The stop action can also be masked until a required condition is satisfied. This only guarantees the constraints actually enforced by the model.

The main limitation is the ordering of the construction sequence. Suppose the target graph contains edges AB and BC. Adding AB first or BC first gives the same final graph, but a history-dependent model can assign different probabilities to these two paths.

```mermaid
flowchart LR
    A["Empty edge set"] --> B["Add AB"]
    A --> C["Add BC"]
    B --> D["Edges AB and BC"]
    C --> D
    D --> E["Stop"]
```

GraphGen uses a canonical depth-first search code, Order Matters learns a distribution of orders, and GraphARM learns the generation order. DeepGMG and G2PT also explore multiple construction sequences. These approaches address the ordering problem, but a fixed-order model is not automatically permutation equivariant.

## 3. Discrete denoising methods (slides 13–20)

Instead of building a graph from nothing, denoising starts from a noisy graph and gradually changes its nodes and edges. The network predicts the next state using the current graph and time, while a predefined time schedule determines when generation ends.

```mermaid
flowchart LR
    A["Noisy graph"] --> B["Denoising step"]
    B --> C["More denoising steps"]
    C --> D["Final graph at time limit"]
```

- **DiGress:** discrete diffusion through a graph transformer that denoises node and edge labels.
- **DeFoG:** discrete flow matching, using a continuous-time chain simulated in small steps.
- **DisCo:** discrete-state diffusion in continuous time.

Denoising does not need to follow a fixed node order. A permutation-equivariant denoiser with permutation-invariant initial noise can produce a permutation-invariant distribution. EDP-GNN and DiGress make use of symmetry, while SwinGNN explores relaxing invariance to make training easier.

The main difficulty is validity. Several edges may change within one time increment, and together these changes could violate a constraint. The time schedule may also end before the graph becomes valid.

Two approaches discussed in the lecture are ConStruct, which removes edges during noising and restores them one at a time, and NSPSG, which uses projection near the end to satisfy graph constraints such as connectedness.

## 4. Kill Matching (slides 21–25)

Kill Matching is a framework based on killed Markov chains. Here "kill" simply means stopping the generation process.

Instead of storing the entire history or using a fixed stopping time, the model uses the **current graph** to decide which action to take and whether to stop.

```mermaid
flowchart TD
    A["Current graph"] --> B{"Stop or continue?"}
    B -->|Continue| C["Choose a valid action"]
    C --> A
    B -->|Stop allowed| D["Output graph"]
```

The Markov property means that the next transition depends on the current state rather than the full sequence of previous states.

For a path $\omega=(s_0,\ldots,s_T,\mathrm{stop})$ starting from a fixed state, let $p(s_{t+1}\mid s_t)$ denote the probability of choosing that transition and $p(\mathrm{stop}\mid s_t)$ the probability of stopping. At each state the probabilities of all transitions and stopping sum to one.

$$
\mathbb{P}(\omega)=
\left[\prod_{t=0}^{T-1}p(s_{t+1}\mid s_t)\right]p(\mathrm{stop}\mid s_T).
$$

### Learning when the paths are known

The lecture gives four requirements for the loss:

- Proper: the true path distribution uniquely minimizes the expected loss.
- Estimable: the loss is an average over observed training paths.
- Local: a path's loss depends only on its probability under the model.
- Smooth: the loss is differentiable with respect to that probability.

Under these requirements, the loss is path cross-entropy, up to constants. If $\mathbb{Q}$ is the target path distribution and $\mathbb{P}$ is the model,

$$
\mathcal{L}(\mathbb{P})=-\mathbb{E}_{\omega\sim\mathbb{Q}}\left[\log\mathbb{P}(\omega)\right].
$$

Substituting the path probability gives

$$
\mathcal{L}=-\mathbb{E}_{\omega\sim\mathbb{Q}}\left[\sum_{t=0}^{T-1}\log p(s_{t+1}\mid s_t)+\log p(\mathrm{stop}\mid s_T)\right].
$$

The theorem in the lecture says that the best chain that uses only the current graph is the Markov projection of $\mathbb{Q}$. In simple terms, it learns transitions from the current graph without keeping the full history. Under the theorem's assumptions, its final graphs follow the target distribution $\tau$. It does not have to reproduce every original construction path. If some information about the current graph is lost, the model may not learn the correct target distribution.

## 5. Learning from final graphs only (slides 26–30)

Usually a dataset contains the final graphs, not the paths used to construct them. So which path should be used for training?

The lecture proposes two principles:

1. Shortest paths, because shorter training paths lead to shorter generation paths on average under the stated result.
2. Maximum entropy among shortest paths, so that one construction order is not preferred over another.

As a simple example, suppose a graph has three target edges. Starting with those nodes and no edges, the edges can be added in $3!=6$ different orders. Each order has probability $1/6$ when sampled uniformly.

More generally, for $m$ distinct edges and unrestricted edge addition, there are $m!$ shortest construction orders, with entropy

$$
H=\log(m!).
$$

During training, a target graph is sampled, its shortest construction paths are identified, and one is sampled randomly before stopping. During generation, the model chooses actions and when to stop using its learned probabilities.

This avoids requiring a canonical construction order. Permutation equivariance still depends on the architecture and the transition rules, and validity depends on the action and stop constraints.

## 6. Results and other applications (slides 31–33)

The lecture compares Kill Matching with autoregressive generation on subsets of QM9, a molecular dataset. NLL is negative log-likelihood, and FCD (Fréchet ChemNet Distance) measures how different the generated and reference molecular distributions are. Lower values are preferred for both metrics in this table.

| Method | NLL (1,000 molecules) | NLL (10,000) | FCD (1,000) | FCD (10,000) |
|---|---:|---:|---:|---:|
| Kill Matching | 13.50 ± 0.02 | 12.37 ± 0.01 | 0.626 ± 0.029 | 0.115 ± 0.002 |
| Autoregressive (SMILES order, graph + history) | 16.37 ± 0.19 | 13.14 ± 0.02 | 2.158 ± 0.208 | 0.201 ± 0.010 |

These results are from slide 31. The difference is larger for the smaller training dataset.

On the QM9 benchmark in slide 32, Kill Matching reports 100% validity, 96.5% uniqueness and FCD of 0.070, compared with 99.3%, 96.3% and 0.12 for DeFoG. The reported network calls for Kill Matching are 13, 32 and 42 on QM9, MOSES and GuacaMol, respectively, versus 500 for DeFoG.

The motif-based version also allows groups of atoms to be generated together instead of adding one atom at a time. The lecture shows an example of 12 atom steps reduced to three motif steps.

These are the results reported in the lecture, not my own experiments. They do not show that Kill Matching is always better for every graph problem.

Another application is the maximum independent set problem. The objective is to select as many nodes as possible without selecting two adjacent nodes. For a five-node path, selecting nodes 1, 3 and 5 gives a maximum independent set. Masking adjacent nodes keeps the set valid, but validity alone does not guarantee the largest possible set. The lecture uses DIFUSCO as a denoising baseline.

## 7. Summary (slide 34)

| Method | Discrete states | Can enforce validity | No fixed construction order |
|---|---|---|---|
| Autoregressive | Yes | Yes, with masks | Not inherently |
| Discrete denoising | Yes | Not inherently | Yes, with suitable symmetry |
| Kill Matching | Yes | Yes, with constraints | Yes, with suitable symmetry |

The comparison summarizes the approaches discussed in the lecture. The central idea of Kill Matching is to learn where to go and when to stop from the current state, rather than relying on a fixed construction history or clock.

---

Based on Kacper Wyrwal's ANAIS 2026 lecture on 31 December 2026, including the work of Wyrwal, Ceylan and Choromanski, *Kill Matching: learning to generate structured data with killed Markov chains* (2026 preprint, as cited in the lecture).
