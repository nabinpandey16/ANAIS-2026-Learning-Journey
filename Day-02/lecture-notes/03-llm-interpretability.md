# Day 2 — Interpretability of LLMs

**29 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Lecture by Mar Gonzàlez I Català.

## 1. Why interpretability? (slides 2–6)

A model gives the correct answer. But how did it get that answer? This is the main question in interpretability.

### The husky example

A model was given a picture of a husky in the snow. It predicted wolf. The explanation highlighted the snow, not the dog. So the model was using the background to make its prediction.

This is from the LIME paper by Ribeiro et al. (2016) [2]. The classifier was deliberately trained with biased data for the experiment.

Why do we need interpretability?

- To know when we can trust a model.
- To find why a model makes mistakes.
- To understand how the model learns and makes decisions.
- To detect unwanted behaviour.

### How I can use this in my PM2.5 research

Suppose I use temperature, relative humidity, wind speed, fire counts and station information to predict PM2.5 in $\mu\mathrm{g/m^3}$. A model might learn that pollution is usually high in a certain season instead of learning useful relationships with these variables.

I can compare it with a simple seasonal average and test it on different years or unusual fire events. I can also compare the prediction with and without a particular input. If the prediction changes a lot, that input matters for the model under that test. It doesn't prove that the variable causes the pollution.

This is something I can test later using my data.

## 2. How does an LLM work? (slides 7–12)

An LLM predicts the next token. A token can be a word, part of a word or a symbol.

Text → tokens → vectors → transformer layers → logits → next-token probabilities.

A logit is a raw score. To convert logits to probabilities, we use softmax:

$$
p_i=\frac{e^{z_i}}{\sum_{j=1}^{V}e^{z_j}}
$$

Here $z_i$ is the logit of token $i$ and $V$ is the vocabulary size. The probabilities add up to 1.

### 2.1 Attention

In a sentence, some words are more useful than others for predicting what comes next. Attention lets a token collect information from other tokens.

$$
A=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)
$$

$$
O=AV
$$

- $Q$: query (what information is being looked for).
- $K$: key (what information a token can be matched with).
- $V$: value (information carried by the token).
- $d_k$: dimension of the key.
- $M$: mask, which prevents the model from looking at future tokens in a causal LLM.

For example, in "The capital of France is ...", France and capital are useful for predicting Paris.

A high attention weight does not always mean a word is important to the final prediction. The value vectors and later layers also matter.

### 2.2 Neurons and activations

A neuron takes inputs, multiplies them by weights, adds a bias and applies an activation function.

$$
a=f(w^Th+b)
$$

Here $h$ is the input, $w$ is the weight vector, $b$ is the bias and $f$ can be ReLU or GELU.

We can check which inputs activate a neuron. But one neuron can respond to more than one concept.

### 2.3 Residual stream

Think of it as a vector that keeps getting updated as it passes through the layers.

For a simple pre-normalization transformer block,

$$
h'=h+\mathrm{Attn}(\mathrm{LN}(h))
$$

$$
h_{\mathrm{next}}=h'+\mathrm{MLP}(\mathrm{LN}(h'))
$$

LN means layer normalization. Attn is attention and MLP is a feed-forward network. Different transformer architectures can arrange these operations differently.

The attention layer can bring information from other token positions, and the MLP changes the vector at that position.

This is something I can connect with vector algebra in mathematical physics. Instead of looking at individual numbers in the vector, we can look at its direction and projections. The similarity is mathematical, not a physical vector field.

## 3. Which input mattered? (slides 13–16)

### 3.1 Occlusion

The idea is simple. Remove one part of the input and check how the prediction changes.

$$
S_i=p(c\mid x)-p(c\mid x^{(i)})
$$

Here $c$ is the target, $x$ is the original input and $x^{(i)}$ is the input after replacing feature $i$.

For example, I can remove a word from a sentence or hide a small area of an image. If the probability drops from 0.8 to 0.3, the occlusion score is 0.5.

The result depends on what I use to replace the feature. Removing a word may change the sentence itself. For a numerical variable, I should not replace it with zero unless zero makes sense.

### 3.2 Gradient saliency

Instead of removing each feature one by one, we can check how sensitive the output is to small changes in the input.

$$
S_i=\frac{\partial F(x)}{\partial x_i}
$$

$F(x)$ can be the target probability or logit. For text, we take derivatives with respect to continuous token embeddings, not the token IDs.

For a sigmoid model,

$$
p=\sigma(z)=\frac{1}{1+e^{-z}},\qquad z=w^Tx+b
$$

$$
\frac{\partial p}{\partial x_i}=p(1-p)w_i
$$

When $p$ is close to 1 or 0, $p(1-p)$ becomes small. So even an important feature can have a small gradient. This is called saturation.

Gradient saliency tells me about small changes near the current input. Occlusion tells me what happens for the replacement I choose. Neither one tells the whole story.

The notebook uses artificial data to compare these two methods and show how a model can depend on snow. It is not the original husky experiment.

## 4. Which part of the model is doing the work? (slides 17–22)

### 4.1 Probing

We can take the hidden vectors of a model and train a small classifier to check what information is present in them. This is called a probe.

$$
p(y=1\mid h)=\sigma(w^Th+b)
$$

For example, we can train a probe to identify nouns from the hidden vectors of words.

If the probe works well on new examples, it means that the information can be extracted from those vectors. But it doesn't mean the original model actually uses that information.

In the notebook I keep one feature in a hidden vector that the output model does not use. The probe can still identify it.

### 4.2 Logit lens

What would the model predict if we looked at its hidden vector after an earlier layer?

We can apply the output layer to the hidden vector.

$$
z^{(l)}=W_U\mathrm{LN}_f(h^{(l)})+b_U
$$

$$
p^{(l)}=\mathrm{softmax}(z^{(l)})
$$

$W_U$ is the output projection (unembedding), $l$ is the layer number and $\mathrm{LN}_f$ is the final normalization if the model uses one.

We can then see how the probabilities of different tokens change from layer to layer. The output head was trained for the final layer, so these intermediate probabilities are only a way to inspect the model. A tuned lens learns a separate transformation for each layer.

### 4.3 Activation patching

Here we change something inside the model rather than changing the input.

1. Run the model with a clean input and save the activations.
2. Change the input and run the model again.
3. Take one activation from the clean run and put it into the changed run.
4. Check whether the correct answer comes back.

We can use the logit difference as a measurement:

$$
m=z_{\mathrm{correct}}-z_{\mathrm{alternative}}
$$

$$
R=\frac{m_{\mathrm{patched}}-m_{\mathrm{corrupt}}}{m_{\mathrm{clean}}-m_{\mathrm{corrupt}}}
$$

The denominator must not be zero. $R=1$ means full recovery of this measurement and $R=0$ means no recovery. Other values, including values outside 0 to 1, are also possible.

This helps us test whether a particular activation matters. It still depends on the input, the part of the model we change and the metric we use.

### 4.4 Circuits and induction heads

A circuit is a group of components working together to do a task.

For example, given the sequence $A,B,A$, the model might predict $B$ next. One head can pass information about previous tokens, and another head can use that information to find and copy the token that followed $A$ before. This is the basic idea of an induction head circuit.

To find a circuit, we can test different heads, check the connections between them and see whether the proposed circuit works on new inputs. We should also compare with the complete model.

## 5. How are concepts stored? (slides 23–28)

### 5.1 One neuron, one concept?

It would be easy if every neuron had one meaning. But a neuron can respond to several unrelated patterns. This is called polysemanticity.

Instead of one neuron, a concept may be represented by a direction across many neurons.

### 5.2 Superposition

Suppose we have a hidden vector with $d$ dimensions but more than $d$ concepts to represent.

$$
h=\sum_{i=1}^{m}a_i v_i
$$

$v_i$ is the direction of a concept and $a_i$ is its activation.

If $m>d$, all the directions cannot be orthogonal. But if the concepts rarely appear at the same time, we can still represent them in overlapping directions with less interference.

We can compare directions using cosine similarity:

$$
\cos\theta=\frac{v_i^Tv_j}{\|v_i\|\|v_j\|}
$$

When the cosine is close to zero, the directions are nearly perpendicular. In high dimensions, randomly chosen unit vectors are often nearly orthogonal. They are not perfectly orthogonal, so some interference is still possible.

This is similar to vector projections from my mathematical physics course.

### 5.3 Sparse autoencoder (SAE)

A sparse autoencoder tries to separate the concepts that are mixed together in the hidden vector.

Encoder:

$$
f=\mathrm{ReLU}(W_eh+b_e)
$$

Decoder:

$$
\hat h=W_df+b_d
$$

$h$ is the original hidden vector, $f$ contains the feature activations and $\hat h$ is the reconstructed vector.

We want to reconstruct $h$ using only a few active features.

$$
L=\frac{1}{N}\sum_{n=1}^N\left(\|h_n-\hat h_n\|^2+\lambda\|f_n\|_1\right)
$$

The first term measures reconstruction error and the second encourages sparsity. $\lambda$ decides how much we penalize the feature activations. We usually constrain decoder column norms so the model cannot avoid the sparsity penalty just by rescaling the weights. Other SAEs may use Top-K sparsity.

A sparse feature doesn't automatically have a clear meaning. We still need to test what activates it and whether changing it affects the original model.

In the notebook I use a known dictionary with three features in two dimensions to try sparse reconstruction. This is a small example of the idea, not a trained SAE.

## 6. Can we change a concept in the model? (slides 29–31)

We already discussed that a concept can be a direction in a hidden space. If we add that direction to a hidden vector, can we change the output?

$$
h'=h+\alpha v
$$

$v$ is the direction and $\alpha$ controls how strongly we add it. This is called activation steering.

We can get a direction from a linear probe or by subtracting two mean activation vectors:

$$
v=\bar h_{\mathrm{positive}}-\bar h_{\mathrm{negative}}
$$

For example, we can compare the average representations of positive and negative sentences.

The Golden Gate Claude experiment increased a feature related to the Golden Gate Bridge. The model then talked about the bridge much more often. It shows that changing internal features can affect the output.

A direction that is useful for classifying examples may not be the best direction for steering. We need to test that separately and also check if other abilities are affected.

## 7. Can we understand the reasoning? (slides 32–36)

### 7.1 Chain-of-thought monitoring

We can use a second model to check the reasoning produced by another model. It may detect errors or attempts to bypass rules that we cannot see from the answer alone.

But models may hide what they are doing. Making the written reasoning look better does not necessarily fix the behaviour. We should check the actual outputs and actions too.

### 7.2 Reasoning or rationalization?

Sometimes a model gives a good explanation after reaching an answer. Did it actually use those steps, or is it just giving a reason for an answer it already selected?

In physics also, a correct final answer is not enough. If I use the wrong equation but somehow get the right number, the solution is still wrong. I need to check the steps, units and assumptions.

### 7.3 Entropy

Entropy tells us how spread out the probabilities are.

$$
H(p)=-\sum_{i=1}^{V}p_i\log p_i
$$

With natural logs, the unit is nats. We take $0\log 0=0$.

If one token is almost certain, the entropy is low. If several tokens have similar probabilities, entropy is higher.

This connects with Gibbs entropy from statistical physics (PHY101):

$$
S=-k_B\sum_i p_i\log p_i
$$

Here $k_B$ is the Boltzmann constant. The equations look similar but the LLM entropy is not thermodynamic entropy.

High token entropy does not necessarily mean uncertainty about the answer. The model might only be choosing different words to explain the same thing. Low entropy doesn't guarantee a correct answer either.

### 7.4 Answer-distribution trajectories

Instead of checking the final answer only, we can check how the probabilities of different answers change during reasoning.

For candidate answers $a_1,\ldots,a_K$, at step $t$,

$$
p_t=(P(a_1\mid x,r_{1:t}),\ldots,P(a_K\mid x,r_{1:t}))
$$

$x$ is the question and $r_{1:t}$ is the reasoning up to that step. We can normalize the probabilities over the selected answers. We need to specify the candidates and how the probabilities are estimated.

The sequence $p_0,p_1,\ldots,p_T$ is the answer-distribution trajectory.

Suppose two models finally answer 18. One favoured 18 from the beginning. The other first favoured 12 and then changed to 18. Looking only at the final answer won't show this difference.

Also, $(0.8,0.1,0.1)$ and $(0.1,0.8,0.1)$ have the same entropy, but favour different answers.

The notebook gives a simple artificial example of this. We can think of it as the evolution of a probability vector, similar to the mathematical idea of following a state over time in physics. It is not a quantum state or a physical system.

The lecturer's paper on this topic is in reference [10].

## 8. What can we do next? (slides 37–42)

There are two broad approaches to interpretability. One is to understand as much of the internal mechanism as possible. The other is to use interpretability to solve specific problems such as debugging a model or checking its safety. We can work on both.

Some small project ideas:

- Check how a model copies repeated tokens or solves simple arithmetic.
- Compare two explanation methods on the same task.
- See how a concept appears during training.
- Compare interpretability for Nepali and English prompts.

For any experiment, I should start with a simple baseline and ask what result would show that my explanation is wrong.

### Learning resources

- [ARENA: Transformer interpretability](https://learn.arena.education/chapter1_transformer_interp/) — exercises.
- [Neuronpedia](https://www.neuronpedia.org/) — explore features and steering.
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) — Python tools for looking inside transformers.
- [BlueDot Technical AI Safety](https://bluedot.org/courses/technical-ai-safety), [MATS](https://www.matsprogram.org/apply) and [SPAR](https://sparai.org/) — courses and research programmes mentioned in the lecture.

The examples in my notebook use artificial data and small models. No LLM or real research data is required.

## References

1. Mar Gonzàlez I Català, *Interpretability of LLMs*, 7th Annual Nepal AI School (ANAIS), NAAMII, 29 December 2026, slides 1–42.
2. Ribeiro, Singh and Guestrin (2016), [Why Should I Trust You? Explaining the Predictions of Any Classifier](https://arxiv.org/abs/1602.04938).
3. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
4. Jain and Wallace (2019), [Attention is not Explanation](https://arxiv.org/abs/1902.10186).
5. Alain and Bengio (2016), [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644).
6. Meng et al. (2022), [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262).
7. Elhage et al. (2022), [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html).
8. Cunningham et al. (2023), [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600).
9. Turner et al. (2023), [Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248).
10. Gonzàlez I Català et al. (2026), [Answer-Distribution Trajectories: A Stochastic-Dynamics View of LLM Reasoning](https://arxiv.org/abs/2609.09030).
11. Tribhuvan University, [Curriculum of B.Sc. Four Year (Physics), 2015](https://media.collegeinfonepal.com/courses/curriculum_files/BSc_Physics_-_Tribhuvan_University_Syllabus__Course_Structure.pdf).
12. Olsson et al. (2022), [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895).
13. nostalgebraist (2020), [Interpreting GPT: the logit lens](https://www.greaterwrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).
14. Anthropic (2024), [Golden Gate Claude](https://www.anthropic.com/research/golden-gate-claude).
15. Baker et al. (2025), [Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation](https://arxiv.org/abs/2503.11926).
