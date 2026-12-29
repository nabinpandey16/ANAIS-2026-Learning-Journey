# Day 2 — LLM Alignment

**29 December 2026 | ANAIS 2026**  
**Nabin Pandey | B.Sc. Physics**

Lecture by Ashutosh Modi, Department of Computer Science and Engineering, IIT Kanpur.

A language model can predict text, but predicting text and answering a question properly are two different things. Alignment is about making the model behave in a more useful and reliable way. These notes cover how reinforcement learning and preference learning are used in this process.

## 1. How a language model is trained

There are three main stages, although the exact pipeline depends on the model.

| Stage | Main idea | Example |
| --- | --- | --- |
| Pre-training | Learn language by predicting tokens | Predict the next token of a paragraph |
| Mid-training | Continue training on more targeted data | Math, code, long documents or multilingual text |
| Post-training | Learn to follow instructions and preferences | Answer a question instead of just continuing its text |

For a sequence of tokens $w_1,w_2,\ldots,w_T$, the autoregressive probability is

$$
P(w_1,\ldots,w_T)=\prod_{t=1}^{T}P(w_t\mid w_{<t})
$$

The usual next-token loss is

$$
L=-\sum_{t=1}^{T}\log P_\theta(w_t\mid w_{<t})
$$

Here $\theta$ represents the model parameters. If the probability of the correct token is 0.8, the loss is about 0.223. If the probability is 0.1, the loss becomes 2.303. Minimizing this loss increases the probability of the correct tokens.

Mid-training is optional. It may change the data mixture or context length to improve particular capabilities. Post-training includes supervised fine-tuning (SFT), preference optimization, safety training and sometimes tool-use training. Learning preferences does not guarantee factual correctness.

## 2. Reinforcement learning (RL)

Suppose a robot is trying to reach a target. It does not receive a correct action for every step. Instead, it receives a reward when it reaches the target and a penalty for unnecessary movement. Over many trials it can learn a better way of moving.

The main parts of RL are:

- **Agent:** the decision maker.
- **Environment:** the system in which it acts.
- **State:** the current situation.
- **Action:** what the agent decides to do.
- **Reward:** numerical feedback.
- **Policy:** how actions are selected.
- **Value:** expected future reward.
- **Model:** a description of the environment's transition and reward dynamics, if available.

The agent observes $s_t$, chooses $a_t$ and receives $r_{t+1}$ and $s_{t+1}$.

### 2.1 Markov decision process (MDP)

An MDP can be written as $(S,A,P,R,\gamma)$. Here $S$ is the state space, $A$ the action space, $P$ the transition probability, $R$ the reward and $\gamma$ the discount factor. There is also an initial state distribution and a time horizon.

The Markov property means that the next state depends on the current state and action, not on the whole history once the current state is known.

$$
P(s_{t+1}\mid s_0,a_0,\ldots,s_t,a_t)=P(s_{t+1}\mid s_t,a_t)
$$

A state must contain enough information for this to hold. In a mechanical system, position alone may not be enough because velocity also affects the next position.

### 2.2 Return and discount factor

The discounted return from time $t$ is

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1}
$$

where $0\leq\gamma\leq1$. A smaller discount factor gives less importance to distant rewards. For rewards $[0,0,10]$ and $\gamma=0.9$, the return from the first step is $0+0.9(0)+0.9^2(10)=8.1$. With no discounting it is 10.

### 2.3 Policy, value and advantage

A policy $\pi(a\mid s)$ gives the probability of selecting action $a$ in state $s$.

$$
V^\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s]
$$

$$
Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid s_t=s,a_t=a]
$$

$V$ tells the expected return from a state, and $Q$ tells the expected return after choosing a particular action and then following the policy.

$$
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)
$$

The advantage compares one action with the average action at the same state.

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

For two equally likely actions with $Q$ values 4 and 8, the value of the state is 6. Their advantages are -2 and +2.

### 2.4 Bellman equations

The Bellman equation breaks a long-term problem into the reward now and the value of the next state.

$$
V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)[R(s,a,s')+\gamma V^\pi(s')]
$$

$$
Q^\pi(s,a)=\sum_{s'}P(s'\mid s,a)[R(s,a,s')+\gamma V^\pi(s')]
$$

A useful estimate of advantage is the temporal-difference residual:

$$
\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t)
$$

At a terminal state, the future value is zero. The notebook has a small example of value iteration in a simple environment.

### 2.5 Types of RL algorithms

| Type | Meaning | Examples |
| --- | --- | --- |
| Model-based | Use or learn the environment dynamics to plan | Planning using a transition model |
| Model-free | Learn from interactions without a separate transition model | Q-learning, REINFORCE |
| Value-based | Learn values and choose actions from them | DQN |
| Policy-based | Directly learn the action probabilities | REINFORCE |
| Actor-critic | Learn a policy and a value estimate together | PPO |
| On-policy | Mainly learn from recent samples of the current policy | REINFORCE, PPO |
| Off-policy | Can learn from data collected by another policy | Q-learning, SAC |

PPO uses a recent policy to collect samples and can reuse them for a limited number of updates.

### Connection with classical mechanics

In B.Sc. physics, motion can be described by position and momentum. For a spring of mass $m$ and spring constant $k$,

$$
\dot{x}=v,\qquad \dot{v}=-\frac{k}{m}x+\frac{F}{m}
$$

The state is $(x,v)$ and the action could be a controlled force $F$ in newtons. An RL agent could learn to bring the spring to rest using a reward that penalizes displacement, velocity and excessive force. This is a possible control problem, not a method for replacing Newton's laws. It connects with the mechanics and mathematical physics studied in PHY101 and PHY301.

## 3. RLHF: reinforcement learning from human feedback

For an LLM, it is difficult to write one exact mathematical rule for a good answer. Humans may prefer one response because it is correct, clear and follows the instruction.

A common RLHF pipeline is:

1. Start with a pre-trained language model.
2. Fine-tune it using instruction-answer examples.
3. Generate several answers to prompts and collect preferences.
4. Train a reward model from those preferences.
5. Optimize the language model using the reward while controlling how much the model changes.

In standard RL there can be many decisions with delayed rewards. For single-turn LLM alignment, the whole response can be treated as one action in a contextual bandit. The prompt is $x$, the response is $y$, and the policy is $\pi_\theta(y\mid x)$. At token level the state includes the prompt and generated prefix. Appending a selected token changes that prefix deterministically. The reward often comes at the end of the answer and $\gamma=1$ is common.

The reward model is not the same as the language model being trained. In a typical PPO setup there are a trainable policy, a frozen reference policy, a reward model and a critic (value function). Other algorithms may not need the critic or a separate learned reward model.

### Why can post-training work?

The elicitation idea is that a base model already has many useful capabilities and post-training helps bring them out in a suitable form. The superficial alignment hypothesis (LIMA) proposes that much of the knowledge comes from pre-training and alignment mainly changes the response style and format.

These are explanations, not universal laws. Post-training can also improve how models solve reasoning tasks. It is difficult to separate a change in style from an improvement in capability.

## 4. Instruction fine-tuning (IFT/SFT)

In SFT, the training data contains a prompt and a desired response. For example:

- Prompt: Explain why acceleration due to gravity has units of metres per second squared.
- Response: Acceleration is the change in velocity per unit time, so its unit is metres per second divided by seconds.

If $x$ is the prompt and $y=(y_1,\ldots,y_T)$ is the answer, the response-only loss is

$$
L_{\mathrm{SFT}}=-\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t})
$$

Prompt tokens are usually masked from this supervised loss when training with response-only labels; they still provide context. Fine-tuning can update all parameters or use small adapters such as LoRA. Rejection sampling selects good generated answers for further supervised training.

Good evaluation needs held-out questions, not only training loss. Instruction-following tests, human evaluation and model-based judges can be useful, but judges can be biased.

## 5. Reward modeling

### 5.1 Bradley–Terry (BT) model

For a given prompt, suppose $y_w$ is the preferred answer and $y_l$ is the less preferred answer. A reward model gives scalar scores $r_\phi(x,y)$.

$$
P(y_w\succ y_l\mid x)=\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))
$$

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

The negative log-likelihood for one pair is

$$
L_{\mathrm{BT}}=-\log\sigma(r_w-r_l)
$$

If the reward difference is 2, the predicted preference probability is about 0.881. The scores themselves do not have a unique zero; adding the same constant to both scores does not change the preference. A transformer with a scalar reward head is one common architecture. Its raw score is not itself a probability.

Example: Two answers explain Newton's second law. One gives the formula, meaning and units; the other confuses force with energy. A preference label can favor the first. Many such examples are needed to learn a useful reward.

### 5.2 Reward margin and ranking

If there is a margin $m\geq0$ representing how strongly the first answer is preferred, one variant uses

$$
L=-\log\sigma(r_w-r_l-m)
$$

This pushes the preferred answer's score further above the other one. It is only useful if the margin labels have meaning.

In InstructGPT-style training, several answers are ranked, then ordered pairs can be generated from the ranking. For 4 responses with a strict ranking there are 6 pairs. They share the same prompt and are not independent observations.

The Plackett–Luce model instead models the probability of a full ranking $y_1\succ y_2\succ\cdots\succ y_K$:

$$
P(\mathrm{ranking})=\prod_{i=1}^{K}\frac{e^{r_i}}{\sum_{j=i}^{K}e^{r_j}}
$$

For $K=2$, this reduces to Bradley–Terry.

### 5.3 Other reward models

| Model | What is scored | Example |
| --- | --- | --- |
| Preference reward | Relative quality of complete answers | Which explanation is clearer? |
| Outcome reward model (ORM) | Correctness of the final result | Does a program pass its tests? |
| Process reward model (PRM) | Intermediate reasoning steps | Is each algebraic step valid? |
| Generative reward model | A judgment generated in text, often with a verdict | Compare two candidate explanations |

An ORM may output a whole-response score or per-token estimates of outcome correctness, depending on its design. A PRM can produce a score at each marked step. Both can be trained using cross-entropy for binary correctness labels:

$$
L=-[c\log p+(1-c)\log(1-p)]
$$

Here $c$ is 1 for correct and 0 for incorrect. The training labels, whether human or automatic, can be wrong. Scoring a long solution with a mean versus its minimum step score can change which solution is selected.

For example, if a physics problem asks for the kinetic energy of a 2 kg body moving at 3 m/s, the result is 9 J. A solution could reach 9 J by an incorrect calculation. An outcome verifier may accept it, but a process verifier can check both the formula and substitution.

A generative judge can explain why it favors one answer. Swapping the order of answers is one way to test position bias. An AI judge is not automatically a reliable source of truth.

## 6. RLHF objective and KL divergence

If we optimize only the reward, the model may find ways to get a high score without being genuinely useful. A reference policy helps reduce extreme changes.

$$
J(\theta)=\mathbb{E}_{x,y\sim\pi_\theta}[r_\phi(x,y)]-\beta\mathbb{E}_x[D_{\mathrm{KL}}(\pi_\theta\mid\mid\pi_{\mathrm{ref}})]
$$

For a fixed prompt,

$$
D_{\mathrm{KL}}(p\mid\mid q)=\sum_y p(y)\log\frac{p(y)}{q(y)}
$$

$\beta$ controls the strength of the penalty. KL divergence is nonnegative, is zero when the two distributions are equal, and is not symmetric. The reference must have positive probability wherever the current policy has positive probability for the KL to be finite.

In an ideal finite-action example, maximizing the above objective gives

$$
\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}
$$

where $Z$ normalizes the probabilities. This looks mathematically similar to the Boltzmann distribution from statistical physics: the exponential favors higher reward rather than lower energy. This is a mathematical analogy, not physical temperature. For a uniform reference, $Z$ is proportional to a sum of exponential weights.

The notebook calculates this distribution for three possible answers with artificial rewards.

## 7. Policy gradient

Instead of selecting the best action directly, we can adjust $\theta$ to improve the expected reward.

For a one-step problem with reward $r(a)$,

$$
J(\theta)=\sum_a\pi_\theta(a)r(a)
$$

Using the identity

$$
\nabla_\theta\pi_\theta(a)=\pi_\theta(a)\nabla_\theta\log\pi_\theta(a)
$$

we obtain

$$
\nabla_\theta J=\mathbb{E}_{a\sim\pi_\theta}[r(a)\nabla_\theta\log\pi_\theta(a)]
$$

This is the log-derivative trick. It allows us to estimate the gradient by sampling actions instead of summing every possible action. The same idea applies to entire trajectories using their log-probabilities and returns. For language models,

$$
\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})
$$

The policy-gradient update is gradient ascent:

$$
\theta\leftarrow\theta+\alpha\widehat{\nabla_\theta J}
$$

where $\alpha$ is a positive learning rate. Unlike supervised learning, here the action is sampled from the policy, rather than always supplied as a target label.

### 7.1 REINFORCE and baselines

REINFORCE uses sampled returns (Monte Carlo) to estimate a policy gradient. The estimate can be noisy. An action-independent baseline $b(s)$ gives

$$
\widehat{g}=(G-b(s))\nabla_\theta\log\pi_\theta(a\mid s)
$$

Why can we subtract the baseline? For any fixed state,

$$
\mathbb{E}_{a\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a\mid s)]=0
$$

This follows by differentiating the sum of probabilities, which is 1. Thus a baseline independent of the sampled action does not change the expected gradient. It can reduce variance, although not every baseline reduces it in every setting.

Common choices include a running mean, a global batch mean, and a batch mean with standard-deviation normalization (REINFORCE++ style). A mean computed using the very sample being updated is not strictly independent of that sample; finite-batch normalization may change the estimator.

### 7.2 REINFORCE leave-one-out (RLOO)

For $K>1$ sampled responses to the same prompt, the baseline for response $i$ is the mean of the other rewards.

$$
b_i=\frac{1}{K-1}\sum_{j\neq i}r_j
$$

$$
A_i=r_i-b_i=\frac{K}{K-1}(r_i-\bar r)
$$

This provides a prompt-specific comparison without a learned critic. For rewards $[1,0,1,0]$, the RLOO advantages are $[2/3,-2/3,2/3,-2/3]$. More responses mean more sampling cost. The notebook compares gradient estimates with and without an independent baseline using a tiny bandit.

## 8. PPO: proximal policy optimization

If we take a large gradient step, an action probability may change too much at once. PPO uses a clipped surrogate objective to discourage this.

For a token or action sampled from the old policy,

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}
$$

$$
J_{\mathrm{clip}}=\mathbb{E}_t[\min(\rho_t A_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)]
$$

The old policy is the one used to collect the current batch. It is different from the frozen reference policy used for the KL penalty.

- If $A_t>0$, increasing the probability is encouraged, but gains stop above $1+\epsilon$.
- If $A_t<0$, decreasing the probability is encouraged, but gains stop below $1-\epsilon$.

For $\epsilon=0.2$, $\rho=1.5$ and $A=2$, the unclipped gain is 3 but the clipped objective is 2.4. For $\rho=0.5$ and $A=-2$, the objective is -1.6 rather than -1. PPO clipping is not a hard guarantee that all probability ratios stay within the interval.

A critic is often used to estimate advantages. A common method is generalized advantage estimation (GAE):

$$
\widehat{A}_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}
$$

$\lambda$ controls how much later residuals contribute. A full PPO implementation may also train the critic using squared value error, use entropy regularization and add a reference KL penalty. The notebook plots the clipped objective for both signs of advantage, not a full PPO training run.

## 9. Group relative policy optimization (GRPO)

Instead of training a separate critic, GRPO samples a group of responses to the same question and compares their rewards. If their rewards are $r_1,\ldots,r_K$,

$$
A_i=\frac{r_i-\bar r}{s_r+\epsilon}
$$

where $s_r$ is the standard deviation within the group. The same response-level advantage is often assigned to the tokens in that answer when using terminal rewards.

A simplified token-level objective is

$$
J_{\mathrm{GRPO}}=\frac{1}{K}\sum_i\frac{1}{T_i}\sum_t\min(\rho_{i,t}A_i,\mathrm{clip}(\rho_{i,t},1-\eta,1+\eta)A_i)
$$

A reference KL penalty can also be included, as in the original GRPO formulation. Here $T_i$ is the response length, $\eta$ the clipping width and $\rho_{i,t}$ the ratio of new to old token probability.

For rewards $[1,1,0,0]$, using population standard deviation gives advantages close to $[1,1,-1,-1]$. If all answers receive the same reward, the relative advantage is zero. The standard deviation normalization can affect how different prompts are weighted, and averaging by response length can also influence training. Removing a critic saves memory but several sampled completions are still needed.

## 10. Group sequence policy optimization (GSPO)

GRPO usually calculates a ratio for each token. GSPO calculates one length-normalized ratio for the response.

$$
s_i=\exp\left(\frac{1}{T_i}\sum_{t=1}^{T_i}\left[\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})-\log\pi_{\mathrm{old}}(y_{i,t}\mid x,y_{i,<t})\right]\right)
$$

This is the geometric mean of token ratios. It is not the ordinary product of ratios for the whole sequence.

The clipped objective uses $s_i$ rather than each individual token ratio:

$$
J_{\mathrm{GSPO}}=\frac{1}{K}\sum_i\min(s_i A_i,\mathrm{clip}(s_i,1-\eta,1+\eta)A_i)
$$

For token ratios $[0.8,1.25]$, the geometric mean is 1. The response-level ratio may be stable even when individual tokens have changed. Sequence-level clipping matches the granularity of the response reward, but it does not ensure every token is stable.

## 11. Direct preference optimization (DPO)

DPO can learn from chosen and rejected answers without a separate reward model or an online RL optimizer. The reference policy is still used.

Starting from the ideal KL-regularized policy in section 6, rearrange the equation:

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x)
$$

In a preference pair, both answers share the same prompt, so the normalization term cancels from the difference in rewards. Combining this with Bradley–Terry gives

$$
L_{\mathrm{DPO}}=-\log\sigma\left(\beta\left[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right]\right)
$$

DPO increases the relative preference for the chosen answer. The gradient is larger when the current model predicts the preference incorrectly. It does not need to generate fresh answers at each optimization step in standard offline DPO. The ideal-policy derivation assumes a particular reward/preference model; finite data and imperfect optimization do not guarantee the exact solution.

One limitation is **preference displacement**. Suppose the probabilities for a chosen, rejected and third answer change from $[0.5,0.4,0.1]$ to $[0.3,0.1,0.6]$. The chosen/rejected ratio increases, even though the probability of the chosen answer decreases. Comparing only the margin may miss this problem.

### Other direct alignment methods (short notes)

- REBEL: regresses relative policy log-ratios toward reward differences.
- Conservative DPO (cDPO): accounts for noisy preference labels using soft targets.
- IPO: uses a different objective for the preference gap, helping avoid excessively large margins.
- ODPO: uses an offset that can reflect different preference strengths.
- ORPO: combines supervised loss with an odds-ratio preference term, without a separate reference model.
- SimPO: uses length-normalized log-probabilities with a target margin, without a separate reference model.

These have different assumptions and training objectives. There is no single best method for every task.

## 12. How I could use preference learning

A possible application for my studies is a small physics question-answering assistant. Instead of rewarding only fluent writing, I could compare answers using criteria such as:

- Correct physical equation and units.
- Correct numerical result.
- Clear explanation of assumptions.
- No invented data or references.

I could create a small set of original physics questions, make paired example answers and label them using a rubric. A simple reward model could be compared with a basic answer verifier on held-out questions. Questions from the same problem template should not be treated as fully independent when splitting data.

For another general example, a coding assistant can be evaluated using executable unit tests. Passing tests is an outcome reward, but incomplete tests can be exploited. Human review is still useful for readability and correctness outside the tests.

These are possible applications. The companion notebook uses artificial scores and small probability distributions, not a trained language model or real human-feedback dataset.

## 13. Quick comparison

| Method | Main signal | Separate critic? |
| --- | --- | --- |
| SFT | Desired answer tokens | No |
| REINFORCE | Sampled return | No |
| RLOO | Return minus other responses' mean | No |
| PPO | Estimated advantage and clipped ratio | Usually |
| GRPO | Group-normalized advantage, token ratios | No |
| GSPO | Group advantage, sequence ratio | No |
| DPO | Offline preference pairs and reference probabilities | No |

A better training reward does not necessarily mean better answers in practice. Evaluation should include correctness, robustness, behavior outside the training data and the goals of the intended users.

## References

1. Ashutosh Modi, *LLM Alignment*, 7th Annual Nepal AI School (ANAIS), Kathmandu, 29 December 2026. Lecture: PDF pages 7–23 (training stages), 25–78 (RL), 80–112 (RLHF and SFT), 114–181 (reward models), 183–253 (policy gradients), 255–298 (PPO, GRPO, GSPO), 300–318 (direct alignment). PDF page numbers differ from slide numbers.
2. Nathan Lambert, [Reinforcement Learning from Human Feedback](https://rlhfbook.com/), the book used in the lecture.
3. Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
4. Ouyang et al. (2022), [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155).
5. Rafailov et al. (2023), [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).
6. Zhou et al. (2023), [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206).
7. Tribhuvan University, IoST Physics Subject Committee, [Curriculum of B.Sc. Four Year (Physics), 2015](https://media.collegeinfonepal.com/courses/curriculum_files/BSc_Physics_-_Tribhuvan_University_Syllabus__Course_Structure.pdf), for mechanics and statistical physics connections.
8. Ahmadian et al. (2024), [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740).
9. Shao et al. (2024), [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (GRPO).
10. Zheng et al. (2025), [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071).
