# Day 6 — Foundations of Reinforcement Learning

**ANAIS 2026 | 2 January 2027**  
**Nabin Pandey | B.Sc. Physics**

Session 1: Dr. Manoj Shakya, Kathmandu University — *Foundations of Reinforcement Learning*.

## 1. Reinforcement learning (slides 4–31)

Reinforcement learning (RL) is about learning to make decisions through interaction with an environment. In supervised learning the correct output is given during training. In RL the agent receives a reward for its action, but it is not directly told which action is correct.

An example is learning to balance a pendulum on a moving cart. A controller applies a force, observes the new position and angle of the pole, receives a reward and gradually learns which actions keep it balanced.

~~~mermaid
flowchart LR
    S["Current state"] --> A["Agent: choose action"]
    A --> E["Environment: apply action"]
    E --> R["Next state and reward"]
    R --> U["Learn from experience"]
    U --> S
~~~

| Term | Meaning |
|---|---|
| Agent | Decision-maker, such as a robot or controller |
| Environment | System in which the agent takes actions |
| State | Information about the current situation |
| Action | Decision taken by the agent |
| Reward | Numerical feedback after an action |
| Policy | Strategy for selecting actions |

At time $t$, the agent observes state $S_t$ and takes action $A_t$. The environment returns a new state $S_{t+1}$ and reward $R_{t+1}$. The policy may be deterministic (always selects one action for a state) or stochastic (selects actions according to probabilities).

The reward is immediate feedback. The objective is to maximize the expected cumulative reward, not just the reward from the next step.

### Cart-pole problem

The lecture uses an inverted pendulum attached to a cart.

$$
s=(x,\dot{x},\theta,\dot{\theta})
$$

- $x$: cart position (m).
- $\dot{x}$: cart velocity (m/s).
- $\theta$: pole angle (rad).
- $\dot{\theta}$: angular velocity (rad/s).

An action applies a horizontal force. A simple reward is +1 for each time step that the pole remains balanced. An episode ends when the pole falls or the cart leaves the allowed region.

A position-only state is not enough: two poles at the same angle may be moving in different directions. Position and velocity describe the motion more fully, as in classical mechanics.

### Other examples from the lecture

| Application | State | Action | Objective |
|---|---|---|---|
| Robot locomotion | Joint angles, positions and motion | Joint torques | Move forward while remaining upright |
| Atari or Go | Game screen or board | Game move | Increase score or win |
| Autonomous driving | Position, speed and traffic situation | Driving control | Navigate safely |
| Building energy control | Temperature, energy demand | Cooling and heating controls | Reduce energy use while maintaining comfort |
| Inventory management | Current stock and outstanding orders | Order quantity | Reduce shortage and storage cost |

The introduction also shows AlphaGo, reinforcement learning in the training of ChatGPT, tokamak plasma control, CERN's AWAKE experiment as a scientific context, data-centre cooling and research on clinical decision-making. These are examples of different sequential decision problems; not all use the same algorithm or reward. The lecture also mentions finance, recommendations, industrial control and communication networks.

## 2. Multi-armed bandit (slides 32–36)

Imagine three machines that produce random rewards. Their reward distributions are unknown. There is a limited number of times to try them, so choosing the best machine requires learning from observations.

- **Exploitation:** Select the action with the highest estimated reward.
- **Exploration:** Try a less familiar action to learn whether it might be better.

| Action | Observed mean reward | Number of observations |
|---|---:|---:|
| A | 8 | 100 |
| B | 9 | 2 |
| C | Unknown | 0 |

Action B has the highest observed average, but two observations are not enough to estimate its mean reliably. Trying B and C can provide useful information. Always exploring also wastes opportunities to use a good action.

For a simple bandit, the estimated reward of an action $a$ is the sample mean:

$$
\hat{\mu}_a=\frac{1}{N_a}\sum_{i=1}^{N_a}r_i
$$

where $N_a$ is the number of times action $a$ has been tried.

A measure of how much is lost by repeatedly selecting worse actions is expected cumulative regret:

$$
\mathrm{Regret}(T)=T\mu^{\ast}-\sum_{t=1}^{T}\mathbb{E}[R_t]
$$

Here $\mu^{\ast}$ is the largest true mean reward of any arm. Good exploration tries to reduce regret over time.

A simple exploration method is **epsilon-greedy**, where the agent selects a greedy action with probability $1-\epsilon$ and samples a random available action with probability $\epsilon$. The random choice may also select the best action. Epsilon can decrease during training when estimates improve, though changing environments may still require exploration.

## 3. Grid world and Markov Decision Process (slides 37–43)

In a grid world, each cell is a state and actions move the agent up, down, left or right.

- Deterministic transition: moving up always gives the same next state, given the current position.
- Stochastic transition: the action can produce different next states. A robot might slip left or right while trying to move up.

For example, an intended upward move could have probability 0.8 of going up, 0.1 of going left and 0.1 of going right. These are illustrative probabilities; their sum is 1.

The transition function is

$$
P(s'\mid s,a)=\Pr(S_{t+1}=s'\mid S_t=s,A_t=a).
$$

A Markov Decision Process (MDP) gives a mathematical description of this problem.

$$
\mathrm{MDP}=(S,A,P,R,\gamma)
$$

- $S$: set of states.
- $A$: set of actions.
- $P$: transition probabilities.
- $R$: reward function or distribution.
- $\gamma$: discount factor.

The **Markov property** means the current state gives enough information about the past for predicting the next state and reward, given the action.

$$
\Pr(S_{t+1},R_{t+1}\mid S_t,A_t,S_{t-1},\ldots)=\Pr(S_{t+1},R_{t+1}\mid S_t,A_t)
$$

Here the past includes observations, actions and rewards. This does not mean every real system is Markov when only a few variables are measured. For a physically moving pendulum, angle and angular velocity are usually more useful than angle alone.

### Robot car example from the lecture

A car wants to move far and quickly, but driving too fast can overheat it.

~~~mermaid
flowchart LR
    C["Cool"] -->|"Slow: 1.0, reward +1"| C
    C -->|"Fast: 0.5, reward +2"| C
    C -->|"Fast: 0.5, reward +2"| W["Warm"]
    W -->|"Slow: 0.5, reward +1"| C
    W -->|"Slow: 0.5, reward +1"| W
    W -->|"Fast: 1.0, reward -10"| O["Overheated"]
~~~

The arrows show the action, transition probability and reward. Driving fast from a cool state gives +2, but the same action when warm gives -10 and ends the episode. The best strategy depends on future rewards, not only the immediate reward.

## 4. Discounted rewards (slides 44–46, 49)

Rewards received further in the future can be given less weight. The discounted return is

$$
G_t=\sum_{k=0}^{\infty}\gamma^kR_{t+k+1}
$$

$$
G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots
$$

For a finite episode the sum stops at the end. For continuing tasks, a discount factor below 1 helps keep the sum of bounded rewards finite.

| Discount factor | Interpretation |
|---|---|
| 0 | Only the reward from the current action matters |
| 0.5 | Distant rewards lose weight quickly |
| 0.99 | Future rewards retain much of their weight |

Suppose action A gives 5 now and action B gives 10 after two more time steps, with no other rewards. For $\gamma=0.5$, action B has discounted value $10(0.5)^2=2.5$, so action A is better. For $\gamma=0.9$, the delayed reward becomes $10(0.9)^2=8.1$, so action B is better.

For a positive discount factor below 1, the weight $\gamma^k=e^{-\lambda k}$, where $\lambda=-\ln\gamma$. The mathematical form is similar to exponential decay. In RL, the decay represents a preference for rewards received earlier, not a physical process.

## 5. Value functions (slides 47–49)

A reward tells how good an immediate outcome is. A value function estimates how good a state or action is over time.

### State-value function

$$
V^\pi(s)=\mathbb{E}_{\pi}[G_t\mid S_t=s]
$$

This is the expected return when starting in state $s$ and following policy $\pi$.

### Action-value function (Q-function)

$$
Q^\pi(s,a)=\mathbb{E}_{\pi}[G_t\mid S_t=s,A_t=a]
$$

This is the expected return after choosing action $a$ in state $s$, then following the policy.

The state-value is the probability-weighted average of the action-values:

$$
V^\pi(s)=\sum_{a\in A}\pi(a\mid s)Q^\pi(s,a).
$$

For example, if slow and fast driving have illustrative Q-values of 8 and 2, and the policy selects them with probabilities 0.7 and 0.3,

$$
V^\pi(s)=0.7(8)+0.3(2)=6.2.
$$

The two actions are alternatives. Their Q-values should not be added directly. The equation is an expectation value, similar to averaging quantities over probabilistic states in statistical mechanics.

## 6. Bellman equation (slides 49–51)

The return can be split into the immediate reward and the discounted future return:

$$
G_t=R_{t+1}+\gamma G_{t+1}.
$$

Taking the conditional expectation given the current state and policy gives the Bellman expectation equation:

$$
V^\pi(s)=\mathbb{E}_{\pi}[R_{t+1}+\gamma V^\pi(S_{t+1})\mid S_t=s].
$$

The value of a state depends on the next reward and the values of possible future states. The Markov property allows the future return to be represented by the next state's value.

For discrete states and actions, the same equation can be written as

$$
V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)[R(s,a,s')+\gamma V^\pi(s')].
$$

Here $R(s,a,s')$ is the mean immediate reward for that transition.

For example, an action gives a reward of 3 and reaches a state with value 8. If the transition is deterministic and the policy always selects that action, then for $\gamma=0.5$,

$$
V^\pi(s)=3+0.5(8)=7.
$$

### Bellman optimality equation

The optimal action-value satisfies

$$
Q^{\ast}(s,a)=\mathbb{E}[R_{t+1}+\gamma\max_{a'}Q^{\ast}(S_{t+1},a')\mid S_t=s,A_t=a].
$$

The maximum selects the best possible action in the next state. This is the equation behind Q-learning. A policy that always selects the action with the largest optimal Q-value is optimal for the MDP.

## 7. Q-learning (slide 52)

Q-learning estimates optimal action-values by repeatedly interacting with the environment. The agent can start with a table of zeros. Every row represents a state and every column represents an action.

| State | Left | Right | Up | Down |
|---|---:|---:|---:|---:|
| S1 | 0 | 0 | 0 | 0 |
| S2 | 0 | 0 | 0 | 0 |
| S3 | 0 | 0 | 0 | 0 |

After each transition the selected entry is updated:

$$
Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)].
$$

- $\alpha$: learning rate.
- $r$: reward received.
- $s'$: new state.
- $\gamma$: discount factor.

The expression inside the square brackets is the temporal difference (TD) error. It is the difference between the new target and the current Q-value.

For a terminal state, there is no future reward, so the target is just $r$.

~~~mermaid
flowchart TD
    A["Initialize Q-table"] --> B["Reset to start state"]
    B --> C["Select action using epsilon-greedy policy"]
    C --> D["Apply action and observe reward and next state"]
    D --> E["Update selected Q-value"]
    E --> F{"Episode finished?"}
    F -->|No| C
    F -->|Yes| G{"More training episodes?"}
    G -->|Yes| B
    G -->|No| H["Select greedy actions from learned table"]
~~~

Suppose the old Q-value is 4, the reward is 2, the largest next-state Q-value is 10, $\gamma=0.9$ and $\alpha=0.1$.

$$
Q_{\mathrm{new}}=4+0.1[2+0.9(10)-4]=4.7.
$$

If the learning rate is zero, the table never changes. A large learning rate reacts quickly to new observations but may cause noisy estimates in stochastic environments.

Q-learning is off-policy: the agent can explore using an epsilon-greedy policy, while the update targets the greedy action. Convergence to the optimal Q-values in a finite stationary MDP requires suitable learning rates and enough exploration of state-action pairs.

A possible practical is a small grid world with positive reward at the goal, negative reward at an obstacle and a small cost per step. The learned policy can be compared with a random policy on fresh episodes, measuring success rate and mean episode return.

## 8. Deep reinforcement learning (slides 53–54)

A Q-table is useful for small discrete state spaces. A moving pendulum, however, has continuous angle and angular velocity. Dividing each of four state variables into 100 bins would already create $100^4=10^8$ states.

Instead of storing every value, a neural network approximates the Q-function:

$$
Q(s,a)\approx Q_\theta(s,a)
$$

For a Deep Q-Network (DQN), the input is the state and the output contains a score for every discrete action. The network weights are updated to reduce the difference between the predicted Q-value and the Bellman target.

~~~mermaid
flowchart LR
    S["State"] --> Q["Online Q-network"]
    Q --> A["Epsilon-greedy action"]
    A --> E["Environment"]
    E --> M["Store transition in replay buffer"]
    E --> S
    M --> B["Sample a batch"]
    B --> T["Target network: next-state values"]
    B --> L["Loss: predicted Q vs target"]
    T --> L
    Q -->|Predicted Q-values| L
    L --> U["Update online network"]
    U --> Q
    Q -.->|"Periodic weight copy"| T
~~~

The main components are:

- **Online Q-network:** Predicts the current action-values.
- **Experience replay:** Stores transitions and samples batches to reduce the dependence between consecutive observations.
- **Target network:** A separate copy of the network, updated periodically, to make the learning targets more stable.

For a nonterminal transition, the target is

$$
y=r+\gamma\max_{a'}Q_{\theta^-}(s',a'),
$$

where $\theta^-$ is the target network's weight set. If the transition ends the episode, $y=r$.

A common loss is

$$
\mathcal{L}(\theta)=\mathbb{E}[(y-Q_\theta(s,a))^2].
$$

The standard DQN uses discrete actions even when the state has continuous variables. For continuous control forces or torques, other methods such as TD3 or SAC may be more suitable.

## 9. Inventory and other RL algorithms (slides 55–59)

The newsvendor problem is a simple inventory decision under uncertain demand. Ordering too much leads to unsold stock, while ordering too little means missed sales. The lecture shows a reinforcement learning approach using PPO (Proximal Policy Optimization).

In the beer game, a retailer orders from a supply chain with uncertain demand and shipment delays. The state may include available stock, pending orders and customer demand. The action is the order quantity. The reward is related to inventory holding costs and unmet demand. The lecture presents a DQN approach for the retailer.

These examples show why a policy must consider delayed effects, not just current rewards.

| RL approach | Basic idea | Examples mentioned in the lecture |
|---|---|---|
| Model-free, value-based | Learn values directly from experience | Q-learning, DQN, C51, QR-DQN |
| Model-free, policy optimization | Learn the policy directly | Policy gradient, A2C/A3C, PPO, TRPO |
| Actor-critic | Learn a policy and a value function together | DDPG, TD3, SAC |
| Model-based | Use a known or learned model of the environment for planning | World models, I2A, MBMF, MBVE, AlphaZero |

HER (Hindsight Experience Replay) is also shown in the lecture's algorithm map. It is a way of relabelling experiences with achieved goals, rather than a separate basic Q-update rule. Distributional methods such as C51 and QR-DQN estimate a distribution of returns instead of only a mean. Actor-critic methods combine some ideas from policy learning and value learning, so these categories can overlap.

## 10. Challenges and tools (slides 58–61)

- **High-dimensional states and actions:** The number of possible combinations grows very quickly.
- **Reward shaping:** A poorly designed reward can encourage the wrong behaviour.
- **Sparse or delayed rewards:** It may take many actions before useful feedback arrives.
- **Sample efficiency:** Real interactions with robots or other systems can be expensive.
- **Interpretability:** The decisions of deep RL agents can be difficult to explain.

PyTorch can be used to build neural networks for RL. Stable-Baselines3 provides implementations of several RL algorithms, and Gym-style environments provide a common interface for states, actions, rewards and episode endings.

### Possible physics-related application: soil moisture control

As an additional study idea, an irrigation controller could use soil moisture, rainfall, temperature and a short weather forecast as the state. An action could be a fixed amount of irrigation (mm), with a reward that penalizes water use and plant water stress. A soil-water balance model could provide a synthetic environment.

For a fair test, compare the learned policy against a simple threshold-based irrigation rule on held-out rainfall and temperature sequences. Include physical limits on watering and soil water storage. An experiment using artificial weather cannot establish how well the policy would work on a real farm.

## Source

Dr. Manoj Shakya, Kathmandu University, *Foundations of Reinforcement Learning*, ANAIS 2026, 2 January 2027, slides 1–62.

The workflows are original diagrams based on the lecture concepts. The lecture also recommends Richard S. Sutton and Andrew G. Barto, *Reinforcement Learning: An Introduction*, second edition, and OpenAI's Spinning Up overview of RL algorithms.
