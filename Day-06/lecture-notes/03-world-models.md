# Day 6 — World Models for Reasoning and Control

**ANAIS | 2 January 2027**  
**Nabin Pandey | B.Sc. Physics**

Session 3: Dr. Saurav Jha, Mila — Quebec AI Institute.

## Concept map

~~~mermaid
flowchart TD
    W["World models"] --> P["Planning and control"]
    W --> R["Representation"]
    W --> D["Dynamics"]
    P --> C["Objective and action search (CEM)"]
    P --> A["Policy or VLA"]
    R --> V["Reconstruction: VAE"]
    R --> S["Semantic features: JEPA, DINO, SigLIP"]
    D --> M["Memory: RNN and RSSM"]
    D --> T["Video prediction: causal DiT"]
    C --> E["Evaluate world model"]
    A --> E
    V --> E
    S --> E
    T --> E
    E --> Q["Visual fidelity, action information, task success"]
~~~

A world model learns how an environment changes. A policy decides what action to take, while a world model predicts what may happen after that action. Good predictions are useful only if they preserve enough information for the task.

## 1. Why world models? (slides 5–10)

In many text-based tasks, feedback is quick and mistakes can be corrected easily. In a real physical environment, a wrong decision may be expensive or difficult to reverse. Driving and robotics are examples.

An LLM agent can propose an action for a given state and goal. A world model can predict its consequences before the action is taken:

$$
P(s_{t+1}\mid s_t,a_t,h_t)
$$

- $s_t$: current state.
- $a_t$: proposed action.
- $h_t$: memory of previous observations and actions.
- $s_{t+1}$: possible next state.

The model estimates a distribution of possible outcomes. It does not necessarily know the true laws of the environment. The difference between a simulated environment and the actual physical environment is called the **sim-to-real gap**. A good simulation can reduce the amount of real-world trial and error, but predictions still need to be checked against reality.

A familiar example in physics is the state of a pendulum. Its angle and angular velocity are needed to predict its motion. Newton's laws can provide a known dynamics model; a learned world model instead estimates the dynamics from observations and actions.

## 2. Objective-driven planning (slides 11–12)

Predicting the next state is not enough. The agent also needs an objective, such as moving an object to a particular location.

For a simple one-step deterministic prediction, the best action minimizes a cost:

$$
a^{\ast}=\arg\min_a C(\hat{s}_{t+1}(a))
$$

Here $C$ measures how far the predicted outcome is from the desired one. With uncertain outcomes, the expected cost can be used instead. In a longer planning problem, a sequence of actions is evaluated over several future steps.

The **Cross-Entropy Method (CEM)** is a gradient-free way of searching for actions. Sample candidate action sequences, predict their outcomes, keep the best ones and update the sampling distribution using those candidates. Repeat until a good sequence is found. The first action can then be executed and the plan updated after a new observation. This is model predictive control (MPC).

~~~mermaid
flowchart LR
    O["Current observation"] --> W["World model"]
    A["Sample action sequences"] --> W
    W --> F["Predict future states"]
    F --> C["Calculate cost"]
    C --> K["Keep best candidates"]
    K --> U["Update action distribution"]
    U -->|More search| A
    K -->|After search| X["Execute first action"]
    X --> O
~~~

Early visual MPC predicted future images directly. A 256 by 256 RGB frame contains 196,608 values. Repeatedly predicting future frames for many candidate actions is expensive. A smaller representation can make this search easier.

## 3. Latent action-conditioned world model (slides 13–19)

The classic World Models paper by Ha and Schmidhuber introduced an architecture with three parts: Vision (V), Memory (M) and Controller (C).

~~~mermaid
flowchart TD
    O["Image observation"] --> V["Vision encoder (V)"]
    V --> Z["Latent state z"]
    Z --> M["Memory and dynamics (M)"]
    H["Previous memory and action"] --> M
    M --> F["Predicted next latent state"]
    M --> S["Current memory"]
    Z --> C["Controller (C)"]
    S --> C
    C --> A["Action"]
    A --> E["Environment"]
    E --> O
    A -->|Next prediction| M
~~~

### Vision (V): spatial information

A variational autoencoder (VAE) compresses the observation $x$ into a latent variable $z$. Instead of directly maximizing the intractable marginal log likelihood, it maximizes the evidence lower bound (ELBO):

$$
\log p_{\theta}(x)\geq
\mathbb{E}_{q_{\phi}(z\mid x)}[\log p_{\theta}(x\mid z)]
-D_{\mathrm{KL}}(q_{\phi}(z\mid x)\Vert p(z))
$$

The first term measures reconstruction quality as an expected log likelihood. The KL term regularizes the latent distribution towards the prior. The encoder $q_{\phi}$ estimates a distribution over latent states, while the decoder $p_{\theta}$ reconstructs the observation.

### Memory (M): temporal information

The memory model predicts the future latent state based on the current latent, action and previous memory:

$$
P(z_{t+1}\mid z_t,a_t,h_t)
$$

The original model uses a recurrent neural network (RNN) with a mixture of Gaussians for the next latent distribution. A single image of a moving object may not reveal its velocity. Previous observations help describe its motion.

### Controller (C): action selection

$$
a_t\sim\pi(a_t\mid z_t,h_t)
$$

The original controller is a small fully connected layer. The vision and memory models are trained first, and the controller is trained afterwards. The lecture shows car racing and VizDoom examples, including a comparison with memory removed in car racing.

## 4. Recurrent state-space models (slides 20–23)

A problem with the early model is that the RNN sees encoded real observations during training. During an imagined rollout, it instead sees its own predicted latents. A small mistake can become larger after many prediction steps. This is a form of exposure bias.

The Recurrent State-Space Model (RSSM) combines a deterministic memory state $h_t$ with a stochastic latent state $z_t$:

$$
h_t=f(h_{t-1},z_{t-1},a_{t-1})
$$

$$
z_t\sim p(z_t\mid h_t)
$$

During training, an observed frame helps estimate a posterior $q(z_t\mid h_t,o_t)$. A KL divergence aligns it with the prior $p(z_t\mid h_t)$. During imagination, the prior generates the next latent without needing a new real observation. Observation and reward prediction losses train the representation and dynamics; the deterministic path carries temporal information.

The policy can choose actions inside the predicted environment, forming a closed loop. Training on noisy or self-generated context is another way of exposing a model to its own errors. RSSMs help address the training-inference mismatch, but prediction errors can still accumulate.

~~~mermaid
flowchart LR
    A["Latent state and memory"] --> B["Policy chooses action"]
    B --> C["RSSM updates memory"]
    C --> D["Sample next latent from prior"]
    D --> A
    D --> R["Predict observation and reward"]
~~~

## 5. Generative video world models (slides 24–30)

Modern models can learn from large collections of videos instead of only a single game. The lecture shows examples from driving, robots and interactive video environments: Seoul world model, NVIDIA DreamZero, Waymo world model and Google Genie.

A useful distinction is between generating how a scene looks, simulating its dynamics and planning actions. A realistic-looking video is not necessarily a physically correct simulation. For control, the changes in the scene must also be consistent with the action and environment.

| Model | Input | Typical output |
| --- | --- | --- |
| LLM | Text | Text |
| VLM (vision-language model) | Image and text | Text about the image |
| VLA (vision-language-action model) | Image and instruction | Robot action |
| Action-conditioned world model | Previous observations and actions | Predicted future observations |

Robotics data contain sequences of observations with action labels. Examples in the lecture include Open X-Embodiment, Bridge V2, DROID and SOAR. The observations can include several camera views. An action vector can contain three position changes, three orientation changes and a gripper command.

The architecture has evolved from a VAE, RNN and small controller to a pretrained encoder, a diffusion transformer for dynamics and a VLA acting as the policy. In the original model, the latent and memory feed the controller. In the modern example, the world model can generate frames on which a VLA policy can be tested.

## 6. Vision-language-action models (slides 31–32)

A VLA takes a camera image and a language instruction, such as picking up a cup, and returns robot actions. The lecture uses OpenVLA as an example. Visual features are projected into a language model, which predicts action tokens. These tokens are converted back to numerical commands.

A possible robot action has seven components:

$$
a_t=(\Delta x,\Delta y,\Delta z,\Delta\phi,\Delta\theta,\Delta\psi,g)
$$

The first three are position changes (m), the next three are orientation changes (rad), and $g$ is the gripper command. The exact convention depends on the robot and dataset.

The lecture contrasts a small task-specific 2018 controller (867 parameters for car racing) with the 7-billion-parameter OpenVLA model. VLA policies can learn several tasks by imitating robot demonstrations rather than training a separate small controller for each task.

## 7. Diffusion transformers for dynamics (slides 33–38)

A diffusion transformer (DiT) learns to remove noise from latent representations using transformer blocks. In a common formulation, Gaussian noise $\epsilon$ is added to a clean latent $z_0$:

$$
z_n=\sqrt{\bar{\alpha}_n}z_0+\sqrt{1-\bar{\alpha}_n}\epsilon
$$

Here $n$ is the diffusion noise step (different from the physical time $t$) and $\bar{\alpha}_n$ sets the signal and noise levels. The network learns to predict the added noise (or an equivalent denoising target). During generation, repeated denoising produces a new latent.

The action is provided as a conditioning signal. Adaptive layer normalization (adaLN) uses the diffusion step and action embedding to scale, shift and gate features inside the transformer. The same current scene can therefore produce different predicted futures for different actions.

For video, the transformer processes spatial and temporal information:

- Spatial attention: a patch can attend to the other patches of its frame.
- Causal temporal attention: a frame can use present and earlier frames, not future frames. This prevents future information from being used to predict the past.

The lecture compares a VAE with modern video representations: a 256 by 256 RGB image has 196,608 pixel values, while a 32 by 32 by 4 latent has 4,096 values, a 48-fold reduction in the number of elements.

~~~mermaid
flowchart TD
    O["Past camera frames"] --> E["Frozen visual encoder"]
    E --> L["Past latents"]
    A["Robot action sequence"] --> D["Causal diffusion transformer"]
    L --> D
    N["Noise for next frame"] --> D
    D --> Z["Predicted next latent"]
    Z --> L
    Z --> X["Decoder"]
    X --> F["Imagined future frame"]
    F --> P["VLA policy"]
    G["Task instruction"] --> P
    P --> A
~~~

Training uses real frames paired with actions. During an autoregressive rollout, the predicted latent is added to the history and the next action is used to predict another frame.

## 8. Reconstruction versus semantics (slides 39–43)

A VAE is usually trained to reconstruct pixels. However, a useful robot representation should also retain object identities, motion, spatial relations and details needed for actions.

An object outside the training distribution (OOD) can lead to unrealistic predictions. The lecture shows VAE-based video rollouts where the model hallucinates objects after distractors are introduced.

Semantic representations aim to retain meaningful features:

| Encoder | Main idea |
| --- | --- |
| VAE | Compact latent trained for reconstruction |
| VA-VAE | VAE with visual feature alignment |
| SigLIP | Image-text representation learned with a sigmoid-based alignment objective |
| DINO / Web-DINO | Self-supervised visual representations |
| V-JEPA | Predict representations of masked regions of video instead of reconstructing every pixel |

The research presented in the lecture, *Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models*, compares six candidate encoders (SD3 VAE, VA-VAE, Cosmos CI, V-JEPA 2.1, Web-DINO and SigLIP 2). A frozen encoder represents past frames; an optional adapter reduces the feature dimension; a latent DiT predicts future states; a decoder reconstructs frames.

The experiments evaluate more than how a video looks.

| Evaluation | What it measures |
| --- | --- |
| Policy / planning | VLA task success, success with OOD changes, CEM action error |
| Visual fidelity | Similarity and quality of generated images and videos |
| Latent quality | Recoverability of actions, task success classification and encoder-decoder ceiling |

SSIM (higher) measures structural similarity. PSNR (higher) measures pixel reconstruction quality. LPIPS (lower) measures perceptual distance. FID and FVD (lower) compare distributions of generated and real image or video features. Optical flow can also test whether predicted motion is consistent.

## 9. Results discussed in the lecture (slides 44–51)

These are observations from the presented robotic world model experiments, not results from a separate experiment.

- Semantic encoders such as V-JEPA 2.1, Web-DINO and SigLIP 2 gave stronger action recovery and task-success classification than the VAE-like encoders in the DiT-S comparison.
- V-JEPA 2.1 also performed well on the visual fidelity comparison (SSIM and FVD) and was more robust to distracting OOD objects.
- The semantic representations showed less degradation when extra camera views were introduced.
- All models accumulated errors as rollouts became longer. The encoder-decoder ceiling measures how well real frames can be reconstructed without using the world model. Comparing predicted frames with this ceiling helps separate encoder limitations from dynamics prediction errors.
- Increasing the DiT backbone size improved VAE results on some visual measures, including FID and FVD. Semantic encoders still performed well on policy and latent measures.

A sharp image does not necessarily mean the model understands an action. The results suggest that useful representations for control need to preserve both visual information and the effects of actions. They are specific to the datasets, models and tests presented.

## 10. Representation autoencoders and high-dimensional diffusion (slides 53–57)

Semantic encoders can have many more latent features than VAEs. In the lecture's example, a DINOv2 representation has dimensions 16 by 16 by 768, giving 196,608 values — the same number as the original 256 by 256 RGB image, but with a different meaning.

The **ambient dimension** is the number of coordinates used to represent the data. The **intrinsic dimension** is the number of independent variables needed to describe it. A trajectory of a pendulum in a high-dimensional video can still have a low intrinsic dimension.

Representation autoencoders (RAEs) combine a pretrained representation encoder with a learned decoder. The encoder preserves semantic features, but high-dimensional latents can make diffusion difficult.

The lecture discusses two approaches:

- Use a shallow, wide denoising head so the network has enough width to represent the latent features. Shift the noise schedule to account for the high-dimensional representation.
- Use adapters (e.g. P/S-VAE and SemanticGen) to reduce the ambient dimension while keeping useful semantic information and allowing reconstruction.

A noise schedule shift shown in the lecture is

$$
t_m=\frac{\alpha t_n}{1+(\alpha-1)t_n}
$$

where $t_n$ is the original noise-time value and $\alpha$ controls the shift. With $\alpha=1$, the schedule stays unchanged. The shift can increase the noise level under the lecture's noise-time convention. The adapters can be trained using pixel reconstruction, semantic feature reconstruction and KL regularization.

## 11. Inverse dynamics model (slides 58–60)

A forward world model predicts future states given actions. An inverse dynamics model (IDM) estimates the actions that could have produced a sequence of states.

$$
(z_t,z_{t+1},\ldots,z_{t+K})\longrightarrow
(\hat a_t,\ldots,\hat a_{t+K-1})
$$

There are $K+1$ latent states for $K$ intervening actions. If the representation loses motion information, reconstructing the actions becomes more difficult.

~~~mermaid
flowchart TD
    R["Held-out robot video"] --> E["Frozen encoder"]
    E --> L["Real-frame latents"]
    E --> W["Action-conditioned DiT rollout"]
    W --> P["Predicted latents"]
    L --> I["Inverse dynamics model"]
    P --> I
    I --> A["Estimated actions"]
    A --> V["Compare with recorded actions"]
    G["Ground-truth robot actions"] --> W
    G --> V
    V --> C["Action error and correlation"]
~~~

The IDM on encoder latents provides a reference ceiling for recoverable action information. Testing on predicted latents shows how much action information is retained after world-model prediction.

The lecture also uses canonical correlation analysis (CCA) to find directions in the IDM features that are most correlated with the recorded actions. A two-dimensional projection helps visualize trajectories on held-out episodes. The final slide reports a stronger action-space visualization for V-JEPA and Web-DINO, followed by SigLIP 2, Cosmos/VA-VAE and VAE in this experiment.

## Possible application: soil moisture prediction

A simpler, physically meaningful world model does not need a video transformer. For example, a synthetic soil-water balance could use the state $S_t$ (soil-water storage in mm), rainfall $P_t$, irrigation $I_t$, evapotranspiration $ET_t$ and drainage or runoff $D_t$ (all in mm per time step):

$$
S_{t+1}=S_t+P_t+I_t-ET_t-D_t
$$

The state is constrained by physical soil capacity and the terms must maintain a consistent water balance. A learned correction or dynamics model could predict soil-water storage under different rainfall and irrigation scenarios. An irrigation policy could compare predicted water stress with water use.

This is a possible study extension, not a completed experiment or part of the lecture's robotic benchmarks. A simple bucket model would be a useful baseline, and testing on held-out weather sequences would be necessary before applying it to a real location.

## References

- Saurav Jha, *World Models for Reasoning and Control*, ANAIS, 2 January 2027, slides 1–60.
- Ha and Schmidhuber, *World Models* (2018).
- Ebert et al., *Visual Foresight: Model-Based Deep Reinforcement Learning for Robotic Control* (2018).
- Hafner et al., *Learning Latent Space Dynamics for Planning from Pixels* (2019).
- Peebles and Xie, *Scalable Diffusion Models with Transformers* (2023).
- Nilaksh, Jha, Zholus and Chandar, *Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models*, research presented in the lecture.

The concept map and workflows are original summaries of the lecture.
