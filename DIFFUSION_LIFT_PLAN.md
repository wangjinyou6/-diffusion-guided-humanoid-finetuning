# 扩散模型引导的类人机器人运动策略微调

English subtitle:

```text
Diffusion-Guided Fine-Tuning for Humanoid Locomotion
```

## Goal

Turn the existing LIFT humanoid project into a personal extension:

**Diffusion-Guided Model-Based Fine-Tuning for Humanoid Locomotion**

Core idea:

- Keep LIFT's SAC pretrained policy and physics-informed world model.
- Train a low-dimensional diffusion action prior from SAC replay data.
- Use the diffusion prior as an actor action prior / regularizer during
  world-model fine-tuning, not as a replacement for the SAC actor.
- Compare original SAC-in-WM fine-tuning against diffusion-guided fine-tuning.
- After the diffusion comparison is complete, extend the target-simulator
  adaptation from the current MuJoCo Playground -> Brax setting toward an
  Isaac Sim target adapter.

This is inspired by Diffusion Policy, but adapted from visuomotor manipulation to low-dimensional humanoid locomotion.

## Practical Scope

This is an internship-oriented project. The goal is to show clear understanding,
reasonable engineering, and thoughtful experiments. It is acceptable if the final
numbers do not beat LIFT.

Do first:

- original SAC-in-WM fine-tuning baseline
- offline diffusion action prior
- world-model proposal evaluation
- diffusion actor-prior fine-tuning comparison

Do later only if time remains:

- residual / double-head world model
- Isaac Sim target-environment adapter

Do not start by rewriting the world model. A residual WM is a good idea, but it
is optional and should not block the diffusion MVP.

Current simulator status:

```text
Stage-1 pretraining source: MuJoCo Playground / MJX
Current Stage-3 target:     Brax T1LowDimSimFinetuneJoystick environment
Planned target extension:   Isaac Sim adapter
```

Algorithmically, Brax and Isaac Sim both play the role of `target dynamics`.
The model-based fine-tuning abstraction is the same:

```text
small target rollout -> update WM -> imagined rollout in WM -> update SAC actor
```

The difference is engineering and dynamics gap size. Isaac Sim requires an
adapter for robot assets, joint ordering, PD control, observation construction,
reward/done logic, and replay-buffer transition export.

## Background Mapping

Diffusion Policy:

- Conditions on observations.
- Generates a future action sequence.
- Uses receding-horizon control.
- Handles multimodal action distributions.

Our adaptation:

- Conditions on proprioceptive humanoid state, command, phase, and action history.
- Generates future 12-DoF joint target action sequences.
- Uses the generated actions as a prior or proposal inside LIFT fine-tuning.
- Uses the world model to evaluate or filter generated actions.

## Version Roadmap

### V0: Baseline Reproduction

Use existing LIFT outputs:

- Pretrained SAC policy from stage 1.
- Pretrained world model from stage 2.
- Original stage 3 sim2sim fine-tuning.

Record:

- `eval/episode_reward`
- reward collapse depth during early fine-tuning
- steps to recover to reward 90+
- environment interaction seconds = `env_steps * 0.02`
- action smoothness if available
- WM prediction plots

### V1: Reward-Shaped Baseline

Use the modified reward profile:

- Add light smoothness and energy costs.
- Add light safety costs.
- Relax over-strong foot-geometry penalties.
- Save fine-tuned policy checkpoints.

Compare with V0:

- Does early reward collapse become smaller?
- Does recovery to reward 90+ happen earlier?
- Does final reward remain close to or better than baseline?
- Are actions/feet trajectories smoother?

### V2: Offline Diffusion Action Prior

Train a diffusion model from stage-1 replay buffer.

Input condition:

- `state` or `wm_state`
- velocity command
- gait phase
- last action
- optional short observation history

Prediction target:

- future action sequence `a[t:t+H]`
- action dimension: 12
- horizon example: `H = 8` or `H = 16`

Training:

- Build dataset from `buffer_data/*.pkl`.
- Sample contiguous action sequences.
- Add Gaussian diffusion noise to action sequences.
- Train model to predict the noise.
- Loss: denoising MSE.

Metrics:

- action reconstruction MSE
- smoothness of generated actions
- command-conditioned behavior sanity check
- compare generated action statistics with SAC replay action statistics

This is the main personal contribution in the first version.

### V3: Diffusion Proposal Analysis in World Model

Use diffusion model to generate candidate action sequences during evaluation or model rollout.

Important clarification:

- The WM is not useful because actions must be random.
- The WM is useful because it can cheaply evaluate candidate action sequences.
- Candidate actions can come from random sampling, CEM, the SAC actor, actor
  with noise, diffusion, or mixtures.
- Diffusion is a proposal distribution hypothesis, not an assumption.
- Therefore V3 must compare diffusion proposals against non-diffusion proposal
  baselines under the same WM scorer.

Procedure:

1. Sample current state from `env_buffer`.
2. Generate `N` action sequences with a chosen proposal method.
3. Roll each sequence in the world model.
4. Score each sequence by predicted reward.
5. Optionally penalize high uncertainty.
6. Select top sequence or top transitions.
7. Log results first; only later insert into SAC/model replay buffer.

Purpose:

- Diffusion may provide diverse but plausible action candidates.
- World model acts as evaluator.
- This avoids replacing SAC actor too early.
- This can produce a useful project result even before changing SAC training.
- If the SAC actor proposal is stronger than diffusion, diffusion should not
  replace the actor. It should be treated as an auxiliary prior, filter, or
  minority rollout source.

Proposal baselines:

- random Gaussian / uniform actions
- SAC actor action repeated or rolled forward
- SAC actor + Gaussian noise
- diffusion action prior
- optional CEM starting from random or diffusion samples

Metrics:

- predicted return of diffusion proposals
- predicted return of baseline proposals
- actual short MuJoCo return for top-k WM-selected proposals
- WM predicted-vs-actual reward gap
- WM uncertainty of selected actions
- action smoothness
- percentage of proposals passing safety filters
- diversity among valid proposals

Validation logic:

- If diffusion has better top-k predicted and actual return, it is a useful WM
  proposal prior.
- If diffusion is smoother/safer but lower-return, it is useful as a safety or
  regularization prior.
- If the SAC actor baseline beats diffusion, keep actor rollout as the main
  Stage-3 mechanism and test diffusion as an actor prior / regularizer.
- If random or CEM beats diffusion, diffusion should be treated as an optional
  prior or initialization, not the main proposal method.
- If WM-selected actions fail in MuJoCo, the main bottleneck is WM reliability.

### V4: Diffusion as SAC Actor Prior

Use diffusion prior to regularize the SAC actor.

This is now the preferred integration. Do not replace actor-in-WM rollout.
Keep the original LIFT Stage-3 mechanism and add diffusion as a behavior prior.

Actor loss becomes:

```text
actor_loss_total = actor_loss_sac + lambda_prior * prior_loss
```

Possible prior losses:

```text
prior_loss = mean(||a_actor - a_diffusion||^2)
```

or:

```text
prior_loss = -log p_diffusion(a_actor | obs)
```

Start with MSE because it is simpler.

Purpose:

- SAC still optimizes reward through Q-values.
- Diffusion prior keeps actor close to plausible pretrained behavior.
- This may reduce early fine-tuning collapse.
- This may accelerate stable gait recovery during early target fine-tuning.
- The prior should be weak, decayed, or uncertainty-gated so it does not block
  later target-environment exploration.

Metrics:

- early reward collapse depth
- recovery speed
- final reward
- KL/MSE distance between actor and diffusion action
- action smoothness
- WM rollout uncertainty
- episode length / fall rate

Expected trade-off:

```text
stronger diffusion prior -> better early stability, less OOD exploration
stronger diffusion prior -> possible lower final optimality if target dynamics
                            require actions outside the source replay manifold
```

Recommended prior schedule:

```text
early stage:  medium prior weight
middle stage: linearly decay prior weight
late stage:   weak or zero prior weight
```

Optional advanced variant:

```text
lambda_prior = base_lambda * normalized(WM_uncertainty)
```

Interpretation:

- When WM uncertainty is high, actor actions are likely out-of-distribution, so
  the diffusion prior should pull exploration back toward the successful action
  manifold.
- When WM uncertainty is low, actor exploration can be freer.

Implement after V2 and V3 are working and the original baseline has been logged.

### V5: Isaac Sim Target Adapter

This is the planned extension after the diffusion-vs-baseline fine-tuning
comparison.

The current LIFT sim2sim path is:

```text
MuJoCo Playground / MJX pretraining -> Brax target fine-tuning
```

The planned extension is:

```text
MuJoCo/Brax source pipeline -> Isaac Sim target rollout adapter
```

Minimum adapter requirements:

- load or convert the T1 robot asset into Isaac Sim
- align joint names, joint order, limits, mass/inertia, and collision geometry
- implement the same 12-D action interface and PD-control semantics
- construct the same 47-D actor state and 57-D WM state
- align coordinate frames for base velocity, angular velocity, quaternion, and
  projected gravity
- implement reward and done logic compatible with the existing T1 task
- export Isaac Sim transitions in the existing replay format:

```text
observation["state"]
observation["privileged_state"]
observation["wm_state"]
action
reward
discount
next_observation
```

Implementation stages:

1. zero-shot SAC policy rollout in Isaac Sim
2. Isaac transition recorder / replay adapter
3. WM update using small Isaac Sim transition batches
4. SAC-in-WM target fine-tuning with Isaac-collected data
5. diffusion-guided actor-prior fine-tuning on the Isaac target setting

Do not claim full Isaac Sim results until this adapter is implemented and
validated. In documents and resumes before that point, use wording such as
"toward MuJoCo/Brax -> Isaac Sim target adaptation" or "supports extension to
Isaac Sim target environments."

### V6 Optional: Residual / Double-Head World Model

This is optional.

Motivation:

- LIFT already uses a physics-informed world model.
- A residual head can model contact effects, integration error, or unmodeled forces.
- An uncertainty head can estimate where WM rollouts are risky.

Simple first design:

```text
base_prediction = original_world_model(state, action)
residual = residual_head(state, action)
final_prediction = base_prediction + residual
```

Possible losses:

- next-state prediction loss
- residual magnitude regularization
- autoregressive rollout consistency loss
- optional uncertainty-weighted loss

Treat this as a separate ablation:

```text
Original WM vs Residual WM
```

Do not combine residual WM and diffusion integration in the first coding pass.

## Proposed File Structure

```text
diffusion_policy/
  __init__.py
  dataset.py
  networks.py
  diffusion.py
  train_action_prior.py
  eval_action_prior.py
  wm_proposal_eval.py
```

Optional later:

```text
world_model/residual_wm_networks.py
world_model/residual_wm_losses.py
```

## Implementation Steps

### Step 1: Dataset Loader

Create `diffusion_policy/dataset.py`.

Requirements:

- Load `buffer_data/*.pkl` from stage-1 logs.
- Extract `observation`, `action`, `next_observation`.
- Support sequence sampling.
- Return:
  - condition vector
  - action sequence

Initial condition choice:

```text
condition = current observation["state"]
target = future action sequence
```

Later condition choice:

```text
condition = observation["wm_state"] + command + phase + last_action
target = future action sequence
```

### Step 2: Diffusion Network

Create `diffusion_policy/networks.py`.

Start simple:

- MLP or small temporal Conv1D.
- Inputs:
  - noisy action sequence
  - diffusion timestep embedding
  - condition embedding
- Output:
  - predicted noise with same shape as action sequence

Do not start with a large Transformer.

### Step 3: Diffusion Utilities

Create `diffusion_policy/diffusion.py`.

Implement:

- noise schedule
- forward noising
- denoising sampling loop
- action clipping

### Step 4: Train Offline Action Prior

Create `diffusion_policy/train_action_prior.py`.

Inputs:

```bash
python diffusion_policy/train_action_prior.py \
  --data_path /root/gpufree-data/lift-logs/<stage1_run>/buffer_data \
  --save_dir /root/gpufree-data/lift-logs/diffusion_action_prior_v1
```

Outputs:

- model checkpoint
- training loss curve
- generated action samples
- action reconstruction metrics

### Step 5: Offline Evaluation

Create `diffusion_policy/eval_action_prior.py`.

Evaluate:

- reconstruction MSE
- generated action range
- action smoothness
- mean/std vs SAC replay actions

### Step 6: World-Model Proposal Evaluation

Create `diffusion_policy/wm_proposal_eval.py`.

Inputs:

- diffusion prior checkpoint
- pretrained WM checkpoint
- pretrained SAC policy checkpoint
- sample states from replay/env buffer

Evaluate:

- diffusion-generated sequences in WM
- predicted return
- safety/uncertainty filters
- compare against SAC actor action sequence

Do this before modifying SAC training.

### Step 7: Integrate as SAC Actor Prior

Modify `world_model/finetune_wm_ac.py` only after V2/V3 work.

Add optional config:

```text
use_diffusion_prior: bool
diffusion_prior_path: str
diffusion_prior_weight: float
```

Modify actor update:

```text
actor_loss_total = actor_loss_sac + lambda_prior * prior_loss
```

Start with small or scheduled `lambda_prior`, for example:

```text
lambda_prior = 0.01
```

Preferred first version:

```text
lambda_prior starts positive and decays across fine-tuning.
```

### Step 8: Diffusion-Guided Fine-Tuning Experiment

Run:

```text
Baseline:  original SAC-in-WM fine-tuning
Ours:      SAC-in-WM + diffusion actor prior
```

Control variables:

- same pretrained SAC checkpoint
- same pretrained WM checkpoint
- same target environment
- same random seeds if feasible
- same number of target interaction steps
- same evaluation frequency

Primary metrics:

- early reward collapse depth
- time / steps to recover stable gait
- reward AUC during early fine-tuning
- final reward
- episode length / fall rate
- forward velocity tracking
- action smoothness and saturation fraction
- WM rollout uncertainty

Interpretation:

- If diffusion improves early stability but final reward is lower, report the
  stability-vs-exploration trade-off and test weaker / decayed prior weights.
- If diffusion improves both early stability and final reward, it supports the
  main claim.
- If diffusion does not help, analyze whether the bottleneck is replay-prior
  quality, WM reliability, prior weight, or target dynamics gap.

### Step 9: Isaac Sim Adapter

Implement only after the diffusion baseline comparison is understood.

Target:

```text
MuJoCo/Brax -> Isaac Sim target adaptation
```

First success criterion:

```text
The pretrained SAC policy can run closed-loop in Isaac Sim with matched
observation and action semantics.
```

Second success criterion:

```text
Isaac Sim rollouts can be exported as transitions that the existing WM training
pipeline can consume.
```

### Step 10 Optional: Residual WM Ablation

Only do this after the diffusion prior pipeline is complete.

Add optional config:

```text
use_residual_wm: bool
residual_loss_weight: float
```

Keep the current WM interface unchanged. Compare:

- one-step prediction error
- autoregressive rollout error
- predicted reward error
- stage-3 reward curve

## Main Experiments

### Experiment A: Original SAC-in-WM Baseline

- Original reward.
- Original SAC+WM fine-tuning.
- Record baseline.

### Experiment B: Reward-v1

- Modified reward only.
- No diffusion.
- Tests reward shaping effect.

### Experiment C: Diffusion Prior Offline

- Train diffusion on stage-1 replay.
- No fine-tuning change.
- Tests whether diffusion learns plausible humanoid actions.

### Experiment D: Diffusion Proposal in WM

- Use diffusion-generated action candidates.
- Evaluate in WM.
- No SAC training change initially.
- Tests whether diffusion proposes high-quality action sequences.

### Experiment E: Diffusion Prior Regularized SAC

- Add actor prior loss / action-prior regularization.
- Compare with original SAC-in-WM under the same target setup.
- Tests whether diffusion reduces fine-tuning instability and accelerates
  stable gait recovery.

### Experiment E2: Prior Weight Ablation

Compare:

```text
lambda_prior = 0
small fixed prior
medium fixed prior
decayed prior
optional uncertainty-gated prior
```

Purpose:

- verify that any benefit comes from action-prior regularization
- identify whether strong priors over-constrain target exploration
- separate early stability gains from final-performance trade-offs

### Experiment F: Isaac Sim Target Adapter

- Start with zero-shot policy rollout in Isaac Sim.
- Export Isaac transitions in the current replay format.
- Update WM with small Isaac target data.
- Repeat SAC-in-WM vs diffusion-guided comparison if the adapter is stable.

### Experiment G Optional: Residual WM

- Original WM + reward-v1.
- Residual WM + reward-v1.
- Residual WM + diffusion proposal if time allows.
- Tests whether residual modeling improves WM rollout accuracy.

## Key Comparison Metrics

Use environment seconds:

```text
env_seconds = env_steps * 0.02
```

Report:

- initial reward
- minimum reward in first 10000 steps
- steps/env_seconds to recover above reward 90
- best reward
- final reward
- action smoothness
- torque/power/action-rate metrics
- WM prediction error
- qualitative gait video or plots

Minimum report table:

```text
Method | Min reward first 10k | Steps to reward 90+ | Env seconds to reward 90+ | Best reward | Final reward | Notes
```

Recommended methods:

```text
LIFT baseline
Diffusion prior offline evaluation
Diffusion WM proposal evaluation
SAC-in-WM + diffusion actor prior
Diffusion actor prior with decayed lambda
Isaac Sim target adapter, if implemented
Residual WM, optional
```

## Expected Claim

If successful:

> Diffusion action priors learned from large-scale SAC replay can provide
> plausible, smooth, state-conditioned action manifolds for humanoid locomotion.
> When used as a weak or scheduled prior on the SAC actor during world-model
> fine-tuning, they may reduce out-of-distribution actor exploration, lower
> model-exploitation risk, reduce early reward collapse, and accelerate stable
> gait recovery without discarding the pretrained SAC controller.

Expected limitation:

> A strong diffusion prior can over-constrain actor exploration and reduce final
> target-environment optimality. This should be reported as a
> stability-vs-exploration trade-off and addressed with prior-weight decay or
> uncertainty-gated regularization.

If results are not better:

> This still demonstrates a complete attempt to transfer Diffusion Policy ideas from visuomotor manipulation to low-dimensional humanoid locomotion. Negative results can be analyzed through action smoothness, distribution mismatch, WM rollout error, and early fine-tuning instability.

## Recommended Final Story

Use this story for internship interviews:

```text
I reproduced LIFT's SAC + physics-informed WM pipeline for humanoid locomotion,
where the pretrained SAC policy is first learned in MuJoCo Playground and then
adapted in a Brax target environment through model-based fine-tuning. The core
benefit of the WM is that only limited target-environment rollouts are needed
to update the model, while most policy improvement can happen through imagined
rollouts, reducing dangerous or expensive target-environment exploration.

I observed that early fine-tuning can collapse when the WM is still adapting and
the actor explores out-of-distribution actions inside the model. To address
this, I trained a state-conditioned diffusion action prior from SAC replay. The
diffusion model is not used to replace the actor; it regularizes actor
exploration toward plausible multi-step humanoid action sequences. The main
experiment compares original SAC-in-WM fine-tuning against diffusion-guided
actor-prior fine-tuning on early collapse, recovery speed, final reward, action
smoothness, and WM uncertainty. After this comparison, the same abstraction can
be extended toward an Isaac Sim target adapter.
```

Main deliverables:

- explanation of LIFT's three stages
- reward-v1 implementation
- diffusion action prior implementation
- offline action prior evaluation
- WM proposal evaluation
- comparison table and plots
- diffusion actor-prior fine-tuning comparison

Stretch deliverables:

- Isaac Sim target adapter
- residual / double-head world model
