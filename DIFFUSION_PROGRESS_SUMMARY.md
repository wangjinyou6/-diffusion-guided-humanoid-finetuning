# Diffusion LIFT Progress Summary

## Current Agreed Direction

Project title:

```text
扩散模型引导的类人机器人运动策略微调
Diffusion-Guided Fine-Tuning for Humanoid Locomotion
```

The project is based on LIFT-Humanoid and extends its original pipeline:

```text
Stage 1: SAC policy pretraining in MuJoCo Playground / MJX
Stage 2: physics-informed probabilistic ensemble world model training
Stage 3: model-based fine-tuning in the current Brax target environment
Ours:    diffusion action prior regularizes actor exploration during Stage 3
```

Important clarification:

```text
Diffusion is not replacing the SAC actor.
Diffusion is used as an action prior / regularizer for the SAC actor.
The actor still optimizes reward through SAC Q-values.
The WM still evaluates imagined transitions and provides model-based data.
```

Current sim2sim status:

```text
Current implemented target: MuJoCo Playground -> Brax
Planned later extension:    MuJoCo/Brax -> Isaac Sim target adapter
```

Brax and Isaac Sim play the same algorithmic role as target dynamics, but Isaac
Sim requires extra engineering: robot asset import, joint order alignment, PD
control matching, observation construction, reward/done logic, coordinate-frame
alignment, and replay transition export.

## Final Experiment Plan

Primary baseline:

```text
Original SAC-in-WM model-based fine-tuning
```

Primary method:

```text
SAC-in-WM + state-conditioned diffusion action prior
```

Diffusion-prior hypothesis:

```text
During early fine-tuning, the WM is still adapting to the target dynamics and
the SAC actor may explore out-of-distribution actions inside the WM. These OOD
actions can amplify model error, bias the critic, and cause early policy
collapse. A diffusion prior trained from successful SAC replay can keep actor
exploration closer to the plausible locomotion action manifold, reducing early
collapse and accelerating stable gait recovery.
```

Expected benefit:

- lower early reward collapse depth
- faster stable gait recovery
- smoother and less saturated actions
- lower WM rollout uncertainty
- improved early reward AUC

Expected limitation:

- if the prior is too strong, actor exploration in the target environment can
  be over-constrained
- this may improve early stability but reduce final target-environment
  optimality
- therefore the correct interpretation is a stability-vs-exploration trade-off

Recommended integration:

```text
actor_loss_total = actor_loss_sac + lambda_prior * prior_loss
```

Preferred schedule:

```text
early fine-tuning:  moderate prior weight
middle fine-tuning: decay prior weight
late fine-tuning:   weak or zero prior weight
```

Optional advanced variant:

```text
lambda_prior = base_lambda * normalized(WM_uncertainty)
```

Rationale:

- if WM uncertainty is high, actor actions are likely OOD, so prior should be
  stronger
- if WM uncertainty is low, actor should be freer to adapt to target dynamics

## Comparison Metrics

Use the same pretrained SAC checkpoint, pretrained WM checkpoint, target
environment, evaluation schedule, and target interaction budget whenever
possible.

Core metrics:

- `eval/episode_reward`
- `eval/avg_episode_length`
- `eval/episode_forward_vel`
- early collapse depth
- steps / walltime to recover stable gait
- early reward AUC
- final reward
- action smoothness
- action saturation fraction
- WM rollout uncertainty, e.g. `generate_model/model_output_std_totalmean`
- model training loss / eval loss

Interpretation:

- diffusion better early and better final: supports the main claim
- diffusion better early but worse final: prior improves stability but limits
  target exploration; test weaker / decayed / uncertainty-gated prior
- diffusion no better: analyze replay-prior quality, WM reliability, prior
  weight, and target dynamics gap

## Later Isaac Sim Extension

Do this after the current baseline and diffusion-guided comparison are
understood.

Steps:

1. run the pretrained SAC policy closed-loop in Isaac Sim
2. align action interface, PD gains, joint order, and control frequency
3. construct the same 47-D actor state and 57-D WM state
4. export Isaac Sim rollouts as the existing transition format
5. update WM with small Isaac target batches
6. repeat SAC-in-WM vs diffusion-guided fine-tuning

Resume-safe wording before implementation:

```text
面向 MuJoCo/Brax -> Isaac Sim 的 Sim-to-Sim 策略微调
```

Do not claim completed Isaac Sim results until the adapter is implemented and
validated.

## Current Goal

We are extending LIFT with an offline diffusion action prior:

```text
Diffusion-Guided Model-Based Fine-Tuning for Humanoid Locomotion
```

The stage-1 SAC policy and replay buffer already exist. We do not retrain SAC
stage 1. We use its saved `buffer_data/*.pkl` to train a diffusion model that
generates plausible future humanoid action sequences conditioned on the current
proprioceptive state.

## Why Diffusion Is Useful For The World Model

The world model (WM) is not useful because actions must be random. The WM is
useful because it can cheaply evaluate many candidate action sequences before
we spend real MuJoCo/environment interaction on them.

So the key design question is:

```text
Where do candidate action sequences come from?
```

Possible proposal distributions:

- random Gaussian / uniform actions
- CEM-refined random actions
- current SAC actor actions
- SAC actor + noise
- diffusion-generated action sequences
- mixtures of the above

Random proposals are a valid baseline, not a strawman. They give coverage and
exploration. However, pure random actions in 12-D humanoid control over a
multi-step horizon often produce candidates outside the SAC behavior
distribution:

```text
random actions -> unrealistic joint targets -> bad WM extrapolation -> unreliable predicted reward
```

The diffusion prior is introduced as a hypothesis:

```text
A state-conditioned diffusion proposal should produce candidate action
sequences that are more plausible, smoother, and easier for the WM to evaluate
reliably than pure random proposals.
```

This must be experimentally compared, not assumed. The intended flow is:

```text
current state
  -> sample N candidate action sequences from one proposal method
  -> WM rolls out each sequence
  -> score by predicted reward / smoothness / safety
  -> compare proposal methods under the same WM scorer
```

So diffusion is not replacing the WM. It is one candidate proposal generator.
The WM is the evaluator. The experiment should test whether diffusion improves
proposal quality compared with random, actor, actor+noise, and/or CEM proposals.

The problem it targets:

- SAC fine-tuning can collapse early because actor exploration may move outside
  the stable pretrained behavior distribution.
- The WM is unreliable when asked to evaluate out-of-distribution actions.
- Humanoid locomotion actions must be temporally smooth, not independent random
  single-step controls.
- Random proposals may have useful exploration coverage but poor sample
  efficiency in high-dimensional multi-step action space.

The diffusion prior helps by generating smooth, multi-step, state-conditioned
action proposals before we modify SAC actor training.

## Proposal Hypotheses And Required Comparisons

Each idea must have a measurable comparison.

Hypothesis 1:

```text
Diffusion proposals are more in-distribution than random proposals.
```

Evaluate with:

- action mean/std gap vs replay
- action smoothness gap vs replay
- clipping / saturation fraction
- optional nearest-neighbor distance to replay action sequences

Hypothesis 2:

```text
The WM gives more reliable predictions on diffusion proposals than random
proposals.
```

Evaluate with:

- WM prediction uncertainty if available
- short MuJoCo rollout verification for top-k WM-selected candidates
- gap between WM-predicted reward and actual MuJoCo reward

Hypothesis 3:

```text
Diffusion proposals give better candidate sequences under the same WM scorer.
```

Evaluate proposal methods:

- random
- actor
- actor + Gaussian noise
- diffusion
- optional diffusion + small noise or CEM refinement

Metrics:

- top-k predicted return
- top-k actual MuJoCo return after short rollout
- smoothness / energy
- fall or safety violation rate
- diversity among valid candidates

Important interpretation:

- If random wins on return but has bad safety/smoothness, diffusion is useful as
  a safety prior.
- If diffusion is too conservative, combine it with actor noise or CEM.
- If WM-predicted gains do not transfer to MuJoCo, the bottleneck is WM
  reliability, not necessarily diffusion quality.

## Implemented Files

### Step 1: Dataset Loader

File:

```text
diffusion_policy/dataset.py
```

Main class:

```python
ActionSequenceDataset
```

Function:

- Loads `buffer_data/*.pkl` from stage-1 SAC replay.
- Reconstructs flattened replay rows into SAC transition structure.
- Extracts:
  - `condition = observation["state"]`
  - `target = future action sequence`
- Returns PyTorch tensors:

```text
condition:  [B, 47]
action_seq: [B, H, 12]
```

Default horizon used so far:

```text
H = 8
```

### Step 2: Diffusion Network

File:

```text
diffusion_policy/networks.py
```

Main model:

```python
DiffusionMLP
```

Inputs:

```text
noisy_action_seq: [B, H, 12]
timesteps:        [B]
condition:        [B, 47]
```

Output:

```text
pred_noise:       [B, H, 12]
```

Architecture:

- MLP branch for noisy action sequence.
- MLP branch for condition/state.
- sinusoidal timestep embedding + MLP.
- concatenate the three embeddings and predict diffusion noise.

### Step 3: Diffusion Utilities

File:

```text
diffusion_policy/diffusion.py
```

Main class:

```python
GaussianDiffusionActionPrior
```

Implements:

- linear beta schedule
- forward noising `q_sample`
- denoising training loss
- reverse diffusion sampling loop
- action clipping to `[-1, 1]`

Training objective:

```text
sample real action sequence x0 from replay
sample timestep t
sample Gaussian noise eps
construct noisy xt
model predicts eps
loss = MSE(pred_noise, eps)
```

### Step 4: Offline Training

File:

```text
diffusion_policy/train_action_prior.py
```

Outputs:

- `best.pt`
- `last.pt`
- `checkpoint_epoch_*.pt`
- `losses.csv`
- `loss_curve.png`
- `action_stats.png`
- `smoothness_curve.png`
- `generated_samples.pt`
- `config.json`

Current trained checkpoint:

```text
/root/gpufree-data/lift-logs/diffusion_action_prior_v1_gpu_3shards/best.pt
```

Training data:

```text
/root/gpufree-data/lift-logs/T1LowDimSimFinetuneJoystickFlatTerrain-20260408-233525
```

Training setup:

```text
max_shards: 3
dataset_size: 2,999,979
train_size: 2,849,981
val_size: 149,998
horizon: 8
action_dim: 12
condition_dim: 47
num_diffusion_steps: 1000
batch_size: 4096
epochs: 10
device: cuda
GPU: NVIDIA RTX 4090
```

Training result:

```text
epoch 1:  train 0.327597, val 0.178759
epoch 2:  train 0.174808, val 0.172340
epoch 3:  train 0.168453, val 0.166429
epoch 4:  train 0.164206, val 0.161339
epoch 5:  train 0.160670, val 0.158538
epoch 6:  train 0.156280, val 0.154861
epoch 7:  train 0.153752, val 0.153196
epoch 8:  train 0.152002, val 0.154088
epoch 9:  train 0.150832, val 0.148515
epoch 10: train 0.149959, val 0.150269
```

Interpretation:

- No obvious overfitting.
- Best validation loss occurs at epoch 9.
- Epoch 10 slightly worsens, so use `best.pt`.
- Loss plateaus around `0.15`, so 3 shards are enough for the first WM proposal
  experiment. Full 45-shard training is not necessary before Step 6.

### Step 5: Offline Evaluation

File:

```text
diffusion_policy/eval_action_prior.py
```

Current evaluation output:

```text
/root/gpufree-data/lift-logs/diffusion_action_prior_v1_gpu_3shards_eval
```

Outputs:

- `eval_metrics.json`
- `eval_metrics.csv`
- `eval_samples.pt`
- `action_histogram.png`
- `per_action_dim_std.png`

Evaluation checkpoint:

```text
/root/gpufree-data/lift-logs/diffusion_action_prior_v1_gpu_3shards/best.pt
```

Evaluation metrics:

```text
noise_mse:              0.218062
x0_reconstruction_mse:  0.543625
x0_mse_low_t:           0.174723
x0_mse_mid_t:           0.417499
x0_mse_high_t:          1.040541

generated_mean:         -0.014742
replay_mean:             0.011900
mean_abs_mean_gap:       0.026642

generated_std:           0.478930
replay_std:              0.594269
std_gap:                 0.115339

generated_smoothness:    0.431813
replay_smoothness:       0.678611
smoothness_gap:          0.246798

clip_fraction_generated: 0.021678
```

Interpretation:

- The model learned meaningful denoising.
- Reconstruction is easier at low timestep and harder at high timestep, as
  expected.
- Generated actions are in the correct range and have similar mean to replay.
- Generated action variance is smaller than replay, so the prior is somewhat
  conservative.
- Generated actions are smoother than replay.
- This is acceptable for Step 6, but the conservative variance should be watched
  during WM proposal evaluation.

## MuJoCo / Replay Data Flow

Stage-1 replay data is generated by SAC interacting with MuJoCo/MJX simulation.

Important files:

```text
train_in_mujoco_playground.py
policy_pretrain/train.py
brax_env/brax_env_utils.py
mujoco_playground/.../t1_12dof_sim_finetune/joystick.py
```

Flow:

```text
registry.load(env_name)
  -> creates MuJoCo Playground environment
SAC policy(obs_t)
  -> action_t
env.step(action_t)
  -> MuJoCo/MJX physics update
  -> obs_{t+1}, reward_t, done_t
actor_step packages:
  observation, action, reward, discount, next_observation, extras
replay_buffer.insert(transition)
periodically dill.dump(buffer_state)
  -> buffer_data/N_0.pkl
diffusion dataset reads buffer_data
  -> condition/action_seq samples
```

## Step 6: WM Proposal Evaluation

Implemented:

```text
diffusion_policy/wm_proposal_eval.py
```

Purpose:

- Compare action-sequence proposal distributions on the same replay states.
- Roll proposals through the pretrained WM when a WM checkpoint is provided.
- Do this before touching SAC actor loss.

Compared proposal methods:

- `replay_future`: actual future replay action sequence, used as behavioral reference.
- `random_uniform`: uniform random actions in action range.
- `random_gaussian`: Gaussian actions using replay mean/std.
- `diffusion`: trained diffusion action prior samples.
- `actor_wm`: pretrained SAC actor autoregressively rolled out in the WM.
- `actor_noise_wm`: `actor_wm` plus small Gaussian action noise.

Step 6.1 run:

```text
Output:
/root/gpufree-data/lift-logs/diffusion_step6_wm_eval_v1

Diffusion checkpoint:
/root/gpufree-data/lift-logs/diffusion_action_prior_v1_gpu_3shards/best.pt

WM checkpoint:
/root/gpufree-data/lift-logs/T1LowDimSimFinetuneJoystickFlatTerrain-20260409-102445/wm_states/wm_state40.pkl

Replay source:
/root/gpufree-data/lift-logs/T1LowDimSimFinetuneJoystickFlatTerrain-20260408-233525

Setup:
max_shards=1
max_transitions_per_shard=10000
batch_size=64
num_batches=8
wm_batches=4
proposals_per_state=4
horizon=8
```

Key metrics:

```text
diffusion/wm_return_mean:        0.109760
random_gaussian/wm_return_mean:  0.101481
replay_future/wm_return_mean:    0.101893
random_uniform/wm_return_mean:   0.068471

diffusion/wm_return_top1_mean:        0.157091
random_gaussian/wm_return_top1_mean:  0.143991
replay_future/wm_return_top1_mean:    0.101893
random_uniform/wm_return_top1_mean:   0.109231

diffusion/smoothness:        0.358371
random_gaussian/smoothness:  0.197483
replay_future/smoothness:    0.197302
random_uniform/smoothness:   0.666476

diffusion/wm_model_std_mean:        0.032101
random_gaussian/wm_model_std_mean:  0.031105
replay_future/wm_model_std_mean:    0.031038
random_uniform/wm_model_std_mean:   0.042730
```

Interpretation:

- Diffusion beats uniform random in WM predicted return and has much lower WM
  uncertainty than uniform random.
- Diffusion also gives the best top-1 predicted return among the tested
  methods in this run.
- Diffusion is less smooth than replay/random_gaussian here, so smoothness or
  action-delta penalties should be considered in the next proposal scorer.
- Random uniform has the worst WM model uncertainty, supporting the idea that
  pure random action sequences are more OOD for the WM.
- This is still an offline WM-predicted result, not final MuJoCo validation.
  The next evaluation should verify top-k WM-selected proposals in MuJoCo.

Step 6.2 actor-baseline run:

```text
Output:
/root/gpufree-data/lift-logs/diffusion_step6_actor_eval_v1

SAC checkpoint:
/root/gpufree-data/lift-logs/T1LowDimSimFinetuneJoystickFlatTerrain-20260408-233525/policies/policy45009000.pkl

Same diffusion checkpoint, WM checkpoint, replay source, horizon, batch size,
and proposal count as Step 6.1.
```

Key Step 6.2 metrics:

```text
actor_wm/wm_return_mean:         0.159447
actor_noise_wm/wm_return_mean:   0.154320
diffusion/wm_return_mean:        0.109760
random_gaussian/wm_return_mean:  0.101481
replay_future/wm_return_mean:    0.101893
random_uniform/wm_return_mean:   0.068471

actor_wm/wm_return_top1_mean:         0.193624
actor_noise_wm/wm_return_top1_mean:   0.191358
diffusion/wm_return_top1_mean:        0.157091
random_gaussian/wm_return_top1_mean:  0.143991
random_uniform/wm_return_top1_mean:   0.109231

actor_wm/smoothness:         0.196125
actor_noise_wm/smoothness:   0.229912
diffusion/smoothness:        0.358371
random_gaussian/smoothness:  0.197483
random_uniform/smoothness:   0.666476

actor_wm/wm_model_std_mean:         0.026704
actor_noise_wm/wm_model_std_mean:   0.027403
diffusion/wm_model_std_mean:        0.032101
random_gaussian/wm_model_std_mean:  0.031105
random_uniform/wm_model_std_mean:   0.042730
```

Updated interpretation:

- The original LIFT-style `actor_wm` baseline is strongest in this offline WM
  evaluation.
- Therefore diffusion should not replace actor rollout as the main Stage-3
  mechanism.
- Diffusion still beats uniform random and has reasonable top-k predicted
  return, so it remains useful as an auxiliary proposal / behavior prior.
- The most defensible next integration is actor-centered:
  `actor_wm` remains the main rollout source, while diffusion is tested as a
  prior regularizer, safety/smoothness filter, or small mixed-rollout source.
- Directly filling the SAC model buffer with only diffusion actions would be
  poorly aligned with the current actor distribution and is not recommended.

Important engineering note:

- WM evaluation works under `/opt/conda/envs/lift/bin/python` because the
  default Python 3.11 environment has Flax/Brax dataclass compatibility issues.
- Diffusion-only proposal diagnostics can run in the default environment.

## Recommended Next Step

Step 7 should be actor-centered. Recommended next experiment:

```text
Diffusion actor-prior regularization or actor+diffusion mixed rollout
```

Goal:

- Keep SAC actor rollout as the primary WM rollout mechanism.
- Add a small diffusion prior term or small diffusion-generated augmentation.
- Measure whether it reduces early reward collapse / action roughness without
  hurting final return.
- Still add MuJoCo short-rollout verification for top-k proposals if feasible.

## Current Best Artifacts

Use these in the next page/session:

```text
Diffusion checkpoint:
/root/gpufree-data/lift-logs/diffusion_action_prior_v1_gpu_3shards/best.pt

Training output:
/root/gpufree-data/lift-logs/diffusion_action_prior_v1_gpu_3shards

Eval output:
/root/gpufree-data/lift-logs/diffusion_action_prior_v1_gpu_3shards_eval

Step 6 WM proposal output:
/root/gpufree-data/lift-logs/diffusion_step6_wm_eval_v1

Step 6.2 actor-baseline proposal output:
/root/gpufree-data/lift-logs/diffusion_step6_actor_eval_v1

Stage-1 replay source:
/root/gpufree-data/lift-logs/T1LowDimSimFinetuneJoystickFlatTerrain-20260408-233525
```
