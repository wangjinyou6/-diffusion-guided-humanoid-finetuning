# Diffusion-Guided Fine-Tuning for Humanoid Locomotion

中文名：扩散模型引导的类人机器人运动策略微调

This repository contains my personal extension of a humanoid locomotion fine-tuning pipeline. The core idea is to add a **state-conditioned diffusion action prior** to model-based SAC fine-tuning, so the actor explores inside the world model with actions that stay closer to successful locomotion behavior.

The code is built on top of the open-source **LIFT-Humanoid** framework. This repository focuses on my added diffusion-prior modules, experiment instrumentation, and project documentation. Please see the acknowledgement section for the original LIFT-Humanoid paper and project page.

## Motivation

Model-based fine-tuning improves sample efficiency by moving most stochastic policy exploration from the target environment into a learned world model. However, early fine-tuning can still be unstable:

```text
actor explores OOD actions inside WM
-> WM prediction error is amplified
-> critic learns biased Q estimates
-> actor exploits model error
-> early policy collapse
```

I introduce a diffusion action prior trained from successful SAC replay trajectories. The prior is not used to replace the SAC actor. Instead, it regularizes actor exploration during world-model rollouts.

```text
actor_loss_total = actor_loss_sac + lambda_prior * prior_loss
```

Expected behavior:

- reduce out-of-distribution actor actions in the world model;
- lower early-stage policy collapse risk;
- accelerate stable gait recovery during sim-to-sim fine-tuning;
- expose the trade-off between action-prior stability and target-environment exploration.

## Current Scope

Implemented / prepared:

- offline replay-buffer parser for low-dimensional humanoid action sequences;
- diffusion MLP for state-conditioned multi-step action denoising;
- Gaussian diffusion utilities and sampling loop;
- offline diffusion training and evaluation scripts;
- world-model proposal evaluation against random, replay, actor, actor-noise, and diffusion proposals;
- local metrics logging for baseline fine-tuning comparisons;
- experiment plan for diffusion actor-prior regularization;
- plan for later Isaac Sim target adaptation.

Current sim-to-sim path:

```text
MuJoCo Playground / MJX pretraining -> Brax target fine-tuning
```

Planned extension:

```text
MuJoCo/Brax -> Isaac Sim target adapter
```

## Repository Layout

```text
diffusion_policy/
  dataset.py              # replay-buffer to action-sequence dataset
  networks.py             # state-conditioned diffusion MLP
  diffusion.py            # Gaussian diffusion utilities
  train_action_prior.py   # offline diffusion training
  eval_action_prior.py    # offline diffusion evaluation
  wm_proposal_eval.py     # proposal comparison inside the world model

DIFFUSION_LIFT_PLAN.md        # full project plan
DIFFUSION_PROGRESS_SUMMARY.md # implementation and experiment status
finetune.py                   # fine-tuning entry with local metric logging
world_model/                  # physics-informed WM code inherited from LIFT
policy_pretrain/              # SAC policy code inherited from LIFT
```

Large replay buffers, checkpoints, and training logs are intentionally not included.

## Method Overview

### 1. SAC Replay Data

The first-stage SAC policy generates replay data containing:

```text
observation["state"]:           47-D actor state
observation["wm_state"]:        57-D world-model state
action:                         12-D joint target action
reward / discount
next_observation
```

The diffusion dataset extracts contiguous future action sequences:

```text
condition = current observation["state"]
target    = action[t : t + H]
```

### 2. Diffusion Action Prior

The diffusion model learns:

```text
p(a[t:t+H] | state_t)
```

Training objective:

```text
sample Gaussian noise eps
noisy_action = q(action_seq, timestep, eps)
pred_eps = diffusion_model(noisy_action, timestep, state)
loss = MSE(pred_eps, eps)
```

This teaches the model to denoise plausible multi-step locomotion actions conditioned on the current humanoid state.

### 3. World-Model Proposal Evaluation

Before changing actor training, the diffusion prior is evaluated as a proposal generator inside the world model:

```text
state -> proposal method -> action sequence -> WM rollout -> predicted return / uncertainty / smoothness
```

Compared proposal methods:

- replay future actions;
- random uniform / Gaussian actions;
- SAC actor rollout;
- SAC actor + noise;
- diffusion-generated sequences.

### 4. Diffusion as Actor Prior

The intended integration keeps SAC as the main policy optimizer and adds diffusion as a weak prior:

```text
actor_loss_total = actor_loss_sac + lambda_prior * prior_loss
```

Recommended schedule:

```text
early fine-tuning:  moderate prior weight
middle fine-tuning: decayed prior weight
late fine-tuning:   weak or zero prior weight
```

This is designed to improve early stability without permanently blocking target-environment exploration.

## Experiment Design

Primary comparison:

```text
Baseline: original SAC-in-WM fine-tuning
Ours:     SAC-in-WM + diffusion action prior
```

Metrics:

- episode reward;
- episode length / fall rate;
- forward velocity tracking;
- early collapse depth;
- steps to recover stable gait;
- early reward AUC;
- action smoothness and saturation;
- world-model rollout uncertainty;
- final reward.

Interpretation:

- if diffusion improves early and final performance, it supports the main claim;
- if diffusion improves early stability but lowers final performance, it indicates a stability-exploration trade-off;
- if diffusion does not help, analyze prior quality, prior weight, WM reliability, and target dynamics gap.

## Example Commands

Train the offline diffusion action prior:

```bash
python diffusion_policy/train_action_prior.py \
  --data_path /path/to/stage1_run \
  --save_dir /path/to/output/diffusion_action_prior \
  --horizon 8 \
  --batch_size 4096 \
  --epochs 10 \
  --device cuda
```

Evaluate the diffusion prior:

```bash
python diffusion_policy/eval_action_prior.py \
  --checkpoint /path/to/diffusion_action_prior/best.pt \
  --data_path /path/to/stage1_run \
  --save_dir /path/to/eval_output \
  --device cuda
```

Evaluate proposals inside the world model:

```bash
python diffusion_policy/wm_proposal_eval.py \
  --diffusion_checkpoint /path/to/diffusion_action_prior/best.pt \
  --wm_checkpoint /path/to/wm_state.pkl \
  --sac_checkpoint /path/to/policy.pkl \
  --data_path /path/to/stage1_run \
  --save_dir /path/to/proposal_eval \
  --env_name T1LowDimSimFinetuneJoystickFlatTerrain \
  --device cuda
```

Run a local baseline fine-tuning comparison with CSV/JSONL metrics:

```bash
CUDA_VISIBLE_DEVICES=0 python finetune.py \
  --env_name T1LowDimSimFinetuneJoystickFlatTerrain \
  --log_root /path/to/logs \
  --suffix baseline_original_full \
  --ac_training_state_path /path/to/policy.pkl \
  --wm_training_state_path /path/to/wm_state.pkl \
  --disable_wandb \
  --disable_render \
  --save_policy_every 50
```

## Current Results Snapshot

Offline diffusion action prior trained on SAC replay:

- learned denoising behavior on state-conditioned action sequences;
- generated actions stay in valid range;
- generated actions are smoother and lower variance than raw replay actions;
- WM proposal evaluation showed diffusion proposals outperform random-uniform actions and provide plausible action candidates, while SAC actor rollout remains the strongest main proposal source.

Current conclusion:

```text
Diffusion should be used as an actor prior / regularizer, not as a replacement for the SAC actor.
```

## Isaac Sim Extension Plan

The current implemented target is Brax. Isaac Sim is planned as a later target adapter.

Required adapter work:

- import / align T1 robot asset in Isaac Sim;
- match joint order, action scaling, PD gains, torque limits, and control frequency;
- construct the same 47-D actor state and 57-D WM state;
- align coordinate frames for base velocity, angular velocity, quaternion, and projected gravity;
- implement compatible reward and done logic;
- export Isaac Sim transitions in the existing replay format;
- update WM with small Isaac target batches and repeat baseline vs diffusion-guided fine-tuning.

## Acknowledgement

This project is built upon the original LIFT-Humanoid framework. The original project provides the SAC pretraining pipeline, physics-informed world model, Brax/MuJoCo environments, and model-based fine-tuning foundation.

Original project page:

- https://lift-humanoid.github.io/

Original paper:

```bibtex
@inproceedings{
lifthumanoid,
title={Towards Bridging the Gap between Large-Scale Pretraining and Efficient Finetuning for Humanoid Control},
author={Weidong Huang and Zhehan Li and Hangxin Liu and Biao Hou and Yao Su and Jingwen Zhang},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=NEOTsyyYH7}
}
```

Additional dependencies and foundations include Brax, MuJoCo Playground, SSRL, Optuna, and Booster Gym. Please refer to the original LIFT-Humanoid documentation for full installation details and upstream citations.
