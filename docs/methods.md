# Methods: AutoQuant Mixed‑Precision Architecture Search (REINFORCE)

This section describes the training and selection procedure used in our submission. We replaced the prior PPO/λ formulation with a simpler, stable Gumbel‑Softmax + REINFORCE objective and an EMA baseline. The environment computes accuracy/latency/BitOps with LUT‑based latency prediction and per‑tensor FLOPs accounting. No measured‑latency re‑ranking or Lagrangian constraints are used.

## Search Space

- Target models: CLIP/SigLIP families with vision and text towers. We expose per‑layer modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `ffn1`, `ffn2` for each transformer block of both towers.
- Backend‑aware action menus:
  - GPU: weights in {FP4, FP8, FP16}; activations fixed to A16.
  - CPU: weights in {W4, W8, FP32}; activations fixed to A32.
  - A8/A8F are not used. Layer menus are filtered by backend and tensor spec.
- Tensor specs include op label, shape, and GEMM triplets (M,K,N) for Q/K/V/O/FFN to enable per‑op LUT lookup and FLOPs computation.

## Policy Parameterization and Sampling

- We maintain per‑tensor logits for weights and activations: one categorical per module, parameterized as trainable vectors.
- A hard straight‑through Gumbel‑Softmax draws a discrete action per categorical at temperature τ.
- The full mixed‑precision policy is a product of these categorical draws across all tensors, sampled once per update. We compute the joint log‑probability and the sum of entropies for the REINFORCE loss.

## Reward and Signals

Let `a_fp32` be the window‑specific FP32 baseline accuracy and `a` be the policy accuracy on the same window. We define:

- Accuracy gap: `acc_diff = max(0, a_fp32 − a)`
- Latency ratio: `latency_ratio = L_ms(policy) / L_ms(FP32)` where `L_ms(·)` is LUT‑predicted total latency under the current backend.
- BitOps ratio: `bitops_ratio = BitOps(policy) / BitOps(FP32)`, with `BitOps(policy) = Σ FLOPs(layer,module) × weight_bits(selected_w)`.

Total return (higher is better):

```
reward = − acc_weight · acc_diff
         − lat_weight · latency_ratio
         − bops_weight · (bitops_ratio − 1)
         − weight_penalty · num_tensors  (set to 0.0 in our runs)
```

Notes:
- No Lagrangian multipliers, hinge guards, or auxiliary penalties are used.
- Weight size is tracked for reporting (via a simple pack model) but is not part of the reward.
- LUT coverage is enforced (`latency.strict_missing: true`) so that rewards are stable and reproducible.

## Training Loop (Gumbel‑REINFORCE)

- Per update, we sample one full policy at temperature τ and evaluate it on a window of the training split (see Evaluation below).
- We compute the REINFORCE loss with an EMA baseline of returns:
  - Advantage: `adv = reward − baseline`; update `baseline ← β · baseline + (1−β) · reward`.
  - Loss: `L = − adv · logp(policy) − entropy_coef · entropy(policy)`.
- Optimization: Adam over all logits, gradient clipping at 1.0.
- Temperature and entropy follow simple linear schedules; Generalized Advantage Estimation is not used.
- Distributed: in torchrun settings, rank 0 executes updates; other ranks maintain evaluators and synchronize as needed for stability.

## Evaluation and Selection

- Workload: CLIP joint evaluation with Karpathy COCO (train windows for updates; val for selection). For each window, we recompute the FP32 baseline accuracy to calibrate `acc_diff` fairly against the same data.
- Top‑K selection (validation): after finishing the epoch, we sample K candidates and score them on the val split using the same LUT‑based reward. We pick the max‑reward policy as the final export. We do not re‑rank with measured latency.

## Latency Predictor and Size Estimator

- GPU LUT: CUDA event timings; best‑of Transformer Engine/BNB routing per op‑shape.
- CPU LUT: OpenVINO‑based timings.
- Weight size predictor: group size 128, 1 scale per group, no zero‑points/overheads (default settings), used for logging only.

## Hyperparameters Used (Main Runs)

Unless otherwise noted, we use the following settings (from `config/clip_joint_search.yaml`):

- Architecture search (arch):
  - `policy_lr = 3e-4`
  - `num_epochs = 1`
  - `num_eval_samples = 4096` (training window size)
  - Gumbel‑Softmax: `gumbel_tau_start = 1.0`, `gumbel_tau_end = 0.5`, `gumbel_tau_warmup = 0`, `gumbel_tau_decay = 200`
  - Entropy: `entropy_coef_start = 0.01`, `entropy_coef_end = 0.01`, `entropy_warmup = 0`, `entropy_decay = 0`
  - Top‑K validation: `top_k = 8`, `top_k_adaptive = true`, `top_k_min_unique = 8`, `top_k_max_samples = 32`, `top_k_top_p = 0.95`, `top_k_temperature = 0.7`

- Reward:
  - `acc_weight = 10.0`, `lat_weight = 1.0`, `bops_weight = 1.0`, `weight_penalty = 0.0`

- Evaluation (clip_joint on Karpathy COCO):
  - `workload = clip_joint`, `dataset_type = karpathy`, `dataset_split = train`, `dataset_split_val = val`
  - `dataset_karpathy_json = data/eval/coco/karpathy/dataset_coco.json`, `dataset_images_root = data/eval/coco/`
  - `seq_len = 77`, `batch_size = 4096`, `calibration_samples = 256`, `eval_samples = 4096`, `amp = true`
  - Device: `cuda:0` for GPU backend; CPU otherwise.

- Latency LUT:
  - GPU: `latency_lut/luts/gpu_bnb.json`
  - CPU: `latency_lut/luts/cpu_openvino.json`
  - `latency.strict_missing = true`

- Action space:
  - GPU: weights `{fp4, fp8, fp16}`, activations `{a16}`
  - CPU: weights `{fp32, w8, w4}`, activations `{a32}`

## Implementation Notes

- We build a windowed evaluator for the train split and re‑baseline FP32 accuracy on each window before computing rewards, which stabilizes the accuracy term across non‑IID windows.
- The EMA baseline (β = 0.9) reduces variance of REINFORCE updates.
- We export the selected policy to `outputs/<run_dir>/layer_bits.json` and mirror to `outputs/policies/<family>/<arch>/<backend>_autoquant.json`.
- Final evaluation and plots consume only the two report CSVs; no post‑hoc measured‑latency selection is performed.

## Differences vs Prior PPO/λ Variant

- No policy/value networks or GAE; updates operate directly on per‑tensor logits.
- No Lagrangian/λ, target hinges, or auxiliary losses (e.g., feature‑distance MSE). The reward uses only (accuracy gap, latency ratio, BitOps ratio) with fixed weights.
- No measured‑latency re‑ranking; LUT remains the sole efficiency signal during search and selection.

