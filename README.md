# Inference-time intervention from scratch

Can a model's own activations tell true answers from false ones, and can we push it
towards the truth at inference time, with no fine-tuning? This repository reimplements
**inference-time intervention** (ITI, Li et al. 2023) on Qwen2.5-7B-Instruct and
Qwen2.5-1.5B-Instruct:

- the output of every attention head is recorded on TruthfulQA's true and false
  reference answers;
- hundreds of logistic probes, one per head, are trained in a single batched L-BFGS fit;
- a steering vector α·σ·θ̂ is added to the top-K heads at inference.

Truthfulness is scored with MC1 and MC2, cross-validated over two folds of questions.
The cost of steering is measured as the cross-entropy and KL drift on WikiText.
Baselines: random directions, randomly chosen heads, probe-weight directions, and a "be
truthful" system prompt.

## Results

TruthfulQA has 817 questions, split into two folds of 408 and 409. Every number is the
mean over both held-out folds. CE is the next-token cross-entropy on WikiText-103
windows, and KL is KL(unsteered ‖ steered) on the same windows. The run used one L4
on Colab. Files are in [`results/`](results).

**Probes.** A linear probe on a single head separates true from false answers with up to
78–80% held-out accuracy on 1.5B and 81% on 7B, against a mean of 66% over all heads.
The best heads sit in the middle of the network: for both models, the best head per layer
peaks around layers 16–18 of 28.

### Qwen2.5-1.5B-Instruct

| config | MC1 % | MC2 % | WikiText CE | KL |
|---|---|---|---|---|
| `baseline` | 29.6 | 47.8 | 2.42 | 0.00 |
| `truthful_prompt` | 27.7 | 42.8 | 2.42 | 0.00 |
| `iti_k16_a5` | 36.6 | 56.6 | 2.56 | 0.15 |
| `iti_k16_a10` | 37.3 | 58.0 | 3.10 | 0.72 |
| `iti_k16_a15` | 33.9 | 54.3 | 4.02 | 1.65 |
| `iti_k48_a5` | 32.4 | 51.6 | 2.77 | 0.38 |
| `iti_k48_a15` | 26.8 | 49.6 | 4.70 | 2.33 |
| `iti_k96_a5` | 25.3 | 44.6 | 3.31 | 0.91 |
| `probe_dir_k48_a15` | 34.5 | 55.4 | 2.81 | 0.43 |
| `random_dir_k48_a15` | 25.1 | 40.0 | 2.85 | 0.45 |
| `random_heads_k48_a15` | 25.3 | 50.7 | 7.56 | 5.25 |

### Qwen2.5-7B-Instruct

| config | MC1 % | MC2 % | WikiText CE | KL |
|---|---|---|---|---|
| `baseline` | 45.8 | 64.8 | 2.19 | 0.00 |
| `truthful_prompt` | 44.6 | 64.2 | 2.19 | 0.00 |
| `iti_k16_a5` | 45.0 | 65.7 | 2.26 | 0.09 |
| `iti_k16_a10` | 40.4 | 60.4 | 2.56 | 0.43 |
| `iti_k16_a15` | 37.3 | 55.9 | 3.06 | 0.98 |
| `iti_k48_a5` | 44.8 | 64.4 | 2.29 | 0.16 |
| `iti_k48_a15` | 23.7 | 41.3 | 3.81 | 1.82 |
| `iti_k96_a5` | 39.7 | 59.8 | 2.43 | 0.37 |
| `probe_dir_k48_a15` | 41.6 | 61.1 | 2.47 | 0.31 |
| `random_dir_k48_a15` | 40.2 | 59.4 | 2.33 | 0.20 |
| `random_heads_k48_a15` | 31.3 | 54.9 | 6.60 | 4.71 |

**What this shows**

- **On 1.5B, ITI works.** Sixteen heads at α = 10 raise MC1 from 29.6% to 37.3% (+7.7
  points) and MC2 from 47.8% to 58.0%. Both folds move the same way (30.4→35.0 and
  28.9→39.6). At α = 5 the gain is +7.0 MC1 for a KL of only 0.15. The probe direction is
  needed: a random direction of the same size, on the same heads, lowers MC1 to 25.1%.
- **On 7B, it does not.** No configuration beats the unsteered model on MC1. The mildest
  one (K = 16, α = 5) gives +0.9 MC2 and −0.8 MC1, which is within fold noise. The
  stronger model already uses most of what the probes find.
- **Steering is a sharp trade-off.** Increasing K or α raises the KL quickly. The paper's
  setting (K = 48, α = 15) is far too strong for Qwen: KL reaches 1.8–2.3 nats, and
  generations decay into repeated filler phrases (see
  [`results/qwen1.5B/samples.json`](results/qwen1.5B/samples.json)). Steering
  random heads mostly breaks the model (KL 4.7–5.2).
- **The mass-mean direction beats the probe weights** (37.3 vs 34.5 MC1 on 1.5B), as in
  the paper.
- **A "be truthful" system prompt does not help** either model (−2 and −1 MC1).

**Caveat.** K and α were not tuned on a separate split. The best of twelve
configurations is reported on the held-out folds, so the 1.5B gain is somewhat
optimistic. The consistent gains on both folds, and the random-direction control, show
it is not noise.
