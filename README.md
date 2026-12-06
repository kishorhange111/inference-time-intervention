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

Results are added once the GPU runs finish.
