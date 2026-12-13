# Crazyflie policy comparison

Gemma 2 and Qwen3 generated reward functions for the same 1,000 prompts. Each reward that passed Pipeline 1 was used to train a separate Crazyflie CF2X policy in Isaac Lab with RSL-RL PPO. All scored runs used 250 iterations, 1,024 environments, and seed 42. The rankings use TensorBoard averages over training iterations 225–249. Distances are measured at episode reset. One policy step is 0.02 simulated seconds.

| Model | Attempted | Scored | Training failures | SFT closer on prompts scored by both methods |
|---|---:|---:|---:|---:|
| Gemma 2 | 1,450 | 1,364 | 86 | 367 of 371 |
| Qwen3 | 1,252 | 1,251 | 1 | 273 of 284 |

On the 942 prompts with SFT scores from both models, the median final distances were 3.93 cm for Gemma 2 and 4.04 cm for Qwen3. Gemma 2 ranked closer on 448 prompts, Qwen3 on 431, and 63 were ties. Gemma 2 met the combined 10 cm and 9.8 s threshold on 765 prompts. Qwen3 met it on 814. The threshold applies to mean endpoint distance and mean episode duration during training. Holding time at the target and task success on fresh evaluation episodes remain unmeasured.

- [Gemma 2 ranking](gemma2/ranking.csv) and [Qwen3 ranking](qwen3/ranking.csv) include the scored policies across all three groups. Each model folder also has rankings for the SFT-only, DPO-only, and matched groups.
- [Prompt-by-prompt comparison](gemma2_qwen3_by_prompt.csv) joins all four model and method combinations. Blank scores represent candidates unavailable for scoring. An empty `closer` cell means one or both scores are unavailable.
- [Training failures](training_failures.csv) contains all 87 candidates that passed Pipeline 1 and failed during policy training. Gemma 2's failures involved CPU and CUDA tensor placement. Qwen3's single failure followed infinite value loss and an invalid standard deviation during PPO action sampling.

The rankings retain two historical Gemma 2 scores for prompt 50, marked `archive_status=missing`. The tables include candidate IDs, batch IDs, and measured runtimes for traceability. Checkpoints, logs, and local file paths are outside this export.
