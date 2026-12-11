# Direction E trains every weight of Inkling-2-Mini by GRPO

Part of [iteration 19](19-deep-detector-grpo.md). Every weight trains against the detector reward, as in SHADE's best run. It is documented so the path is known, and it is not proposed for the December 10 cutoff.

## Why it is on the list

- SHADE's full fine-tune with KL β 0.05 passed 59.1% of first attempts where its LoRA passed 30.3% ([SHADE](https://arxiv.org/abs/2609.22221) (Tommasel and Rodriguez, arXiv 2026)), on a dense 3B model.
- Both published Mini RL sources carry a full-parameter recipe: [SkyRL](https://docs.skyrl.ai/docs/models/inkling2) (documentation, 2026) at learning rate 1e-6 on 8 B200 cards (train reward 0.24 to 0.62 in 50 steps), and [Miles](https://miles.radixark.com/docs/models/thinkingmachines/inkling-2-mini) (RadixArk, Miles documentation, 2026) on a checkpoint dequantized to bf16 and served by SGLang.

## Why it does not fit this week

- **Memory.** Mini is 52.8 GB in bf16. Weights, gradients and optimizer state for all 26.4B parameters do not fit one 96 GB card. The feasibility read of December 6 found a working shape on 4×H200 under Accelerate-managed FSDP2 with AdamWBF16, with parameters gathered for in-process generation at about 124 GB per card.
- **Halo's rules.** Halo's online GRPO refuses any run without a rollout server (`require_vllm_server_mode` in `halo/trainers/grpo/grpo_rules.py`) and refuses weight sync for Mini (`INKLING2_LOOP` in `halo/models/moe/family_specs.py`). Both sit under sensitive paths and are not changed here. The loop would again be stock TRL, now under FSDP2, which plan 18 never ran.
- **Serving.** The pinned vLLM refuses bf16 experts. A full-parameter writer is evaluated in-process only, where prompts of different lengths cannot share a batch and the 300-premise panel becomes impractical, or after an untested requantization of its experts to the release's NVFP4 and MXFP8 formats.
- **Cost.** The December 6 feasibility read, which no other file records, put a probe at $12 to $15 and 500 optimizer steps at about $50 with 4 rows and about $200 with 16, before validation. With in-process validation a run is $300 or more.
- **Evidence.** SHADE's full fine-tune also shortened answers from 551 to 374 words and simplified the language, and its β 0 run collapsed into repeated tokens. SkyRL's held-out score peaked at steps 5 to 25 and drifted down.

## Implementation outline

1. **Checkpoint.** `from_pretrained` dequantizes Mini's experts to bf16 on load ([Inkling 2](../agent-docs/models/inkling2.md)). Load the merged step-875 writer that way, save it once as a bf16 checkpoint on the volume and hash every shard.
2. **Trainer.** `ShadeGRPOTrainer` under `accelerate launch` with Halo's loader on 4×H200, `use_peft: false`, AdamWBF16, gradient checkpointing, learning rate 1e-6 (SkyRL) with linear decay, KL β 0.05 to a frozen copy's log-probs. A second resident model does not fit beside the gathered parameters, so reference log-probs come from the policy itself before a generation batch's first optimizer step, which anchors each batch to the policy that sampled it and not to the parent.
3. **Generation.** In-process on the gathered parameters, 8 briefs × 8 draws, temperature 1.0. Call `reshard_fsdp2_modules` after in-process generation and before any checkpoint write or optimizer build: a forward leaves unsharded parameters registered ([Data Parallelism](../agent-docs/parallelism/data-parallelism.md#how-the-mixin-manages-fsdp)).
4. **Reward and guards.** Direction A's, unchanged, with sequence-level importance ratios ([GSPO](https://arxiv.org/abs/2507.18071) (Zheng et al., arXiv 2025)) because routing shifts under full-parameter updates ([R3](https://arxiv.org/abs/2510.11370) (Ma et al., arXiv 2025)).
5. **Probe gates.** One generation batch and its optimizer steps: finite loss; every rank's parameters change and agree after the step; peak memory per card; seconds per batch; a sampled-token log-prob parity check between generation and the teacher-forced pass under 0.02 mean absolute difference (SkyRL reports 0.017 to 0.020).
6. **Run.** 33 generation batches with validation in-process at the midpoint and the end, the shared gates, and SkyRL's caution that drift grows past about 50 steps.
7. **Release.** Either the bf16 checkpoint with an in-process evaluation command, or requantized experts if a round trip through the release formats holds the validation numbers.

## What would move it up

A direction-A or direction-D result that stalls with the adapter's update norm saturated, enough budget for about 20 H200-hours, and a later deadline.
