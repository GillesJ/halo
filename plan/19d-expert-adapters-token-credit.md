# Direction D adds expert adapters and detector credit per sentence or token

Part of [iteration 19](19-deep-detector-grpo.md). This is the deep design drafted on December 5, revised after the literature review: the adapter reaches Mini's 128 experts, and GPTTrace says which part of an answer drove its score, so the policy gradient is weighted inside the answer. It is the direction closest to "the detector inside the objective", and the least likely to finish before the cutoff.

## Why it ranks low for December 10

- **No proven serving engine.** The upstream vLLM image the experiment pins refuses bf16 experts and refuses expert LoRA over the packed experts (MoE synthesis). The writer answers only through Hugging Face `generate`, about 0.2 seconds per decode step whatever the batch. Mini's short convolutions rule out left padding, so only prompts of equal length share a batch: the 32 validation briefs have about 22 prompt lengths, which makes one validation two to three GPU-hours, and the 300 final premises mostly differ in length, which makes the sealed panel impractical in-process. The manifest's one-command evaluation would need a second path.
- **The credit is unproven.** Dense credit speeds optimization by at most about two times in the literature and changes no outcome class (credit synthesis). Signed gradient × input, the attribution drafted first, is the least accurate one measured on BERT-type classifiers ([Bastings et al.](https://arxiv.org/abs/2111.07367) (arXiv 2022): precision .29 to .59; [Atanasova et al.](https://arxiv.org/abs/2009.13295) (arXiv 2020): near random when mean-reduced).
- **More capacity is not the measured bottleneck.** Plan 18's attention adapter moved 2.25 logits in 528 steps at a learning rate a quarter of what other LoRA runs used.

What speaks for it: every MoE recipe with a published result adapts the experts ([SkyRL](https://docs.skyrl.ai/docs/models/inkling2) (documentation, 2026): rank 128 on linear layers and rank 16 per expert, reward 0.26 to 0.61 in 50 steps; [ESFT](https://aclanthology.org/2024.emnlp-main.46/) (Wang et al., EMNLP 2024); [MoE-Sieve](https://arxiv.org/abs/2603.24044) (Manzoni, arXiv 2026)), and experts hold about 24.5B of Mini's 26.4B weights.

## Design

1. **Adapters.** Attention projections plus Halo's native grouped expert adapters on `gate_up_proj` and `down_proj`, at one rank and scaling for both, as Halo requires: rank 16, α 32 (`lora_r` a multiple of 8). Halo peels the expert names into grouped adapters at EP1 (`gather_expert_lora_adapters`, `load_expert_lora_adapters`, `install_ep_aware_disable_adapter` in `halo/distributed/expert_parallel/moe_layer/expert_lora.py`). TRL's PEFT save writes only the attention adapters, so the experiment saves, hashes and restores the expert adapters beside each checkpoint.
   - Option from ESFT and MoE-Sieve: adapt only the quarter of experts the writing briefs route to most. It needs a routing count over 256 parent answers on the rented card, about $2, and cuts trainable parameters four times.
2. **Reward.** Direction A's [capped, length-adjusted utility with guards](19a-grpo-capped-reward.md#reward). The moving-quantile target of the first draft is dropped: the detector's operating point is a fixed margin near 9.3, so the target is fixed at τ = 8.0.
3. **Credit.** The unit is the sentence, scored by leave-one-out: replace a sentence's detector tokens with mask tokens and read the change in the length-adjusted margin. Masking keeps length constant, which deletion does not. The weights are multiplicative, non-negative, clipped to [0.5, 2], renormalized to mean 1 over the answer, and mixed half and half with uniform weights, so no token's advantage changes sign ([OAR](https://arxiv.org/abs/2601.07408) (Li et al., arXiv 2026), [ABC](https://arxiv.org/abs/2402.00782) (Chan et al., arXiv 2024)). Both signs of credit are kept, since one-sided token rewards produced length hacking ([TLCR](https://arxiv.org/abs/2407.16574) (Yoon et al., arXiv 2024)). The reasoning block takes weight 1. Span-level credit matched token-level at a seventh of the cost in [SCAR](https://arxiv.org/abs/2505.20417) (Cao et al., arXiv 2025).
   - `detector_credit.py` as built implements the first draft: gradient × input on GPTTrace's embeddings, carried to Mini's answer tokens by character offsets, added to the advantage. It stays as the second arm only if it passes the deletion test below. If the gradient route is kept, the unsigned gradient norm is the better importance signal (Bastings: .87 to 1.0).
4. **Optimizer.** Learning rate 1e-4 with linear decay, KL β 0.04, each brief's eight draws in one optimizer step, batch-level reward scaling, as in direction A. SkyRL's Mini recipe uses 2e-5 for a rank-128 adapter on every linear layer, so the probe starts there for the expert adapters if the clipped share passes 5%.
5. **Importance ratio.** Sequence level from the start (`importance_sampling_level: sequence`, `loss_type: grpo`, clips 3e-4 and 4e-4): expert adapters can flip routing between sampling and update, the case [GSPO](https://arxiv.org/abs/2507.18071) (Zheng et al., arXiv 2025) was built for.

## Free test before any paid step

On plan 18's stored draws (`texts.jsonl`, local GPU, no cost):

1. For 200 valid draws compute sentence occlusion scores and the gradient × input scores.
2. Deletion test: mask the top-attributed 20% of sentences and compare the margin drop with masking a random 20%, ten random repeats per draw.
3. Keep an attribution only if its top-20% drop exceeds the random drop in at least 70% of draws. The best published explanation of AI-text detectors located the deciding half of a document 69% of the time against 57% at random ([Schoenegger et al.](https://arxiv.org/abs/2408.14252) (arXiv 2024)), so a failure here is a likely outcome and ends the credit arm.

## Runs

Protocol `deep-detector-protocol.json` (`SHADE_PROTOCOL`), arms `D` (credit) and `S` (the same without credit). Validation runs in-process (`validate_inprocess`). To hold its cost, the validation briefs are regrouped so that each prompt length holds at least eight briefs, as the training pool already is.

| Phase | What runs | Pass rule | Est. cost |
|---|---|---|---|
| 0 | Deletion test; CPU tests for credit weights, expert-adapter save and restore, reward | Tests fail when a rule breaks; attribution passes the deletion test | $0 |
| 1 | Probe: two generation batches, expert adapters change, memory, clipped share, seconds per batch, and the parent's in-process validation | Peak under 90 GiB; cost per validation known | $12 |
| 2 | Arm S, 33 generation batches, two validations | Shared gate | $35 |
| 3 | Arm D, the same | Margin drop per generation batch at least 1.4 times arm S's | $35 |

Arm S alone answers whether expert adapters beat attention adapters at equal rollouts, by comparison with direction A at its second validation.

## Contest fit

The writer cannot be folded into the released packed weights. Publication would ship the attention adapter, the expert adapters and a loading script that needs Halo, and the evaluation command would generate in-process at several times the cost per seed. SGLang is reported to serve bf16 experts after a config rewrite ([Miles](https://miles.radixark.com/docs/models/thinkingmachines/inkling-2-mini) (RadixArk, Miles documentation, 2026)); that path is untested here and Halo's own sync refuses Mini.

One path could change this ranking. Halo's own Inkling 2 vLLM build (`halo:vllm-0.1.dev25249`) serves expert LoRA over the quantized experts, with `halo run export-engine-adapter` converting a saved adapter ([Inkling 2 → Serving a saved adapter](../agent-docs/models/inkling2.md#serving-a-saved-adapter)). It is measured on Inkling-2-Small only, and Halo's page says no engine run has served Mini's adapters. The tool wants `o_proj.linear` trained with the experts and one rank for both halves, which this design meets. A probe would export one checkpoint, load it on that build over Mini's release and compare its log-probs on 16 answers with the in-process model's; a mean gap near the 0.012 to 0.014 nats Halo reports between trainer and engine would open vLLM validation and the sealed panel to this direction. The build needs that image, about $5 of GPU time, and is not part of the recommended spend.

## Code state

`detector_credit.py`, `test_detector_credit.py`, the expert-adapter checkpointing in `shade_online.py`, `validate_inprocess` and the protocol-generic controller were written on December 6 and 7. They are kept behind `SHADE_PROTOCOL=deep-detector-protocol.json`; plan 18's default path is unchanged, and the CPU suites pass under both protocols. Two open points from that work: the expert adapters are bf16 parameters under AdamW, so small late updates may round away, and each checkpoint carries about 0.4B adapter parameters with their optimizer state. The gradient credit is a tested module that the run path does not call yet: `shade_online.run` builds the same reward for arms D and S, and wiring it needs `shade_detector.load_gpttrace` split so the attribution can reach the model (`CreditedReward` around `GPTTraceReward`, `TokenCreditMixin` ahead of `ShadeGRPOTrainer`). Two findings from building it: gradient × input has to be read after ModernBERT's embedding LayerNorm, since on the raw embeddings it is about 1e-7 per token, and attribution costs two to three times a scoring pass. The sentence-occlusion credit and the deletion test are not written, and the protocol file still holds the first draft's settings (a moving target at the 25th percentile, temperature 2, β 0, token-level ratios). They change to this page's before any probe.
