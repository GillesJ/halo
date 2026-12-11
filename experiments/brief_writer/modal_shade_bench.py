"""Time plan 18's in-process generation on Mini at several generation-batch sizes, through TRL's own generation path,
and profile one short decode, to choose an efficient generation batch."""

import json
import time
from collections import Counter
from pathlib import Path

import modal
from modal_train import opts, results

app = modal.App("halo-inkling-shade-bench", include_source=False)
ROOT = Path("/mnt/results/iteration-18")
PARENT = Path("/mnt/results/training-v1/full/dpo-pedrotti/merged")
# (rows, new tokens): a short decode per size, then one size at the full budget for its peak memory.
SHAPES = ((16, 256), (32, 256), (64, 256), (128, 256), (64, 1536))


@app.function(**{**opts, "timeout": 3600})
def bench():
    import torch  # noqa: PLC0415
    from modal_shade_online import pool  # noqa: PLC0415
    from records import write_json  # noqa: PLC0415
    from shade_online import build_trainer, grpo_config, load_policy  # noqa: PLC0415

    results.reload()
    out = Path("/tmp/bench")
    out.mkdir(parents=True, exist_ok=True)
    rows = pool("train")
    length, _ = Counter(r["prompt_tokens"] for r in rows).most_common(1)[0]
    briefs = [r for r in rows if r["prompt_tokens"] == length]
    model, tokenizer, peft_config, _ = load_policy(out, PARENT)

    def no_reward(prompts, completions, **kwargs):
        return [0.0] * len(prompts)

    no_reward.__name__ = "none"
    trainer = build_trainer(model, tokenizer, peft_config, no_reward, rows, grpo_config(out, 8), out, lambda: None)
    prompt_ids, _, _ = trainer._tokenize_prompts([[{"role": "user", "content": b["prompt"]}] for b in briefs])
    found = {"prompt_tokens": length, "briefs_at_length": len(briefs), "shapes": []}
    trainer.model.eval()
    for size, new_tokens in SHAPES:
        trainer.generation_config.max_new_tokens = new_tokens
        trainer.generation_config.min_new_tokens = new_tokens
        batch = [list(prompt_ids[i % len(prompt_ids)]) for i in range(size)]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.monotonic()
        try:
            completions, _ = trainer._generate_single_turn(batch, None, {}, 8)
            torch.cuda.synchronize()
            seconds = time.monotonic() - started
            entry = {
                "rows": size,
                "new_tokens": new_tokens,
                "seconds": seconds,
                "seconds_per_decode_step": seconds / new_tokens,
                "tokens_per_second": sum(len(c) for c in completions) / seconds,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
        except torch.OutOfMemoryError as error:
            entry = {"rows": size, "new_tokens": new_tokens, "error": str(error)[:300]}
        found["shapes"].append(entry)
        print(json.dumps(entry), flush=True)  # noqa: T201
    trainer.generation_config.max_new_tokens = trainer.generation_config.min_new_tokens = 24
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        trainer._generate_single_turn([list(prompt_ids[i % len(prompt_ids)]) for i in range(16)], None, {}, 8)
        torch.cuda.synchronize()
    table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30)
    found["profile_top"] = table
    kernels = sum(e.count for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA)
    found["cuda_kernels_per_decode_step"] = kernels / 24
    print(table, flush=True)  # noqa: T201
    write_json(ROOT / "bench/generation.json", found)
    results.commit()
    return found
