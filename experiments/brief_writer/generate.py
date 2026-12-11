"""Generate one saved, visible Inkling 2 Mini answer per writing assignment."""

import argparse
import fcntl
import json
import os
import re
import time
from functools import cache, partial
from pathlib import Path

import torch
import transformers
from records import file_sha256, index_by_id, json_digest, matched_answers, read_jsonl, sha256_text
from transformers import AutoConfig, AutoTokenizer, GenerationConfig, set_seed
from writer_release import BASE as BASE
from writer_release import DEFAULT_MAX_NEW_TOKENS as DEFAULT_MAX_NEW_TOKENS
from writer_release import REVISION as REVISION

REASONING_EFFORT = 0.2


def resolve_model_revision(model, revision):
    path = Path(model)
    if path.is_dir():
        if revision is not None or (path / "adapter_config.json").exists():
            raise ValueError("use a merged model directory without --revision, or use --adapter")
        weights = sorted(path.glob("model*.safetensors"))
        if not weights:
            raise ValueError(f"{path} has no model safetensors")
        paths = [path / "config.json", *sorted(path.glob("model*.index.json")), *weights]
        fingerprints = {p.name: file_sha256(p) for p in paths}
        return "sha256:" + sha256_text(json.dumps(fingerprints, sort_keys=True))
    revision = revision or (REVISION if model == BASE else None)
    if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("a Hub checkpoint requires a full immutable --revision")
    if model == BASE and revision != REVISION:
        raise ValueError(f"the vanilla baseline uses {BASE} at {REVISION}")
    return revision


def adapter_metadata(directory, source, revision):
    directory = Path(directory)
    config_path = directory / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    recorded = config.get("base_model_name_or_path")
    same_path = recorded and Path(source).is_dir() and Path(source).resolve() == Path(recorded).resolve()
    cached_source = str(Path(f"models--{source.replace('/', '--')}") / "snapshots" / revision)
    if recorded != source and not same_path and not str(recorded).endswith("/" + cached_source):
        raise ValueError(f"adapter declares base {recorded!r}, requested base is {source!r}")
    if config.get("revision") not in (None, revision):
        raise ValueError("adapter base revision differs from the requested checkpoint")
    return {p.name: file_sha256(p) for p in (config_path, directory / "adapter_model.safetensors")}


def attach_adapter(model, directory, source, revision):
    metadata = adapter_metadata(directory, source, revision)
    info = model.load_adapter(str(directory), adapter_name="default")
    if any((info.missing_keys, info.unexpected_keys, info.mismatched_keys, info.error_msgs, info.conversion_errors)):
        raise ValueError(f"PEFT weights do not exactly match the loaded Mini: {info}")
    model.set_adapter("default")
    return metadata


def completion_spans(tokenizer, ids, budget):
    """Mini's visible-text token spans ``[start, end)``, its reasoning token count and stop reason.

    The spans are ``None`` when the blocks do not parse.
    """
    stopped = bool(ids) and ids[-1] == tokenizer.eos_token_id
    stop = "eos" if stopped else "token_limit" if len(ids) == budget else "other_stop"
    size = len(ids) - int(stopped)
    role, think, visible, end = tokenizer.convert_tokens_to_ids(
        ["<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>"]
    )
    specials = set(tokenizer.get_added_vocab().values())
    start = reasoning = 0
    spans = []
    while start < size:
        if ids[start] == role:
            start += 1
            while start < size and ids[start] not in specials:
                start += 1  # Mini permits a named assistant in the header.
        if start == size and not stopped:
            break
        if start == size or ids[start] not in (think, visible):
            return None, reasoning, stop
        field = ids[start]
        start += 1
        close = start
        while close < size and ids[close] not in specials:
            close += 1
        if field == think:
            reasoning += close - start
        else:
            spans.append((start, close))
        if (close < size and ids[close] != end) or (close == size and stopped):
            return None, reasoning, stop
        start = close + 1
    return spans, reasoning, stop


def parse_completion(tokenizer, ids, budget):
    """Read Mini's text blocks at token boundaries and count its separate reasoning tokens."""
    spans, reasoning, stop = completion_spans(tokenizer, ids, budget)
    if spans is None:
        return "", "parse_error", reasoning, stop
    text = "".join(
        tokenizer.decode(ids[s:e], skip_special_tokens=False, clean_up_tokenization_spaces=False) for s, e in spans
    )
    status = ("ok" if text.strip() else "empty") if stop == "eos" else stop
    return text, status, reasoning, stop


def render_prompt(tokenizer, row, **options):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=REASONING_EFFORT,
        **options,
    )


def completion_fields(tokenizer, ids, budget, prompt_tokens):
    text, status, reasoning, stop = parse_completion(tokenizer, ids, budget)
    return {
        "text": text,
        "text_sha256": sha256_text(text),
        "status": status,
        "stop_reason": stop,
        "prompt_tokens": prompt_tokens,
        "reasoning_tokens": reasoning,
        "output_token_ids": ids,
    }


@torch.inference_mode()
def generate_answer(model, tokenizer, config, row, item_seed):
    encoded = render_prompt(tokenizer, row, return_dict=True, return_tensors="pt")
    n = encoded["input_ids"].shape[-1]
    context = min(tokenizer.model_max_length, model.config.get_text_config().max_position_embeddings)
    if n + config.max_new_tokens > context:
        fields = completion_fields(tokenizer, [], config.max_new_tokens, n)
        return {**fields, "status": "context_overflow", "stop_reason": "context_limit"}
    set_seed(item_seed)
    sequence = model.generate(**encoded.to(model.device), generation_config=config)
    return completion_fields(tokenizer, sequence[0, n:].tolist(), config.max_new_tokens, n)


def validate_prompts(prompts):
    """Reject missing or repeated assignment identities and incomplete provenance."""
    index_by_id(prompts)
    for row in prompts:
        if any(
            not isinstance(row.get(k), str) or not row[k].strip()
            for k in ("prompt", "dataset", "revision", "source_id", "group_id", "split")
        ):
            raise ValueError(f"{row['id']}: missing prompt or provenance")


def assignment_seed(seed, prompt_id):
    key = json.dumps([seed, prompt_id], separators=(",", ":"), ensure_ascii=False)
    return int(sha256_text(key)[:8], 16)


def answer_record(prompt, seed, settings, generated, seconds):
    fields = {
        **generated,
        "seed": seed,
        "item_seed": assignment_seed(seed, prompt["id"]),
        "prompt_sha256": sha256_text(prompt["prompt"]),
        "settings": settings,
        "seconds": seconds,
    }
    if any(prompt[k] != fields[k] for k in prompt.keys() & fields.keys()):
        raise ValueError(f"{prompt['id']}: input already contains conflicting generation fields")
    answer = {**prompt, **fields}
    matched_answers([prompt], [answer], seed)
    return answer


def _saved_answer(prompt, seed, settings, generate):
    started = time.monotonic()
    generated = generate(prompt, assignment_seed(seed, prompt["id"]))
    return answer_record(prompt, seed, settings, generated, time.monotonic() - started)


def write_answers(prompts, out, seed, settings, generate):
    """Resume a matching prefix and publish the complete assignments together."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"completed answers already exist at {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_name(out.name + ".partial")
    with open(pending, "a+b", opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists():
            raise FileExistsError(out)
        file.seek(0)
        count = 0
        while line := file.readline():
            if not line.endswith(b"\n"):
                file.truncate(file.tell() - len(line))
                break
            row = json.loads(line)
            if count == len(prompts) or row.get("settings") != settings:
                raise ValueError(f"{pending}: prior run differs in length or generator settings")
            matched_answers([prompts[count]], [row], seed)
            count += 1
        for prompt in prompts[count:]:
            answer = _saved_answer(prompt, seed, settings, generate)
            file.write((json.dumps(answer, ensure_ascii=False, allow_nan=False) + "\n").encode())
            file.flush()
        pending.replace(out)


def _configure_writer(prompts, seed, model, revision, adapter, max_new_tokens, greedy, on_load=None):
    validate_prompts(prompts)
    if not prompts:
        raise ValueError("the writer needs at least one assignment")
    model = BASE if model is None else str(model)
    max_new_tokens = DEFAULT_MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens
    if type(seed) is not int or not 0 <= seed < 2**32 or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("use a positive generation budget and a 32-bit unsigned seed")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("run the full Mini writer on a CUDA GPU with bf16 support in the Halo image")
    set_seed(seed, deterministic=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    revision = resolve_model_revision(model, revision)
    adapter_hashes = adapter_metadata(adapter, model, revision) if adapter is not None else None
    sampling = {
        "do_sample": not greedy,
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "return_dict_in_generate": False,
    }
    if not greedy:
        sampling.update(temperature=0.7, top_p=0.8, top_k=20)
    settings = {
        "model": model,
        "revision": revision,
        "adapter": adapter_hashes,
        "tokenizer_revision": REVISION,
        "template_sha256": sha256_text(tokenizer.get_chat_template()),
        "reasoning_effort": REASONING_EFFORT,
        "sampling": sampling,
        "attention": "eager",
        "dtype": "bfloat16",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "generator_sha256": file_sha256(Path(__file__)),
    }

    @cache
    def load():
        from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415 -- Halo GPU image only

        if on_load is not None:
            torch.cuda.synchronize()
        started = time.monotonic()
        hub_revision = None if Path(model).is_dir() else revision
        config = AutoConfig.from_pretrained(model, revision=hub_revision, trust_remote_code=False)
        if config.model_type != "inkling2_loop":
            raise ValueError(f"expected inkling2_loop, got {config.model_type}")
        # Native SDPA omits Mini's per-token attention sinks.
        writer = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
            model,
            config=config,
            revision=hub_revision,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map={"": "cuda"},
            use_safetensors=True,
        )
        finalize_loaded_model(writer)
        if adapter is not None and attach_adapter(writer, adapter, model, revision) != adapter_hashes:
            raise ValueError("adapter changed while preparing the writer")
        writer.eval()
        # Ignore generation penalties or forced tokens saved with a candidate.
        writer.generation_config = GenerationConfig()
        if on_load is not None:
            torch.cuda.synchronize()
            on_load(time.monotonic() - started)
        return partial(generate_answer, writer, tokenizer, GenerationConfig(**sampling))

    return settings, load


def generate_saved(prompts, *, seed, model, revision, adapter, max_new_tokens, journal, greedy=False, on_load=None):
    """Return one verified native answer per assignment, loading the writer on its first missing item."""
    settings, load = _configure_writer(prompts, seed, model, revision, adapter, max_new_tokens, greedy, on_load)
    settings_hash = json_digest(settings)
    answers = []
    for prompt in prompts:
        key = {
            "id": prompt["id"],
            "seed": seed,
            "assignment_sha256": json_digest(prompt),
            "settings_sha256": settings_hash,
        }
        answer = journal.compute("writer", key, lambda prompt=prompt: _saved_answer(prompt, seed, settings, load()))
        if answer.get("settings") != settings:
            raise ValueError(f"{prompt['id']}: cached answer has different generator settings")
        answers.append(answer)
    return matched_answers(prompts, answers, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--model", default=BASE, help="Mini release, merged model directory, or Hub ID")
    parser.add_argument("--revision", help="40-character commit for a Hub model")
    parser.add_argument("--adapter", type=Path, help="local attention LoRA directory")
    parser.add_argument("--greedy", action="store_true", help="use greedy decoding for IFEval")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or not 0 <= args.seed < 2**32:
        parser.error("use a positive generation budget and a 32-bit unsigned seed")
    if args.out.exists():
        raise FileExistsError(args.out)
    prompts = read_jsonl(args.prompts)
    settings, load = _configure_writer(
        prompts, args.seed, args.model, args.revision, args.adapter, args.max_new_tokens, args.greedy
    )
    write_answers(prompts, args.out, args.seed, settings, load())


if __name__ == "__main__":
    main()
