import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import generate
import pytest
import torch
from generate import (
    BASE,
    REVISION,
    attach_adapter,
    generate_answer,
    generate_saved,
    parse_completion,
    resolve_model_revision,
    write_answers,
)
from journal import Journal
from records import read_jsonl, sha256_text
from safetensors.torch import load_file, save_file
from transformers import (
    GenerationConfig,
    Inkling2LoopConfig,
    Inkling2LoopForConditionalGeneration,
)
from transformers.models.inkling2_loop import modeling_inkling2_loop


@pytest.fixture(autouse=True)
def native_cpu_convolutions(monkeypatch):
    # Halo installs the CUDA-only extension. These CPU fixtures use Mini's upstream PyTorch implementations.
    for name in ("causal_conv1d_fn", "causal_conv1d_update"):
        monkeypatch.setattr(modeling_inkling2_loop, name, inspect.unwrap(getattr(modeling_inkling2_loop, name)))


def test_visible_text_uses_channel_token_boundaries(tokenizer):
    reason = "<|message_model|><|content_thinking|>work<|end_message|>"
    answer = "<|message_model|><|content_text|>line one\n\nline two"
    ids = tokenizer.encode(reason + answer + "<|end_message|><|content_model_end_sampling|>")
    n = len(tokenizer.encode("work"))
    assert parse_completion(tokenizer, ids, len(ids)) == ("line one\n\nline two", "ok", n, "eos")
    partial = tokenizer.encode(reason + answer)
    assert parse_completion(tokenizer, partial, len(partial)) == (
        "line one\n\nline two",
        "token_limit",
        n,
        "token_limit",
    )
    assert parse_completion(tokenizer, tokenizer.encode(reason + tokenizer.eos_token), 64) == ("", "empty", n, "eos")
    thinking = tokenizer.encode("<|content_thinking|>work")
    assert parse_completion(tokenizer, thinking, len(thinking)) == ("", "token_limit", n, "token_limit")
    malformed = tokenizer.encode("<|content_thinking|>work<|content_text|>leak<|end_message|>" + tokenizer.eos_token)
    assert parse_completion(tokenizer, malformed, 64)[:2] == ("", "parse_error")
    toolkit = tokenizer.encode("<|message_tool|><|content_text|>leak<|end_message|>" + tokenizer.eos_token)
    assert parse_completion(tokenizer, toolkit, 64)[:2] == ("", "parse_error")
    named = tokenizer.encode("<|message_model|>editor<|content_text|>work<|end_message|>" + tokenizer.eos_token)
    assert parse_completion(tokenizer, named, 64)[:2] == ("work", "ok")
    assert parse_completion(tokenizer, tokenizer.encode("unframed" + tokenizer.eos_token), 64)[:2] == (
        "",
        "parse_error",
    )


def _prompt(key):
    return {
        "id": key,
        "prompt": "Please write.",
        "dataset": "test",
        "source_id": key,
        "group_id": key,
        "revision": "test-rev",
        "split": "dev",
        "rubric": ["for the reader only"],
    }


def test_resume_preserves_completed_rows_and_seed_assignment(tmp_path):
    prompts = [_prompt("c"), _prompt("a")]
    settings = {"model": BASE, "revision": REVISION}
    out = tmp_path / "answers.jsonl"

    def generate(prompt, seed):
        text = f"answer to {prompt['id']} at {seed}"
        return {"text": text, "text_sha256": sha256_text(text), "status": "ok"}

    def fail_on_second(prompt, seed):
        if prompt["id"] == "a":
            raise RuntimeError("interrupted")
        return generate(prompt, seed)

    with pytest.raises(RuntimeError, match="interrupted"):
        write_answers(prompts, out, 17, settings, fail_on_second)
    assert not out.exists()
    pending = out.with_name(out.name + ".partial")
    first = read_jsonl(pending)[0]
    with pending.open("ab") as file:
        file.write(b'{"broken":')
    with pytest.raises(ValueError, match="settings"):
        write_answers(prompts, out, 17, {**settings, "different": True}, generate)
    with pytest.raises(ValueError, match="differs"):
        write_answers([{**prompts[0], "rubric": ["changed"]}, prompts[1]], out, 17, settings, generate)
    write_answers(prompts, out, 17, settings, generate)
    rows = read_jsonl(out)
    assert rows[0] == first
    assert len(rows) == 2 and not pending.exists()
    assert all(row["rubric"] == ["for the reader only"] for row in rows)
    reordered = tmp_path / "reordered.jsonl"
    write_answers(prompts[::-1], reordered, 17, settings, generate)
    assert [(r["id"], r["item_seed"], r["text"]) for r in rows] == [
        (r["id"], r["item_seed"], r["text"]) for r in reversed(read_jsonl(reordered))
    ]
    with pytest.raises(FileExistsError):
        write_answers(prompts, out, 17, settings, generate)


@pytest.fixture
def journal_writer(tokenizer, monkeypatch):
    completions, loads, fail = [], [], set()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture GPU")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(generate, "set_seed", lambda *args, **kwargs: None)
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(
        generate.AutoConfig, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(model_type="inkling2_loop")
    )
    monkeypatch.setattr(
        Inkling2LoopForConditionalGeneration,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(eval=lambda: None),
    )
    monkeypatch.setattr("halo.model_loading.finalization.finalize_loaded_model", lambda writer: loads.append(writer))

    def answer(model, tokenizer, config, prompt, item_seed):
        if prompt["id"] in fail:
            raise RuntimeError("interrupted writer")
        completions.append(prompt["id"])
        text = f"answer {prompt['id']} at {item_seed}"
        status = "token_limit" if prompt["id"] == "45" else "ok"
        return {"text": text, "text_sha256": sha256_text(text), "status": status}

    monkeypatch.setattr(generate, "generate_answer", answer)
    return completions, loads, fail


def test_smoke_journal_saves_eight_noncontiguous_items_on_a_216_item_development_run(tmp_path, journal_writer):
    completions, loads, _ = journal_writer
    settings = {"seed": 17, "model": BASE, "revision": None, "adapter": None, "max_new_tokens": 64}
    timed = []
    prompts = [_prompt(str(i)) for i in range(216)]
    smoke = [prompts[i] for i in (4, 17, 45, 98, 102, 171, 183, 199)]
    pilot = Journal(tmp_path / "smoke")
    initial = generate_saved(smoke, journal=pilot, on_load=timed.append, **settings)
    assert len(completions) == 8 and len(timed) == len(loads) == 1
    current = Journal(tmp_path / "development", reuse=pilot.root)
    completions.clear()
    answers = generate_saved(prompts, journal=current, on_load=timed.append, **settings)
    assert len(completions) == 208
    assert [row["id"] for row in answers] == [p["id"] for p in prompts]
    assert [answers[int(old["id"])] for old in initial] == initial
    assert answers[45]["status"] == "token_limit"
    assert len(timed) == len(loads) == 2 and all(seconds >= 0 for seconds in timed)
    assert generate_saved(prompts, journal=current, on_load=timed.append, **settings) == answers
    assert len(completions) == 208 and len(timed) == len(loads) == 2
    completions.clear()
    longer = generate_saved(prompts, journal=current, on_load=timed.append, **{**settings, "max_new_tokens": 65})
    assert len(completions) == 216 and len(timed) == len(loads) == 3
    assert all(r["settings"]["sampling"]["max_new_tokens"] == 65 for r in longer)


def test_interrupted_journal_recovers_and_checks_assignment_and_seed(tmp_path, journal_writer):
    completions, _, fail = journal_writer
    prompts = [_prompt("c"), _prompt("a")]
    settings = {"seed": 17, "model": None, "revision": None, "adapter": None, "max_new_tokens": None}
    journal = Journal(tmp_path)
    fail.add("a")
    with pytest.raises(RuntimeError, match="interrupted writer"):
        generate_saved(prompts, journal=journal, **settings)
    assert [key["id"] for stage, key, _ in journal.entries() if stage == "writer"] == ["c"]
    fail.clear()
    answers = generate_saved(prompts, journal=Journal(tmp_path), **settings)
    assert [r["id"] for r in answers] == ["c", "a"] and completions == ["c", "a"]
    generate_saved([{**prompts[0], "rubric": ["different"]}], journal=journal, **settings)
    other_seed = generate_saved(prompts[:1], journal=journal, **{**settings, "seed": 26})
    assert other_seed[0]["item_seed"] != answers[0]["item_seed"] and completions == ["c", "a", "c", "c"]


def _tiny_mini(vocab_size):
    text = {
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 8,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "vocab_size": vocab_size,
        "unpadded_vocab_size": vocab_size,
        "sliding_window_size": 16,
        "rel_extent": 16,
        "d_rel": 4,
        "n_layers_per_attn_res_block": 1,
        "loop_layer_index_start": 1,
        "loop_layer_index_end": 3,
        "loop_num_passes": 2,
        "loop_gate_rank": 8,
    }
    vision = {
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "text_hidden_size": 32,
        "projection_hidden_dim": 32,
    }
    config = Inkling2LoopConfig(text_config=text, vision_config=vision, name_or_path=BASE)
    config._attn_implementation = "eager"
    return Inkling2LoopForConditionalGeneration(config).eval()


def test_native_mini_generates_once_and_respects_context(tokenizer):
    torch.manual_seed(17)
    model = _tiny_mini(len(tokenizer))
    config = GenerationConfig(
        max_new_tokens=2, do_sample=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id
    )
    first = generate_answer(model, tokenizer, config, _prompt("a"), 17)
    second = generate_answer(model, tokenizer, config, {**_prompt("a"), "rubric": ["different private rubric"]}, 17)
    assert first == second and 0 < len(first["output_token_ids"]) <= 2
    assert first["text_sha256"] == sha256_text(first["text"])
    config.max_new_tokens = tokenizer.model_max_length
    rejected = generate_answer(model, tokenizer, config, _prompt("a"), 17)
    assert rejected["status"] == "context_overflow" and rejected["output_token_ids"] == []


def test_merged_mini_revision_identifies_its_weights(tmp_path):
    vanilla = _tiny_mini(96)
    vanilla.save_pretrained(tmp_path)
    first = resolve_model_revision(str(tmp_path), None)
    recovered = Inkling2LoopForConditionalGeneration.from_pretrained(tmp_path, attn_implementation="eager").eval()
    x = torch.tensor([[2, 4, 8]])
    with torch.no_grad():
        torch.testing.assert_close(vanilla(x).logits, recovered(x).logits, rtol=0, atol=0)
        recovered.lm_head.weight.add_(0.1)
    recovered.save_pretrained(tmp_path)
    assert resolve_model_revision(str(tmp_path), None) != first
    with pytest.raises(ValueError, match="immutable"):
        resolve_model_revision("participant/tuned", "main")


def test_attention_adapter_reload_preserves_logits(tmp_path):
    peft = pytest.importorskip("peft")
    torch.manual_seed(17)
    vanilla = _tiny_mini(96)
    live = peft.get_peft_model(
        copy.deepcopy(vanilla),
        peft.LoraConfig(
            r=2,
            lora_alpha=4,
            task_type="CAUSAL_LM",
            target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        ),
    ).eval()
    x = torch.tensor([[3, 4, 5]])
    with torch.no_grad():
        for name, parameter in live.named_parameters():
            if ".lora_B." in name:
                parameter.normal_(std=0.1)
        expected = live(x).logits
        assert not torch.equal(expected, vanilla(x).logits)
    live.save_pretrained(tmp_path, save_embedding_layers=False)
    with pytest.raises(ValueError, match="base"):
        attach_adapter(vanilla, tmp_path, "wrong/writer", REVISION)
    hashes = attach_adapter(vanilla, tmp_path, BASE, REVISION)
    assert "adapter_model.safetensors" in hashes
    with torch.no_grad():
        torch.testing.assert_close(vanilla(x).logits, expected, rtol=0, atol=0)
    weights = tmp_path / "adapter_model.safetensors"
    saved = load_file(weights)
    saved.pop(next(iter(saved)))
    save_file(saved, weights)
    with pytest.raises(ValueError, match="exactly match"):
        attach_adapter(_tiny_mini(96), tmp_path, BASE, REVISION)
    config = Path(tmp_path, "adapter_config.json")
    config.write_text(json.dumps({**json.loads(config.read_text()), "revision": "wrong"}))
    with pytest.raises(ValueError, match="revision"):
        attach_adapter(vanilla, tmp_path, BASE, REVISION)
