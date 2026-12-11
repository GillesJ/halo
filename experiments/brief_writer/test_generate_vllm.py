"""Offline checks for vLLM response normalization and durable scheduling."""

import sys
from types import SimpleNamespace

import ifeval
import pytest
from generate import REVISION, answer_record, assignment_seed
from records import file_sha256, read_jsonl, sha256_text, write_jsonl

pytest.importorskip("loguru", reason="vLLM pilot image dependency")
writer = pytest.importorskip("generate_vllm")


def test_completion_ids_distinguishes_eos_from_length():
    def output(ids, reason, stop=None):
        return SimpleNamespace(token_ids=ids, finish_reason=reason, stop_reason=stop)

    assert writer.completion_ids(output([1, 2], "stop", 9), 9, 3) == [1, 2, 9]
    assert writer.completion_ids(output([1, 2, 9], "stop"), 9, 3) == [1, 2, 9]
    assert writer.completion_ids(output([1, 2, 3], "length"), 9, 3) == [1, 2, 3]
    assert writer.completion_ids(output([1, 2, 9], "length"), 9, 3) == [1, 2, 9]
    with pytest.raises(ValueError, match="unexpected vLLM stop"):
        writer.completion_ids(output([1, 2], "stop", "text stop"), 9, 3)


def test_resume_keeps_chunk_membership_and_rejects_mixed_settings(tmp_path):
    prompts = [{"id": str(i), "prompt": f"prompt {i}"} for i in range(65)]
    settings = {"model": "Mini", "revision": "immutable", "engine": "vllm"}
    seed = 17
    calls = []

    def generate(chunk):
        calls.append([row["id"] for row in chunk])
        return {
            "answers": [
                answer_record(
                    row,
                    seed,
                    settings,
                    {
                        "text": "answer",
                        "text_sha256": sha256_text("answer"),
                        "status": "ok",
                        "stop_reason": "eos",
                        "output_token_ids": [int(row["id"]), 99],
                    },
                    0.1,
                )
                for row in chunk
            ],
            "generation_seconds": 1.0,
            "generated_tokens": len(chunk) * 2,
            "compute_seconds": 1.0,
        }

    def interrupted(chunk):
        if chunk[0]["id"] == "32":
            raise RuntimeError("interrupted")
        return generate(chunk)

    resumed = tmp_path / "resumed"
    resumed.mkdir()
    with pytest.raises(RuntimeError, match="interrupted"):
        writer.run_chunks(prompts[32:], seed, {**settings, "engine": "other"}, resumed, interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        writer.run_chunks(prompts, seed, settings, resumed, interrupted)
    stats = writer.run_chunks(prompts, seed, settings, resumed, generate)
    assert [len(chunk) for chunk in calls] == [32, 32, 1]
    assert stats["cached_chunks"] == 1
    assert stats["completed"] == stats["complete_answers"] == 65

    uninterrupted = tmp_path / "uninterrupted"
    uninterrupted.mkdir()
    writer.run_chunks(prompts, seed, settings, uninterrupted, generate)
    assert read_jsonl(resumed / "answers.jsonl") == read_jsonl(uninterrupted / "answers.jsonl")
    with pytest.raises(ValueError, match="writer request differs"):
        writer.run_chunks(prompts, seed, {**settings, "engine": "other"}, resumed, generate)
    record = next((resumed / "chunks" / "writer_chunk").glob("*.json"))
    record.write_text("{}")
    with pytest.raises(ValueError, match="corrupt"):
        writer.run_chunks(prompts, seed, settings, resumed, generate)


@pytest.mark.parametrize("mode", ["writing", "pilot", "ifeval"])
def test_main_batches_token_ids_with_independent_seeds(tmp_path, monkeypatch, mode):
    base = tmp_path / REVISION
    base.mkdir()
    if mode == "ifeval":
        source = tmp_path / ifeval.INPUT["filename"]
        write_jsonl(
            source,
            [
                {
                    "key": i,
                    "prompt": str(i),
                    "instruction_id_list": ["length_constraints:number_words"],
                    "kwargs": [{}],
                }
                for i in reversed(range(541))
            ],
        )
        monkeypatch.setitem(ifeval.INPUT, "sha256", file_sha256(source))
        expected = ifeval.assignments(tmp_path)
    else:
        (tmp_path / "manifest.json").write_text("{}")
        prompts = [
            {
                "id": str(i),
                "prompt": str(i),
                "dataset": "story",
                "revision": "rev",
                "source_id": str(i),
                "group_id": str(i),
                "split": "dev",
            }
            for i in range(24 if mode == "pilot" else 3)
        ]
        monkeypatch.setattr(writer, "read_split", lambda *_: prompts)
        expected = prompts[:16] if mode == "pilot" else prompts
    tokenizer = SimpleNamespace(
        eos_token_id=99,
        bos_token_id=42,
        pad_token_id=0,
        model_max_length=8192,
        get_chat_template=lambda: "template",
    )
    monkeypatch.setattr(writer.PreTrainedTokenizerFast, "from_pretrained", lambda *_, **__: tokenizer)
    (base / "config.json").write_text(
        '{"model_type":"inkling2_loop","text_config":{"model_max_length":8192},"eos_token_id":99}'
    )
    monkeypatch.setattr(writer, "render_prompt", lambda tokenizer, row, **_: [int(row["prompt"])])
    monkeypatch.setattr(writer.torch.cuda, "get_device_name", lambda: "test GPU")
    monkeypatch.setattr(
        writer,
        "completion_fields",
        lambda _tokenizer, ids, *_: {
            "text": "visible",
            "text_sha256": sha256_text("visible"),
            "status": "ok",
            "output_token_ids": ids,
            "stop_reason": "eos",
        },
    )
    calls = []

    class Engine:
        def __init__(self, **options):
            assert options["model"] == str(base)
            assert options["max_num_seqs"] == 8
            assert not options.get("skip_tokenizer_init")

        def generate(self, batch, sampling, **_):
            calls.append((batch, sampling))
            return [
                SimpleNamespace(
                    prompt_token_ids=row["prompt_token_ids"],
                    finished=True,
                    outputs=[SimpleNamespace(token_ids=[11, 99], finish_reason="stop")],
                )
                for row in batch
            ]

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace, __version__="test")
    )
    out = tmp_path / "answers"
    suite = "ifeval" if mode == "ifeval" else "smoke"
    argv = ["--data", str(tmp_path), "--out", str(out), "--model-path", str(base), "--suite", suite]
    if mode == "pilot":
        argv.extend(("--pilot-batch-size", "8"))
    elif mode == "ifeval":
        with pytest.raises(SystemExit):
            writer.main([*argv, "--source", "writingbench"])
        assert not calls
    stats = writer.main(argv)
    assert stats["completed"] == stats["complete_answers"] == len(expected)
    assert [row["prompt_token_ids"] for batch, _ in calls[1:] for row in batch] == [
        [int(row["prompt"])] for row in expected
    ]
    samples = [param for _, params in calls[1:] for param in params]
    assert [param.seed for param in samples] == [assignment_seed(17, row["id"]) for row in expected]
    answers = read_jsonl(out / "answers.jsonl")
    assert stats["answers_sha256"] == file_sha256(out / "answers.jsonl")
    assert [row["id"] for row in answers] == [row["id"] for row in expected]
    assert [row["output_token_ids"] for row in answers] == [[11, 99]] * len(expected)
    if mode == "ifeval":
        batch_sizes = [32] * 16 + [29]
        assert all(param.temperature == 0 and not hasattr(param, "top_p") for param in samples)
        assert all(not answer["settings"]["sampling"]["do_sample"] for answer in answers)
    else:
        batch_sizes = [8, 8] if mode == "pilot" else [3]
        assert all((param.temperature, param.top_p, param.top_k) == (0.7, 0.8, 20) for param in samples)
        assert all(answer["settings"]["sampling"]["do_sample"] for answer in answers)
    assert [batch["prompts"] for batch in stats["batches"]] == batch_sizes
    assert [batch["stop_reasons"] for batch in stats["batches"]] == [{"eos": len(batch)} for batch, _ in calls[1:]]
    assert stats["estimated_compute_usd"] > 0
    writer.main(argv)
    assert len(calls) == len(batch_sizes) + 1
