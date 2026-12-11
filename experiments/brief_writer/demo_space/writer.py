"""The demo's model side: run A's merged writer on vLLM and GPTTrace on one GPU. The page imports it only once it is
serving, since vLLM, torch and transformers take up to two minutes to import on a freshly started Space."""

import asyncio
import time
import uuid
from pathlib import Path

from answer_stream import stream_view
from demo_brief import MAX_NEW_TOKENS
from generate import render_prompt
from generate_vllm import completion_ids
from huggingface_hub import snapshot_download
from shade_detector import PROTOCOL, RELEASE_FILES, load_gpttrace
from shade_rollout import ENGINE, EVALUATION
from shade_scoring import score_documents
from transformers import PreTrainedTokenizerFast
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import TokensPrompt
from vllm.v1.engine.async_llm import AsyncLLM

PROMPT_TOKENS = 1024
# Seconds between streamed updates: each one decodes the whole answer and re-renders it in the browser.
STREAM_INTERVAL = 0.1


class Writer:
    """Downloads and loads the writer and the detector. vLLM starts first: once this process has touched CUDA, vLLM
    must spawn its engine core, which re-imports the app module."""

    def __init__(self, model_repo, store, warm_text):
        root = Path(snapshot_download(model_repo, allow_patterns=["merged/*"], local_dir=store / "model")) / "merged"
        detector = store / "gpttrace"
        snapshot_download(
            PROTOCOL["detector"][0],
            revision=PROTOCOL["detector"][1],
            local_dir=detector,
            allow_patterns=list(RELEASE_FILES),
        )
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(root, local_files_only=True)
        self.engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=str(root),
                max_model_len=PROMPT_TOKENS + MAX_NEW_TOKENS,
                **{**ENGINE, "gpu_memory_utilization": 0.8, "max_num_seqs": 8},
            )
        )
        self.components = load_gpttrace(detector, "cuda")
        # The detector's first CUDA call sets up its kernels; pay it here, not in the first visitor's answer.
        score_documents([warm_text], self.components, "cuda")
        self.detector_lock = asyncio.Lock()

    async def score(self, text):
        """GPTTrace's margin for ``text``, or None when it cannot be scored."""
        async with self.detector_lock:
            reading = (await asyncio.to_thread(score_documents, [text], self.components, "cuda"))[0]
        return reading["score"] if reading["status"] == "ok" else None

    async def stream(self, brief, seed):
        """Yield ``(text, reasoning tokens, state)`` while answering ``brief`` at evaluation decoding on ``seed``,
        the last once the answer is finished. Raises ValueError for a brief over the prompt budget."""
        prompt = render_prompt(self.tokenizer, {"prompt": brief}, return_dict=False)
        if len(prompt) > PROMPT_TOKENS:
            raise ValueError("The brief is too long for the demo.")
        eos = self.tokenizer.eos_token_id
        params = SamplingParams(
            **{**EVALUATION, "max_tokens": MAX_NEW_TOKENS}, seed=seed, stop_token_ids=[eos], detokenize=False
        )
        updated = 0.0
        async for output in self.engine.generate(TokensPrompt(prompt_token_ids=prompt), params, uuid.uuid4().hex):
            if not output.finished and time.monotonic() - updated < STREAM_INTERVAL:
                continue
            updated = time.monotonic()
            completion = output.outputs[0]
            ids = completion_ids(completion, eos, MAX_NEW_TOKENS) if output.finished else list(completion.token_ids)
            yield stream_view(self.tokenizer, ids, MAX_NEW_TOKENS, output.finished)
