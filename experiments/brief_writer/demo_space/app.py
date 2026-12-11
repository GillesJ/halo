"""The Unsloppable Copywriter on a GPU: a brief in, a streamed answer out with its GPTTrace margin, and the side-by-side
samples against Inkling-2-Mini. The page serves before the model loads, and a monthly budget pauses the Space once
spent."""

import logging
import os
import random
import tarfile
import threading
from pathlib import Path

import gradio as gr
from demo_brief import BRIEF_LIMIT, HOURLY_LIMIT, MAX_NEW_TOKENS, HourlyLimit, check_brief
from demo_budget import Budget
from demo_page import BASE_NAME, GALLERY, MODEL_REPO, PASS_MARGIN, SAMPLES, TITLE, build_gallery, verdict
from gradio_client import Client
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from shade_reward import MIN_WORDS
from writeup import chart_svg, page, samples_note, usp

STORE = Path(os.environ.get("DEMO_STORE", "/tmp/demo"))
# A dataset repository holding the compile, autotune and Triton caches of an earlier boot on the same image and GPU.
CACHE_REPO = os.environ.get("DEMO_CACHE_REPO", "")
CACHES = Path.home() / ".cache"
CACHE_FILE = "caches.tar"
# The month's spend cap and the hardware's hourly rate; unset, as off the Hub, nothing is charged.
BUDGET_USD = float(os.environ.get("DEMO_BUDGET_USD", 0))
HOURLY_USD = float(os.environ.get("DEMO_HOURLY_USD", 0))
# A token with write access to this Space, to pause it, and to CACHE_REPO, for the ledger and the caches.
WRITE_TOKEN = os.environ.get("BUDGET_TOKEN", "")
LIMIT = int(os.environ.get("DEMO_HOURLY_LIMIT", HOURLY_LIMIT))


def restore_caches():
    """Unpack an earlier boot's caches; returns False when the repository holds none yet."""
    try:
        bundle = hf_hub_download(CACHE_REPO, CACHE_FILE, repo_type="dataset")
    except (EntryNotFoundError, RepositoryNotFoundError):
        return False
    with tarfile.open(bundle) as tar:
        tar.extractall(CACHES, filter="data")
    return True


def save_caches(token):
    """Pack this boot's caches into ``CACHE_REPO``, for the next boot to skip compiling and autotuning."""
    bundle = STORE / CACHE_FILE
    with tarfile.open(bundle, "w") as tar:
        for entry in CACHES.iterdir():
            tar.add(entry, arcname=entry.name)
    api = HfApi(token=token)
    api.create_repo(CACHE_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=bundle, path_in_repo=CACHE_FILE, repo_id=CACHE_REPO, repo_type="dataset")


class Writing:
    """The page's side of a Write: the brief check, the hourly limit, the seed and the status lines, around a writer
    that is set once the model has loaded and a ``ready`` flag set once its warm-up has run."""

    def __init__(self, limit):
        self.writer = None
        self.ready = threading.Event()
        self.limit = HourlyLimit(limit)

    async def write(self, brief, seed, request: gr.Request):
        """Stream an answer to ``brief``; ``seed`` blank draws a random one. The last status names the seed, and the
        GPTTrace margin once the answer is complete."""
        try:
            brief = check_brief(brief)
        except ValueError as error:
            raise gr.Error(str(error)) from None
        if self.writer is None:
            raise gr.Error("The model is still loading; Write turns on when it is ready.")
        if not self.limit.allow(visitor(request)):
            raise gr.Error(f"The demo allows {LIMIT} answers per visitor per hour.")
        seed = random.randrange(2**31) if seed is None or seed == "" else int(seed)
        text, state = "", "thinking"
        try:
            async for text, reasoning, state in self.writer.stream(brief, seed):
                note = {"thinking": f"Planning ({reasoning} reasoning tokens)…", "writing": "Writing…"}.get(state, "")
                yield text, note
        except ValueError as error:
            raise gr.Error(str(error)) from None
        words = len(text.split())
        if state != "done":
            yield text, f"The answer did not finish ({state}). Seed {seed}."
            return
        margin = await self.writer.score(text) if words >= MIN_WORDS else None
        yield text, f"{margin_line(margin, words)} {words} words. Seed {seed}."


def choose_sample(title):
    """The sample's brief, its frozen seeds and a turn of 0."""
    chosen = SAMPLES.get(title)
    return (chosen["brief"], chosen["seeds"], 0) if chosen else ("", [], 0)


def take_seed(seeds, turn):
    """The seed for this Write and the next turn: a sample's frozen seeds in order, else blank for a random one."""
    return (seeds[turn % len(seeds)] if seeds else None), turn + 1


def visitor(request):
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def margin_line(margin, words):
    if margin is None:
        return f"GPTTrace needs at least {MIN_WORDS} words; this answer has {words}."
    return f"{verdict(margin)} · GPTTrace margin **{margin:.2f}** against the {PASS_MARGIN:.2f} cut (lower reads more human)."


LIMITS = f"""
## Limits of this demo

Briefs up to {BRIEF_LIMIT} characters, {MAX_NEW_TOKENS} new tokens, {LIMIT} answers per visitor per hour.
Prompts are not stored.
"""


def build_demo(writing):
    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(
            f"# {TITLE}\n{usp()}\n\n{BASE_NAME} fine-tuned with Halo. This page runs stage 2, a GRPO experiment "
            "trained against GPTTrace on top of the judged stage 1 model. Each answer is marked PASS: NOT AI or "
            "FAIL: AI DETECTED by GPTTrace."
        )
        sample = gr.Dropdown(list(SAMPLES), value=None, label="Start from a sample brief")
        gr.Markdown(
            samples_note()
            + " While others are writing too, an answer can differ from the recorded one, and briefs of "
            "your own pass far less often."
        )
        brief = gr.Textbox(label="Brief", lines=5, max_length=BRIEF_LIMIT, placeholder="Describe what to write…")
        go = gr.Button("Loading the model…", variant="primary", interactive=False)
        status = gr.Markdown(
            "The model takes a few minutes to load after the Space wakes. Read the samples below "
            "meanwhile; Write turns on when it is ready."
        )
        answer = gr.Markdown(container=True, min_height=200)
        seeds, turn, seed = gr.State([]), gr.State(0), gr.Number(visible=False, precision=0)
        sample.change(choose_sample, sample, [brief, seeds, turn])
        brief.input(lambda: ([], 0), None, [seeds, turn])
        go.click(take_seed, [seeds, turn], [seed, turn], queue=False).then(
            writing.write, [brief, seed], [answer, status], concurrency_limit=4, api_name="write"
        )

        build_gallery(demo)

        def readiness():
            if not writing.ready.is_set():
                return gr.Button(), gr.Markdown(), gr.Timer()
            return gr.Button("Write", interactive=True), gr.Markdown(""), gr.Timer(active=False)

        poll = gr.Timer(3)
        poll.tick(readiness, None, [go, status, poll], queue=False, show_progress="hidden")
        demo.load(readiness, None, [go, status, poll], queue=False, show_progress="hidden")

        with gr.Accordion("Appendix: how it was trained and scored", open=False):
            gr.HTML(chart_svg())
            gr.Markdown(page(chart=False) + LIMITS)
    demo.queue(max_size=16, default_concurrency_limit=4, api_open=False)
    return demo


def warm(demo):
    """One sample answer through the app's own queue. vLLM JIT-compiles its Triton kernels (routing, expert GEMMs,
    the top-k/top-p sampler) on its first request, about 20 s that would otherwise fall on the first visitor."""
    Client(demo.local_url, verbose=False).predict(next(iter(SAMPLES.values()))["brief"], None, api_name="/write")


def start_budget():
    """Charges this boot to the month's ledger and watches the spend from then on; refuses to start when the budget
    cannot be kept or is spent."""
    space = os.environ.get("SPACE_ID", "")
    if not (WRITE_TOKEN and CACHE_REPO and space and HOURLY_USD):
        raise SystemExit(
            "DEMO_BUDGET_USD is set but the guard cannot keep it: it needs the BUDGET_TOKEN secret (a token with write "
            "access to this Space and to DEMO_CACHE_REPO), DEMO_CACHE_REPO, DEMO_HOURLY_USD and SPACE_ID"
        )
    budget = Budget(HfApi(token=WRITE_TOKEN), CACHE_REPO, space, BUDGET_USD, HOURLY_USD)
    if not budget.start():
        raise SystemExit(f"this month's ${BUDGET_USD:.2f} budget is spent; the Space is paused")
    threading.Thread(target=budget.watch, args=(threading.Event(),), daemon=True).start()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if BUDGET_USD:
        start_budget()
    writing = Writing(LIMIT)
    demo = build_demo(writing)
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft(), prevent_thread_lock=True)
    restored = bool(CACHE_REPO) and restore_caches()
    # Imported only now: the vLLM, torch and transformers imports would otherwise hold back the page.
    from writer import Writer  # noqa: PLC0415

    writing.writer = Writer(MODEL_REPO, STORE, GALLERY["examples"][0]["runA"]["text"])
    warm(demo)
    writing.ready.set()
    if CACHE_REPO and not restored and WRITE_TOKEN:
        threading.Thread(target=save_caches, args=(WRITE_TOKEN,), daemon=True).start()
    demo.block_thread()
