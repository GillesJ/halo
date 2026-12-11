"""The free page of the Unsloppable Copywriter: the writeup, each sample brief's answers recorded on a GPU and
replayed at about the speed they were written, the side-by-side samples and a link to the live GPU demo. It runs no
model."""

import os
import time

import gradio as gr
from demo_page import BASE_NAME, SAMPLES, TITLE, build_gallery, replay_frames, verdict
from writeup import DEMO_WRITER, chart_svg, page, samples_note, usp

# The GPU writer plans for about a second and writes a sample answer in about 9 more.
PLANNING_SECONDS = 1.0
WRITING_SECONDS = 9.0
TICK_SECONDS = 0.1
# The GPU Space's address, a Space variable `deploy_demo.py lite` sets.
LIVE_DEMO = os.environ.get("DEMO_FULL_SPACE", "")


def choose(title):
    """The sample's brief and a turn of 0."""
    return (SAMPLES[title]["brief"], 0) if title in SAMPLES else ("", 0)


def replay(title, turn):
    """Plays the sample's recorded answer for this turn, then names its seed and verdict; yields the answer, the
    status line and the next turn."""
    if title not in SAMPLES:
        raise gr.Error("Pick a sample brief first.")
    answers = SAMPLES[title]["answers"]
    answer = answers[turn % len(answers)]
    yield "", "Planning…", turn + 1
    time.sleep(PLANNING_SECONDS)
    for frame in replay_frames(answer["text"], round(WRITING_SECONDS / TICK_SECONDS)):
        yield frame, "Writing…", turn + 1
        time.sleep(TICK_SECONDS)
    yield (
        answer["text"],
        f"Recorded answer {turn % len(answers) + 1} of {len(answers)} · seed {answer['seed']} · "
        f"{verdict(answer['margin'])} · GPTTrace margin {answer['margin']:.2f}",
        turn + 1,
    )


def build_demo():
    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(
            f"# {TITLE}\n{usp()}\n\n{BASE_NAME} fine-tuned with Halo. This page replays answers from stage 2, a GRPO "
            "experiment trained against GPTTrace on top of the judged stage 1 model, each marked PASS: NOT AI or FAIL: "
            "AI DETECTED by GPTTrace; it runs no model."
            + (
                f"\n\n**[Try the live demo]({LIVE_DEMO})** to write from a brief of your own. It runs on a GPU and "
                "wakes in a few minutes if nobody has used it lately."
                if LIVE_DEMO
                else ""
            )
        )
        with gr.Tab("Writeup"):
            gr.HTML(chart_svg())
            gr.Markdown(page(chart=False))
        with gr.Tab("Recorded answers"):
            gr.Markdown(samples_note())
            sample = gr.Dropdown(list(SAMPLES), value=None, label="Sample brief")
            brief = gr.Textbox(label="Brief", lines=5, interactive=False)
            go = gr.Button("Play a recorded answer", variant="primary")
            status = gr.Markdown(
                f"Each press plays the next answer the {DEMO_WRITER} wrote for the brief, one seed each."
            )
            answer = gr.Markdown(container=True, min_height=200)
            turn = gr.State(0)
            sample.change(choose, sample, [brief, turn])
            go.click(replay, [sample, turn], [answer, status, turn], concurrency_limit=None)
        with gr.Tab("Side by side"):
            build_gallery(demo)
    demo.queue(max_size=64, default_concurrency_limit=None, api_open=False)
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())
