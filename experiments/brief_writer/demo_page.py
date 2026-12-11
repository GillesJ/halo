"""What both demo pages show: the side-by-side samples of Inkling-2-Mini and the Unsloppable Copywriter, hand-picked
and complete, and the frozen sample briefs with their recorded answers, read from the JSON files beside this module."""

import json
import os
import re
from pathlib import Path

import gradio as gr
from writeup import DEMO_WRITER, NAME, PASS_MARGIN, PICKS

HERE = Path(__file__).resolve().parent
MODEL_REPO = os.environ.get("MODEL_REPO", "")
TITLE = os.environ.get("DEMO_TITLE", NAME)
BASE_NAME = "Inkling-2-Mini"
GALLERY = json.loads((HERE / "demo-gallery.json").read_bytes())
SAMPLES = {s["title"]: s for s in json.loads((HERE / "demo-samples.json").read_bytes())["samples"]}
COLLECTIONS = {"Picks": PICKS["examples"], "Every pair": GALLERY["examples"]}


PASS_LABEL = "✅ PASS: NOT AI"
FAIL_LABEL = "❌ FAIL: AI DETECTED"


def verdict(margin):
    """The GPTTrace verdict every demo page shows: a pass at or below the cut, a fail above it."""
    return f"**{PASS_LABEL if margin <= PASS_MARGIN else FAIL_LABEL}**"


def gallery_card(writer_name, answer):
    margin = answer["margin"]
    head = f"**{writer_name}**: " + (
        f"{verdict(margin)} · GPTTrace margin {margin:.2f}"
        if margin is not None
        else f"not scored ({answer['status']}, {answer['words']} words)"
    )
    return f"{head}\n\n{answer['text']}"


def example_choices(collection):
    """Dropdown entries: each example's title, numbered within its title."""
    seen, choices = {}, []
    for i, example in enumerate(COLLECTIONS[collection]):
        seen[example["title"]] = seen.get(example["title"], 0) + 1
        choices.append((f"{example['title']} {seen[example['title']]}", i))
    return choices


def pick_collection(collection):
    return gr.update(choices=example_choices(collection), value=0), collection_note(collection)


def show_example(collection, index):
    example = COLLECTIONS[collection][int(index or 0)]
    return (
        f"**Brief:** {example['brief']}",
        gallery_card(BASE_NAME, example["vanilla"]),
        gallery_card(DEMO_WRITER, example["runA"]),
    )


def collection_note(collection):
    if collection == "Picks":
        s = PICKS["summary"]
        return (
            f"Hand-picked for prose from {PICKS['pairs']} pairs: 40 copywriting briefs, each answered six times by both "
            f"models on shared seeds. Stage 2 passed GPTTrace in {s['runA']['passes']} answers and {BASE_NAME} in "
            f"{s['vanilla']['passes']}; with curly quotes, dashes and markdown folded to plain text it is "
            f"{s['runA']['passes_plain']} against {s['vanilla']['passes_plain']}. These {len(PICKS['examples'])} come "
            f"from the {PICKS['qualifying']} pairs where stage 2 passed and {BASE_NAME} did not, so they show the "
            "best case."
        )
    s = GALLERY["summary"]
    return (
        f"Every pair on 8 template briefs, two seeds each, none left out. Mean margin: {BASE_NAME} "
        f"{s['vanilla']['mean_margin']:.2f}, stage 2 {s['runA']['mean_margin']:.2f}. Passes at the cut: "
        f"{s['vanilla']['passes']} of {s['vanilla']['answers']} and {s['runA']['passes']} of {s['runA']['answers']}."
    )


def build_gallery(demo):
    """The samples section inside ``demo``'s layout: a collection, an example, and the two answers side by side."""
    gr.Markdown(
        f"{BASE_NAME} and stage 2 of the {NAME}, the GRPO experiment rather than the judged model, answered each brief on the same seed. GPTTrace marks an answer {PASS_LABEL} "
        f"at a margin of {PASS_MARGIN:.2f} or below and {FAIL_LABEL} above it; lower reads more human."
    )
    collection = gr.Radio(list(COLLECTIONS), value="Picks", show_label=False)
    note = gr.Markdown(collection_note("Picks"))
    picker = gr.Dropdown(example_choices("Picks"), value=0, label="Example")
    shown = gr.Markdown()
    with gr.Row(equal_height=False):
        left, right = gr.Markdown(container=True), gr.Markdown(container=True)
    collection.change(pick_collection, collection, [picker, note])
    picker.change(show_example, [collection, picker], [shown, left, right])
    demo.load(show_example, [collection, picker], [shown, left, right])


def replay_frames(text, ticks):
    """``text`` revealed in ``ticks`` growing prefixes, whitespace kept, the last of them ``text`` itself."""
    parts = re.split(r"(\s+)", text)
    step = -(-len(parts) // ticks)
    return ["".join(parts[: i + step]) for i in range(0, len(parts), step)]
