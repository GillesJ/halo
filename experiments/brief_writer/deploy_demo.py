"""Publish the Unsloppable Copywriter, one stage per command: ``gallery`` writes and scores the side-by-side examples
on Modal, ``picks`` runs the pick search, ``pick ID...`` keeps chosen pairs, ``model --release stage-1|stage-2``
uploads a writer and its card to a private Hub repository, ``card`` rewrites both cards, ``space`` builds the private
GPU Space, which pauses itself once its month costs ``DEMO_BUDGET_USD`` ($50 unset), ``lite`` builds the free page
with the writeup and recorded answers and a link to the GPU Space, ``wake``, ``pause`` and ``status`` operate the GPU
Space, ``rename`` moves the stage 2 model and the page from their earlier names, and ``publish`` makes both models,
the data, the trajectories and both Spaces public.

Paid Modal stages run under ``SHADE_PROTOCOL=capped-reward-protocol.json`` and its metered-spend stop. The Hub
namespace is read from the logged-in token and never written to the repository."""

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from writeup import CHART, INPUTS, LIVE_DEMO_URL, NAME, chart_svg, headline, page

HERE = Path(__file__).resolve().parent
SPACE_SOURCE = HERE / "demo_space"
LITE_SOURCE = HERE / "lite_space"
GALLERY = HERE / "demo-gallery.json"
CANDIDATES = HERE / "demo-pick-candidates.json"
PICKS = HERE / "demo-picks.json"
DATA = ("shade-protocol.json", *INPUTS)
TITLE = NAME
# The two released writers: stage 1 (DPO), the judged checkpoint, and stage 2 (GRPO on top), the one the demo shows.
MODEL_NAMES = {"stage-1": "Unsloppable-Copywriter", "stage-2": "Unsloppable-Copywriter-GRPO"}
DEMO_RELEASE = "stage-2"
DATASET_NAME = "Unsloppable-Copywriter-training-data"
TRAJECTORIES_NAME = "Unsloppable-Copywriter-trajectories"  # the redacted agent sessions the manifest links
# The GPU Space keeps its first name: its budget token is scoped to it and to its cache repository.
SPACE_NAME = "inkling-2-mini-unsloppable-copywriter"
LITE_NAME = "unsloppable-copywriter"
# Names the model and the public page were first uploaded under; ``rename`` moves them.
OLD_NAMES = {"model": "Inkling-2-Mini-Unsloppable-Copywriter", "space": "inkling-2-mini-unsloppable-copywriter-lite"}
GRADIO_VERSION = "6.33.0"
HARDWARE = "rtx-pro-6000"
# The Hub's hourly rate for HARDWARE, at which the Space's budget guard charges its awake time.
HOURLY_USD = {"rtx-pro-6000": 2.75}[HARDWARE]
# The Space pauses itself once its awake time this UTC month costs this much.
BUDGET_USD = float(os.environ.get("DEMO_BUDGET_USD", 50))
SLEEP_SECONDS = 180
# Two vLLM loads with 16 answers each and one GPTTrace pass, on one RTX PRO 6000 at about $4 an hour.
GALLERY_FORECAST_USD = 3.0
UPLOAD_FORECAST_USD = 0.5
# 480 answers on two RTX PRO 6000 containers and one scoring pass; the participant capped the search at $5.
PICKS_CAP_USD = 5.0
WATCH_SECONDS = 60


def report(entry):
    sys.stdout.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def local_imports(path, root=HERE):
    """The modules of ``root`` that ``path`` imports at module level, followed transitively, ``path`` excluded."""
    found, pending = set(), [Path(path)]
    while pending:
        tree = ast.parse(pending.pop().read_text(encoding="utf-8"))
        for node in tree.body:
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module]
                if isinstance(node, ast.ImportFrom) and node.module and not node.level
                else []
            )
            for name in names:
                module = name.split(".")[0]
                if (root / f"{module}.py").is_file() and module not in found:
                    found.add(module)
                    pending.append(root / f"{module}.py")
    return sorted(found)


def card(front, text):
    lines = ["---", *(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in front.items()), "---", ""]
    return "\n".join(lines) + text


def space_card(model_repo):
    front = {
        "title": TITLE,
        "emoji": "✍️",
        "colorFrom": "gray",
        "colorTo": "indigo",
        "sdk": "docker",
        "app_port": 7860,
        "startup_duration_timeout": "1h",
        "pinned": False,
        "license": "apache-2.0",
        "short_description": f"Sick of AI slop? Detectors pass {headline()[1]} of its stories",
        "models": ["thinkingmachines/Inkling-2-Mini", model_repo, "nakas/gpttrace-v8s-1b"],
    }
    return card(front, f"The {NAME} on a GPU: write from a brief and read GPTTrace's margin on the answer.\n")


def lite_card(model_repo):
    front = {
        "title": TITLE,
        "emoji": "✍️",
        "colorFrom": "gray",
        "colorTo": "indigo",
        "sdk": "gradio",
        "sdk_version": GRADIO_VERSION,
        "python_version": "3.12",
        "app_file": "app.py",
        "pinned": True,
        "license": "apache-2.0",
        "short_description": f"Sick of AI slop? Detectors pass {headline()[1]} of its stories",
        "models": [
            "thinkingmachines/Inkling-2-Mini",
            model_repo,
            "nakas/gpttrace-v8s-1b",
            "SES-Lab-OTH/deberta-conpara",
            "tiiuae/falcon-7b",
            "AQuarterMile/WritingBench-Critic-Model-Qwen-7B",
        ],
        "tags": ["white-circle-halo-competition"],
    }
    return card(front, page())


def assemble(dest, model_repo, gallery=GALLERY, picks=PICKS, source=SPACE_SOURCE, readme=space_card):
    """The Space folder: the app of ``source``, its other files, every repository module they import, the data they
    read, the gallery, the picks and the ``readme`` card."""
    dest = Path(dest)
    if not Path(gallery).is_file():
        raise FileNotFoundError(f"{gallery} is missing; run `deploy_demo.py gallery` first")
    if not Path(picks).is_file():
        raise FileNotFoundError(
            f"{picks} is missing; run `deploy_demo.py picks` and `deploy_demo.py pick ID...` first"
        )
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    for module in {m for path in source.glob("*.py") for m in local_imports(path)}:
        shutil.copy2(HERE / f"{module}.py", dest)
    for name in DATA:
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / name, dest / name)
    shutil.copy2(gallery, dest / GALLERY.name)
    shutil.copy2(picks, dest / PICKS.name)
    (dest / "README.md").write_text(readme(model_repo), encoding="utf-8")
    (dest / CHART).write_text(chart_svg(), encoding="utf-8")
    return dest


FILES = {
    "stage-1": """- `merged/`: the servable writer, the stage 1 DPO adapter folded into the release in its own NVFP4/MXFP8
  precision. This is the checkpoint the competition reruns.
- `adapter/`: the stage 1 DPO adapter on the release.""",
    "stage-2": """- `merged/`: the servable writer, both adapters folded into the release in its own NVFP4/MXFP8 precision. The
  demo's answers come from this checkpoint.
- `adapter/`: the stage 2 GRPO adapter, trained on top of stage 1.
- `adapter/parent/`: the stage 1 DPO adapter on the release.""",
}


def model_card(release, page_repo):
    """A released writer's card: the whole writeup, then its files and how to serve them."""
    return f"""---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
tags: [white-circle-halo-competition, dpo, grpo, ai-text-detection, copywriting]
---

{page()}
## Files and serving

{FILES[release]}

Serve `merged/` with vLLM's Inkling 2 Mini support (we used `vllm/vllm-openai@sha256:eaa63fd6…`, vLLM
0.34.0rc1.dev1235) and pass `reasoning_effort=0.2` to the chat template. The [live demo]({LIVE_DEMO_URL}) runs
stage 2 on a GPU, and the [free page](https://huggingface.co/spaces/{page_repo}) replays recorded answers.

The model is Apache-2.0, as is the Inkling-2-Mini release. GPTTrace (CC BY-SA 4.0) was a frozen
reward and is not redistributed here.
"""


def hub():
    from huggingface_hub import HfApi  # noqa: PLC0415 -- the controller's own environment

    api = HfApi()
    return api, api.whoami()["name"]


def modal_stage(forecast):
    """The demo app and its Modal functions, after the metered-spend check of the protocol in force."""
    import modal  # noqa: PLC0415
    from shade_online_protocol import PROTOCOL  # noqa: PLC0415
    from shade_online_run import require_budget  # noqa: PLC0415

    if PROTOCOL["iteration"] != "19a":
        raise RuntimeError("run with SHADE_PROTOCOL=capped-reward-protocol.json")
    report({"metered_usd": require_budget(forecast), "forecast_usd": forecast})
    import modal_demo  # noqa: PLC0415

    return modal, modal_demo


def spend_stop(app_name, cap):
    """A daemon thread that stops ``app_name`` once the workspace's metered spend reaches ``cap``; set the returned
    event to end it."""
    from shade_online_run import ENVIRONMENT, metered  # noqa: PLC0415

    done = threading.Event()

    def loop():
        while not done.wait(WATCH_SECONDS):
            spent = metered()
            if spent >= cap:
                subprocess.run(["modal", "app", "stop", app_name, "--env", ENVIRONMENT, "--yes"], check=False)
                report({"stopped": app_name, "metered_usd": spent, "cap_usd": cap})
                return

    threading.Thread(target=loop, daemon=True).start()
    return done


def gallery():
    modal, demo = modal_stage(GALLERY_FORECAST_USD)
    with modal.enable_output(), demo.app.run(environment_name="main"):
        report({"generated": list(demo.gallery_generate.map(demo.WRITERS))})
        found = demo.gallery_score.remote()
    GALLERY.write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    report({"summary": found["summary"]})


def picks():
    """Both writers answer every pick-search brief six times; every pair, scored, goes to ``CANDIDATES``."""
    modal, demo = modal_stage(PICKS_CAP_USD)
    from shade_online_run import metered  # noqa: PLC0415

    done = spend_stop(demo.app.name, metered() + PICKS_CAP_USD)
    try:
        with modal.enable_output(), demo.app.run(environment_name="main"):
            report({"generated": list(demo.picks_generate.map(demo.WRITERS))})
            found = demo.picks_score.remote()
    finally:
        done.set()
    CANDIDATES.write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    report({"summary": found["summary"], "qualifying": len(qualifying(found))})


def qualifying(found):
    """The candidate pairs where run A's answer passes the cut and vanilla's, scored or not, does not."""
    cut = found["pass_margin"]
    return [
        e
        for e in found["examples"]
        if e["runA"]["margin"] is not None
        and e["runA"]["margin"] <= cut
        and not (e["vanilla"]["margin"] is not None and e["vanilla"]["margin"] <= cut)
    ]


def pick(ids):
    """``PICKS``: the chosen candidate pairs, refused unless each qualifies, with the counts they were chosen from."""
    found = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    eligible = {e["id"]: e for e in qualifying(found)}
    refused = [i for i in ids if i not in eligible]
    if refused or not ids or len(set(ids)) != len(ids):
        raise ValueError(f"pick distinct qualifying pairs; these do not qualify: {refused}")
    picked = {
        "pass_margin": found["pass_margin"],
        "candidates": CANDIDATES.name,
        "pairs": len(found["examples"]),
        "summary": found["summary"],
        "qualifying": len(eligible),
        "examples": [eligible[i] for i in ids],
    }
    PICKS.write_text(json.dumps(picked, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    report({k: v for k, v in picked.items() if k != "examples"})


def model(release):
    """Uploads ``release``'s verified writer and adapters, with its card, to its private Hub repository."""
    api, namespace = hub()
    repo = f"{namespace}/{MODEL_NAMES[release]}"
    import modal  # noqa: PLC0415
    import modal_demo as demo  # noqa: PLC0415
    from shade_online_run import metered  # noqa: PLC0415

    # A release upload, not a training stage: it reports its spend and is not bound by the GRPO protocol's frozen cap.
    report({"metered_usd": metered(), "forecast_usd": UPLOAD_FORECAST_USD})
    with modal.enable_output(), demo.upload.run(environment_name="main"):
        report(demo.upload_model.remote(release, repo, model_card(release, f"{namespace}/{LITE_NAME}")))


def card_only():
    """Rewrites both models' cards and charts from the committed results, without touching their weights."""
    api, namespace = hub()
    for release, name in MODEL_NAMES.items():
        repo = f"{namespace}/{name}"
        card = model_card(release, f"{namespace}/{LITE_NAME}")
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
        api.upload_file(path_or_fileobj=chart_svg().encode(), path_in_repo=CHART, repo_id=repo)
        report({"repo": repo, "card": "README.md"})


def space():
    api, namespace = hub()
    repo, model_repo = f"{namespace}/{SPACE_NAME}", f"{namespace}/{MODEL_NAMES[DEMO_RELEASE]}"
    token = os.environ.get("HF_DEMO_READ_TOKEN")
    if not token:
        report({"warning": "HF_DEMO_READ_TOKEN is unset: the Space keeps the HF_TOKEN secret it has"})
    with tempfile.TemporaryDirectory() as folder:
        assemble(folder, model_repo)
        api.create_repo(repo, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
        api.add_space_variable(repo, "MODEL_REPO", model_repo)
        api.add_space_variable(repo, "DEMO_TITLE", TITLE)
        api.add_space_variable(repo, "DEMO_CACHE_REPO", f"{repo}-cache")
        api.add_space_variable(repo, "DEMO_BUDGET_USD", str(BUDGET_USD))
        api.add_space_variable(repo, "DEMO_HOURLY_USD", str(HOURLY_USD))
        if token:
            api.add_space_secret(repo, "HF_TOKEN", token)
        api.request_space_hardware(repo, HARDWARE, sleep_time=SLEEP_SECONDS)
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=folder)
    status()


def lite():
    """The free page, on CPU hardware; it links the GPU Space for briefs of one's own."""
    api, namespace = hub()
    repo, model_repo = f"{namespace}/{LITE_NAME}", f"{namespace}/{MODEL_NAMES[DEMO_RELEASE]}"
    with tempfile.TemporaryDirectory() as folder:
        assemble(folder, model_repo, source=LITE_SOURCE, readme=lite_card)
        api.create_repo(repo, repo_type="space", space_sdk="gradio", private=True, exist_ok=True)
        api.add_space_variable(repo, "MODEL_REPO", model_repo)
        api.add_space_variable(repo, "DEMO_TITLE", TITLE)
        api.add_space_variable(repo, "DEMO_FULL_SPACE", f"https://huggingface.co/spaces/{namespace}/{SPACE_NAME}")
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=folder)
    report({"repo": repo, "stage": api.get_space_runtime(repo).stage})


def spent(api, cache_repo):
    """This UTC month's charge in the Space's budget ledger, in dollars at ``HOURLY_USD``."""
    from demo_budget import load_ledger, month  # noqa: PLC0415 -- needs huggingface_hub, as hub() does

    return round(load_ledger(api, cache_repo).get(month(), 0) * HOURLY_USD / 3600, 2)


def held_at(api, repo, kind):
    """Whether ``repo`` names a repository itself, not a redirect left by an earlier move."""
    return api.repo_exists(repo, repo_type=kind) and api.repo_info(repo, repo_type=kind).id == repo


def status():
    api, namespace = hub()
    for repo, kind in (
        (f"{namespace}/{SPACE_NAME}", "space"),
        (f"{namespace}/{LITE_NAME}", "space"),
        *((f"{namespace}/{name}", "model") for name in MODEL_NAMES.values()),
        *((f"{namespace}/{name}", "dataset") for name in (DATASET_NAME, TRAJECTORIES_NAME)),
    ):
        if not held_at(api, repo, kind):
            report({"repo": repo, "exists": False})
            continue
        info = api.repo_info(repo, repo_type=kind)
        line = {"repo": repo, "private": info.private}
        if repo.endswith(SPACE_NAME):
            runtime = api.get_space_runtime(repo)
            line |= {
                "stage": runtime.stage,
                "hardware": runtime.hardware,
                "requested": runtime.requested_hardware,
                "sleep_time": runtime.sleep_time,
                "spent_usd": spent(api, f"{repo}-cache"),
            }
        report(line)


def wake():
    api, namespace = hub()
    api.restart_space(f"{namespace}/{SPACE_NAME}")
    status()


def pause():
    api, namespace = hub()
    api.pause_space(f"{namespace}/{SPACE_NAME}")
    status()


def rename():
    """Moves the stage 2 model and the public page from their earlier names, ``OLD_NAMES`` or stage 1's name, which
    it held before stage 1 was released; the Hub redirects the old names."""
    api, namespace = hub()
    stage1, stage2 = (f"{namespace}/{MODEL_NAMES[r]}" for r in ("stage-1", "stage-2"))
    holds_stage2 = held_at(api, stage1, "model") and api.file_exists(stage1, "adapter/parent/adapter_config.json")
    moves = [
        (f"{namespace}/{OLD_NAMES['model']}", stage2, "model"),
        (stage1 if holds_stage2 else None, stage2, "model"),
    ]
    moves.append((f"{namespace}/{OLD_NAMES['space']}", f"{namespace}/{LITE_NAME}", "space"))
    for old, new, kind in moves:
        if old and held_at(api, old, kind) and not held_at(api, new, kind):
            api.move_repo(old, new, repo_type=kind)
            report({"moved": old, "to": new})
    status()


def publish():
    """Makes both models, the training data and both Spaces public. The GPU Space bills by the hour and pauses itself
    once its month costs ``BUDGET_USD``."""
    api, namespace = hub()
    repos = [*((f"{namespace}/{name}", "model") for name in MODEL_NAMES.values())]
    repos += [(f"{namespace}/{name}", "dataset") for name in (DATASET_NAME, TRAJECTORIES_NAME)]
    repos += [(f"{namespace}/{name}", "space") for name in (LITE_NAME, SPACE_NAME)]
    for repo, kind in repos:
        api.update_repo_settings(repo, private=False, repo_type=kind)
    status()


STAGES = {f.__name__: f for f in (gallery, picks, model, space, lite, status, wake, pause, rename, publish)}
STAGES["card"] = card_only

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=[*STAGES, "pick"])
    parser.add_argument("ids", nargs="*", help="for pick: the candidate pair ids to show, in order")
    parser.add_argument("--release", choices=list(MODEL_NAMES), help="for model: the writer to upload")
    args = parser.parse_args()
    if args.stage == "pick":
        pick(args.ids)
    elif args.stage == "model":
        if not args.release:
            parser.error("model needs --release")
        model(args.release)
    else:
        STAGES[args.stage]()
