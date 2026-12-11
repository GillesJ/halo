"""Score a saved response on each WritingBench criterion using the authors' open critic."""

import json
import re
import time
from statistics import mean

import torch
from records import json_digest, sha256_text, source_file
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

CRITIC = "AQuarterMile/WritingBench-Critic-Model-Qwen-7B"
REVISION = "fb5f30a944174bd28042a4f19a1c1de86606a6cd"
TEMPLATE = {
    "filename": "writingbench-prompt.py",
    "url": "https://raw.githubusercontent.com/X-PLUG/WritingBench/ae2d5176449b7b769815482641d35926f26793eb/prompt.py",
    "sha256": "c5bf21f28d4b4e54b682236cbe815831f3e362ff9b4f3e8c7c10467c491ecad1",
}
MAX_NEW_TOKENS = 2048


def load_templates(cache):
    # The pinned release stores its two prompts as triple-quoted string literals.
    source = source_file(cache, TEMPLATE).read_text(encoding="utf-8")
    return {
        name: s.strip() for name, s in re.findall(r'(evaluate_system|evaluate_prompt) = """(.*?)"""', source, re.S)
    }


def messages_for(row, criterion, templates):
    # Restore the upstream names and insertion order used in its template's Python dict representation.
    criteria = {"name": criterion["name"], "criteria_description": criterion["description"]}
    criteria.update({key: criterion[key] for key in ("1-2", "3-4", "5-6", "7-8", "9-10")})
    prompt = templates["evaluate_prompt"].format(query=row["prompt"], response=row["text"], criteria=criteria)
    return [{"role": "system", "content": templates["evaluate_system"]}, {"role": "user", "content": prompt}]


def parse_rating(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.removeprefix("```").removeprefix("json").removesuffix("```").strip()
    try:
        rating = json.loads(text)
    except ValueError:
        return None
    if not isinstance(rating, dict) or type(rating.get("score")) is not int or not 1 <= rating["score"] <= 10:
        return None
    if not isinstance(rating.get("reason"), str) or not rating["reason"].strip():
        return None
    return {"score": rating["score"], "reason": rating["reason"]}


def load_critic(device, cache, *, journal=None, protocol=None, on_load=None):
    """Load weights once, on the first criterion that needs inference."""
    model = tokenizer = templates = None

    @torch.inference_mode()
    def grade(row, i):
        nonlocal model, tokenizer, templates
        if model is None:
            start = time.monotonic()
            templates = load_templates(cache)
            tokenizer = AutoTokenizer.from_pretrained(CRITIC, revision=REVISION)
            model = AutoModelForCausalLM.from_pretrained(
                CRITIC, revision=REVISION, dtype=torch.bfloat16, device_map={"": device}
            ).eval()
            if on_load is not None:
                on_load(time.monotonic() - start)
        batch = tokenizer.apply_chat_template(
            messages_for(row, row["rubric"][i], templates),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        length = batch["input_ids"].shape[1]
        if length + MAX_NEW_TOKENS > model.config.max_position_embeddings:
            return {"status": "context_overflow"}
        judge_seed = int(sha256_text(f"writingbench-critic-v1/{row['id']}/{i}")[:8], 16)
        for attempt in range(3):
            set_seed((judge_seed + attempt) % 2**32)
            output = model.generate(
                **batch,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=0,
                repetition_penalty=1.0,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            reply = tokenizer.decode(output[0, length:], skip_special_tokens=True)
            rating = parse_rating(reply)
            if rating is not None:
                return {"status": "ok", "attempts": attempt + 1, **rating}
        return {"status": "invalid_rating", "attempts": 3, "reply": reply}

    def score(row):
        criteria = []
        grading_input = json_digest([row["prompt"], row["text"], row["rubric"]])
        for i in range(len(row["rubric"])):
            if journal is None:
                criteria.append(grade(row, i))
            else:
                key = {"id": row["id"], "index": i, "input_sha256": grading_input, "protocol": protocol}
                criteria.append(journal.compute("critic", key, lambda i=i: grade(row, i)))
        scores = [item["score"] for item in criteria if item["status"] == "ok"]
        complete = len(scores) == len(criteria)
        return {
            "status": "rated" if complete else "incomplete_rating",
            "mean": mean(scores) if complete else None,
            "criteria": criteria,
            "rater": f"{CRITIC}@{REVISION}",
        }

    return score
