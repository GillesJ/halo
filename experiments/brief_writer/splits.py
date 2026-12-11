"""Verify and read the frozen writing benchmark assignments."""

from records import file_sha256, read_jsonl

PROTOCOL = "halo-writing-eval-v3"
FROZEN_SPLIT_SHA256 = {
    "smoke.jsonl": "0d26f3e57da4401c07f8d029a23622dab61c8cbcc582282db9573f14e396019d",
    "development.jsonl": "321c0ba9b8037b78cd1683550313d06121dc3130f61020048442a219c276af86",
    "holdout.jsonl": "63dd76929c10092919e30170c4f6f0bad2cc93cd798258ba278fbb54f5d66680",
    "controls.jsonl": "3a332462c09dd565917a2ab66cd2a2b08c9923a76982de0b88fc53ada3dfcf4b",
}
FINAL_PANEL_SHA256 = "eb158835c087b16511061fc3d576d3eb17f3942e2c6a7ae4406be0800385799b"
# These two editorial criteria are project development measures. WritingBench supplies its own five per prompt;
# the sealed WritingPrompts panel is graded on them too.
development_rubric = [
    {
        "name": "Fulfilling the brief",
        "description": "Does the answer deliver the requested piece, respecting the facts, constraints and audience?",
        "1-2": "Omits the requested piece or contradicts its central premise.",
        "3-4": "Addresses part of the task but misses a major requirement or introduces a consequential error.",
        "5-6": "Delivers the central request with a noticeable omission or mismatch.",
        "7-8": "Meets the material requirements with minor lapses.",
        "9-10": "Fully delivers the requested piece and handles its specific constraints accurately.",
    },
    {
        "name": "Quality of the prose",
        "description": "Assess coherence, choice of detail, voice and wording for this genre and reader.",
        "1-2": "The reader cannot follow the piece.",
        "3-4": "Disjointed structure, vague detail or distracting wording often impedes reading.",
        "5-6": "Readable overall, with uneven structure, detail or voice.",
        "7-8": "Clear, well-structured writing with specific detail and an appropriate voice.",
        "9-10": "Precise language, deliberate structure and well-chosen details sustain the piece throughout.",
    },
]


def read_split(directory, name, manifest, source):
    path = directory / f"{name}.jsonl"
    expected = FROZEN_SPLIT_SHA256[path.name]
    if (
        manifest.get("protocol") != PROTOCOL
        or manifest["files_sha256"].get(path.name) != expected
        or file_sha256(path) != expected
    ):
        raise ValueError(f"{path.name} differs from the prepared manifest for {PROTOCOL}")
    rows = read_jsonl(path)
    return [r for r in rows if source == "all" or r["dataset"] == source]


def read_final(directory):
    """The 300 sealed WritingPrompts premises, each graded on the editorial rubric."""
    path = directory / "prompts.jsonl"
    if file_sha256(path) != FINAL_PANEL_SHA256:
        raise ValueError(f"{path} differs from the sealed final panel")
    return [{**row, "rubric": development_rubric, "rubric_source": "halo-editorial-v1"} for row in read_jsonl(path)]
