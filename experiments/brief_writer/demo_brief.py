"""Copywriting briefs of the public demo: templates with named fields, the brief cap and the per-visitor hourly
limit."""

import json
import string
import time
from collections import defaultdict, deque
from pathlib import Path

TEMPLATES_PATH = Path(__file__).with_name("demo_templates.json")
PICK_BRIEFS_PATH = Path(__file__).with_name("demo_pick_briefs.json")
FIELDS = ("product", "audience", "features", "tone", "words")
BRIEF_LIMIT = 2000
MAX_NEW_TOKENS = 3072
HOURLY_LIMIT = 10
GALLERY_DRAWS = 2
PICK_DRAWS = 6


def placeholders(brief):
    return [field for _, field, _, _ in string.Formatter().parse(brief) if field is not None]


def load_templates(path=TEMPLATES_PATH):
    """Templates by id, refused unless each names only known fields and its example fills exactly those."""
    templates = {}
    for template in json.loads(Path(path).read_text(encoding="utf-8")):
        if set(template) != {"id", "title", "brief", "example"}:
            raise ValueError(f"template {template.get('id')!r} has keys {sorted(template)}")
        if template["id"] in templates:
            raise ValueError(f"duplicate template id {template['id']!r}")
        named = placeholders(template["brief"])
        if not set(named) <= set(FIELDS) or set(named) != set(template["example"]):
            raise ValueError(f"template {template['id']!r} fields {named} differ from its example or {FIELDS}")
        templates[template["id"]] = template
    return templates


def check_brief(text):
    """The brief stripped; refused when empty or longer than ``BRIEF_LIMIT`` characters."""
    text = text.strip()
    if not text:
        raise ValueError("the brief is empty")
    if len(text) > BRIEF_LIMIT:
        raise ValueError(f"the brief has {len(text)} characters; the demo takes at most {BRIEF_LIMIT}")
    return text


def fill(template, values):
    """The template's brief with every field filled; refused on a missing, empty or unknown field."""
    named = set(placeholders(template["brief"]))
    unknown, missing = set(values) - named, named - set(values)
    if unknown or missing:
        raise ValueError(f"unknown fields {sorted(unknown)}, missing fields {sorted(missing)}")
    empty = sorted(k for k, v in values.items() if not str(v).strip())
    if empty:
        raise ValueError(f"empty fields {empty}")
    return check_brief(template["brief"].format(**{k: str(v).strip() for k, v in values.items()}))


def gallery_probes(templates, draws=GALLERY_DRAWS):
    """Each template's example brief once per draw, as probe rows whose seeds follow from their ids."""
    return [
        {
            "id": f"demo-{tid}#{d}",
            "brief_id": f"demo-{tid}",
            "group_id": f"demo-{tid}",
            "template": tid,
            "prompt": fill(template, template["example"]),
        }
        for tid, template in templates.items()
        for d in range(draws)
    ]


def pick_probes(templates, path=PICK_BRIEFS_PATH, draws=PICK_DRAWS):
    """The pick search's probe rows: each template's example brief and the extra briefs of ``path`` for it, numbered
    from 0 per template, once per draw; refused on an unknown template or a brief its template cannot fill."""
    briefs = {tid: [template["example"]] for tid, template in templates.items()}
    for extra in json.loads(Path(path).read_text(encoding="utf-8")):
        if set(extra) != {"template", "values"} or extra["template"] not in templates:
            raise ValueError(f"pick brief {extra} names no known template")
        briefs[extra["template"]].append(extra["values"])
    return [
        {
            "id": f"pick-{tid}-{k}#{d}",
            "brief_id": f"pick-{tid}-{k}",
            "group_id": f"pick-{tid}-{k}",
            "template": tid,
            "prompt": fill(templates[tid], values),
        }
        for tid, rows in briefs.items()
        for k, values in enumerate(rows)
        for d in range(draws)
    ]


class HourlyLimit:
    """At most ``limit`` calls per key in any trailing hour."""

    def __init__(self, limit=HOURLY_LIMIT, window=3600.0, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self.calls = defaultdict(deque)

    def allow(self, key):
        now, calls = self.clock(), self.calls[key]
        while calls and now - calls[0] >= self.window:
            calls.popleft()
        if len(calls) >= self.limit:
            return False
        calls.append(now)
        return True
