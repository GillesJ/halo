"""The registered catastrophic-forgetting rule of iteration 17."""

PROBE_STEPS = range(4, 33, 4)
CAPABILITIES = ("narrative", "instruction")


def severe(child, parent):
    """Severe loss of one capability on a 16-brief panel: at most 4 and at least 8 below the parent."""
    return child <= 4 and child <= parent - 8


def lost(counts, baseline):
    """The capabilities ``counts`` has severely lost against the parent's ``baseline`` on the same panel."""
    return [c for c in CAPABILITIES if severe(counts[c], baseline[c])]
