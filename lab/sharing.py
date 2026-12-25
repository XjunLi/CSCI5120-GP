"""Depth-plus search constraints and block indexing. No training dependencies."""
from itertools import product


DEPTH = {"unique_layers": [2, 4, 6, 8, 10, 12], "repeats": [1, 2, 3]}
TIES = ("share_attention", "share_mlp", "share_values")
EXTRA = {**{name: [True, False] for name in TIES}, "layout": ["stack", "pairs"]}
SPACE = {**DEPTH, **EXTRA}
DEFAULTS = {k: levels[0] for k, levels in EXTRA.items()}


def canonical(c):
    """Remove no-op edits and all-untied aliases before making the agent's menu."""
    for key, values in SPACE.items():
        if type(c.get(key)) is not type(values[0]) or c[key] not in values:
            return False
    if c["repeats"] == 1:
        return all(c[k] == v for k, v in DEFAULTS.items())
    if c["unique_layers"] == 2 and c["layout"] == "pairs":
        return False
    # A completely untied network belongs to repeats=1, not a recurrence arm.
    return any(c[k] for k in TIES)


def configurations():
    for values in product(*SPACE.values()):
        config = dict(zip(SPACE, values))
        if canonical(config):
            yield config


def sources(c):
    """For each execution slot, index the initial modules used for tied weights."""
    u, r = c["unique_layers"], c["repeats"]
    if c["layout"] == "stack":
        return tuple(range(u)) * r
    # Repeat adjacent pairs, preserving odd/even value-embedding and gate slots.
    return tuple(i for first in range(0, u, 2) for _ in range(r) for i in (first, first + 1))


def tie_modules(model, c):
    if not canonical(c):
        raise ValueError("Invalid depth-plus sharing configuration")
    layers, values = model.transformer.h, model.value_embeds
    blocks, embeddings = tuple(layers), dict(values.items())
    # Freeze references before editing. In ABABCDCD, position 2 is overwritten
    # before original C is needed at position 4.
    attn = tuple(b.attn for b in blocks)
    mlps = tuple(b.mlp for b in blocks)
    for i, j in enumerate(sources(c)):
        if c["share_attention"] and c["share_mlp"]:
            layers[i] = blocks[j]
        elif c["share_attention"]:
            layers[i].attn = attn[j]
        elif c["share_mlp"]:
            layers[i].mlp = mlps[j]
        if c["share_values"] and str(i) in embeddings:
            values[str(i)] = embeddings[str(j)]


def parameter_count(c, width):
    """Exact for the frozen depth track with four query heads and two KV heads."""
    u, v = c["unique_layers"], c["vocab_size"]
    d = u * c["repeats"]
    a, m, e = (u if c[k] else d for k in TIES)
    return (2 * v * width + 2 * d + a * (3 * width**2 + 32)
            + m * (8 * width**2) + (e // 2) * v * (width // 2))


def context(config, width):
    return {
        "meaning": ("U=unique_layers, R=repeats. Execute U*R blocks. Each true flag reuses U "
                    "attention modules (including gates), U MLPs or U/2 value tables respectively. "
                    "A false flag gives that component independent weights at each applicable position. "
                    "Residual scalars and windows follow execution positions. At 4x2 stack is ABCDABCD, "
                    "pairs is ABABCDCD. All untied controls use R=1. The byte cap applies after export."),
        "effective_depth": config["unique_layers"] * config["repeats"],
        "parameters": parameter_count(config, width),
    }
