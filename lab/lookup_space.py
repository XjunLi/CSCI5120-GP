from .protocol import baseline, identity
from .settings import SETTINGS

GRID = SETTINGS["optimizer_grid"]
SEED = GRID["seed"]
FAMILIES = tuple(GRID["families"])
RATES = tuple(GRID["rate_scales"])
PROFILES = list(GRID["recipes"].items())
TARGET = len(FAMILIES) * len(RATES) * len(PROFILES)


def configuration(family, scale, changes, profile="team"):
    cfg = baseline(profile)
    cfg.update(optimizer=family, matrix_lr_scale=scale, **GRID["defaults"])
    cfg.update(changes)
    cfg.setdefault("aux_warmdown", cfg["warmdown"])
    beta, start, end = GRID["momentum_modes"][cfg.pop("momentum_mode")]
    if family == "adamw":
        cfg.update(matrix_lr=GRID["base_lr"]["adamw"] * scale, matrix_beta1=beta)
    else:
        cfg.update(matrix_lr=GRID["base_lr"]["muon"] * scale, momentum_start=start, momentum_end=end)
    return cfg


def plan(profile="team"):
    # Preserve the launch order, including the family-balanced fallback rows.
    n = len(RATES) - 1
    cells = [(0, s) for s in RATES] + [(i, RATES[0]) for i in range(1, len(PROFILES))]
    cells += [(i, RATES[1 + ((i + j - 1) % n)]) for j in range(n) for i in range(1, len(PROFILES))]
    cells += [(i, GRID["reserve_scale"]) for i in range(len(PROFILES))]
    rows = []
    for j, (recipe, scale) in enumerate(cells):
        tag, edits = PROFILES[recipe]
        for pos in range(len(FAMILIES)):
            family = FAMILIES[(j + pos) % len(FAMILIES)]
            config = configuration(family, scale, edits, profile)
            i = len(rows)
            rows.append(dict(index=i, id=identity(config), recipe=tag, config=config,
                             block=j, seed=SEED, reserve=i >= TARGET))
    if len({r["id"] for r in rows}) != len(rows) or not TARGET:
        raise ValueError("Invalid design")
    return rows
