from .protocol import baseline, identity

SEED = 42
FAMILIES = ("normuon", "muon_polar", "muon_ns", "muon_row", "adamw")
RATES = (1.0, 0.65, 1.25, 0.5, 1.5, 0.75, 0.8, 0.625)
PROFILES = [
    ("reference", {}),
    ("long_decay", dict(warmdown=0.75)),
    ("short_decay", dict(warmdown=0.4)),
    ("wd095", dict(weight_decay=0.095)),
    ("wd025", dict(weight_decay=0.025)),
    ("no_wd", dict(weight_decay=0.0)),
    ("clip", dict(clip=0.3)),
    ("momentum97", dict(momentum_mode="high")),
    ("momentum99", dict(momentum_mode="higher")),
    ("warmup", dict(warmup=20)),
    ("floor", dict(floor=0.1)),
    ("cosine", dict(curve="cosine")),
    ("split", dict(warmdown=0.8, aux_warmdown=0.4)),
    ("full08", dict(warmdown=0.8)),
    ("two_thirds", dict(warmdown=0.667)),
    ("power", dict(curve="power")),
    ("constant_wd", dict(wd_curve="constant")),
    ("aux_beta", dict(aux_beta1=0.9)),
    ("embed", dict(embed_lr=0.7)),
    ("head", dict(head_lr=0.008)),
    ("aux_wd", dict(aux_wd=0.001)),
    ("tail_ema", dict(ema=0.9965)),
    ("long_floor", dict(warmdown=0.75, floor=0.1)),
    ("long_wd095", dict(warmdown=0.75, weight_decay=0.095)),
    ("golf_mix", dict(warmdown=0.75, weight_decay=0.095, clip=0.3, momentum_mode="high",
                      aux_beta1=0.9, floor=0.1)),
]
TARGET = len(FAMILIES) * len(RATES) * len(PROFILES)


def configuration(family, scale, changes, profile="team"):
    cfg = baseline(profile)
    cfg.update(optimizer=family, matrix_lr_scale=scale, clip=0.0, warmup=0, floor=0.0,
               curve="linear", wd_curve="linear", aux_beta1=0.8, embed_lr=0.6,
               head_lr=0.004, aux_wd=0.0, ema=0.0, momentum_mode="reference")
    cfg.update(changes)
    cfg.setdefault("aux_warmdown", cfg["warmdown"])
    mode = ("reference", "high", "higher").index(cfg.pop("momentum_mode"))
    if family == "adamw":
        cfg.update(matrix_lr=0.001 * scale, matrix_beta1=(0.8, 0.9, 0.95)[mode])
    else:
        cfg.update(matrix_lr=0.04 * scale, momentum_start=(0.85, 0.92, 0.92)[mode],
                   momentum_end=(0.95, 0.97, 0.99)[mode])
    return cfg


def plan(profile="team"):
    cells = [(0, s) for s in RATES] + [(i, 1.0) for i in range(1, len(PROFILES))]
    cells += [(i, RATES[1 + ((i + j - 1) % 7)]) for j in range(7) for i in range(1, len(PROFILES))]
    cells += [(i, 0.875) for i in range(len(PROFILES))]
    rows = []
    for j, (recipe, scale) in enumerate(cells):
        tag, edits = PROFILES[recipe]
        for pos in range(len(FAMILIES)):
            family = FAMILIES[(j + pos) % len(FAMILIES)]
            config = configuration(family, scale, edits, profile)
            i = len(rows)
            rows.append(dict(index=i, id=identity(config), recipe=tag, config=config,
                             block=j, seed=SEED, reserve=i >= TARGET))
    if len({r["id"] for r in rows}) != len(rows) or TARGET != 1000:
        raise ValueError("Invalid design")
    return rows
