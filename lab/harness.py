from collections import defaultdict

from . import sharing
from .protocol import PROFILES, ROUNDS, allowed, identity


def initial_policy():
    return {"version": 0, "route": "open", "stage": "active", "since": 0}


def update_policy(policy, records, arm):
    if arm == "fixed" or len(records) == ROUNDS:
        return policy
    recent = records[policy["since"]:]
    if len(recent) < 2:
        return policy
    gained = any(r["kept"] for r in recent)
    version = policy["version"] + 1
    evidence = [r["round"] for r in recent]
    if policy["stage"] == "trial":
        chosen = policy["route"] if gained else policy["parent"]
        return {"version": version, "route": chosen, "stage": "active", "since": len(records),
                "decision": "promote" if gained else "rollback", "evidence": evidence}
    rule = records[-1].get("proposal", {}).get("rule")
    if rule is None:
        return {**policy, "decision": "no_rule", "since": len(records), "evidence": evidence}
    outcome = "if_kept" if records[-1]["kept"] else "if_rejected"
    challenger = rule[outcome]
    return {"version": version, "route": challenger, "parent": policy["route"], "stage": "trial",
            "decision": "try", "branch": outcome, "since": len(records), "evidence": evidence}


def incumbent(base, records):
    return next((r for r in reversed(records) if r["kept"]), base)


def options(spec, base, records):
    parent = incumbent(base, records)
    space = allowed(spec["track"], spec["profile"])
    seen = {identity(r["config"]) for r in [base, *records] if r.get("config")}
    available = {}
    for key, levels in space.items():
        choices = []
        for value in levels:
            config = parent["config"] | {key: value}
            if spec["track"] == "depth_plus" and not sharing.canonical(config):
                continue
            if identity(config) not in seen:
                choices.append(value)
        if choices:
            available[key] = choices
    policy = records[-1]["next_policy"] if records else initial_policy()
    grouped = defaultdict(list)
    for r in records:
        if r.get("config"):
            key = next(iter(r["proposal"]["change"]))
            grouped[key].append(r)
    route = policy["route"]
    if route.startswith("focus:"):
        key = route.split(":", 1)[1]
        if key in available:
            available = {key: available[key]}
        else:
            route = "broaden"
    if route == "broaden" and available:
        fewest = min(len(grouped[k]) for k in available)
        available = {k: vs for k, vs in available.items() if len(grouped[k]) == fewest}
    memory = {}
    if policy["route"] != "open":
        memory = {k: {"attempts": [r["round"] for r in rows],
                      "improved": [r["round"] for r in rows if r["kept"]]}
                  for k, rows in grouped.items()}
    return parent, policy, available, memory


def brief(spec, base, records):
    if len(records) >= ROUNDS:
        raise ValueError("Search budget exhausted")
    parent, policy, choices, memory = options(spec, base, records)
    budget = PROFILES[spec["profile"]]
    state = {
        "track": spec["track"], "profile": spec["profile"], "round": len(records) + 1,
        "training_budget": {"steps": budget["steps"], "batch_tokens": budget["batch_tokens"],
                            "tokens": budget["steps"] * budget["batch_tokens"]},
        "agent": spec["agent"], "model": spec["model"], "seed": spec["seed"],
        "rounds_left": ROUNDS - len(records), "baseline_bpb": base["val_bpb"],
        "parent_round": parent["round"], "incumbent": parent["config"],
        "incumbent_bpb": parent["val_bpb"], "policy": policy, "memory": memory,
        "allowed_changes": choices,
        "history": [{k: r.get(k) for k in ("round", "proposal", "status", "kept", "val_bpb",
                                         "artifact_bytes", "tokens", "reason")} for r in records],
    }
    if spec["track"] == "depth_plus":
        state["sharing"] = sharing.context(parent["config"], budget["width"])
    if len(records) == 1:
        state["rule_choices"] = ["broaden", *("focus:" + key for key in choices)]
    for row in state["history"]:
        if row["proposal"]:
            row["proposal"] = {k: v for k, v in row["proposal"].items() if k != "rule"}
    return state


def candidate(proposal, state):
    keys = {"round", "hypothesis", "prediction", "change"}
    if "rule_choices" in state:
        keys.add("rule")
    if not isinstance(proposal, dict) or set(proposal) != keys:
        raise ValueError(f"Expected exactly {sorted(keys)}")
    if type(proposal["round"]) is not int or proposal["round"] != state["round"]:
        raise ValueError("Stale or incorrect round")
    if "rule" in proposal:
        rule = proposal["rule"]
        if (not isinstance(rule, dict) or set(rule) != {"if_kept", "if_rejected"}
                or any(route not in state["rule_choices"] for route in rule.values())):
            raise ValueError("Choose if_kept and if_rejected from rule_choices")
    if proposal["prediction"] not in ("lower_bpb", "similar_bpb", "higher_bpb"):
        raise ValueError("Predict lower_bpb, similar_bpb or higher_bpb")
    change = proposal["change"]
    if not isinstance(change, dict) or len(change) != 1:
        raise ValueError("Change exactly one setting")
    key, value = next(iter(change.items()))
    hypothesis = proposal["hypothesis"]
    if (not isinstance(hypothesis, str) or not hypothesis.startswith(key + " ")
            or not 8 <= len(hypothesis[len(key):].strip()) <= 800):
        raise ValueError("Begin the hypothesis with the changed key, a space, then a causal explanation")
    for item in state["allowed_changes"].get(key, []):
        if type(item) is type(value) and item == value:
            return state["incumbent"] | {key: item}
    raise ValueError("Forbidden, repeated or out-of-range change. Use the current allowed_changes.")
