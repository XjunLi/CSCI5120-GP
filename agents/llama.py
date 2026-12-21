import argparse
import json
import sys
from urllib.request import ProxyHandler, Request, build_opener


def schema(state):
    def obj(fields):
        return {"type": "object", "required": list(fields), "properties": fields,
                "additionalProperties": False}

    branches = []
    for key, values in state["allowed_changes"].items():
        fields = {"round": {"const": state["round"]}, "change": obj({key: {"enum": values}}),
                  "hypothesis": {"type": "string", "pattern": "^" + key + r' [^"\\\n\r]{8,240}$'},
                  "prediction": {"enum": ["lower_bpb", "similar_bpb", "higher_bpb"]}}
        if "rule_choices" in state:
            fields["rule"] = obj({k: {"enum": state["rule_choices"]} for k in ("if_kept", "if_rejected")})
        branches.append(obj(fields))
    return {"oneOf": branches}


def main():
    parser = argparse.ArgumentParser(description="One schema-constrained proposal from a local llama.cpp server")
    parser.add_argument("--port", type=int, default=18421)
    args = parser.parse_args()
    prompt = sys.stdin.buffer.read().decode()
    state = json.loads(prompt.splitlines()[-1])
    endpoint = f"http://127.0.0.1:{args.port}/v1"
    client = build_opener(ProxyHandler({}))
    with client.open(endpoint + "/models", timeout=10) as response:
        if state["model"] not in {m["id"] for m in json.load(response)["data"]}:
            sys.exit("The requested model is not loaded")
    request = {"model": state["model"], "temperature": 0, "seed": state["seed"],
               "max_tokens": 384, "messages": [{"role": "user", "content": prompt}],
               "response_format": {"type": "json_schema",
                                   "json_schema": {"name": "proposal", "strict": True, "schema": schema(state)}}}
    req = Request(endpoint + "/chat/completions", data=json.dumps(request).encode(),
                  headers={"Content-Type": "application/json"})
    with client.open(req, timeout=150) as response:
        reply = json.load(response)
    sys.stdout.buffer.write(reply["choices"][0]["message"]["content"].encode())


if __name__ == "__main__":
    main()
