"""One proposal from a native CLI, using only the public prompt on stdin.

Run this worker inside the benchmark's isolated contestant environment. A
temporary cwd and CLI permissions are not OS-level filesystem isolation.
Provider credentials/configuration belong to that environment. Neither the
measurement table nor any scorer path is an argument of this worker.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit


HARNESSES = ("codex", "pi", "opencode", "dsh", "claude", "claw")
DSH_DISABLED = (
    "session-title-llm", "session-telemetry-otel", "agent-instructions", "skill-filesystem",
    "tool-plugin-manager", "tool-working-directory", "tool-bash", "tool-pwsh", "tool-jobs", "tool-fs",
    "tool-fs-search", "tool-skill", "tool-subagent-control", "tool-subagent-list-agents", "tool-subagent",
    "tool-subagent-fork", "tool-workflow", "tool-todo", "tool-goal", "tool-web", "user-questions",
    "plan-mode", "mcp-resources",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cli_version(text):
    # OpenCode prefixes the semver with "v"; styled builds may emit ANSI SGR.
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    version = re.search(r"(?<![\w.])v?(\d+\.\d+\.\d+(?:[-+][\w.-]+)?)", clean)
    require(version, "CLI did not report a version")
    return version.group(1)


def json_lines(data):
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    require(rows and all(isinstance(row, dict) for row in rows), "invalid CLI event stream")
    return rows


def last_event(rows, kind):
    for row in reversed(rows):
        if row.get("type") == kind:
            return row
    raise ValueError(f"missing terminal event {kind}")


def final_fields(harness, data, work, version=None, model=None):
    """Return only the final assistant answer and provider-reported metadata."""
    if harness == "claude":
        row = json.loads(data)
        require(row.get("type") == "result" and row.get("subtype") == "success"
                and row.get("is_error") is False, "Claude did not return a successful result")
        models = row.get("modelUsage") or {}
        model = next(iter(models)) if len(models) == 1 else None
        return row.get("result"), row.get("usage"), model
    if harness == "claw":
        row = json.loads(data)
        require(row.get("tool_uses") == [] and row.get("tool_results") == []
                and isinstance(row.get("iterations"), int), "unexpected Claw prompt result or tool use")
        return row.get("message"), row.get("usage"), row.get("model")
    rows = json_lines(data)
    require(not any(row.get("type") in ("error", "turn.failed") for row in rows), "CLI reported a failed turn")
    if harness == "codex":
        for row in rows:
            if row.get("type", "").startswith("item."):
                item = row.get("item", {})
                missing_catalog = (row.get("type") == "item.completed" and item.get("type") == "error"
                                   and model and item.get("message") == f"Model metadata for `{model}` not found. "
                                   "Defaulting to fallback metadata; this can degrade performance and cause issues.")
                require(missing_catalog or item.get("type") in ("agent_message", "reasoning"),
                        "Codex used a tool in the proposal-only condition")
        end = last_event(rows, "turn.completed")
        return (work / "last-message.txt").read_text(encoding="utf-8"), end.get("usage"), None
    if harness == "dsh":
        require(not any(row["type"] in ("tool_call", "tool_result") for row in rows),
                "DSH used a tool in the proposal-only condition")
        end = rows[-1]
        # rc.3 relies on the process exit code and emits {type:final,text}.
        statuses = [row for row in rows if row["type"] == "status"]
        turn_ends = [row for row in statuses if row.get("phase") == "turn_end"]
        old_success = (version == "0.2.1-rc.3" and "reason" not in end and turn_ends
                       and (turn_ends[-1].get("reason") or {}).get("kind") == "completed")
        require(end.get("type") == "final" and (old_success or (end.get("reason") or {}).get("kind") == "completed"),
                "DSH did not report a completed final event")
        usages = [row["usage"] for row in statuses if row.get("phase") == "step_end" and "usage" in row]
        return end.get("text"), usages[0] if len(usages) == 1 else None, None
    if harness == "pi":
        require(last_event(rows, "agent_settled").get("aborted") is False, "Pi did not settle successfully")
        answers = [row["message"] for row in rows if row.get("type") == "message_end"
                   and row.get("message", {}).get("role") == "assistant"]
        require(len(answers) == 1 and answers[0].get("stopReason") == "stop",
                "expected one completed Pi assistant message without tool calls")
        answer = answers[0]
        return "".join(p["text"] for p in answer["content"] if p["type"] == "text"), answer.get("usage"), answer.get("model")
    # OpenCode emits text, reasoning, and tools separately. Only concatenate
    # assistant text parts for the terminal step's message ID (v2 CLI).
    require(not any(row["type"] == "tool_use" for row in rows), "OpenCode used a tool in the proposal-only condition")
    steps = [row["part"] for row in rows if row.get("type") == "step_finish"]
    require(len(steps) == 1 and steps[0].get("reason") == "stop", "expected one completed OpenCode step")
    msg_id = steps[0].get("messageID")
    require(isinstance(msg_id, str) and msg_id, "missing OpenCode final message ID")
    parts = [row["part"]["text"] for row in rows if row.get("type") == "text"
             and row["part"].get("type") == "text" and row["part"].get("messageID") == msg_id]
    return "".join(parts), steps[0].get("tokens"), None


def local_environment(work, url):
    parts = urlsplit(url)
    require(parts.scheme == "http" and parts.hostname in ("127.0.0.1", "::1", "localhost")
            and parts.port and not parts.username and not parts.password and not parts.query and not parts.fragment
            and parts.path.rstrip("/") == "/v1", "local base URL must be an explicit HTTP loopback /v1 endpoint")
    # Give local inference no host provider credentials or user CLI settings.
    keep = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "PROCESSOR_ARCHITECTURE",
            "NUMBER_OF_PROCESSORS", "PROGRAMFILES", "PROGRAMFILES(X86)", "SYSTEMDRIVE", "LANG", "LC_ALL"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "TMPDIR", "CODEX_HOME",
                 "CLAUDE_CONFIG_DIR", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
        directory = work / name.lower()
        directory.mkdir(exist_ok=True)
        env[name] = str(directory)
    return env


def invocation(harness, executable, model, work, env, local_url=None):
    if model:
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/+#@-]*", model), "invalid model identifier")
    model_flag = ["--model", model] if model else []
    local_id = model.split("/", 1)[-1] if model else None
    if local_url:
        require(model, "local inference requires an explicit model")
        local_url = local_url.rstrip("/")
    if harness == "codex":
        provider = []
        if local_url:
            provider = ["-c", 'model_provider="golf_local"', "-c", 'model_providers.golf_local.name="Local"',
                        "-c", f'model_providers.golf_local.base_url="{local_url}"',
                        "-c", 'model_providers.golf_local.wire_api="responses"', "-c", 'model_reasoning_effort="none"',
                        "-c", "model_providers.golf_local.stream_max_retries=0",
                        "-c", "model_providers.golf_local.request_max_retries=0"]
        disabled = ("shell_tool", "multi_agent", "apps", "plugins", "skill_search", "remote_plugin", "image_generation",
                    "view_image", "goals", "sleep_tool", "tool_suggest", "in_app_browser")
        restrictions = [arg for feature in disabled for arg in ("--disable", feature)]
        return [executable, "-a", "never", "exec", "--sandbox", "read-only", *restrictions,
                "--ignore-user-config", "--ignore-rules", "-c", 'web_search="disabled"',
                "--skip-git-repo-check", "--ephemeral", "--json", "-o", "last-message.txt", *provider, *model_flag, "-"]
    if harness == "pi":
        env.setdefault("PI_CODING_AGENT_DIR", str(work / "pi-agent"))
        if local_url:
            require(model.startswith("pg-local/"), "Pi local model must start with pg-local/")
            models = {"providers": {"pg-local": {"baseUrl": local_url, "api": "openai-completions", "apiKey": "unused-local",
                      "models": [{"id": local_id, "contextWindow": 16384, "maxTokens": 160, "reasoning": False}]}}}
            directory = Path(env["PI_CODING_AGENT_DIR"])
            directory.mkdir(exist_ok=True)
            (directory / "models.json").write_text(json.dumps(models), encoding="utf-8")
        return [executable, "--mode", "json", "--no-session", "--no-tools", "--no-mcp",
                "--no-context-files", "--no-skills", "--no-extensions", "--no-prompt-templates", *model_flag]
    if harness == "opencode":
        config = {"permissions": [{"action": "*", "resource": "*", "effect": "deny"}]}
        if local_url:
            require(model.startswith("pg-local/"), "OpenCode local model must start with pg-local/")
            config.update(model=model, providers={"pg-local": {"name": "Local CPU",
                          "package": "@opencode/ai/providers/openai-compatible", "settings": {"baseURL": local_url,
                          "apiKey": "unused-local"}, "models": {local_id: {"name": local_id}}}})
        (work / "opencode.json").write_text(json.dumps(config), encoding="utf-8")
        for name in ("XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
            env.setdefault(name, str(work / name.lower()))
        return [executable, "run", "--standalone", "--format", "json", *model_flag]
    if harness == "claude":
        if local_url:
            env.update(ANTHROPIC_BASE_URL=local_url.removesuffix("/v1"), ANTHROPIC_API_KEY="unused-local",
                       CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", DISABLE_AUTOUPDATER="1")
        return [executable, "-p", "--output-format", "json", "--safe-mode", "--restricted", "--tools", "",
                "--disallowedTools", "mcp__*", "--no-session-persistence", *model_flag]
    if harness == "claw":
        if local_url:
            require(model.startswith("local/"), "Claw local model must start with local/")
            env.update(OPENAI_BASE_URL=local_url, OPENAI_API_KEY="unused-local")
        # v0.1.13 refuses an empty --allowedTools. Its read-only mode refuses
        # WebFetch execution; this single advertised tool is the whole allowlist.
        return [executable, "--permission-mode", "read-only", "--allowedTools", "web_fetch",
                *model_flag, "prompt", "--output-format", "json"]
    env.setdefault("DSH_HOME", str(work / "dsh-home"))
    env["DSH_PERMISSION_MODE"] = "read-only"
    env["DSH_TOOLS_MODE"] = "native"
    command = [executable, "--profile", "headless"]
    overlay = [{"id": item, "disabled": True} for item in DSH_DISABLED]
    if model:
        provider, sep, model_id = model.partition("/")
        if not sep:
            provider, model_id = "deepseek-official", model
        require(model_id, "DSH requires a nonempty model ID")
        overlay.append({"id": "agent-default-model", "config": {"provider": provider, "model": model_id}})
        if local_url:
            require(provider == "pg-local", "DSH local model must start with pg-local/")
            env["GOLFBENCH_LOCAL_PLACEHOLDER"] = "unused-local"
            overlay.append({"id": "llm-pi-ai", "config": {"providers": {"pg-local": {
                           "apiKeyEnv": "GOLFBENCH_LOCAL_PLACEHOLDER", "baseURL": local_url, "api": "openai-completions",
                           "compat": {"supportsDeveloperRole": False, "maxTokensField": "max_tokens"},
                           "models": [{"id": model_id, "contextWindow": 16384, "maxTokens": 160}]}}}})
            overlay.extend({"id": item, "disabled": True} for item in ("llm-deepseek", "llm-deepseek-account"))
    (work / "proposal.yml").write_text(json.dumps(overlay), encoding="utf-8")
    return [*command, "--patch", "proposal.yml", "--json", "-"]


def run_process(command, prompt, cwd, env, timeout):
    with subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, start_new_session=os.name != "nt") as proc:
        try:
            stdout, _ = proc.communicate(prompt.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"),
                                "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.kill()
            raise ValueError("CLI timed out") from None
        require(proc.returncode == 0, f"CLI exited with code {proc.returncode}")
    return stdout.decode("utf-8-sig")


def run(harness, model, executable, timeout, request):
    require(isinstance(request, dict) and isinstance(request.get("prompt"), str)
            and request["prompt"].strip(), "expected a nonempty public prompt")
    require(math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite")
    exe = shutil.which(executable or harness)
    require(exe, f"{harness} executable unavailable")
    exe = str(Path(exe).resolve())
    with tempfile.TemporaryDirectory(prefix="golf-proposal-") as folder:
        cwd = Path(folder)
        local_url = os.environ.get("GOLFBENCH_LOCAL_BASE_URL")
        env = local_environment(cwd, local_url) if local_url else os.environ.copy()
        command = invocation(harness, exe, model, cwd, env, local_url)
        version_text = run_process([exe, "--version"], "", cwd, env, min(timeout, 20))
        version = cli_version(version_text)
        stdout = run_process(command, request["prompt"], cwd, env, timeout)
        reply, usage, actual_model = final_fields(harness, stdout, cwd, version, model)
    require(isinstance(reply, str), "missing final assistant text")
    require(usage is None or isinstance(usage, dict), "invalid native usage metadata")
    require(actual_model is None or isinstance(actual_model, str), "invalid native model metadata")
    return {"reply": reply, "usage": usage, "harness": harness, "version": version,
            "request_id": request.get("request_id"), "model": actual_model, "requested_model": model}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", choices=HARNESSES, required=True)
    parser.add_argument("--model")
    parser.add_argument("--executable")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    try:
        request = json.load(sys.stdin.buffer)
        result = run(args.harness, args.model, args.executable, args.timeout, request)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        # Native stderr may include reasoning, host paths or account details.
        print(f"harness_worker: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
