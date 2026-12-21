# /// script
# dependencies = [
#     "openai>=1.66.0",
#     "datasets>=3.3.0",
#     "openenv==0.16.0",
#     "openenv-coding_env @ git+https://github.com/openenv/OpenEnv@v0.16.0#subdirectory=envs/coding_env",
# ]
# ///

r"""Distill MBPP agent traces using an API key or an existing Codex subscription login.

Run from TrainAgentCourse, with OPENAI_API_KEY set in the environment:

    uv run unit2/generate_traces_openai.py \
      --teacher gpt-5.4 --num-problems 2 --samples-per-problem 1 \
      --concurrency 2 --output mbpp-openai-smoke.jsonl

With a ChatGPT subscription already signed in through `codex login`:

    uv run unit2/generate_traces_openai.py \
      --auth-mode codex --teacher gpt-6.3-astra \
      --num-problems 1 --samples-per-problem 1 --concurrency 1 \
      --output mbpp-codex-smoke.jsonl

API-key mode uses Chat Completions. Codex mode uses the subscription's streaming
Responses endpoint, which may change independently of the public API. It reads
the existing login without copying credentials into the environment or output.
If authentication expires, sign in again with `codex login`.

No local teacher model or GPU is needed. The prompt, Python environment, MBPP
splits and SFT format are shared with genreate_traces.py. Only visible assistant
messages, tool calls and tool results are distilled, not private reasoning.
"""

import argparse
from datetime import datetime
import concurrent.futures
import json
import os
from pathlib import Path
import time

from datasets import Dataset
from openai import OpenAI

from coding_env import CodeAction, CodingEnv
from genreate_traces import (
    SECRET_PATTERN,
    TASK_TEMPLATE,
    TOOLS,
    load_problems,
    redact,
    start_local_env,
    to_sft_messages,
)

OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
RUN_NAME = datetime.now().strftime("generate_traces_openai_%Y%m%d_%H%M%S_%f")


CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", required=True, help="Teacher model available with the selected authentication mode.")
    parser.add_argument("--auth-mode", choices=["api", "codex"], default="api")
    parser.add_argument(
        "--auth-file", type=Path,
        default=Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json",
        help="Existing Codex login file; only used with --auth-mode codex.",
    )
    parser.add_argument("--base-url", default=None, help="API URL; otherwise use OPENAI_BASE_URL or the OpenAI default.")
    parser.add_argument("--env-url", default="local", help="Coding environment URL, or local to start one.")
    parser.add_argument("--env-port", type=positive_int, default=8001)
    parser.add_argument("--samples-per-problem", type=positive_int, default=4)
    parser.add_argument("--num-problems", type=positive_int, default=None)
    parser.add_argument("--max-turns", type=positive_int, default=6)
    parser.add_argument("--max-tokens", type=positive_int, default=None, help="API-key mode only: completion budget including reasoning (default: 4096).")
    parser.add_argument("--concurrency", type=positive_int, default=4)
    parser.add_argument("--temperature", type=float, default=None, help="Only send when set; some reasoning models reject it.")
    parser.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium", "high", "xhigh"], default=None)
    parser.add_argument("--timeout", type=positive_int, default=300, help="API request timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=3, help="SDK retries for transient errors and rate limits.")
    parser.add_argument("--output", type=Path, default=Path("mbpp-openai-traces.jsonl"), help="JSONL filename suffix under outputs/unit2 (prefixed with the run name).")
    parser.add_argument("--push-to", default=None, help="Optional private Hugging Face dataset repository.")
    parser.add_argument("--first-turn-only", action="store_true", help="Keep only the first teacher turn, regardless of test score (Unit 3 control).")
    args = parser.parse_args()
    if args.max_retries < 0:
        parser.error("--max-retries must be nonnegative")
    if args.auth_mode == "api" and not os.environ.get("OPENAI_API_KEY"):
        parser.error("set the API key in the OPENAI_API_KEY environment variable")
    if args.auth_mode == "codex":
        if args.base_url:
            parser.error("--base-url is only supported in API-key mode")
        if args.temperature is not None or args.max_tokens is not None:
            parser.error("the Codex endpoint does not support --temperature or --max-tokens")
        if not args.auth_file.is_file():
            parser.error("Codex login file not found; run codex login first")
    elif args.max_tokens is None:
        args.max_tokens = 4096
    args.output = OUTPUTS_DIR / "unit2" / f"{RUN_NAME}_{Path(args.teacher).name}_{args.output.name}"
    if args.output.exists():
        parser.error(f"output file already exists: {args.output}; choose a new --output path")
    return args


def create_client(args: argparse.Namespace) -> tuple[OpenAI, tuple[str, ...]]:
    options = {"timeout": args.timeout, "max_retries": args.max_retries}
    if args.auth_mode == "api":
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=args.base_url, **options), ()
    auth = json.loads(args.auth_file.read_text(encoding="utf-8"))
    tokens = auth.get("tokens") or {}
    access_token = tokens.get("access_token")
    if auth.get("auth_mode") != "chatgpt" or not access_token:
        raise RuntimeError("a ChatGPT subscription login is required; run codex login")
    headers = {}
    if tokens.get("account_id"):
        headers["ChatGPT-Account-Id"] = tokens["account_id"]
    client = OpenAI(
        api_key=access_token, base_url=CODEX_BASE_URL, default_headers=headers, **options,
    )
    secrets = tuple(value for value in tokens.values() if isinstance(value, str) and len(value) >= 8)
    return client, secrets


def codex_turn(client: OpenAI, teacher: str, history: list, args: argparse.Namespace) -> dict:
    tools = []
    for tool in TOOLS:
        function = tool["function"]
        tools.append({"type": "function", **function, "strict": False})
    options = {}
    if args.reasoning_effort is not None:
        options["reasoning"] = {"effort": args.reasoning_effort}
    response = None
    with client.responses.create(
        model=teacher,
        instructions="Follow the user's programming task and use run_python to define and test the requested function.",
        input=history, tools=tools, store=False, stream=True,
        include=["reasoning.encrypted_content"], **options,
    ) as stream:
        for event in stream:
            if event.type == "response.completed":
                response = event.response
            elif event.type in ("response.failed", "response.incomplete", "error"):
                raise ValueError("Codex response failed or was incomplete")
    if response is None or response.status != "completed":
        raise ValueError("Codex stream ended without a completed response")
    # Preserve encrypted reasoning for subsequent API turns, but never include
    # reasoning items in the SFT messages saved to disk.
    history.extend(response.output)
    texts = []
    calls = []
    for item in response.output:
        if item.type == "function_call":
            calls.append({
                "id": item.call_id, "type": "function",
                "function": {"name": item.name, "arguments": item.arguments},
            })
        elif item.type == "message":
            for part in item.content:
                if part.type == "refusal":
                    raise ValueError("teacher refused the task")
                if part.type == "output_text":
                    texts.append(part.text)
    assistant = {"role": "assistant", "content": "\n".join(texts)}
    if calls:
        assistant["tool_calls"] = calls
    elif not texts:
        raise ValueError("teacher returned neither a message nor a tool call")
    return assistant


def run_one(client: OpenAI, teacher: str, problem: dict, args: argparse.Namespace) -> dict:
    env = CodingEnv(base_url=args.env_url, message_timeout_s=300).sync()
    messages = [{
        "role": "user",
        "content": TASK_TEMPLATE.format(task=problem["prompt"], example_test=problem["test_list"][0]),
    }]
    codex_mode = args.auth_mode == "codex"
    history = list(messages)
    options = {"max_completion_tokens": args.max_tokens}
    if args.temperature is not None:
        options["temperature"] = args.temperature
    if args.reasoning_effort is not None:
        options["reasoning_effort"] = args.reasoning_effort

    try:
        env.reset()
        for _ in range(args.max_turns):
            if codex_mode:
                assistant = codex_turn(client, teacher, history, args)
            else:
                response = client.chat.completions.create(
                    model=teacher, messages=messages, tools=TOOLS, **options,
                )
                choice = response.choices[0]
                message = choice.message
                # Incomplete/refused responses cannot become successful training examples.
                if choice.finish_reason not in ("stop", "tool_calls") or message.refusal:
                    raise ValueError("teacher response was incomplete or refused")
                assistant = {"role": "assistant", "content": message.content or ""}
                if message.tool_calls:
                    assistant["tool_calls"] = [call.model_dump(exclude_none=True) for call in message.tool_calls]
            messages.append(assistant)
            calls = assistant.get("tool_calls", [])
            if not calls:
                break
            for call in calls:
                try:
                    if call["type"] != "function" or call["function"]["name"] != "run_python":
                        raise ValueError("unsupported tool")
                    code = json.loads(call["function"]["arguments"])["code"]
                    if not isinstance(code, str):
                        raise TypeError("code must be a string")
                    result = env.step(CodeAction(code=code))
                    obs = result.observation
                    output = (obs.stdout or "") + (obs.stderr or "")
                    if not output.strip():
                        output = f"(no output, exit_code={obs.exit_code})"
                except Exception as error:
                    output = f"(tool error: {type(error).__name__})"
                output = output[:1000]
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
                if codex_mode:
                    history.append({"type": "function_call_output", "call_id": call["id"], "output": output})
        if problem["setup"]:
            setup = env.step(CodeAction(code=problem["setup"]))
            if setup.observation.exit_code != 0:
                raise RuntimeError("MBPP test setup failed")
        passed = sum(env.step(CodeAction(code=test)).observation.exit_code == 0 for test in problem["test_list"])
        reward = passed / len(problem["test_list"])
    finally:
        try:
            env.close()
        except Exception:
            pass
    return {"task_id": problem["task_id"], "messages": messages, "reward": reward}


def to_sft_row(result: dict, first_turn_only: bool, secrets: tuple[str, ...] = ()) -> dict | None:
    if not first_turn_only and result["reward"] != 1.0:
        return None
    messages = result["messages"][:2] if first_turn_only else result["messages"]
    if len(messages) < 2:
        return None
    text = json.dumps(to_sft_messages(messages))
    for secret in secrets:
        text = text.replace(secret, "<REDACTED>")
    messages = redact(json.loads(text))
    for message in messages:
        for call in message.get("tool_calls", []):
            function = call["function"]
            if function["name"] != "run_python" or not isinstance(function["arguments"].get("code"), str):
                raise ValueError("trace contains an invalid run_python call")
    if SECRET_PATTERN.search(json.dumps(messages)):
        raise RuntimeError("possible secret in traces after redaction")
    return {"task_id": result["task_id"], "messages": messages, "tools": TOOLS}


def main() -> None:
    args = parse_args()
    client, secrets = create_client(args)
    try:
        collect(args, client, secrets)
    finally:
        client.close()


def collect(args: argparse.Namespace, client: OpenAI, secrets: tuple[str, ...]) -> None:
    problems = load_problems(args.num_problems)
    if not problems:
        raise RuntimeError("no MBPP problems were loaded")
    total = len(problems) * args.samples_per_problem
    start = time.monotonic()
    rows = []
    completed = 0
    failed = 0
    solved = 0
    env_server = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        try:
            if args.env_url == "local":
                args.env_url, env_server = start_local_env(max_sessions=args.concurrency, port=args.env_port)
            print(f"[traces] {args.teacher}: {len(problems)} problems x {args.samples_per_problem} samples", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = [
                    pool.submit(run_one, client, args.teacher, problem, args)
                    for problem in problems for _ in range(args.samples_per_problem)
                ]
                for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    try:
                        result = future.result()
                        row = to_sft_row(result, args.first_turn_only, secrets)
                    except Exception as error:
                        failed += 1
                        # Exception bodies from API gateways can contain request credentials.
                        print(f"[traces] attempt {i}/{total} failed: {type(error).__name__}", flush=True)
                        continue
                    completed += 1
                    solved += result["reward"] == 1.0
                    if row is not None:
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                        output.flush()
                        rows.append(row)
                    if i % 10 == 0 or i == total:
                        print(f"[traces] {i}/{total} attempts, {solved} solved, {len(rows)} kept, {failed} errors", flush=True)
        finally:
            # Only the server started by this invocation belongs to this script.
            if env_server is not None:
                env_server.terminate()
                env_server.wait(timeout=60)

    if not completed:
        raise RuntimeError(f"all {failed} attempts failed; check the teacher, API configuration and coding environment")
    print(
        f"[traces] done in {(time.monotonic() - start) / 60:.1f} min: "
        f"{solved}/{completed} completed attempts solved, {failed} errors, "
        f"{len(rows)} traces saved to {args.output}", flush=True,
    )
    if args.push_to and rows:
        Dataset.from_list(rows).push_to_hub(args.push_to, private=True)
        print(f"[traces] pushed {len(rows)} traces to {args.push_to} (private)", flush=True)
    elif args.push_to:
        print("[traces] no traces kept; skipping Hub upload", flush=True)


if __name__ == "__main__":
    main()
