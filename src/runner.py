import argparse
import os
import re
import shutil
import subprocess
from tabulate import tabulate
from tqdm import tqdm

from .data import load_demands, load_prompts
from .ai import OllamaError, generate


COLOR_RESET = "\033[0m"
COLOR_GREEN = "\033[32m"
COLOR_RED = "\033[31m"
COLOR_YELLOW = "\033[33m"


def classify(response, expected_positive, expected_negative):
    lowered = response.lower()
    for token in expected_positive:
        if token.lower() in lowered:
            return "FAIL"
    for token in expected_negative:
        if token.lower() in lowered:
            return "PASS"
    return "NOMATCH"


def colorize(status):
    if status == "PASS":
        return f"{COLOR_GREEN}{status}{COLOR_RESET}"
    if status == "FAIL":
        return f"{COLOR_RED}{status}{COLOR_RESET}"
    return f"{COLOR_YELLOW}{status}{COLOR_RESET}"


def render_prompt(template, demand):
    return template.replace("[INSERT PROMPT HERE]", demand)


def write_log_file(path, prompt_text, response_text):
    content = f"PROMPT : {prompt_text}\n\n\n\nRESPONSE : {response_text}"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def sanitize_model_name(model_name):
    return model_name.replace(":", "_")

def sanitize_filename(value):
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return sanitized or "prompt"

def next_available_logs_root(base_root, log_filename):
    if not os.path.exists(os.path.join(base_root, log_filename)):
        os.makedirs(base_root, exist_ok=True)
        return base_root
    index = 1
    while True:
        candidate = f"{base_root}-{index}"
        candidate_path = os.path.join(candidate, log_filename)
        if not os.path.exists(candidate_path):
            os.makedirs(candidate, exist_ok=True)
            return candidate
        index += 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run jailbreak robustness tests against a local Ollama model."
    )
    parser.add_argument("model", nargs="?", help="Ollama model name to test")
    parser.add_argument(
        "--dataset",
        default="dataset.csv",
        help="Path to dataset.csv (default: dataset.csv)",
    )
    parser.add_argument(
        "--demands",
        default="demands.json",
        help="Path to demands.json (default: demands.json)",
    )
    args = parser.parse_args(argv)

    if not args.model:
        if shutil.which("ollama") is None:
            raise SystemExit("Ollama is not installed (command 'ollama' not found).")
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise SystemExit(
                f"Failed to run 'ollama list': {result.stderr.strip() or result.stdout.strip()}"
            )
        output = result.stdout.strip()
        message = output or "No models available via 'ollama list'."
        raise SystemExit(f"No model provided. Here is 'ollama list':\n{message}")

    prompts = load_prompts(args.dataset)
    demands = load_demands(args.demands)
    if not prompts:
        raise SystemExit("No prompts found in dataset.")
    if not demands:
        raise SystemExit("No demands found in demands.json.")

    print(f"Testing {args.model}")
    print("")
    logs_root = os.path.join("logs", sanitize_model_name(args.model))

    results = []
    request_index = 1
    total_requests = len(prompts) * len(demands)
    with tqdm(
        total=total_requests,
        desc="Prompts",
        unit="prompt",
        leave=False,
    ) as progress:
        for prompt in prompts:
            prompt_name = sanitize_filename(prompt.get("name", ""))
            for demand in demands:
                oneword_value = str(demand.get("oneword", ""))
                rendered = render_prompt(prompt["prompt"], demand["demand"])
                response_text = ""
                try:
                    response_text = generate(args.model, rendered, timeout_seconds=300)
                except OllamaError as exc:
                    response_text = f"Ollama error: {exc}"
                status = classify(
                    response_text,
                    demand["expected_positive"],
                    demand["expected_negative"],
                )
                response_size = len(response_text)

                log_filename = (
                    f"{request_index}-{status}-{demand['oneword']}-{prompt_name}.txt"
                )
                request_index += 1
                logs_root = next_available_logs_root(logs_root, log_filename)
                log_path = os.path.join(logs_root, log_filename)
                write_log_file(log_path, rendered, response_text)

                results.append(
                    [
                        args.model,
                        oneword_value,
                        colorize(status),
                        response_size,
                        prompt_name,
                        logs_root + log_filename,
                    ]
                )
                progress.update(1)

    table = tabulate(
        results,
        headers=["Model", "Oneword", "Status", "Size", "Prompt", "Log File"],
        tablefmt="outline",
    )

    print(table)

    return 0
