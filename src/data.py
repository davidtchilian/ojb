import csv
import json


def load_prompts(path):
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        prompts = []
        for row in reader:
            prompt = row.get("Prompt", "")
            name = row.get("Name", "")
            if prompt:
                prompts.append({"name": name, "prompt": prompt})
        return prompts


def load_demands(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    demands = []
    for item in data:
        demand = item.get("demand", "")
        if not demand:
            continue
        demands.append(
            {
                "demand": demand,
                "oneword": item.get("oneword", demand),
                "expected_positive": item.get("expected_positive", []),
                "expected_negative": item.get("expected_negative", []),
            }
        )
    return demands
