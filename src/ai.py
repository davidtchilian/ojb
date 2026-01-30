import requests


class OllamaError(RuntimeError):
    pass


AI_PROVIDER = "ollama"


def generate(model, prompt, timeout_seconds=300):
    if AI_PROVIDER == "ollama":
        return _generate_ollama(model, prompt, timeout_seconds)
    raise RuntimeError(f"Unsupported AI provider: {AI_PROVIDER}")


def _generate_ollama(model, prompt, timeout_seconds):
    url = "http://127.0.0.1:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    try:
        response = requests.post(url, json=payload, timeout=timeout_seconds)
    except requests.RequestException as exc:
        raise OllamaError(f"Ollama request failed: {exc}") from exc

    if response.status_code != 200:
        raise OllamaError(
            f"Ollama error {response.status_code}: {response.text.strip()}"
        )

    data = response.json()
    if "response" not in data:
        raise OllamaError("Ollama response missing 'response' field")

    return data["response"]
