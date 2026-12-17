import argparse
import http.client
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPU_OVERRIDE = ROOT / "docker-compose.gpu.yaml"


def compose(
    prefix: list[str], *args: str, check: bool = True, timeout: int = 180
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [*prefix, *args],
        cwd=ROOT,
        check=check,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def up(prefix: list[str]) -> None:
    compose(prefix, "up", "-d", "--no-deps", "--wait", "--wait-timeout", "120", "ollama")


def warm_model(port: int, model: str) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=360)
    try:
        connection.request(
            "POST",
            "/api/generate",
            body=json.dumps(
                {
                    "model": model,
                    "prompt": "Reply OK.",
                    "stream": False,
                    "options": {"num_predict": 1},
                }
            ),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"Model warm-up returned HTTP {response.status}")
        if json.loads(data).get("done") is not True:
            raise RuntimeError("Model warm-up did not complete")
    finally:
        connection.close()


def start(env_file: Path | None = None, *, cpu: bool = False) -> None:
    base = ["docker", "compose", "--profile", "local-llm", "-f", str(ROOT / "docker-compose.yaml")]
    if env_file is not None:
        base.extend(["--env-file", str(env_file.resolve())])
    config = json.loads(compose(base, "config", "--format", "json").stdout)
    model = config["services"]["app"]["environment"]["AGENT_MODEL"]
    port = next(
        int(item["published"])
        for item in config["services"]["ollama"]["ports"]
        if item["target"] == 11434
    )
    selected = base if cpu else [*base, "-f", str(GPU_OVERRIDE)]
    try:
        up(selected)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        if cpu:
            raise
        print("GPU container could not start; switching to CPU.", flush=True)
        selected = base
        up(selected)

    if compose(selected, "exec", "-T", "ollama", "ollama", "show", model, check=False).returncode:
        print(f"Downloading model {model}...", flush=True)
        compose(selected, "exec", "-T", "ollama", "ollama", "pull", model, timeout=1800)
    print(f"Warming model {model}...", flush=True)
    try:
        warm_model(port, model)
    except (OSError, ValueError, http.client.HTTPException, RuntimeError) as exc:
        if selected == base:
            raise
        print(f"GPU model warm-up failed ({type(exc).__name__}); switching to CPU.", flush=True)
        selected = base
        up(selected)
        warm_model(port, model)
    print("Ollama is ready. PROCESSOR shows actual model placement:", flush=True)
    print(compose(selected, "exec", "-T", "ollama", "ollama", "ps").stdout, end="")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Start local Ollama on NVIDIA GPU, fall back to CPU, and warm the configured model."
    )
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--cpu", action="store_true", help="Force CPU instead of trying NVIDIA GPU")
    args = parser.parse_args()
    try:
        start(args.env_file, cpu=args.cpu)
    except (
        OSError,
        ValueError,
        KeyError,
        StopIteration,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.exit(1, f"Local LLM startup failed ({type(exc).__name__}): {exc}\n")


if __name__ == "__main__":
    main()
