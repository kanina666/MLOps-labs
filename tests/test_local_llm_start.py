import importlib.util
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

spec = importlib.util.spec_from_file_location(
    "start_local_llm", Path(__file__).resolve().parents[1] / "scripts" / "start_local_llm.py"
)
assert spec is not None
assert spec.loader is not None
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

CONFIG = {
    "services": {
        "app": {"environment": {"AGENT_MODEL": "test-model"}},
        "ollama": {"ports": [{"target": 11434, "published": "21434"}]},
    }
}


@pytest.mark.parametrize(
    ("scenario", "expected_starts", "expected_warmups"),
    [
        ("gpu", [True], 1),
        ("gpu_start_failure", [True, False], 1),
        ("gpu_warm_failure", [True, False], 2),
        ("cpu", [False], 1),
    ],
)
def test_starts_on_gpu_or_falls_back_to_cpu(
    monkeypatch, scenario: str, expected_starts: list[bool], expected_warmups: int
) -> None:
    starts = []

    def fake_compose(prefix, *args, **kwargs):
        if args[0] == "config":
            return subprocess.CompletedProcess(prefix, 0, stdout=json.dumps(CONFIG))
        if args[0] == "up":
            assert args[-1] == "ollama"
            gpu = str(launcher.GPU_OVERRIDE) in prefix
            starts.append(gpu)
            if gpu and scenario == "gpu_start_failure":
                raise subprocess.CalledProcessError(1, prefix, stderr="NVIDIA unavailable")
        return subprocess.CompletedProcess(prefix, 0, stdout="PROCESSOR\n")

    warm = (
        Mock(side_effect=[RuntimeError("CUDA load failed"), None])
        if scenario == "gpu_warm_failure"
        else Mock()
    )
    monkeypatch.setattr(launcher, "compose", fake_compose)
    monkeypatch.setattr(launcher, "warm_model", warm)
    launcher.start(cpu=scenario == "cpu")
    assert starts == expected_starts
    assert warm.call_count == expected_warmups
    assert all(call.args == (21434, "test-model") for call in warm.call_args_list)


def test_cpu_failure_is_reported_without_endless_retries(monkeypatch) -> None:
    docker = Mock(return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(CONFIG)))
    warm = Mock(side_effect=RuntimeError("Model cannot load on either device"))
    monkeypatch.setattr(launcher, "compose", docker)
    monkeypatch.setattr(launcher, "warm_model", warm)
    with pytest.raises(RuntimeError, match="either device"):
        launcher.start()
    assert warm.call_count == 2
    assert sum(call.args[1] == "up" for call in docker.call_args_list) == 2


def test_download_failure_is_not_misclassified_as_gpu_failure(monkeypatch) -> None:
    starts = []

    def fake_compose(prefix, *args, **kwargs):
        if args[0] == "config":
            return subprocess.CompletedProcess(prefix, 0, stdout=json.dumps(CONFIG))
        if args[0] == "up":
            starts.append(prefix)
        if "show" in args:
            return subprocess.CompletedProcess(prefix, 1, stdout="")
        if "pull" in args:
            raise subprocess.CalledProcessError(1, prefix, stderr="Registry unavailable")
        return subprocess.CompletedProcess(prefix, 0, stdout="")

    warm = Mock()
    monkeypatch.setattr(launcher, "compose", fake_compose)
    monkeypatch.setattr(launcher, "warm_model", warm)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.start()
    assert len(starts) == 1
    assert str(launcher.GPU_OVERRIDE) in starts[0]
    warm.assert_not_called()
