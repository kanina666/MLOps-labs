import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


def verify(url: str) -> dict[str, Any]:
    with httpx.Client(base_url=url.rstrip("/"), timeout=httpx.Timeout(420, connect=5)) as client:
        health = client.get("/api/v1/health")
        health.raise_for_status()
        question = client.post(
            "/api/v1/agent/chat",
            json={
                "message": "Как сейчас работает конвейер? Укажи состояние зависимостей, ready/unacked/DLQ, скорость обработки, RSS воркеров в МиБ и недавние ошибки за 15 минут. Используй актуальные данные.",
            },
        )
        question.raise_for_status()
        question_data = question.json()
        snapshots = [
            s["result"] for s in question_data["steps"] if s["tool"] == "get_pipeline_status"
        ]
        if not snapshots or not question_data["answer"].strip():
            raise RuntimeError("The LLM did not inspect the actual pipeline")
        snapshot = snapshots[0]
        if snapshot["api_dependencies"].get("status") != "ok":
            raise RuntimeError("The agent could not read dependency health")
        if snapshot["metrics"].get("queue_ready") is None:
            raise RuntimeError("The agent could not read real RabbitMQ metrics")
        log_results = [
            s["result"] for s in question_data["steps"] if s["tool"] == "get_recent_errors"
        ]
        logs = log_results[0] if log_results else snapshot.get("recent_errors", {})
        if "events" not in logs or "error" in logs:
            raise RuntimeError("The agent could not read actual Loki events")
        action = client.post(
            "/api/v1/agent/chat",
            json={
                "message": "Запусти один проверочный прогноз через очередь, дождись результата и сообщи его фактический статус, прогноз и версию модели.",
                "allow_actions": True,
            },
        )
        action.raise_for_status()
        action_data = action.json()
        probes = [s["result"] for s in action_data["steps"] if s["tool"] == "run_prediction_probe"]
        if not probes or probes[0].get("status") != "COMPLETED":
            raise RuntimeError(f"The agent did not complete a real prediction: {action_data}")
        probe = probes[0]
        task = client.get(f"/api/v1/tasks/{probe['task_id']}")
        task.raise_for_status()
        actual = task.json()
        for field in ("task_id", "status", "prediction", "model_version", "run_id"):
            if probe[field] != actual[field]:
                raise RuntimeError(f"Agent evidence differs from the task API: {field}")
        if actual["prediction"] is None or actual["model_version"] is None:
            raise RuntimeError("The worker did not report its actual prediction/model version")
        return {
            "verified_at": datetime.now(UTC).isoformat(),
            "question": question_data,
            "action": action_data,
            "task_from_api": actual,
            "timings_seconds": {
                "question": round(question.elapsed.total_seconds(), 3),
                "action": round(action.elapsed.total_seconds(), 3),
            },
            "checks": {
                "real_llm_tools": True,
                "real_queue_metrics": True,
                "real_loki_query": True,
                "prediction_matches_task_api": True,
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live acceptance test: real LLM tools, RabbitMQ, worker, MLflow and PostgreSQL."
    )
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--output", type=Path, default=Path("artifacts/agent-verification.json"))
    args = parser.parse_args()
    try:
        report = verify(args.url)
    except httpx.HTTPStatusError as exc:
        parser.exit(
            1,
            f"Live acceptance test FAILED (HTTP {exc.response.status_code}):\n"
            f"{exc.response.text}\n",
        )
    except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as exc:
        parser.exit(1, f"Live acceptance test FAILED: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Live acceptance test PASSED; report: {args.output}")


if __name__ == "__main__":
    main()
