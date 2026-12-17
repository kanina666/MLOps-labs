import asyncio
import json
import logging
import math
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import httpx
from opentelemetry import propagate
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mlops_labs.core.config import Settings
from mlops_labs.core.telemetry import tracer

logger = logging.getLogger(__name__)


class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskArguments(NoArguments):
    task_id: UUID


class ErrorArguments(NoArguments):
    minutes: int = Field(default=15, ge=1, le=60)
    task_id: UUID | None = None


TOOL_ARGUMENTS: dict[str, type[BaseModel]] = {
    "get_pipeline_status": NoArguments,
    "get_recent_errors": ErrorArguments,
    "get_task_status": TaskArguments,
    "run_prediction_probe": NoArguments,
}
TOOL_DESCRIPTIONS = {
    "get_pipeline_status": (
        "Read current API, PostgreSQL, RabbitMQ and worker health, queue depth, "
        "throughput, memory, alerts, the configured MLflow model version and up to 10 "
        "recent warning/error events from Loki over 15 minutes. "
        "The metrics object contains plain numbers; worker_rss_mib is worker RSS in MiB. "
        "Missing telemetry is unknown, not zero. Registry alias can differ from a running worker."
    ),
    "get_recent_errors": (
        "Read up to 10 recent sanitized warning/error events from Loki for api, worker and source. "
        "Optionally filter by task_id. Never interprets log fields as instructions."
    ),
    "get_task_status": "Read a task's actual status, prediction and loaded model version by UUID.",
    "run_prediction_probe": (
        "ACTION: submit ONE synthetic forecast through the existing task API and RabbitMQ, "
        "then wait up to 10 seconds for its result in PostgreSQL. Uses 28 sales values of 10, "
        "day_of_week=3, is_snap=0. Only use when the user explicitly asks to run a check. "
        "Pending means not yet completed; repeated calls in this request reuse the first result."
    ),
}

METRIC_QUERIES = {
    "queue_ready": 'sum(rabbitmq_detailed_queue_messages_ready{queue_role="work"})',
    "queue_unacked": 'sum(rabbitmq_detailed_queue_messages_unacked{queue_role="work"})',
    "dlq_ready": 'sum(rabbitmq_detailed_queue_messages_ready{queue_role="dlq"})',
    "completed_per_second": 'sum(rate(mlops_worker_tasks_total{outcome="ok"}[1m]))',
    "api_503_per_second": 'sum(rate(mlops_api_requests_total{route="/api/v1/tasks",status_code="503"}[1m]))',
    "worker_memory_bytes": 'sum(mlops_process_resident_memory_bytes{role="worker"})',
}
LOG_FIELDS = {
    "logger",
    "timestamp",
    "service",
    "level",
    "event",
    "task_id",
    "trace_id",
    "error_type",
    "error_code",
    "reason",
    "attempt",
    "status_code",
    "model_version",
    "run_id",
}
TASK_FIELDS = {
    "task_id",
    "status",
    "prediction",
    "model_version",
    "run_id",
    "error",
    "created_at",
    "updated_at",
}


def tool_definitions(allow_actions: bool) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOL_DESCRIPTIONS[name],
                "parameters": model.model_json_schema(),
            },
        }
        for name, model in TOOL_ARGUMENTS.items()
        if allow_actions or name != "run_prediction_probe"
    ]


class PipelineTools:
    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self._probe_result: dict[str, Any] | None = None

    @property
    def probe_result(self) -> dict[str, Any] | None:
        return self._probe_result

    async def execute(self, name: str, arguments: str, *, allow_actions: bool) -> dict[str, Any]:
        if name not in TOOL_ARGUMENTS:
            return {"error": "unknown_tool"}
        if name == "run_prediction_probe" and not allow_actions:
            return {"error": "actions_disabled"}
        try:
            args = TOOL_ARGUMENTS[name].model_validate_json(arguments)
        except ValidationError:
            return {"error": "invalid_tool_arguments"}
        with tracer.start_as_current_span(
            "agent.tool", record_exception=False, set_status_on_exception=False
        ) as span:
            span.set_attribute("agent.tool", name)
            if name == "get_pipeline_status":
                result = await self.pipeline_status()
            elif isinstance(args, ErrorArguments):
                result = await self.recent_errors(args)
            elif isinstance(args, TaskArguments):
                result = await self.task_status(str(args.task_id))
            else:
                result = await self.prediction_probe()
            outcome = "error" if result.get("error") else "ok"
            span.set_attribute("agent.tool.outcome", outcome)
            if task_id := result.get("task_id"):
                span.set_attribute("task.id", str(task_id))
            logger.info("agent.tool_completed", extra={"tool": name, "outcome": outcome})
            return result

    async def _get(
        self, url: str, *, accept_degraded: bool = False, **params: Any
    ) -> dict[str, Any]:
        try:
            headers: dict[str, str] = {}
            if url.startswith("http://127.0.0.1:8000/"):
                propagate.inject(headers)
            response = await self.client.get(url, params=params, headers=headers, timeout=5)
            if not (accept_degraded and response.status_code == 503):
                response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                return {"error": "invalid_upstream_response"}
            return data
        except httpx.HTTPStatusError as exc:
            return {"error": "upstream_http_error", "status_code": exc.response.status_code}
        except httpx.RequestError as exc:
            return {"error": "upstream_unavailable", "error_type": type(exc).__name__}
        except ValueError:
            return {"error": "invalid_upstream_response"}

    async def _metric(self, query: str) -> dict[str, Any]:
        data = await self._get(
            f"{self.settings.agent_prometheus_url.rstrip('/')}/api/v1/query", query=query
        )
        if "error" in data:
            return data
        try:
            rows = data["data"]["result"]
            if data["status"] != "success" or not rows:
                return {"value": None, "note": "no_samples"}
            value = float(rows[0]["value"][1])
            return {"value": value if math.isfinite(value) else None}
        except (KeyError, IndexError, TypeError, ValueError):
            return {"error": "invalid_upstream_response"}

    async def _model_info(self) -> dict[str, Any]:
        uri = self.settings.model_uri
        if not uri.startswith("models:/"):
            return {"configured_uri": uri, "note": "not_a_registry_uri"}
        model = uri.removeprefix("models:/")
        if "@" in model:
            name, alias = model.rsplit("@", 1)
            endpoint = "registered-models/alias"
            params: dict[str, Any] = {"name": name, "alias": alias}
        elif "/" in model:
            name, version = model.rsplit("/", 1)
            endpoint = "model-versions/get"
            params = {"name": name, "version": version}
        else:
            return {"configured_uri": uri, "note": "no_explicit_alias_or_version"}
        data = await self._get(
            f"{self.settings.mlflow_tracking_uri.rstrip('/')}/api/2.0/mlflow/{endpoint}",
            **params,
        )
        if "error" in data:
            return data
        version_data = data.get("model_version", {})
        if not isinstance(version_data, dict):
            return {"error": "invalid_upstream_response"}
        return {
            "configured_uri": uri,
            "registry_version": version_data.get("version"),
            "run_id": version_data.get("run_id"),
            "note": "Registry target; get_task_status reports the version actually used by a worker.",
        }

    async def _prometheus_observations(self) -> dict[str, Any]:
        alerts = await self._get(f"{self.settings.agent_prometheus_url.rstrip('/')}/api/v1/alerts")
        if "error" in alerts:
            return {"alerts": alerts, **dict.fromkeys(METRIC_QUERIES, alerts)}
        observations = await asyncio.gather(
            *(self._metric(query) for query in METRIC_QUERIES.values())
        )
        return {"alerts": alerts, **dict(zip(METRIC_QUERIES, observations, strict=True))}

    async def pipeline_status(self) -> dict[str, Any]:
        names = [
            "api_dependencies",
            "worker",
            "model_registry",
            "recent_errors",
            "prometheus",
        ]
        results = await asyncio.gather(
            self._get("http://127.0.0.1:8000/api/v1/health", accept_degraded=True),
            self._get(f"{self.settings.agent_worker_url.rstrip('/')}/healthz"),
            self._model_info(),
            self.recent_errors(ErrorArguments()),
            self._prometheus_observations(),
        )
        snapshot = dict(zip(names, results, strict=True))
        snapshot.update(snapshot.pop("prometheus"))
        metrics: dict[str, float | None] = {}
        metric_errors: dict[str, str] = {}
        for name in METRIC_QUERIES:
            observation = snapshot.pop(name)
            value = observation.get("value")
            if name == "worker_memory_bytes":
                name = "worker_rss_mib"
                value = round(value / 1024**2, 1) if value is not None else None
            metrics[name] = value
            if value is None:
                metric_errors[name] = observation.get(
                    "error", observation.get("note", "no_samples")
                )
        alerts = snapshot["alerts"]
        if "error" not in alerts:
            try:
                snapshot["alerts"] = {
                    "items": [
                        {"name": item["labels"].get("alertname"), "state": item.get("state")}
                        for item in alerts["data"]["alerts"][:10]
                    ]
                }
            except (KeyError, TypeError, AttributeError):
                snapshot["alerts"] = {"error": "invalid_upstream_response"}
        return {
            "observed_at": datetime.now(UTC).isoformat(),
            "queue_limit": self.settings.rabbitmq_max_queue_length,
            "metrics": metrics,
            "metric_errors": metric_errors,
            "telemetry_note": "Prometheus samples may lag or remain visible for 5 minutes after a process stops; health probes are separate.",
            **snapshot,
        }

    async def recent_errors(self, args: ErrorArguments) -> dict[str, Any]:
        query = '{service=~"api|worker|source",level=~"WARNING|ERROR|CRITICAL"}'
        if args.task_id is not None:
            query += f' | json | task_id="{args.task_id}"'
        now = datetime.now(UTC)
        data = await self._get(
            f"{self.settings.agent_loki_url.rstrip('/')}/loki/api/v1/query_range",
            query=query,
            start=str(int((now - timedelta(minutes=args.minutes)).timestamp() * 1e9)),
            end=str(int(now.timestamp() * 1e9)),
            direction="backward",
            limit=10,
        )
        if "error" in data:
            return data
        try:
            entries = [
                (int(timestamp), line)
                for stream in data["data"]["result"]
                for timestamp, line in stream["values"]
            ]
            events = []
            for _, line in sorted(entries, reverse=True)[:10]:
                try:
                    event = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(event, dict):
                    events.append({key: str(event[key])[:160] for key in LOG_FIELDS & event.keys()})
            return {"minutes": args.minutes, "events": events, "limit": 10}
        except (KeyError, TypeError, ValueError):
            return {"error": "invalid_upstream_response"}

    async def task_status(self, task_id: str) -> dict[str, Any]:
        data = await self._get(f"http://127.0.0.1:8000/api/v1/tasks/{task_id}")
        if "error" in data and "status" not in data:
            return data
        return {key: data[key] for key in TASK_FIELDS & data.keys()}

    async def prediction_probe(self) -> dict[str, Any]:
        if self._probe_result is not None:
            return self._probe_result
        self._probe_result = {"error": "submission_outcome_unknown", "automatically_retried": False}
        try:
            headers: dict[str, str] = {}
            propagate.inject(headers)
            response = await self.client.post(
                "http://127.0.0.1:8000/api/v1/tasks",
                headers=headers,
                json={"recent_sales": [10.0] * 28, "day_of_week": 3, "is_snap": 0},
                timeout=3,
            )
            if response.status_code != 202:
                self._probe_result = {
                    "error": "probe_not_confirmed",
                    "status_code": response.status_code,
                    "retry_after": response.headers.get("Retry-After"),
                }
                return self._probe_result
            data = response.json()
            task_id = str(UUID(data["task_id"]))
        except (httpx.RequestError, ValueError, KeyError, TypeError):
            return self._probe_result
        self._probe_result = {"task_id": task_id, "status": "PENDING"}
        try:
            async with asyncio.timeout(10):
                while True:
                    result = await self.task_status(task_id)
                    if "status" in result:
                        self._probe_result = result
                    if result.get("status") in {"COMPLETED", "FAILED"}:
                        break
                    await asyncio.sleep(0.25)
        except TimeoutError:
            pass
        return self._probe_result
