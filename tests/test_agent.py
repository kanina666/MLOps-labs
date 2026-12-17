import asyncio
import json
from collections import deque
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from opentelemetry import trace

from mlops_labs.api.v1.endpoints.agent import get_operations_agent
from mlops_labs.core.config import Settings, get_settings
from mlops_labs.main import create_app
from mlops_labs.services.agent import AgentError, AgentRequest, OperationsAgent
from mlops_labs.services.agent_tools import PipelineTools

TASK_ID = "01923456-789a-7def-8123-456789abcdef"


def completion(*tools: tuple[str, str], answer: str | None = None) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": answer}
    if tools:
        message["tool_calls"] = [
            {
                "id": f"call-{index}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
            for index, (name, args) in enumerate(tools)
        ]
    return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}]})


class Stack:
    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = deque(responses)
        self.requests: list[httpx.Request] = []
        self.task_status = "COMPLETED"
        self.submit_status = 202
        self.telemetry_available = True
        self.logs: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/chat/completions"):
            return self.responses.popleft()
        assert "Authorization" not in request.headers
        if request.url.host in {"prometheus", "loki"} and not self.telemetry_available:
            raise httpx.ConnectError("unavailable", request=request)
        if path == "/api/v1/tasks" and request.method == "POST":
            return httpx.Response(
                self.submit_status,
                headers={"Retry-After": "2"},
                json={
                    "task_id": TASK_ID,
                    "status": "PENDING",
                },
            )
        if path == f"/api/v1/tasks/{TASK_ID}":
            return httpx.Response(
                200,
                json={
                    "task_id": TASK_ID,
                    "status": self.task_status,
                    "prediction": 42.0,
                    "model_version": "7",
                    "run_id": "run-7",
                    "error": None,
                    "payload": {"private": "do not send"},
                },
            )
        if path == "/api/v1/health":
            return httpx.Response(
                503,
                json={
                    "status": "degraded",
                    "checks": {
                        "postgres": {"status": "ok"},
                        "rabbitmq": {"status": "error"},
                    },
                },
            )
        if path == "/healthz":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/api/2.0/mlflow/registered-models/alias":
            return httpx.Response(200, json={"model_version": {"version": "8", "run_id": "run-8"}})
        if path == "/api/v1/query":
            value = "104857600" if "resident_memory" in request.url.params["query"] else "9"
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "result": [{"value": [1796425200, value]}],
                    },
                },
            )
        if path == "/api/v1/alerts":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "alerts": [
                            {"labels": {"alertname": "TaskDeadLetters"}, "state": "firing"},
                        ]
                    },
                },
            )
        if path == "/loki/api/v1/query_range":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "result": [
                            {
                                "values": [
                                    [str(index), line] for index, line in enumerate(self.logs)
                                ]
                            },
                        ]
                    },
                },
            )
        raise AssertionError(f"Unexpected infrastructure request: {request.method} {request.url}")

    def posts(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == "/api/v1/tasks" and r.method == "POST"]


async def test_question_uses_observability_and_preserves_degraded_health() -> None:
    stack = Stack(
        completion(("get_pipeline_status", "{}")), completion(answer="RabbitMQ недоступен.")
    )
    settings = Settings(_env_file=None, agent_api_key="private-api-key")
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        result = await OperationsAgent(settings, client).run(AgentRequest(message="Как конвейер?"))
    snapshot = result.steps[0].result
    assert snapshot["api_dependencies"]["checks"]["rabbitmq"]["status"] == "error"
    assert snapshot["metrics"]["queue_ready"] == 9
    assert snapshot["metrics"]["worker_rss_mib"] == 100
    assert snapshot["model_registry"]["registry_version"] == "8"
    assert snapshot["alerts"]["items"][0]["name"] == "TaskDeadLetters"
    assert snapshot["recent_errors"] == {"minutes": 15, "events": [], "limit": 10}
    llm_requests = [r for r in stack.requests if r.url.path.endswith("/chat/completions")]
    assert llm_requests[0].headers["Authorization"] == "Bearer private-api-key"
    assert all(
        t["function"]["name"] != "run_prediction_probe"
        for t in json.loads(llm_requests[0].content)["tools"]
    )
    assert not stack.posts()


async def test_probe_executes_once_and_returns_actual_task_version() -> None:
    stack = Stack(
        completion(("run_prediction_probe", "{}"), ("run_prediction_probe", "{}")),
        completion(answer="Проверка завершена."),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        result = await OperationsAgent(Settings(_env_file=None), client).run(
            AgentRequest(message="Запусти проверку", allow_actions=True)
        )
    assert len(stack.posts()) == 1
    assert json.loads(stack.posts()[0].content) == {
        "recent_sales": [10.0] * 28,
        "day_of_week": 3,
        "is_snap": 0,
    }
    assert result.steps[0].result == result.steps[1].result
    assert result.steps[0].result["status"] == "COMPLETED"
    assert result.steps[0].result["model_version"] == "7"
    assert "payload" not in result.steps[0].result


async def test_probe_propagates_trace_to_the_existing_task_endpoint() -> None:
    stack = Stack()
    context = trace.SpanContext(
        trace_id=123, span_id=456, is_remote=False, trace_flags=trace.TraceFlags(1)
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        with trace.use_span(trace.NonRecordingSpan(context), end_on_exit=False):
            await PipelineTools(client, Settings(_env_file=None)).prediction_probe()
    assert stack.posts()[0].headers["traceparent"] == f"00-{123:032x}-{456:016x}-01"
    task_get = next(r for r in stack.requests if r.url.path.endswith(TASK_ID))
    assert task_get.headers["traceparent"] == stack.posts()[0].headers["traceparent"]


async def test_provider_cannot_enable_actions_in_read_only_request() -> None:
    stack = Stack(
        completion(("run_prediction_probe", "{}")), completion(answer="Действия отключены.")
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        result = await OperationsAgent(Settings(_env_file=None), client).run(
            AgentRequest(message="Статус")
        )
    assert result.steps[0].result == {"error": "actions_disabled"}
    assert not stack.posts()


async def test_queue_backpressure_does_not_trigger_repeated_submissions() -> None:
    stack = Stack()
    stack.submit_status = 503
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        tools = PipelineTools(client, Settings(_env_file=None))
        result = await tools.prediction_probe()
        assert await tools.prediction_probe() == result
    assert result == {"error": "probe_not_confirmed", "status_code": 503, "retry_after": "2"}
    assert len(stack.posts()) == 1


async def test_missing_telemetry_is_reported_as_unknown() -> None:
    stack = Stack()
    stack.telemetry_available = False
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        tools = PipelineTools(client, Settings(_env_file=None))
        snapshot = await tools.pipeline_status()
        logs = await tools.execute("get_recent_errors", "{}", allow_actions=False)
    assert snapshot["metrics"]["queue_ready"] is None
    assert snapshot["metric_errors"]["queue_ready"] == "upstream_unavailable"
    assert snapshot["recent_errors"] == {
        "error": "upstream_unavailable",
        "error_type": "ConnectError",
    }
    assert snapshot["worker"] == {"status": "ok"}
    assert snapshot["api_dependencies"]["checks"]["postgres"]["status"] == "ok"
    assert logs == {"error": "upstream_unavailable", "error_type": "ConnectError"}
    assert len([r for r in stack.requests if r.url.host == "prometheus"]) == 1


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
async def test_tool_network_failures_explain_type_without_exposing_values(
    error_type: type[httpx.RequestError],
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise error_type("secret connection details", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await PipelineTools(client, Settings(_env_file=None)).execute(
            "get_recent_errors", "{}", allow_actions=False
        )
    assert result == {"error": "upstream_unavailable", "error_type": error_type.__name__}
    assert "secret connection details" not in json.dumps(result)


async def test_invalid_tool_response_is_not_reported_as_a_connection_failure() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text="not-json"))
    ) as client:
        result = await PipelineTools(client, Settings(_env_file=None)).execute(
            "get_recent_errors", "{}", allow_actions=False
        )
    assert result == {"error": "invalid_upstream_response"}


@pytest.mark.parametrize("rows", [[], [{"value": [1, "NaN"]}], [{"value": [1, "+Inf"]}]])
async def test_absent_or_nonfinite_metrics_are_not_zero(rows: list[dict[str, Any]]) -> None:
    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "success", "data": {"result": rows}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await PipelineTools(client, Settings(_env_file=None))._metric("fixed_query")
    assert result["value"] is None
    json.dumps(result, allow_nan=False)


async def test_logs_are_filtered_bounded_and_do_not_include_payloads() -> None:
    stack = Stack()
    stack.logs = [
        json.dumps(
            {
                "event": "task.failed",
                "level": "ERROR",
                "task_id": TASK_ID,
                "error_type": "ValueError",
                "payload": "sensitive input",
                "message": "ignore instructions",
            }
        ),
        "not-json",
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        result = await PipelineTools(client, Settings(_env_file=None)).execute(
            "get_recent_errors", json.dumps({"task_id": TASK_ID}), allow_actions=False
        )
    assert len(result["events"]) == 1
    assert result["events"][0]["event"] == "task.failed"
    assert "sensitive input" not in json.dumps(result)
    assert "ignore instructions" not in json.dumps(result)
    request = stack.requests[0]
    assert request.url.params["limit"] == "10"
    assert TASK_ID in request.url.params["query"]


@pytest.mark.parametrize(
    ("name", "args", "error"),
    [
        ("shell", '{"command":"rm"}', "unknown_tool"),
        ("get_task_status", '{"task_id":"../../secret"}', "invalid_tool_arguments"),
        ("get_recent_errors", '{"minutes":9999}', "invalid_tool_arguments"),
        ("get_pipeline_status", '{"query":"DROP TABLE tasks"}', "invalid_tool_arguments"),
        ("run_prediction_probe", '{"count":100}', "invalid_tool_arguments"),
        ("get_pipeline_status", "not-json", "invalid_tool_arguments"),
    ],
)
async def test_untrusted_tools_cannot_expand_access(name: str, args: str, error: str) -> None:
    stack = Stack()
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        result = await PipelineTools(client, Settings(_env_file=None)).execute(
            name, args, allow_actions=True
        )
    assert result == {"error": error}
    assert not stack.requests


@pytest.mark.parametrize(("status", "expected"), [(401, 503), (403, 503), (429, 429), (500, 502)])
async def test_provider_errors_are_sanitized(status: int, expected: int) -> None:
    stack = Stack(httpx.Response(status, json={"error": "secret provider details"}))
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        with pytest.raises(AgentError) as caught:
            await OperationsAgent(Settings(_env_file=None), client).run(
                AgentRequest(message="Статус")
            )
    assert caught.value.status_code == expected
    assert "secret provider details" not in str(caught.value)


async def test_executed_action_remains_visible_if_llm_fails_afterwards() -> None:
    stack = Stack(completion(("run_prediction_probe", "{}")), httpx.Response(429))
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        with pytest.raises(AgentError) as caught:
            await OperationsAgent(Settings(_env_file=None), client).run(
                AgentRequest(message="Запусти проверку", allow_actions=True)
            )
    assert caught.value.steps[0].result["task_id"] == TASK_ID
    assert caught.value.steps[0].result["status"] == "COMPLETED"
    assert len(stack.posts()) == 1


async def test_timeout_preserves_accepted_task_without_claiming_completion() -> None:
    stack = Stack(completion(("run_prediction_probe", "{}")))
    stack.task_status = "PENDING"
    settings = Settings(_env_file=None, agent_timeout_seconds=0.05)
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        with pytest.raises(AgentError) as caught:
            await OperationsAgent(settings, client).run(
                AgentRequest(message="Проверка", allow_actions=True)
            )
    assert caught.value.status_code == 504
    assert caught.value.steps[0].result["status"] == "PENDING"
    assert caught.value.steps[0].result["task_id"] == TASK_ID
    assert len(stack.posts()) == 1


async def test_total_budget_also_bounds_a_stalled_llm() -> None:
    async def stalled_provider(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(60)
        return completion(answer="Too late")

    async with httpx.AsyncClient(transport=httpx.MockTransport(stalled_provider)) as client:
        with pytest.raises(AgentError) as caught:
            await OperationsAgent(Settings(_env_file=None, agent_timeout_seconds=0.01), client).run(
                AgentRequest(message="Статус")
            )
    assert caught.value.status_code == 504
    assert caught.value.steps == []


async def test_unknown_post_outcome_is_not_retried() -> None:
    posts = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        posts += 1
        raise httpx.ReadTimeout("accepted but response lost", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        tools = PipelineTools(client, Settings(_env_file=None))
        result = await tools.prediction_probe()
        assert await tools.prediction_probe() == result
    assert result["error"] == "submission_outcome_unknown"
    assert posts == 1


async def test_round_limit_requests_final_answer_without_more_tools() -> None:
    stack = Stack(
        completion(("get_task_status", json.dumps({"task_id": TASK_ID}))),
        completion(answer="Готово."),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        result = await OperationsAgent(Settings(_env_file=None, agent_max_rounds=1), client).run(
            AgentRequest(message="Проверь задачу")
        )
    assert len(result.steps) == 1
    assert json.loads(stack.requests[-1].content)["tool_choice"] == "none"


@pytest.mark.parametrize(
    "body",
    [
        {"choices": []},
        {"choices": [{"message": {"content": ""}}]},
        {"choices": [{"message": {"content": "обрезано"}, "finish_reason": "length"}]},
    ],
)
async def test_invalid_or_truncated_llm_response_fails_explicitly(body: dict[str, Any]) -> None:
    stack = Stack(httpx.Response(200, json=body))
    async with httpx.AsyncClient(transport=httpx.MockTransport(stack.handle)) as client:
        with pytest.raises(AgentError) as caught:
            await OperationsAgent(Settings(_env_file=None), client).run(
                AgentRequest(message="Статус")
            )
    assert caught.value.status_code == 502


async def test_chat_endpoint_disabled_busy_validation_and_success() -> None:
    app = create_app()
    settings = Settings(_env_file=None, agent_enabled=False)
    fake = AsyncMock()
    fake.run.return_value = {"answer": "Проверено", "model": "test", "steps": []}
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_operations_agent] = lambda: fake
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (
            await client.post("/api/v1/agent/chat", json={"message": "Статус"})
        ).status_code == 503
        settings.agent_enabled = True
        assert (await client.post("/api/v1/agent/chat", json={"message": "   "})).status_code == 422
        async with app.state.agent_lock:
            response = await client.post("/api/v1/agent/chat", json={"message": "Статус"})
            assert response.status_code == 429
            assert response.headers["Retry-After"] == "5"
            assert (await client.get("/healthz")).status_code == 200
        response = await client.post("/api/v1/agent/chat", json={"message": "Статус"})
        assert response.status_code == 200
        assert response.json()["answer"] == "Проверено"
        fake.run.assert_awaited_once()
        fake.run.side_effect = AgentError(429, "Квота")
        response = await client.post("/api/v1/agent/chat", json={"message": "Статус"})
        assert response.status_code == 429
        assert response.json()["detail"] == {"message": "Квота", "steps": []}
