import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request

from mlops_labs.core.config import Settings, get_settings
from mlops_labs.services.agent import AgentError, AgentRequest, AgentResponse, OperationsAgent

router = APIRouter(prefix="/agent", tags=["agent"])


async def get_operations_agent(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[OperationsAgent]:
    async with httpx.AsyncClient() as client:
        yield OperationsAgent(settings, client)


@router.post("/chat", response_model=AgentResponse)
async def chat(
    payload: AgentRequest,
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    agent: Annotated[OperationsAgent, Depends(get_operations_agent)],
) -> AgentResponse:
    if not settings.agent_enabled:
        raise HTTPException(503, "Агент отключён. Установи AGENT_ENABLED=true.")
    lock: asyncio.Lock = request.app.state.agent_lock
    if lock.locked():
        raise HTTPException(429, "Агент занят. Повтори запрос позже.", headers={"Retry-After": "5"})
    async with lock:
        try:
            return await agent.run(payload)
        except AgentError as exc:
            raise HTTPException(
                exc.status_code,
                detail={"message": exc.message, "steps": [step.model_dump() for step in exc.steps]},
                headers={"Retry-After": "30"} if exc.status_code == 429 else None,
            ) from exc
