"""Runs claims through Jev concurrently and applies the routing policy."""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Any

from typesafe_sdk import AsyncTypeSafeClient, SystemOneResponse

from . import simulator
from .policy import Decision, decide, jev_state
from .questions import build_other_questions, build_questions
from .response import ClaimTriageResponse

PRICE_PER_MTOK = 0.042  # USD per million input tokens; output is free
MAX_IN_FLIGHT = 16      # well under the documented 1,200 requests/minute


@dataclass
class Result:
    claim: dict[str, Any]
    response: ClaimTriageResponse
    decision: Decision
    latency_ms: float
    subtype: SystemOneResponse | None = None  # second-level call, only for "other"


OPENROUTER_BASE_URL = "https://openrouter.ai/api"
OPENROUTER_MODEL = "~typesafe/jev-latest"


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def backend() -> str:
    """Which Jev endpoint to use: a direct TypeSafe key wins, then OpenRouter,
    otherwise the offline simulator."""
    if _env("TYPESAFE_API_KEY"):
        return "typesafe"
    if _env("OPENROUTER_API_KEY"):
        return "openrouter"
    return "offline"


def model_id() -> str:
    """The model id sent with each request (TYPESAFE_DEFAULT_MODEL overrides)."""
    default = OPENROUTER_MODEL if backend() == "openrouter" else "jev-latest"
    return _env("TYPESAFE_DEFAULT_MODEL") or default


def make_client() -> AsyncTypeSafeClient:
    match backend():
        case "typesafe":
            return AsyncTypeSafeClient(model=model_id())
        case "openrouter":
            # OpenRouter serves the TypeSafe API shape, so the same SDK works
            # with a different base URL, key and model id.
            return AsyncTypeSafeClient(
                api_key=_env("OPENROUTER_API_KEY"),
                base_url=OPENROUTER_BASE_URL,
                model=model_id(),
            )
        case _:
            return AsyncTypeSafeClient(
                api_key="sk-offline-simulator", model=model_id(), transport=simulator.transport()
            )


async def classify_other(client: AsyncTypeSafeClient, claim: dict[str, Any]) -> SystemOneResponse:
    return await client.system_one(jev_state(claim), build_other_questions())


async def triage_one(client: AsyncTypeSafeClient, claim: dict[str, Any]) -> Result:
    start = time.perf_counter()
    response = await client.system_one(
        jev_state(claim),
        build_questions(),
        response_model=ClaimTriageResponse,
    )
    subtype = None
    if response.claim_type.choice == "other":
        subtype = await classify_other(client, claim)
    latency_ms = (time.perf_counter() - start) * 1000
    other = subtype.choices["other_subtype"] if subtype else None
    return Result(claim, response, decide(claim, response, other=other), latency_ms, subtype)


async def triage_all(claims: list[dict[str, Any]]) -> list[Result]:
    gate = asyncio.Semaphore(MAX_IN_FLIGHT)
    async with make_client() as client:

        async def run(claim: dict[str, Any]) -> Result:
            async with gate:
                return await triage_one(client, claim)

        return await asyncio.gather(*(run(c) for c in claims))
