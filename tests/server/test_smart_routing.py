"""Tests for the server-side intelligent model routing module.

Covers model inference, the RoutingClient protocol, the default
LLMRoutingClient (which calls a remote ``routes:select`` endpoint), and
the public ``route_turn`` entry point.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from omnigent.server.smart_routing import (
    LLMRoutingClient,
    RoutingResult,
    fetch_runner_models,
    infer_models,
    route_turn,
)

# ── Stubs ───────────────────────────────────────────────────────────


@contextlib.contextmanager
def _mock_endpoint(
    handler: Callable[[httpx.Request], httpx.Response],
) -> Iterator[None]:
    """Patch ``httpx.AsyncClient`` so the routing client hits *handler*.

    The client constructs its own ``httpx.AsyncClient`` internally, so we
    swap in a factory that injects a ``MockTransport``.
    """
    real = httpx.AsyncClient

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    with patch("httpx.AsyncClient", _factory):
        yield


def _select_response(model: str | None, harness: str | None, rationale: str = "") -> str:
    """Build a ``SelectRouteResponse`` JSON body (camelCase, as a gateway emits)."""
    option: dict[str, str] = {}
    if model is not None:
        option["model"] = model
    if harness is not None:
        option["harness"] = harness
    return json.dumps({"routeSelection": [{"routeOption": option}], "rationale": rationale})


class _FakeRoutingClient:
    """Stub RoutingClient for route_turn integration tests."""

    def __init__(self, result: RoutingResult | None) -> None:
        self._result = result
        self.seen_available: dict[str, list[str]] | None = None

    async def route(
        self, message: str, available_models: dict[str, list[str]]
    ) -> RoutingResult | None:
        del message
        self.seen_available = available_models
        return self._result


# ── infer_models ────────────────────────────────────────────────────


def test_infer_models_claude_sdk() -> None:
    """claude-sdk returns the claude model list."""
    models = infer_models("claude-sdk")
    assert models is not None
    assert any("haiku" in m for m in models)
    assert any("opus" in m for m in models)
    # Ordered cheapest → most powerful
    haiku_idx = next(i for i, m in enumerate(models) if "haiku" in m)
    opus_idx = next(i for i, m in enumerate(models) if "opus" in m)
    assert haiku_idx < opus_idx


def test_infer_models_native_harnesses() -> None:
    assert infer_models("claude-native") is not None
    assert infer_models("codex-native") is not None


def test_infer_models_codex() -> None:
    models = infer_models("codex")
    assert models is not None
    assert any("gpt" in m for m in models)


def test_infer_models_openai_agents() -> None:
    assert infer_models("openai-agents") is not None


def test_infer_models_pi() -> None:
    """pi is multi-model — both Claude and GPT."""
    models = infer_models("pi")
    assert models is not None
    assert any("haiku" in m for m in models)
    assert any("gpt" in m for m in models)


def test_infer_models_unknown_harness() -> None:
    assert infer_models("cursor") is None
    assert infer_models("antigravity") is None
    assert infer_models(None) is None


# ── LLMRoutingClient (remote routes:select endpoint) ───────────────


@pytest.mark.asyncio
async def test_llm_routing_client_returns_result() -> None:
    """Happy path: the endpoint's selected model + harness flow through."""
    captured: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            text=_select_response("databricks-claude-opus-4-8", "claude-sdk", "hard refactor"),
        )

    models = infer_models("claude-sdk")
    assert models is not None
    client = LLMRoutingClient(
        "https://host/ai-gateway/routing/v1", token="tok123", router="task_v0"
    )
    with _mock_endpoint(_handler):
        result = await client.route("refactor auth", {"claude-sdk": models})

    assert result is not None
    assert result.model == "databricks-claude-opus-4-8"
    assert result.rationale == "hard refactor"
    assert result.harness == "claude-sdk"
    # Endpoint shape: base + routes:select, bearer token, router (not router_name),
    # and each option carries both model AND harness.
    assert captured["url"] == "https://host/ai-gateway/routing/v1/routes:select"
    assert captured["auth"] == "Bearer tok123"
    assert captured["body"]["route_selector"] == {"router": "task_v0"}
    assert captured["body"]["route_options"][0] == {
        "model": models[0],
        "harness": "claude-sdk",
    }
    assert captured["body"]["task"]["prompt"] == "refactor auth"


@pytest.mark.asyncio
async def test_llm_routing_client_harness_mismatch_re_resolves() -> None:
    """If the endpoint picks a harness that doesn't own the model, fall back."""
    claude_models = infer_models("claude-sdk")
    assert claude_models is not None

    def _handler(request: httpx.Request) -> httpx.Response:
        # codex doesn't have claude models
        return httpx.Response(
            200, text=_select_response("databricks-claude-opus-4-8", "codex", "deep")
        )

    client = LLMRoutingClient("http://h/v1")
    with _mock_endpoint(_handler):
        result = await client.route(
            "hard task", {"claude-sdk": claude_models, "codex": ["databricks-gpt-5-4"]}
        )
    assert result is not None
    assert result.model == "databricks-claude-opus-4-8"
    # harness re-resolved to the one that owns the model
    assert result.harness == "claude-sdk"


@pytest.mark.asyncio
async def test_llm_routing_client_omitted_harness_re_resolves() -> None:
    """When the endpoint omits harness, resolve it from the model owner."""
    models = infer_models("claude-sdk")
    assert models is not None

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text=_select_response("databricks-claude-haiku-4-5", None, "simple")
        )

    client = LLMRoutingClient("http://h/v1")
    with _mock_endpoint(_handler):
        result = await client.route("hello", {"claude-sdk": models})
    assert result is not None
    assert result.model == "databricks-claude-haiku-4-5"
    assert result.harness == "claude-sdk"


@pytest.mark.asyncio
async def test_llm_routing_client_clamps_unknown_model() -> None:
    """A model the endpoint returns that we did not offer is clamped to cheapest."""
    models = infer_models("claude-sdk")
    assert models is not None

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=_select_response("hallucinated-model", "claude-sdk"))

    client = LLMRoutingClient("http://h/v1")
    with _mock_endpoint(_handler):
        result = await client.route("hard task", {"claude-sdk": models})
    assert result is not None
    assert result.model == models[0]  # clamped to cheapest


@pytest.mark.asyncio
async def test_llm_routing_client_rejects_empty_selection() -> None:
    """An empty route_selection yields no verdict."""
    models = infer_models("claude-sdk")
    assert models is not None

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=json.dumps({"routeSelection": []}))

    client = LLMRoutingClient("http://h/v1")
    with _mock_endpoint(_handler):
        result = await client.route("hello", {"claude-sdk": models})
    assert result is None


@pytest.mark.asyncio
async def test_llm_routing_client_returns_none_on_http_error() -> None:
    """Fail open on a non-2xx response."""
    models = infer_models("claude-sdk")
    assert models is not None

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    client = LLMRoutingClient("http://h/v1")
    with _mock_endpoint(_handler):
        result = await client.route("hello", {"claude-sdk": models})
    assert result is None


@pytest.mark.asyncio
async def test_llm_routing_client_omits_auth_without_token() -> None:
    """No Authorization header when no token is configured."""
    captured: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, text=_select_response("databricks-claude-haiku-4-5", None))

    models = infer_models("claude-sdk")
    assert models is not None
    client = LLMRoutingClient("http://h/v1")
    with _mock_endpoint(_handler):
        await client.route("hello", {"claude-sdk": models})
    assert captured["auth"] is None


# ── fetch_runner_models ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_fetch_runner_models_parses_catalog() -> None:
    catalog_payload = {
        "workers": {
            "self": {
                "source": "catalog",
                "verified": True,
                "models": [
                    {"id": "databricks-claude-haiku-4-5", "family": "claude"},
                    {"id": "databricks-claude-opus-4-8", "family": "claude"},
                ],
                "note": "",
            },
            "claude_code": {
                "source": "catalog",
                "verified": True,
                "models": [
                    {"id": "databricks-claude-haiku-4-5", "family": "claude"},
                    {"id": "databricks-claude-sonnet-4-6", "family": "claude"},
                ],
                "note": "",
            },
        }
    }
    mock_response = MagicMock()
    mock_response.json.return_value = catalog_payload
    mock_response.raise_for_status = MagicMock()

    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    result = await fetch_runner_models("conv_123", mock_client)
    assert result is not None
    assert "databricks-claude-haiku-4-5" in result["self"]
    assert "databricks-claude-opus-4-8" in result["self"]
    assert "databricks-claude-sonnet-4-6" in result["claude_code"]


@pytest.mark.asyncio
async def test_fetch_runner_models_returns_none_on_http_error() -> None:
    import httpx

    mock_client = MagicMock()
    mock_client.get = AsyncMock(side_effect=httpx.HTTPError("connection refused"))

    result = await fetch_runner_models("conv_123", mock_client)
    assert result is None


@pytest.mark.asyncio
async def test_fetch_runner_models_returns_none_on_empty_workers() -> None:
    mock_response = MagicMock()
    mock_response.json.return_value = {"workers": {}}
    mock_response.raise_for_status = MagicMock()

    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    result = await fetch_runner_models("conv_123", mock_client)
    assert result is None


# ── route_turn (integration) ───────────────────────────────────────


@dataclass
class _FakeCaps:
    routing_client: Any = None  # type: ignore[explicit-any]


@pytest.mark.asyncio
async def test_route_turn_uses_caps_routing_client() -> None:
    expected = RoutingResult(
        model="databricks-claude-haiku-4-5",
        rationale="trivial",
        harness="claude-sdk",
    )
    caps = _FakeCaps(routing_client=_FakeRoutingClient(expected))
    with patch(
        "omnigent.runtime._globals._caps",
        new=caps,
    ):
        model, v = await route_turn("claude-sdk", "hello")
    assert model == "databricks-claude-haiku-4-5"
    assert v is not None
    # The verdict now surfaces the routed harness alongside the model.
    assert v["harness"] == "claude-sdk"
    assert v["model"] == "databricks-claude-haiku-4-5"


@pytest.mark.asyncio
async def test_route_turn_returns_none_when_no_client() -> None:
    caps = _FakeCaps(routing_client=None)
    with patch(
        "omnigent.runtime._globals._caps",
        new=caps,
    ):
        model, _v = await route_turn("claude-sdk", "hello")
    assert model is None


@pytest.mark.asyncio
async def test_route_turn_unknown_harness() -> None:
    model, _v = await route_turn("cursor", "hello")
    assert model is None
    assert _v is None


@pytest.mark.asyncio
async def test_route_turn_uses_runner_catalog_when_available() -> None:
    """route_turn uses live runner catalog instead of static table when provided."""
    expected = RoutingResult(
        model="databricks-claude-opus-4-8",
        rationale="complex task",
        harness="claude-sdk",
    )

    mock_response = MagicMock()
    mock_response.json.return_value = {
        "workers": {
            "self": {
                "source": "catalog",
                "verified": True,
                "models": [
                    {"id": "databricks-claude-haiku-4-5"},
                    {"id": "databricks-claude-opus-4-8"},
                ],
                "note": "",
            }
        }
    }
    mock_response.raise_for_status = MagicMock()
    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    routing_client = _FakeRoutingClient(expected)
    caps = _FakeCaps(routing_client=routing_client)
    with patch("omnigent.runtime._globals._caps", new=caps):
        model, _v = await route_turn(
            "claude-sdk",
            "complex task",
            session_id="conv_123",
            runner_client=mock_client,
        )
    assert model == "databricks-claude-opus-4-8"
    # The live "self" catalog entry is keyed by the session's harness so the
    # routing endpoint receives a meaningful harness with each model.
    assert routing_client.seen_available == {
        "claude-sdk": ["databricks-claude-haiku-4-5", "databricks-claude-opus-4-8"]
    }
    # Runner endpoint was called
    mock_client.get.assert_called_once()
    call_url = mock_client.get.call_args[0][0]
    assert "conv_123" in call_url and "models" in call_url


@pytest.mark.asyncio
async def test_route_turn_falls_back_to_static_when_runner_unavailable() -> None:
    """Falls back to infer_models when runner catalog fetch fails."""
    import httpx

    mock_client = MagicMock()
    mock_client.get = AsyncMock(side_effect=httpx.HTTPError("runner down"))

    expected = RoutingResult(
        model="databricks-claude-haiku-4-5",
        rationale="simple",
        harness="claude-sdk",
    )
    caps = _FakeCaps(routing_client=_FakeRoutingClient(expected))
    with patch("omnigent.runtime._globals._caps", new=caps):
        model, _v = await route_turn(
            "claude-sdk",
            "hello",
            session_id="conv_123",
            runner_client=mock_client,
        )
    # Still routes — fell back to static infer_models
    assert model == "databricks-claude-haiku-4-5"
