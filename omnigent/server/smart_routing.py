"""Server-side intelligent model routing.

Infers available models from the session's harness type and delegates
the routing decision to the :class:`RoutingClient` on
:attr:`RuntimeCaps.routing_client`.  The default implementation
(:class:`LLMRoutingClient`) forwards the task and candidate
model/harness pairs to a remote ``routes:select`` endpoint and applies
the route it returns.  Managed deployments can swap in a different
implementation via ``RuntimeCaps``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import httpx  # used in type annotations only; runtime import is lazy in fetch_runner_models

_logger = logging.getLogger(__name__)

# ── Model lists per harness family ──────────────────────────────────────────
#
# Ordered cheapest → most powerful within each family.

MODEL_LISTS: dict[str, list[str]] = {
    "claude": [
        "databricks-claude-haiku-4-5",
        "databricks-claude-sonnet-4-6",
        "databricks-claude-opus-4-8",
    ],
    "gpt": [
        "databricks-gpt-5-4-nano",
        "databricks-gpt-5-4-mini",
        "databricks-gpt-5-4",
        "databricks-gpt-5-5",
    ],
    # pi is multi-model: Claude and GPT both available.
    "pi": [
        "databricks-gpt-5-4-nano",
        "databricks-claude-haiku-4-5",
        "databricks-gpt-5-4-mini",
        "databricks-claude-sonnet-4-6",
        "databricks-gpt-5-4",
        "databricks-claude-opus-4-8",
        "databricks-gpt-5-5",
    ],
}

_HARNESS_FAMILY: dict[str, str] = {
    "claude-sdk": "claude",
    "claude_sdk": "claude",
    "claude-native": "claude",
    "pi": "pi",
    "codex": "gpt",
    "codex-native": "gpt",
    "openai-agents": "gpt",
    "openai-agents-sdk": "gpt",
    "agents_sdk": "gpt",
}


def infer_models(harness: str | None) -> list[str] | None:
    """Return available models for *harness*, or ``None`` if unroutable."""
    if harness is None:
        return None
    family = _HARNESS_FAMILY.get(harness)
    if family is None:
        return None
    return MODEL_LISTS.get(family)


# ── RoutingClient protocol ──────────────────────────────────────────────────


@dataclass(frozen=True)
class RoutingResult:
    """The routing client's recommendation.

    :param model: Model id to use, e.g. ``"databricks-claude-opus-4-8"``.
    :param rationale: One-sentence explanation from the router.
    :param harness: The harness the router selected, e.g. ``"claude-sdk"``.
        ``None`` when the routing client does not distinguish harnesses (e.g.
        single-harness calls or custom implementations that omit it).
    """

    model: str
    rationale: str
    harness: str | None = None


class RoutingClient(Protocol):
    """Protocol for pluggable model routing implementations."""

    async def route(
        self,
        message: str,
        available_models: dict[str, list[str]],
    ) -> RoutingResult | None:
        """Pick the best model for a session's initial message.

        :param message: The user's first message text.
        :param available_models: Mapping of harness → model ids, each list
            ordered cheapest → most powerful.  A single-harness call passes
            a one-entry dict; multi-agent fan-out passes one entry per
            harness.  Implementations that only need the flat model list can
            call :func:`_flatten_models` to get a deduped ordered sequence.
        :returns: A :class:`RoutingResult`, or ``None`` to skip routing.
        """
        ...


# ── Helpers ────────────────────────────────────────────────────────────────


async def fetch_runner_models(
    session_id: str,
    runner_client: httpx.AsyncClient,
) -> dict[str, list[str]] | None:
    """Fetch live model availability from the runner's ``/v1/sessions/{id}/models`` endpoint.

    Converts the ``sys_list_models``-shaped catalog into the harness →
    model-id-list format expected by :class:`RoutingClient`.  Falls back
    to ``None`` on any HTTP/parse failure so callers can use the static
    :func:`infer_models` table instead.

    :param session_id: Session/conversation identifier.
    :param runner_client: Async HTTP client pointed at the runner.
    :returns: ``{harness: [model_id, ...]}`` ordered cheapest → most
        powerful, or ``None`` when the endpoint is unavailable or the
        response cannot be parsed.
    """
    import httpx as _httpx

    try:
        resp = await runner_client.get(f"/v1/sessions/{session_id}/models", timeout=5.0)
        resp.raise_for_status()
        payload = resp.json()
    except (_httpx.HTTPError, ValueError, KeyError):
        _logger.debug(
            "fetch_runner_models: runner request failed for session=%s", session_id, exc_info=True
        )
        return None

    workers: dict[str, Any] = payload.get("workers", {})
    if not workers:
        return None

    result: dict[str, list[str]] = {}
    for worker_name, row in workers.items():
        if not isinstance(row, dict):
            continue
        models_raw = row.get("models", [])
        if not isinstance(models_raw, list):
            continue
        ids = [m["id"] for m in models_raw if isinstance(m, dict) and isinstance(m.get("id"), str)]
        if ids:
            result[worker_name] = ids
    return result or None


def _flatten_models(available_models: dict[str, list[str]]) -> list[str]:
    """Return a deduped, ordered flat model list from a harness → models map.

    Iterates harness entries in insertion order; within each harness the
    model list is already cheapest → most powerful.  Duplicates (a model
    supported by multiple harnesses) are dropped on second occurrence so
    the first-harness ordering is preserved.
    """
    seen: set[str] = set()
    result: list[str] = []
    for models in available_models.values():
        for m in models:
            if m not in seen:
                seen.add(m)
                result.append(m)
    return result


# ── Default remote-endpoint implementation ─────────────────────────────────

# Route name appended to the caller-configured base endpoint. The base is
# everything up to and including ``/v1`` (OpenAI-style), so we only add the
# resource verb here.
_SELECT_ROUTE = "routes:select"


class LLMRoutingClient:
    """Routing client that delegates the decision to a remote ``routes:select`` endpoint.

    The endpoint speaks the ``omnigent.api.routing.v1`` contract: it is
    given the candidate ``(model, harness)`` pairs and the task prompt, and
    returns the selected route. Failures fail open (``route()`` returns
    ``None``) so a routing outage never blocks a turn.

    :param endpoint: Base routing URL up to ``/v1`` (e.g.
        ``https://host/ai-gateway/routing/v1``); ``routes:select`` is
        appended.
    :param token: Bearer token for the ``Authorization`` header, or
        ``None`` for an unauthenticated endpoint.
    :param router: Name of the routing strategy to request, e.g.
        ``"task_v0"``.
    :param timeout: Per-request timeout in seconds.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        token: str | None = None,
        router: str = "task_v0",
        timeout: float = 10.0,
    ) -> None:
        self._url = f"{endpoint.rstrip('/')}/{_SELECT_ROUTE}"
        self._token = token
        self._router = router
        self._timeout = timeout

    async def route(
        self,
        message: str,
        available_models: dict[str, list[str]],
    ) -> RoutingResult | None:
        import httpx

        flat = _flatten_models(available_models)
        # Build the request body directly (not via the proto): the endpoint
        # expects ``route_selector.router`` (the proto's field is
        # ``router_name``; the gateway maps it).
        body = {
            "route_options": [
                {"model": m, "harness": h}
                for h, models in available_models.items()
                for m in models
            ],
            "task": {"prompt": message[:4000]},
            "route_selector": {"router": self._router},
        }
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        _logger.info("LLMRoutingClient: available_models=%s", dict(available_models))
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(self._url, json=body, headers=headers)
                resp.raise_for_status()
            selection = _parse_select_response(resp.text)
        except Exception:  # noqa: BLE001  # fail-open
            _logger.warning("LLMRoutingClient: routes:select call failed", exc_info=True)
            return None

        if selection is None:
            return None
        model, harness, rationale = selection
        if not model:
            return None

        # Clamp a model the endpoint returned that we did not offer to the
        # cheapest available candidate.
        if flat and model not in flat:
            _logger.info("LLMRoutingClient: clamping unknown model %r to %s", model, flat[0])
            model = flat[0]
        elif not flat:
            return None

        # Resolve the harness: trust the endpoint's pick only when it both is
        # a known harness key AND owns the (possibly clamped) model. Otherwise
        # fall back to the first harness that owns the model.
        if (
            not harness
            or harness not in available_models
            or model not in available_models[harness]
        ):
            harness = next(
                (h for h, models in available_models.items() if model in models),
                None,
            )

        return RoutingResult(model=model, rationale=rationale, harness=harness)


def _parse_select_response(text: str) -> tuple[str | None, str | None, str] | None:
    """Parse a ``SelectRouteResponse`` JSON body into ``(model, harness, rationale)``.

    Uses the generated proto binding with ``ignore_unknown_fields`` for
    forward-compat. Returns ``None`` when the response carries no route
    selection.
    """
    from google.protobuf import json_format

    from omnigent.api.routing.v1.routing_pb2 import SelectRouteResponse

    resp = json_format.Parse(text, SelectRouteResponse(), ignore_unknown_fields=True)
    if not resp.route_selection:
        return None
    option = resp.route_selection[0].route_option
    return option.model or None, option.harness or None, resp.rationale or ""


# ── Public API ──────────────────────────────────────────────────────────────


async def route_turn(
    harness: str | None,
    user_message: str,
    *,
    session_id: str | None = None,
    runner_client: httpx.AsyncClient | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Pick the best model for a turn via :attr:`RuntimeCaps.routing_client`.

    When *session_id* and *runner_client* are provided, fetches live model
    availability from the runner's ``/v1/sessions/{id}/models`` endpoint.
    Falls back to the static :func:`infer_models` lookup table if the runner
    is unreachable or returns no data.
    """
    try:
        from omnigent.runtime._globals import _caps
    except ImportError:
        return None, None

    if _caps is None or _caps.routing_client is None:
        return None, None

    # Prefer live runner catalog — but only the "self" worker entry.
    # The catalog includes sub-agent workers (claude_code, pi, codex…);
    # for brain-turn routing we only want the models this session's own
    # harness can run, not the sub-agents' model lists.  Key the entry by
    # the session's harness (falling back to "self") so the routing
    # endpoint receives a meaningful harness alongside each model.
    available: dict[str, list[str]] | None = None
    if session_id and runner_client is not None:
        catalog = await fetch_runner_models(session_id, runner_client)
        if catalog and "self" in catalog:
            available = {harness or "self": catalog["self"]}
    if not available:
        models = infer_models(harness)
        if models is None:
            return None, None
        available = {harness or "": models}

    result = await _caps.routing_client.route(user_message, available)
    if result is None:
        return None, None

    _logger.info(
        "smart_routing: model=%s harness=%s rationale=%s",
        result.model,
        result.harness,
        result.rationale,
    )
    return result.model, {
        "model": result.model,
        "harness": result.harness,
        "rationale": result.rationale,
    }
