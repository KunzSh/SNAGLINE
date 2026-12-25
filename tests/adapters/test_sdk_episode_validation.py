"""Regression tests for explicit SDK wrappers (issue #1201)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from snagline.adapters import anthropic, openai


@pytest.fixture(params=[openai, anthropic])
def adapter(request: pytest.FixtureRequest) -> ModuleType:
    return request.param


def _client(
    adapter: ModuleType, create: Callable[..., Any]
) -> tuple[SimpleNamespace, SimpleNamespace]:
    resource = SimpleNamespace(create=create)
    if adapter is openai:
        return SimpleNamespace(chat=SimpleNamespace(completions=resource)), resource
    return SimpleNamespace(messages=resource), resource


def _wrapper(adapter: ModuleType) -> Callable[..., Any]:
    return getattr(adapter, f"wrap_{adapter.__name__.rsplit('.', 1)[1]}_client")


@pytest.mark.parametrize("episode_id", ["", "  ", "\t\n", None, 123, True])
def test_invalid_episode_id_rejected_before_client_mutation(
    adapter: ModuleType, episode_id: Any
) -> None:
    def create(**kwargs: Any) -> Any:
        pytest.fail("host SDK must not be called during setup")

    client, resource = _client(adapter, create)
    monitor = SimpleNamespace(ingest=lambda event: None)
    with pytest.raises(ValueError, match="episode_id"):
        _wrapper(adapter)(monitor, client, episode_id=episode_id)
    assert resource.create is create


def test_valid_episode_id_preserved(adapter: ModuleType) -> None:
    response = object()
    client, resource = _client(adapter, lambda **kwargs: response)
    events: list[Any] = []
    monitor = SimpleNamespace(ingest=events.append)
    assert _wrapper(adapter)(monitor, client, episode_id=" ep-1 ") is client
    assert resource.create(model="test-model") is response
    assert len(events) == 1
    assert events[0].episode_id == " ep-1 "


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("host_error", [False, True])
def test_event_construction_failure_does_not_escape_host_call(
    adapter: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    streaming: bool,
    host_error: bool,
) -> None:
    response = object()
    failure = RuntimeError("original SDK error")
    attempts: list[Any] = []
    events: list[Any] = []

    def broken_event(**kwargs: Any) -> Any:
        attempts.append(kwargs)
        raise ValueError("event construction failed")

    monkeypatch.setattr(adapter, "StepEvent", broken_event)

    def sync_stream() -> Any:
        yield response
        if host_error:
            raise failure

    async def async_stream() -> Any:
        yield response
        if host_error:
            raise failure

    def sync_create(**kwargs: Any) -> Any:
        if streaming:
            return sync_stream()
        if host_error:
            raise failure
        return response

    async def async_create(**kwargs: Any) -> Any:
        if streaming:
            return async_stream()
        if host_error:
            raise failure
        return response

    client, resource = _client(adapter, async_create if asynchronous else sync_create)
    _wrapper(adapter)(SimpleNamespace(ingest=events.append), client, episode_id="ep")

    async def run_async() -> None:
        result = await resource.create(model="model", stream=streaming)
        if streaming:
            assert await anext(result) is response
            if host_error:
                await anext(result)
            else:
                with pytest.raises(StopAsyncIteration):
                    await anext(result)
                await result.aclose()
        else:
            assert result is response

    def run_sync() -> None:
        result = resource.create(model="model", stream=streaming)
        if streaming:
            assert next(result) is response
            if host_error:
                next(result)
            else:
                with pytest.raises(StopIteration):
                    next(result)
                result.close()
        else:
            assert result is response

    def run() -> None:
        if asynchronous:
            asyncio.run(run_async())
        else:
            run_sync()

    if host_error:
        with pytest.raises(RuntimeError) as exc:
            run()
        assert exc.value is failure
    else:
        run()

    assert len(attempts) == 1
    assert attempts[0]["error"] is host_error
    assert events == []
