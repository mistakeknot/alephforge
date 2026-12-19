"""Tests for the Metal worker subprocess."""

from __future__ import annotations

import queue
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock

import httpx
import pytest

from server.cascade import CascadeConfig
from server.main import create_app
from server.metal_worker import (
    MetalWorker,
    WorkerCommand,
    WorkerRequest,
    WorkerResponse,
    _worker_loop,
)


def _has_mlx() -> bool:
    """Return True if mlx is importable (Apple Silicon with MLX installed)."""
    try:
        import mlx.core  # noqa: F401

        return True
    except (ImportError, ModuleNotFoundError):
        return False


requires_mlx = pytest.mark.skipif(
    not _has_mlx(),
    reason="mlx not available — requires Apple Silicon with MLX installed",
)


@requires_mlx
def test_metal_worker_starts_and_responds_to_health() -> None:
    """Start the worker, call health(), verify response, and shut down."""
    worker = MetalWorker()
    worker.start()

    try:
        assert worker.is_alive()

        resp = worker.health(timeout=10.0)
        assert resp.status == "ready"
        assert resp.data["memory_limit_bytes"] > 0
        assert resp.data["pid"] != 0
    finally:
        worker.shutdown()

    assert not worker.is_alive()


def test_metal_worker_rejects_when_not_started() -> None:
    """Calling health() before start() must raise RuntimeError."""
    worker = MetalWorker()

    with pytest.raises(RuntimeError, match="not running"):
        worker.health()


# ---------------------------------------------------------------------------
# Chat template / enable_thinking tests (runnable without Apple Silicon MLX)
# ---------------------------------------------------------------------------


class _ThinkingAwareTokenizer:
    """Tokenizer whose apply_chat_template accepts enable_thinking."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[dict], dict]] = []

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **extra,
    ) -> str:
        recorded: dict = {
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
            **extra,
        }
        self.calls.append((messages, recorded))
        # Mimic Qwen3.6 tokenizer default (thinking ON unless enable_thinking=False).
        thinking = extra.get("enable_thinking", True)
        return (
            f"<templated thinking={thinking} "
            f"gen_prompt={add_generation_prompt}>"
        )


class _LegacyTokenizer:
    """Tokenizer whose apply_chat_template rejects enable_thinking with TypeError."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[dict], dict]] = []

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        self.calls.append(
            (
                messages,
                {
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                },
            )
        )
        return f"<legacy gen_prompt={add_generation_prompt}>"


def _run_worker_loop_with_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
    tokenizer: object,
    requests: list[WorkerRequest],
) -> tuple[list[WorkerResponse], list[str], list[str]]:
    """Run _worker_loop in-process with a stubbed mlx module and InferenceEngine."""
    fake_mlx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")
    fake_core.set_memory_limit = lambda limit, relaxed=False: None
    fake_core.get_active_memory = lambda: 0
    fake_core.get_peak_memory = lambda: 0
    fake_core.exp = lambda x: x
    fake_core.max = lambda x: 0.9
    fake_mlx.core = fake_core
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)

    probe_prompts: list[str] = []
    generate_prompts: list[str] = []

    class _FakeEngine:
        def __init__(self, experiment_configs=None) -> None:
            self._models: dict[str, tuple] = {}
            self.last_metrics = None
            self.hook_stats: dict = {}

        def _ensure_loaded(self, model_name: str) -> None:
            self._models[model_name] = (object(), tokenizer)

        def _raw_stream_generate(
            self,
            *,
            model_name: str,
            prompt: str,
            max_tokens: int,
            temperature: float,
        ):
            probe_prompts.append(prompt)
            yield SimpleNamespace(logprobs=[0.9], text="hi")

        def generate(
            self,
            *,
            prompt: str,
            model_name: str,
            max_tokens: int,
            temperature: float,
            kv_bits=None,
            kv_group_size: int = 64,
            max_kv_size=None,
        ):
            generate_prompts.append(prompt)
            yield "ok"

    import server.inference as inference_mod

    monkeypatch.setattr(inference_mod, "InferenceEngine", _FakeEngine)

    req_q: queue.Queue[WorkerRequest] = queue.Queue()
    resp_q: queue.Queue[WorkerResponse] = queue.Queue()
    for req in requests:
        req_q.put(req)
    req_q.put(WorkerRequest(command=WorkerCommand.SHUTDOWN, request_id="shutdown"))

    _worker_loop(req_q, resp_q, memory_limit_bytes=1024)

    responses: list[WorkerResponse] = []
    while not resp_q.empty():
        responses.append(resp_q.get_nowait())
    return responses, probe_prompts, generate_prompts


def test_apply_chat_template_helper_passes_enable_thinking_false_and_preserves_kwargs() -> None:
    """Shared helper passes enable_thinking=False by default and preserves kwargs."""
    from server.metal_worker import _apply_chat_template

    tok = _ThinkingAwareTokenizer()
    msgs = [{"role": "user", "content": "ping"}]
    rendered = _apply_chat_template(tok, msgs, tools=[{"name": "noop"}])

    assert rendered == "<templated thinking=False gen_prompt=True>"
    assert len(tok.calls) == 1
    _, kwargs = tok.calls[0]
    assert kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
        "tools": [{"name": "noop"}],
    }


def test_apply_chat_template_helper_falls_back_only_on_unsupported_enable_thinking_typeerror() -> None:
    """Helper drops enable_thinking on signature TypeError, but never swallows other errors."""
    from server.metal_worker import _apply_chat_template

    legacy = _LegacyTokenizer()
    msgs = [{"role": "user", "content": "ping"}]
    rendered = _apply_chat_template(legacy, msgs)

    assert rendered == "<legacy gen_prompt=True>"
    assert len(legacy.calls) == 1
    assert legacy.calls[0][1] == {
        "tokenize": False,
        "add_generation_prompt": True,
    }

    class _ValueErrorTokenizer:
        def __init__(self) -> None:
            self.count = 0

        def apply_chat_template(self, messages, **kwargs):
            self.count += 1
            raise ValueError("missing chat_template")

    ve_tok = _ValueErrorTokenizer()
    with pytest.raises(ValueError, match="missing chat_template"):
        _apply_chat_template(ve_tok, msgs)
    assert ve_tok.count == 1

    class _BodyTypeErrorTokenizer:
        def __init__(self) -> None:
            self.count = 0

        def apply_chat_template(self, messages, **kwargs):
            self.count += 1
            raise TypeError("messages must be iterable")

    te_tok = _BodyTypeErrorTokenizer()
    with pytest.raises(TypeError, match="messages must be iterable"):
        _apply_chat_template(te_tok, msgs)
    assert te_tok.count == 1


def test_worker_probe_and_generate_default_to_enable_thinking_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both PROBE and GENERATE worker paths pass enable_thinking=False by default."""
    tok = _ThinkingAwareTokenizer()
    msgs = [{"role": "user", "content": "write hello world"}]
    responses, probe_prompts, generate_prompts = _run_worker_loop_with_tokenizer(
        monkeypatch,
        tok,
        [
            WorkerRequest(
                command=WorkerCommand.PROBE,
                request_id="probe-1",
                payload={"model_name": "qwen3.6", "messages": msgs},
            ),
            WorkerRequest(
                command=WorkerCommand.GENERATE,
                request_id="gen-1",
                payload={"model_name": "qwen3.6", "messages": msgs},
            ),
        ],
    )

    assert [r.status for r in responses] == ["ok", "token", "done", "ok"]
    assert probe_prompts == ["<templated thinking=False gen_prompt=True>"]
    assert generate_prompts == ["<templated thinking=False gen_prompt=True>"]
    assert len(tok.calls) == 2
    for _, kwargs in tok.calls:
        assert kwargs["enable_thinking"] is False
        assert kwargs["tokenize"] is False
        assert kwargs["add_generation_prompt"] is True


def test_worker_probe_and_generate_fallback_for_legacy_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both PROBE and GENERATE fall back cleanly when tokenizer rejects enable_thinking."""
    tok = _LegacyTokenizer()
    msgs = [{"role": "user", "content": "write hello world"}]
    responses, probe_prompts, generate_prompts = _run_worker_loop_with_tokenizer(
        monkeypatch,
        tok,
        [
            WorkerRequest(
                command=WorkerCommand.PROBE,
                request_id="probe-legacy",
                payload={"model_name": "llama3", "messages": msgs},
            ),
            WorkerRequest(
                command=WorkerCommand.GENERATE,
                request_id="gen-legacy",
                payload={"model_name": "llama3", "messages": msgs},
            ),
        ],
    )

    assert [r.status for r in responses] == ["ok", "token", "done", "ok"]
    assert probe_prompts == ["<legacy gen_prompt=True>"]
    assert generate_prompts == ["<legacy gen_prompt=True>"]
    assert len(tok.calls) == 2
    for _, kwargs in tok.calls:
        assert kwargs == {"tokenize": False, "add_generation_prompt": True}


def test_worker_probe_and_generate_allow_explicit_enable_thinking_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit enable_thinking=True in worker payload overrides the safe False default."""
    tok = _ThinkingAwareTokenizer()
    msgs = [{"role": "user", "content": "reason carefully"}]
    responses, probe_prompts, generate_prompts = _run_worker_loop_with_tokenizer(
        monkeypatch,
        tok,
        [
            WorkerRequest(
                command=WorkerCommand.PROBE,
                request_id="probe-think",
                payload={
                    "model_name": "qwen3.6",
                    "messages": msgs,
                    "enable_thinking": True,
                },
            ),
            WorkerRequest(
                command=WorkerCommand.GENERATE,
                request_id="gen-think",
                payload={
                    "model_name": "qwen3.6",
                    "messages": msgs,
                    "enable_thinking": True,
                },
            ),
        ],
    )

    assert [r.status for r in responses] == ["ok", "token", "done", "ok"]
    assert probe_prompts == ["<templated thinking=True gen_prompt=True>"]
    assert generate_prompts == ["<templated thinking=True gen_prompt=True>"]
    assert len(tok.calls) == 2
    for _, kwargs in tok.calls:
        assert kwargs["enable_thinking"] is True


def test_metal_worker_handle_payload_includes_enable_thinking() -> None:
    """MetalWorker.probe() and generate() carry enable_thinking (default False) in payload."""
    worker = MetalWorker(enable_watchdog=False)
    sent: list[WorkerRequest] = []
    worker._send = sent.append  # type: ignore[method-assign]

    worker._recv = lambda timeout=10.0: WorkerResponse(  # type: ignore[method-assign]
        request_id="p", status="ok", data={"avg_confidence": 0.9}
    )
    worker.probe("qwen3.6", messages=[{"role": "user", "content": "hi"}])
    worker.probe(
        "qwen3.6",
        messages=[{"role": "user", "content": "hi"}],
        enable_thinking=True,
    )
    assert sent[0].payload["enable_thinking"] is False
    assert sent[1].payload["enable_thinking"] is True

    gen_resps = iter(
        [
            WorkerResponse(request_id="g1", status="done", data={}),
            WorkerResponse(request_id="g2", status="done", data={}),
        ]
    )
    worker._recv = lambda timeout=60.0: next(gen_resps)  # type: ignore[method-assign]
    list(worker.generate("qwen3.6", messages=[{"role": "user", "content": "hi"}]))
    list(
        worker.generate(
            "qwen3.6",
            messages=[{"role": "user", "content": "hi"}],
            enable_thinking=True,
        )
    )
    assert sent[2].payload["enable_thinking"] is False
    assert sent[3].payload["enable_thinking"] is True


@pytest.mark.asyncio
async def test_chat_completions_forwards_enable_thinking_default_false_and_override() -> None:
    """HTTP /v1/chat/completions defaults enable_thinking=False and honors explicit override."""
    app = create_app(
        dry_run=True,
        model_tiers=["qwen3.6"],
        cascade_config=CascadeConfig(enabled=True, accept_threshold=0.5),
        thermal_reject_level="sleeping",
    )
    app.state.dry_run = False

    mock_worker = MagicMock()
    type(mock_worker).is_degraded = PropertyMock(return_value=False)
    type(mock_worker).is_restarting = PropertyMock(return_value=False)
    mock_worker.is_alive.return_value = True
    type(mock_worker).last_generation_metrics = PropertyMock(return_value={})
    mock_worker.probe.return_value = WorkerResponse(
        request_id="p1",
        status="ok",
        data={"avg_confidence": 0.95, "tokens": ["hi"], "probe_time_s": 0.01},
    )
    mock_worker.generate.side_effect = lambda **kwargs: iter([" there"])
    app.state.worker = mock_worker

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp_default = await c.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3.6",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert resp_default.status_code == 200
        assert mock_worker.probe.call_args.kwargs["enable_thinking"] is False
        assert mock_worker.generate.call_args.kwargs["enable_thinking"] is False

        resp_opt_in = await c.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3.6",
                "messages": [{"role": "user", "content": "Think"}],
                "enable_thinking": True,
            },
        )
        assert resp_opt_in.status_code == 200
        assert mock_worker.probe.call_args.kwargs["enable_thinking"] is True
        assert mock_worker.generate.call_args.kwargs["enable_thinking"] is True

        resp_str_false = await c.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3.6",
                "messages": [{"role": "user", "content": "No think"}],
                "chat_template_kwargs": {"enable_thinking": "false"},
            },
        )
        assert resp_str_false.status_code == 200
        assert mock_worker.probe.call_args.kwargs["enable_thinking"] is False
        assert mock_worker.generate.call_args.kwargs["enable_thinking"] is False
