from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import untether.codex_audio_bridge as bridge_module
from untether.codex_audio_bridge import (
    CODEX_AUDIO_TEXT_WRAPPER,
    LIZA_FEEDBACK_TRANSCRIPT_WRAPPER,
    CodexAudioBridge,
    CodexAudioBridgeError,
    CodexAudioOutcomeUnknownError,
    CodexAudioReceipt,
    build_liza_feedback_prompt,
)

_THREAD_ID = "0198f2dd-4c72-7000-8000-000000000001"
_TURN_ID = "0198f2dd-4c72-7000-8000-000000000002"


def _line(message: Mapping[str, Any]) -> bytes:
    return json.dumps(message, separators=(",", ":")).encode() + b"\n"


def _response(request_id: int, result: Mapping[str, Any]) -> dict[str, Any]:
    return {"id": request_id, "result": dict(result)}


def _resume_response(
    *,
    thread_id: str = _THREAD_ID,
    status: str = "idle",
) -> dict[str, Any]:
    return _response(
        2,
        {
            "thread": {
                "id": thread_id,
                "status": {"type": status},
                "turns": [],
            }
        },
    )


def _turn_response(*, status: str = "inProgress") -> dict[str, Any]:
    return _response(
        3,
        {"turn": {"id": _TURN_ID, "status": status, "items": []}},
    )


def _turn_completed(
    *,
    status: str,
    error: str | None = None,
) -> dict[str, Any]:
    turn: dict[str, Any] = {
        "id": _TURN_ID,
        "status": status,
        "items": [],
    }
    if error is not None:
        turn["error"] = {"message": error}
    return {
        "method": "turn/completed",
        "params": {"threadId": _THREAD_ID, "turn": turn},
    }


class _FakeStdin:
    def __init__(self) -> None:
        self.writes: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        if self.closed:
            raise BrokenPipeError
        self.writes.append(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None


class _FakeStdout:
    def __init__(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        block_after: bool,
    ) -> None:
        self._lines = deque(_line(message) for message in messages)
        self._block_after = block_after
        self._never = asyncio.Event()

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.popleft()
        if self._block_after:
            await self._never.wait()
        return b""


class _FakeStderr:
    async def read(self, size: int) -> bytes:
        _ = size
        return b""


class _FakeProcess:
    def __init__(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        block_after: bool = False,
    ) -> None:
        self.stdin = _FakeStdin()
        self.stdout = _FakeStdout(messages, block_after=block_after)
        self.stderr = _FakeStderr()
        self.returncode: int | None = None
        self._finished = asyncio.Event()

    def terminate(self) -> None:
        self.returncode = -15
        self._finished.set()

    def kill(self) -> None:
        self.returncode = -9
        self._finished.set()

    async def wait(self) -> int:
        if self.returncode is None:
            await self._finished.wait()
        assert self.returncode is not None
        return self.returncode


def _install_process(
    monkeypatch: pytest.MonkeyPatch,
    *messages: Mapping[str, Any],
    block_after: bool = False,
) -> tuple[_FakeProcess, list[tuple[tuple[Any, ...], dict[str, Any]]]]:
    process = _FakeProcess(messages, block_after=block_after)
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        calls.append((args, kwargs))
        return process

    monkeypatch.setattr(
        bridge_module.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )
    return process, calls


def _written_messages(process: _FakeProcess) -> list[dict[str, Any]]:
    return [json.loads(payload) for payload in process.stdin.writes]


@pytest.mark.anyio
async def test_dispatch_uses_exact_stable_audio_protocol(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"telegram voice")
    process, spawn_calls = _install_process(
        monkeypatch,
        _response(1, {"userAgent": "codex_cli_rs/0.145.0"}),
        _resume_response(),
        {
            "method": "turn/started",
            "params": {
                "threadId": _THREAD_ID,
                "turn": {"id": _TURN_ID, "status": "inProgress", "items": []},
            },
        },
        _turn_response(),
        {
            "method": "item/agentMessage/delta",
            "params": {
                "threadId": _THREAD_ID,
                "turnId": _TURN_ID,
                "itemId": "msg-1",
                "delta": "draft",
            },
        },
        {
            "method": "item/completed",
            "params": {
                "threadId": _THREAD_ID,
                "turnId": _TURN_ID,
                "item": {
                    "type": "agentMessage",
                    "id": "msg-2",
                    "phase": "final_answer",
                    "text": "Замечание принято.",
                },
            },
        },
        _turn_completed(status="completed"),
    )

    receipt = await CodexAudioBridge().dispatch(
        thread_id=_THREAD_ID,
        audio_path=audio,
    )

    assert receipt == CodexAudioReceipt(
        thread_id=_THREAD_ID,
        turn_id=_TURN_ID,
        status="completed",
        final_text="Замечание принято.",
    )
    assert len(spawn_calls) == 1
    args, kwargs = spawn_calls[0]
    assert args == ("codex", "app-server", "--stdio")
    assert kwargs["stdin"] is asyncio.subprocess.PIPE
    assert kwargs["stdout"] is asyncio.subprocess.PIPE
    assert kwargs["stderr"] is asyncio.subprocess.PIPE

    messages = _written_messages(process)
    assert [message["method"] for message in messages] == [
        "initialize",
        "initialized",
        "thread/resume",
        "turn/start",
    ]
    assert all("jsonrpc" not in message for message in messages)
    assert messages[2]["params"] == {"threadId": _THREAD_ID}
    assert messages[3]["params"] == {
        "threadId": _THREAD_ID,
        "input": [
            {"type": "text", "text": CODEX_AUDIO_TEXT_WRAPPER},
            {"type": "localAudio", "path": str(audio.resolve())},
        ],
    }
    assert all(
        "approvalPolicy" not in message.get("params", {}) for message in messages
    )
    assert not {
        "turn/steer",
        "thread/shellCommand",
    }.intersection(message["method"] for message in messages)


@pytest.mark.anyio
async def test_dispatch_text_uses_exact_thread_without_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process, _spawn_calls = _install_process(
        monkeypatch,
        _response(1, {"userAgent": "codex_cli_rs/0.145.0"}),
        _resume_response(),
        _turn_response(),
        {
            "method": "item/completed",
            "params": {
                "threadId": _THREAD_ID,
                "turnId": _TURN_ID,
                "item": {
                    "type": "agentMessage",
                    "id": "msg-1",
                    "phase": "final_answer",
                    "text": "LIZA_FEEDBACK_STATUS: no_applicable_feedback\nНет правок.",
                },
            },
        },
        _turn_completed(status="completed"),
    )

    prompt = build_liza_feedback_prompt("Сделай приветствие короче.")
    receipt = await CodexAudioBridge().dispatch_text(
        thread_id=_THREAD_ID,
        text=prompt,
    )

    assert receipt.status == "completed"
    assert receipt.final_text.startswith("LIZA_FEEDBACK_STATUS:")
    messages = _written_messages(process)
    assert messages[3]["params"] == {
        "threadId": _THREAD_ID,
        "input": [{"type": "text", "text": prompt}],
    }
    assert "localAudio" not in json.dumps(messages[3])
    assert prompt.startswith(LIZA_FEEDBACK_TRANSCRIPT_WRAPPER)


@pytest.mark.anyio
async def test_active_thread_is_rechecked_fresh_then_submitted_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    processes: list[_FakeProcess] = []

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        _ = args, kwargs
        if not processes:
            messages = [_response(1, {}), _resume_response(status="active")]
        else:
            messages = [
                _response(1, {}),
                _resume_response(status="idle"),
                _turn_response(),
                _turn_completed(status="completed"),
            ]
        process = _FakeProcess(messages)
        processes.append(process)
        return process

    monkeypatch.setattr(
        bridge_module.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    receipt = await CodexAudioBridge(
        timeout_seconds=0.2,
        busy_poll_seconds=0.001,
    ).dispatch(thread_id=_THREAD_ID, audio_path=audio)

    assert receipt.status == "completed"
    assert len(processes) == 2
    first_methods = [message["method"] for message in _written_messages(processes[0])]
    assert first_methods == ["initialize", "initialized", "thread/resume"]
    all_methods = [
        message["method"]
        for process in processes
        for message in _written_messages(process)
        if "method" in message
    ]
    assert all_methods.count("turn/start") == 1


@pytest.mark.anyio
async def test_persistently_active_thread_times_out_without_turn_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    processes: list[_FakeProcess] = []

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        _ = args, kwargs
        process = _FakeProcess([_response(1, {}), _resume_response(status="active")])
        processes.append(process)
        return process

    monkeypatch.setattr(
        bridge_module.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    with pytest.raises(CodexAudioBridgeError, match="stayed busy") as exc_info:
        await CodexAudioBridge(
            timeout_seconds=0.02,
            busy_poll_seconds=0.001,
        ).dispatch(thread_id=_THREAD_ID, audio_path=audio)

    assert not isinstance(exc_info.value, CodexAudioOutcomeUnknownError)
    assert len(processes) >= 2
    methods = [
        message["method"]
        for process in processes
        for message in _written_messages(process)
        if "method" in message
    ]
    assert methods.count("thread/resume") >= 2
    assert "turn/start" not in methods


@pytest.mark.anyio
async def test_resume_requires_the_exact_thread_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    process, _ = _install_process(
        monkeypatch,
        _response(1, {}),
        _resume_response(thread_id="different-thread"),
    )

    with pytest.raises(CodexAudioBridgeError, match="different Codex task"):
        await CodexAudioBridge().dispatch(thread_id=_THREAD_ID, audio_path=audio)

    methods = [message["method"] for message in _written_messages(process)]
    assert methods == ["initialize", "initialized", "thread/resume"]


@pytest.mark.anyio
async def test_turn_start_rejection_is_safe_and_never_retried(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    process, _ = _install_process(
        monkeypatch,
        _response(1, {}),
        _resume_response(),
        {
            "id": 3,
            "error": {
                "code": -32000,
                "message": (
                    "rejected https://internal.invalid/a/b token=super-secret-value"
                ),
            },
        },
    )

    with pytest.raises(CodexAudioBridgeError) as exc_info:
        await CodexAudioBridge().dispatch(thread_id=_THREAD_ID, audio_path=audio)

    assert not isinstance(exc_info.value, CodexAudioOutcomeUnknownError)
    assert "internal.invalid" not in str(exc_info.value)
    assert "super-secret-value" not in str(exc_info.value)
    methods = [message["method"] for message in _written_messages(process)]
    assert methods.count("turn/start") == 1


@pytest.mark.anyio
async def test_transport_loss_after_turn_start_has_unknown_outcome_and_no_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    process, _ = _install_process(
        monkeypatch,
        _response(1, {}),
        _resume_response(),
    )

    with pytest.raises(CodexAudioOutcomeUnknownError) as exc_info:
        await CodexAudioBridge().dispatch(thread_id=_THREAD_ID, audio_path=audio)

    assert exc_info.value.thread_id == _THREAD_ID
    assert exc_info.value.turn_id is None
    methods = [message["method"] for message in _written_messages(process)]
    assert methods.count("turn/start") == 1


@pytest.mark.anyio
async def test_terminal_notification_before_start_response_is_authoritative(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    _install_process(
        monkeypatch,
        _response(1, {}),
        _resume_response(),
        _turn_completed(status="completed"),
    )

    receipt = await CodexAudioBridge().dispatch(
        thread_id=_THREAD_ID,
        audio_path=audio,
    )

    assert receipt.status == "completed"
    assert receipt.turn_id == _TURN_ID


@pytest.mark.anyio
async def test_timeout_after_turn_start_has_unknown_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    process, _ = _install_process(
        monkeypatch,
        _response(1, {}),
        _resume_response(),
        block_after=True,
    )

    with pytest.raises(CodexAudioOutcomeUnknownError):
        await CodexAudioBridge(timeout_seconds=0.02).dispatch(
            thread_id=_THREAD_ID,
            audio_path=audio,
        )

    methods = [message["method"] for message in _written_messages(process)]
    assert methods.count("turn/start") == 1


@pytest.mark.anyio
async def test_cancellation_after_turn_start_has_unknown_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    process, _ = _install_process(
        monkeypatch,
        _response(1, {}),
        _resume_response(),
        block_after=True,
    )
    task = asyncio.create_task(
        CodexAudioBridge(timeout_seconds=10).dispatch(
            thread_id=_THREAD_ID,
            audio_path=audio,
        )
    )
    for _ in range(100):
        methods = [
            message["method"]
            for message in _written_messages(process)
            if "method" in message
        ]
        if "turn/start" in methods:
            break
        await asyncio.sleep(0)
    else:
        raise AssertionError("turn/start was not written")

    task.cancel()
    with pytest.raises(CodexAudioOutcomeUnknownError):
        await task

    methods = [
        message["method"]
        for message in _written_messages(process)
        if "method" in message
    ]
    assert methods.count("turn/start") == 1


@pytest.mark.anyio
async def test_failed_turn_returns_sanitized_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    leaked_error = (
        "failed at /private/secret/file.wav via https://internal.invalid/a/b "
        "with sk-abcdefghijklmnop"
    )
    _install_process(
        monkeypatch,
        _response(1, {}),
        _resume_response(),
        _turn_response(),
        _turn_completed(status="failed", error=leaked_error),
    )

    receipt = await CodexAudioBridge().dispatch(
        thread_id=_THREAD_ID,
        audio_path=audio,
    )

    assert receipt.status == "failed"
    assert receipt.error is not None
    assert "[path]" in receipt.error
    assert "[url]" in receipt.error
    assert "[secret]" in receipt.error
    assert "private/secret" not in receipt.error
    assert "internal.invalid" not in receipt.error
    assert "abcdefghijklmnop" not in receipt.error


@pytest.mark.anyio
async def test_interactive_approval_is_cancelled_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    process, _ = _install_process(
        monkeypatch,
        _response(1, {}),
        _resume_response(),
        _turn_response(),
        {
            "id": "approval-1",
            "method": "item/commandExecution/requestApproval",
            "params": {
                "threadId": _THREAD_ID,
                "turnId": _TURN_ID,
                "itemId": "command-1",
            },
        },
        _turn_completed(status="interrupted"),
    )

    receipt = await CodexAudioBridge().dispatch(
        thread_id=_THREAD_ID,
        audio_path=audio,
    )

    assert receipt.status == "interrupted"
    assert {"id": "approval-1", "result": {"decision": "cancel"}} in (
        _written_messages(process)
    )


@pytest.mark.anyio
async def test_one_bridge_serializes_concurrent_dispatches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "feedback.ogg"
    audio.write_bytes(b"voice")
    active = 0
    max_active = 0

    async def fake_dispatch_once(
        self: CodexAudioBridge,
        *,
        thread_id: str,
        input_payload: list[dict[str, str]],
    ) -> CodexAudioReceipt:
        nonlocal active, max_active
        _ = self, input_payload
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        return CodexAudioReceipt(
            thread_id=thread_id,
            turn_id=_TURN_ID,
            status="completed",
            final_text="ok",
        )

    monkeypatch.setattr(CodexAudioBridge, "_dispatch_once", fake_dispatch_once)
    bridge = CodexAudioBridge()

    await asyncio.gather(
        bridge.dispatch(thread_id=_THREAD_ID, audio_path=audio),
        bridge.dispatch(thread_id=_THREAD_ID, audio_path=audio),
    )

    assert max_active == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("thread_id", "filename", "payload", "max_bytes", "match"),
    [
        (f" {_THREAD_ID}", "voice.ogg", b"x", 10, "Invalid Codex task id"),
        ("last", "voice.ogg", b"x", 10, "canonical UUIDv7"),
        (_THREAD_ID, "voice.txt", b"x", 10, "unsupported audio format"),
        (_THREAD_ID, "voice.ogg", b"", 10, "recording is empty"),
        (_THREAD_ID, "voice.ogg", b"too large", 1, "recording is too large"),
    ],
)
async def test_invalid_input_never_spawns_app_server(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    thread_id: str,
    filename: str,
    payload: bytes,
    max_bytes: int,
    match: str,
) -> None:
    audio = tmp_path / filename
    audio.write_bytes(payload)

    async def forbidden_spawn(*args: Any, **kwargs: Any) -> None:
        _ = args, kwargs
        raise AssertionError("app-server must not be spawned")

    monkeypatch.setattr(
        bridge_module.asyncio,
        "create_subprocess_exec",
        forbidden_spawn,
    )

    with pytest.raises(CodexAudioBridgeError, match=match):
        await CodexAudioBridge(max_audio_bytes=max_bytes).dispatch(
            thread_id=thread_id,
            audio_path=audio,
        )


@pytest.mark.anyio
async def test_relative_audio_path_is_rejected_before_spawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def forbidden_spawn(*args: Any, **kwargs: Any) -> None:
        _ = args, kwargs
        raise AssertionError("app-server must not be spawned")

    monkeypatch.setattr(
        bridge_module.asyncio,
        "create_subprocess_exec",
        forbidden_spawn,
    )

    with pytest.raises(CodexAudioBridgeError, match="must be absolute"):
        await CodexAudioBridge().dispatch(
            thread_id=_THREAD_ID,
            audio_path="voice.ogg",
        )
