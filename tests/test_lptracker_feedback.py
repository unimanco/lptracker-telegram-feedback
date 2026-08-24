from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from stat import S_IMODE
from typing import cast

import httpx
import pytest
from pydantic import SecretStr

from untether.lptracker_feedback import (
    AudioJobStateError,
    AudioJobStatus,
    FeedbackConflictError,
    FeedbackMirror,
    FeedbackRecord,
    FeedbackStatus,
    LPTrackerAuthenticationError,
    LPTrackerCommentSink,
    LPTrackerCredentials,
    LPTrackerDirectAPIClient,
    LPTrackerFeedbackError,
    LPTrackerFeedbackPipeline,
    LPTrackerVerificationError,
    MirrorReceipt,
    SQLiteFeedbackInbox,
    make_feedback_id,
)

FIXED_NOW = datetime(2026, 8, 25, 9, 30, tzinfo=UTC)
AUDIO_SHA256 = "a" * 64


def _inbox(path: Path) -> SQLiteFeedbackInbox:
    return SQLiteFeedbackInbox(path, clock=lambda: FIXED_NOW)


def _record(inbox: SQLiteFeedbackInbox) -> FeedbackRecord:
    return inbox.record_transcript(
        telegram_chat_id=123456,
        telegram_message_id=789,
        telegram_update_id=456789,
        telegram_sender_id=123456,
        subject="Лиза / тестовый звонок",
        transcript="Лиза слишком рано предложила обратный звонок.",
    ).record


def _expected_comment(record: FeedbackRecord) -> str:
    return "\n".join(
        (
            record.marker,
            "Объект: Лиза / тестовый звонок",
            "Расшифровка:",
            record.transcript,
        )
    )


def _credentials(**overrides: object) -> LPTrackerCredentials:
    values: dict[str, object] = {
        "base_url": "https://direct.example.test",
        "token": SecretStr("direct-token"),
    }
    values.update(overrides)
    return LPTrackerCredentials(**values)  # type: ignore[arg-type]


def test_feedback_id_is_stable_and_hides_raw_chat_id() -> None:
    expected_hash = hashlib.sha256(b"telegram:v1:123456:789").hexdigest()
    feedback_id = make_feedback_id(123456, 789)

    assert feedback_id == f"tgfb_{expected_hash}"
    assert "123456" not in feedback_id
    assert feedback_id != make_feedback_id(123456, 790)


def test_sqlite_inbox_deduplicates_and_survives_restart(tmp_path: Path) -> None:
    path = tmp_path / "feedback.sqlite3"
    with _inbox(path) as inbox:
        first = _record(inbox)
        duplicate = _record(inbox)
        assert first == duplicate
        assert first.status is FeedbackStatus.TRANSCRIBED
        assert first.marker.startswith("[TGFB v1 id=tgfb_")
        assert inbox.list_records() == [first]

    with _inbox(path) as reopened:
        assert reopened.get(first.feedback_id) == first
        assert (
            reopened.get_by_telegram(
                telegram_chat_id=123456,
                telegram_message_id=789,
            )
            == first
        )


def test_sqlite_inbox_creates_private_directory_and_database(tmp_path: Path) -> None:
    private_parent = tmp_path / "feedback-private"
    path = private_parent / "feedback.sqlite3"

    with _inbox(path):
        assert S_IMODE(private_parent.stat().st_mode) == 0o700
        assert S_IMODE(path.stat().st_mode) == 0o600
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{path}{suffix}")
            if sidecar.exists():
                assert S_IMODE(sidecar.stat().st_mode) == 0o600


def test_sqlite_inbox_rejects_directory_without_changing_mode(tmp_path: Path) -> None:
    target = tmp_path / "must-remain-a-directory"
    target.mkdir(mode=0o755)
    before = S_IMODE(target.stat().st_mode)

    with pytest.raises(ValueError, match="private regular file"):
        SQLiteFeedbackInbox(target)

    assert target.is_dir()
    assert S_IMODE(target.stat().st_mode) == before


def test_sqlite_inbox_rejects_permissive_existing_parent(tmp_path: Path) -> None:
    parent = tmp_path / "shared-feedback"
    parent.mkdir(mode=0o755)
    parent.chmod(0o755)

    with pytest.raises(ValueError, match="group or other permissions"):
        SQLiteFeedbackInbox(parent / "feedback.sqlite3")

    assert S_IMODE(parent.stat().st_mode) == 0o755
    assert not (parent / "feedback.sqlite3").exists()


def test_sqlite_inbox_rejects_symlink_without_touching_target(tmp_path: Path) -> None:
    target = tmp_path / "must-remain.sqlite3"
    target.write_bytes(b"not-a-database")
    target.chmod(0o644)
    link = tmp_path / "feedback.sqlite3"
    link.symlink_to(target)

    with pytest.raises(ValueError, match="private regular file"):
        SQLiteFeedbackInbox(link)

    assert link.is_symlink()
    assert target.read_bytes() == b"not-a-database"
    assert S_IMODE(target.stat().st_mode) == 0o644


def test_sqlite_inbox_rejects_conflicting_redelivery(tmp_path: Path) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        _record(inbox)
        with pytest.raises(FeedbackConflictError):
            inbox.record_transcript(
                telegram_chat_id=123456,
                telegram_message_id=789,
                telegram_update_id=456789,
                telegram_sender_id=123456,
                subject="Лиза / тестовый звонок",
                transcript="A different transcript",
            )


@pytest.mark.parametrize(
    ("chat_id", "message_id", "update_id", "sender_id", "subject", "transcript"),
    [
        (0, 1, 1, 1, "subject", "text"),
        (1, 0, 1, 1, "subject", "text"),
        (1, 1, -1, 1, "subject", "text"),
        (1, 1, 1, 0, "subject", "text"),
        (1, 1, 1, 1, " ", "text"),
        (1, 1, 1, 1, "subject", "  "),
    ],
)
def test_sqlite_inbox_validates_input(
    tmp_path: Path,
    chat_id: int,
    message_id: int,
    update_id: int,
    sender_id: int,
    subject: str,
    transcript: str,
) -> None:
    with (
        _inbox(tmp_path / "feedback.sqlite3") as inbox,
        pytest.raises(ValueError, match="must"),
    ):
        inbox.record_transcript(
            telegram_chat_id=chat_id,
            telegram_message_id=message_id,
            telegram_update_id=update_id,
            telegram_sender_id=sender_id,
            subject=subject,
            transcript=transcript,
        )


def test_sqlite_inbox_status_queries_and_unknown_update(tmp_path: Path) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        record = _record(inbox)
        mirrored = inbox.mark_mirrored(record.feedback_id, comment_id="44")

        assert mirrored.status is FeedbackStatus.MIRRORED
        assert mirrored.lptracker_comment_id == "44"
        assert inbox.list_records(status=FeedbackStatus.TRANSCRIBED) == []
        assert inbox.list_records(status=FeedbackStatus.MIRRORED) == [mirrored]
        with pytest.raises(ValueError, match="limit must be positive"):
            inbox.list_records(limit=0)
        with pytest.raises(KeyError):
            inbox.mark_failed("missing", last_error="safe")


def test_audio_job_is_durable_and_deduplicated_before_dispatch(tmp_path: Path) -> None:
    path = tmp_path / "feedback.sqlite3"
    with _inbox(path) as inbox:
        first = inbox.record_audio_job(
            telegram_chat_id=123456,
            telegram_message_id=789,
            telegram_update_id=456789,
            telegram_sender_id=123456,
            subject="Лиза / тестовый звонок",
            audio_path=tmp_path / "voice.ogg",
            audio_sha256=AUDIO_SHA256,
        )
        duplicate = inbox.record_audio_job(
            telegram_chat_id=123456,
            telegram_message_id=789,
            telegram_update_id=456789,
            telegram_sender_id=123456,
            subject="Лиза / тестовый звонок",
            audio_path=tmp_path / "redownloaded.ogg",
            audio_sha256=AUDIO_SHA256,
        )

        assert first.duplicate is False
        assert first.record.status is AudioJobStatus.RECEIVED
        assert duplicate.duplicate is True
        assert duplicate.record == first.record

    with _inbox(path) as reopened:
        assert reopened.get_audio_job(first.record.feedback_id) == first.record


@pytest.mark.parametrize(
    ("override_key", "override_value"),
    [
        ("telegram_update_id", 999999),
        ("telegram_sender_id", 999999),
        ("subject", "Другая тема"),
        ("audio_sha256", "b" * 64),
    ],
)
def test_audio_duplicate_rejects_changed_identity_metadata(
    tmp_path: Path,
    override_key: str,
    override_value: int | str,
) -> None:
    values: dict[str, object] = {
        "telegram_chat_id": 123456,
        "telegram_message_id": 789,
        "telegram_update_id": 456789,
        "telegram_sender_id": 123456,
        "subject": "Лиза / тестовый звонок",
        "audio_path": tmp_path / "voice.ogg",
        "audio_sha256": AUDIO_SHA256,
    }
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        inbox.record_audio_job(**values)  # type: ignore[arg-type]
        values[override_key] = override_value
        values["audio_path"] = tmp_path / "redownloaded.ogg"
        with pytest.raises(FeedbackConflictError, match="content or metadata"):
            inbox.record_audio_job(**values)  # type: ignore[arg-type]


def test_audio_job_unknown_state_fences_blind_retry(tmp_path: Path) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        write = inbox.record_audio_job(
            telegram_chat_id=1,
            telegram_message_id=2,
            telegram_update_id=3,
            telegram_sender_id=4,
            subject="Лиза",
            audio_path="/tmp/voice.ogg",
            audio_sha256=AUDIO_SHA256,
        )
        first_claim = inbox.claim_audio_dispatch(write.record.feedback_id)
        duplicate_claim = inbox.claim_audio_dispatch(write.record.feedback_id)
        unknown = inbox.mark_audio_unknown(write.record.feedback_id)
        fenced_claim = inbox.claim_audio_dispatch(write.record.feedback_id)

        assert first_claim.should_dispatch is True
        assert first_claim.record.status is AudioJobStatus.DISPATCHING
        assert duplicate_claim.should_dispatch is False
        assert unknown.status is AudioJobStatus.UNKNOWN
        assert fenced_claim.should_dispatch is False
        assert fenced_claim.record.status is AudioJobStatus.UNKNOWN

        completed = inbox.mark_audio_completed(write.record.feedback_id)
        assert completed.status is AudioJobStatus.COMPLETED
        assert inbox.mark_audio_completed(write.record.feedback_id) == completed
        with pytest.raises(AudioJobStateError):
            inbox.mark_audio_unknown(write.record.feedback_id)


def test_audio_restart_recovery_marks_inflight_unknown(tmp_path: Path) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        first = inbox.record_audio_job(
            telegram_chat_id=1,
            telegram_message_id=2,
            telegram_update_id=3,
            telegram_sender_id=4,
            subject="Лиза",
            audio_path="/tmp/one.ogg",
            audio_sha256=AUDIO_SHA256,
        )
        second = inbox.record_audio_job(
            telegram_chat_id=1,
            telegram_message_id=3,
            telegram_update_id=4,
            telegram_sender_id=4,
            subject="Лиза",
            audio_path="/tmp/two.ogg",
            audio_sha256=AUDIO_SHA256,
        )
        inbox.claim_audio_dispatch(first.record.feedback_id)

        assert inbox.recover_dispatching_audio_as_unknown() == 1
        recovered_first = inbox.get_audio_job(first.record.feedback_id)
        recovered_second = inbox.get_audio_job(second.record.feedback_id)
        assert recovered_first is not None
        assert recovered_second is not None
        assert recovered_first.status is AudioJobStatus.UNKNOWN
        assert recovered_second.status is AudioJobStatus.RECEIVED
        assert inbox.recover_dispatching_audio_as_unknown() == 0
        with pytest.raises(KeyError):
            inbox.claim_audio_dispatch("missing")


def test_audio_restart_recovery_only_unlinks_exact_safe_temp_file(
    tmp_path: Path,
) -> None:
    safe_path = tmp_path / "untether-telegram-voice-safe.ogg"
    unsafe_name_path = tmp_path / "operator-recording.ogg"
    symlink_target = tmp_path / "must-remain.ogg"
    symlink_path = tmp_path / "untether-telegram-voice-link.ogg"
    received_path = tmp_path / "untether-telegram-voice-received.ogg"
    for path in (safe_path, unsafe_name_path, symlink_target, received_path):
        path.write_bytes(b"private audio")
    symlink_path.symlink_to(symlink_target)

    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        for message_id, audio_path in enumerate(
            (safe_path, unsafe_name_path, symlink_path),
            start=10,
        ):
            write = inbox.record_audio_job(
                telegram_chat_id=1,
                telegram_message_id=message_id,
                telegram_update_id=message_id,
                telegram_sender_id=4,
                subject="Лиза",
                audio_path=audio_path,
                audio_sha256=AUDIO_SHA256,
            )
            inbox.claim_audio_dispatch(write.record.feedback_id)
        inbox.record_audio_job(
            telegram_chat_id=1,
            telegram_message_id=20,
            telegram_update_id=20,
            telegram_sender_id=4,
            subject="Лиза",
            audio_path=received_path,
            audio_sha256=AUDIO_SHA256,
        )

        assert inbox.recover_dispatching_audio_as_unknown() == 3

    assert not safe_path.exists()
    assert unsafe_name_path.exists()
    assert symlink_path.is_symlink()
    assert symlink_target.exists()
    assert received_path.exists()


@pytest.mark.parametrize(
    (
        "chat_id",
        "message_id",
        "update_id",
        "sender_id",
        "subject",
        "audio_path",
        "audio_sha256",
    ),
    [
        (0, 1, 1, 1, "subject", "/tmp/a.ogg", AUDIO_SHA256),
        (1, 0, 1, 1, "subject", "/tmp/a.ogg", AUDIO_SHA256),
        (1, 1, -1, 1, "subject", "/tmp/a.ogg", AUDIO_SHA256),
        (1, 1, 1, 0, "subject", "/tmp/a.ogg", AUDIO_SHA256),
        (1, 1, 1, 1, " ", "/tmp/a.ogg", AUDIO_SHA256),
        (1, 1, 1, 1, "subject", " ", AUDIO_SHA256),
        (1, 1, 1, 1, "subject", "/tmp/a.ogg", "not-a-digest"),
    ],
)
def test_audio_job_validates_input(
    tmp_path: Path,
    chat_id: int,
    message_id: int,
    update_id: int,
    sender_id: int,
    subject: str,
    audio_path: str,
    audio_sha256: str,
) -> None:
    with (
        _inbox(tmp_path / "feedback.sqlite3") as inbox,
        pytest.raises(ValueError, match="must"),
    ):
        inbox.record_audio_job(
            telegram_chat_id=chat_id,
            telegram_message_id=message_id,
            telegram_update_id=update_id,
            telegram_sender_id=sender_id,
            subject=subject,
            audio_path=audio_path,
            audio_sha256=audio_sha256,
        )


@pytest.mark.anyio
async def test_pipeline_audio_intake_commits_and_claims_without_crm_mirror(
    tmp_path: Path,
) -> None:
    class MustNotMirror(FeedbackMirror):
        async def mirror(self, record: FeedbackRecord) -> MirrorReceipt:
            pytest.fail(f"audio-only intake unexpectedly mirrored {record.feedback_id}")

    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        pipeline = LPTrackerFeedbackPipeline(inbox, mirror=MustNotMirror())
        first = await pipeline.record_audio_intake(
            1,
            2,
            3,
            4,
            "Лиза / тестовый звонок",
            tmp_path / "voice.ogg",
            AUDIO_SHA256,
        )
        duplicate = await pipeline.record_audio_intake(
            1,
            2,
            3,
            4,
            "Лиза / тестовый звонок",
            tmp_path / "voice.ogg",
            AUDIO_SHA256,
        )

        assert first.duplicate is False
        assert first.status is AudioJobStatus.DISPATCHING
        assert first.should_dispatch is True
        assert duplicate.duplicate is True
        assert duplicate.status is AudioJobStatus.DISPATCHING
        assert duplicate.should_dispatch is False

        unknown = pipeline.mark_audio_unknown(first.feedback_id)
        assert unknown.status is AudioJobStatus.UNKNOWN
        fenced = await pipeline.record_audio_intake(
            1,
            2,
            3,
            4,
            "Лиза / тестовый звонок",
            tmp_path / "voice.ogg",
            AUDIO_SHA256,
        )
        assert fenced.should_dispatch is False
        assert fenced.status is AudioJobStatus.UNKNOWN
        assert pipeline.mark_audio_completed(first.feedback_id).status is (
            AudioJobStatus.COMPLETED
        )


@pytest.mark.anyio
async def test_pipeline_can_stop_at_durable_transcribed_state(tmp_path: Path) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        pipeline = LPTrackerFeedbackPipeline(inbox)
        receipt = await pipeline.record_and_mirror(
            chat_id=11,
            message_id=12,
            update_id=13,
            sender_id=14,
            subject="Лиза / тестовый звонок",
            transcript="В целом звонок хороший.",
        )

        assert receipt.mirror_status is FeedbackStatus.TRANSCRIBED
        assert receipt.duplicate is False
        assert receipt.should_dispatch is True
        record = inbox.get(receipt.feedback_id)
        assert record is not None
        assert record.lptracker_comment_id is None


@pytest.mark.anyio
async def test_pipeline_marks_mirrored_and_skips_completed_redelivery(
    tmp_path: Path,
) -> None:
    @dataclass
    class FakeMirror(FeedbackMirror):
        calls: int = 0

        async def mirror(self, record: FeedbackRecord) -> MirrorReceipt:
            self.calls += 1
            assert record.feedback_id.startswith("tgfb_")
            return MirrorReceipt(comment_id="91", already_present=False)

    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        mirror = FakeMirror()
        pipeline = LPTrackerFeedbackPipeline(inbox, mirror=mirror)
        first = await pipeline.record_and_mirror(
            chat_id=11,
            message_id=12,
            update_id=13,
            sender_id=14,
            subject="Лиза / тестовый звонок",
            transcript="В целом звонок хороший.",
        )
        dispatched = pipeline.mark_agent_dispatched(first.feedback_id)
        duplicate = await pipeline.record_and_mirror(
            chat_id=11,
            message_id=12,
            update_id=13,
            sender_id=14,
            subject="Лиза / тестовый звонок",
            transcript="В целом звонок хороший.",
        )

        assert first.mirror_status is FeedbackStatus.MIRRORED
        assert first.duplicate is False
        assert first.should_dispatch is True
        assert dispatched.agent_dispatched is True
        assert duplicate.mirror_status is FeedbackStatus.MIRRORED
        assert duplicate.duplicate is True
        assert duplicate.should_dispatch is False
        stored = inbox.get(first.feedback_id)
        assert stored is not None
        assert stored.lptracker_comment_id == "91"
        assert mirror.calls == 1


@pytest.mark.anyio
async def test_pipeline_honours_dispatch_and_required_mirror_gates(
    tmp_path: Path,
) -> None:
    class FailingMirror(FeedbackMirror):
        async def mirror(self, record: FeedbackRecord) -> MirrorReceipt:
            assert record.feedback_id.startswith("tgfb_")
            raise RuntimeError("response may contain private payload")

    with _inbox(tmp_path / "required.sqlite3") as required_inbox:
        required = LPTrackerFeedbackPipeline(
            required_inbox,
            mirror=FailingMirror(),
            mirror_required=True,
        )
        failed = await required.record_and_mirror(
            11,
            12,
            13,
            14,
            "Лиза / тестовый звонок",
            "Нужно изменить приветствие.",
        )
        assert failed.mirror_status is FeedbackStatus.FAILED
        assert failed.should_dispatch is False
        stored = required_inbox.get(failed.feedback_id)
        assert stored is not None
        assert stored.last_error == "RuntimeError: feedback mirror failed"

    with _inbox(tmp_path / "disabled.sqlite3") as disabled_inbox:
        disabled = LPTrackerFeedbackPipeline(
            disabled_inbox,
            dispatch_to_agent=False,
        )
        local_only = await disabled.record_and_mirror(
            21,
            22,
            23,
            24,
            "Лиза / тестовый звонок",
            "Нужно изменить приветствие.",
        )
        assert local_only.mirror_status is FeedbackStatus.TRANSCRIBED
        assert local_only.should_dispatch is False

    with (
        _inbox(tmp_path / "invalid.sqlite3") as invalid_inbox,
        pytest.raises(ValueError, match="mirror_required"),
    ):
        LPTrackerFeedbackPipeline(invalid_inbox, mirror_required=True)


def test_credentials_validate_pairs_and_hide_secrets() -> None:
    credentials = LPTrackerCredentials(
        token=SecretStr("token-secret"),
        login=SecretStr("owner@example.test"),
        password=SecretStr("password-secret"),
    )

    rendered = repr(credentials)
    assert "token-secret" not in rendered
    assert "password-secret" not in rendered
    assert "owner@example.test" not in rendered

    with pytest.raises(ValueError, match="token or login/password"):
        LPTrackerCredentials()
    with pytest.raises(ValueError, match="provided together"):
        LPTrackerCredentials(login=SecretStr("owner@example.test"))
    with pytest.raises(ValueError, match="timeout_seconds must be positive"):
        LPTrackerCredentials(token=SecretStr("token"), timeout_seconds=0)


@pytest.mark.anyio
async def test_comment_sink_writes_once_and_verifies_with_fresh_get(
    tmp_path: Path,
) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        record = _record(inbox)
        expected = _expected_comment(record)
        calls: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append((request.method, request.url.path))
            assert request.headers["token"] == "direct-token"
            if request.method == "GET" and len(calls) == 1:
                return httpx.Response(200, json={"status": "success", "result": []})
            if request.method == "POST":
                assert json.loads(request.content) == {"text": expected}
                return httpx.Response(
                    200,
                    json={"status": "success", "result": {"id": "55"}},
                )
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "result": [{"id": "55", "text": expected}],
                },
            )

        client = LPTrackerDirectAPIClient(
            _credentials(),
            transport=httpx.MockTransport(handler),
        )
        try:
            sink = LPTrackerCommentSink(client, lead_id=42)
            receipt = await sink.mirror(record)
        finally:
            await client.close()

        assert receipt == MirrorReceipt(comment_id="55", already_present=False)
        assert calls == [
            ("GET", "/lead/42/comments"),
            ("POST", "/lead/42/comment"),
            ("GET", "/lead/42/comments"),
        ]


@pytest.mark.anyio
async def test_comment_sink_existing_marker_skips_post(tmp_path: Path) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        record = _record(inbox)
        expected = _expected_comment(record)
        methods: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            methods.append(request.method)
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "result": [{"id": 88, "text": expected}],
                },
            )

        client = LPTrackerDirectAPIClient(
            _credentials(),
            transport=httpx.MockTransport(handler),
        )
        try:
            receipt = await LPTrackerCommentSink(client, lead_id=42).mirror(record)
        finally:
            await client.close()

        assert receipt == MirrorReceipt(comment_id="88", already_present=True)
        assert methods == ["GET"]


@pytest.mark.anyio
async def test_client_performs_only_one_bounded_reauthentication(
    tmp_path: Path,
) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        record = _record(inbox)
        expected = _expected_comment(record)
        login_calls = 0
        comments_gets = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal comments_gets, login_calls
            if request.url.path == "/login":
                login_calls += 1
                body = json.loads(request.content)
                assert body["password"] == "password-secret"
                return httpx.Response(
                    200,
                    json={"status": "success", "result": {"token": "fresh-token"}},
                )
            if request.headers["token"] == "expired-token":
                return httpx.Response(
                    401,
                    json={"status": "error", "errors": [{"code": 401}]},
                )
            assert request.headers["token"] == "fresh-token"
            if request.method == "GET":
                comments_gets += 1
                comments = [] if comments_gets == 1 else [{"id": 9, "text": expected}]
                return httpx.Response(
                    200,
                    json={"status": "success", "result": comments},
                )
            return httpx.Response(
                200,
                json={"status": "success", "result": {"id": 9}},
            )

        credentials = _credentials(
            token=SecretStr("expired-token"),
            login=SecretStr("owner@example.test"),
            password=SecretStr("password-secret"),
        )
        client = LPTrackerDirectAPIClient(
            credentials,
            transport=httpx.MockTransport(handler),
        )
        try:
            receipt = await LPTrackerCommentSink(client, lead_id=42).mirror(record)
        finally:
            await client.close()

        assert receipt.comment_id == "9"
        assert login_calls == 1


@pytest.mark.anyio
async def test_auth_failure_is_not_retried_without_login() -> None:
    requests = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            403,
            json={"status": "error", "errors": [{"code": 403}]},
        )

    client = LPTrackerDirectAPIClient(
        _credentials(),
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(LPTrackerAuthenticationError):
            await client.list_comments(42)
    finally:
        await client.close()

    assert requests == 1


@pytest.mark.anyio
async def test_ambiguous_post_is_not_retried_and_next_run_recovers(
    tmp_path: Path,
) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        seed = _record(inbox)
        expected = _expected_comment(seed)
        server_has_comment = False
        post_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal post_count, server_has_comment
            if request.method == "GET":
                comments = (
                    [{"id": "73", "text": expected}] if server_has_comment else []
                )
                return httpx.Response(
                    200,
                    json={"status": "success", "result": comments},
                )
            post_count += 1
            server_has_comment = True
            raise httpx.ReadTimeout("ambiguous result", request=request)

        client = LPTrackerDirectAPIClient(
            _credentials(),
            transport=httpx.MockTransport(handler),
        )
        pipeline = LPTrackerFeedbackPipeline(
            inbox,
            mirror=LPTrackerCommentSink(client, lead_id=42),
        )
        try:
            failed = await pipeline.record_and_mirror(
                chat_id=123456,
                message_id=789,
                update_id=456789,
                sender_id=123456,
                subject="Лиза / тестовый звонок",
                transcript=seed.transcript,
            )
            failed_record = inbox.get(failed.feedback_id)
            recovered = await pipeline.record_and_mirror(
                chat_id=123456,
                message_id=789,
                update_id=456789,
                sender_id=123456,
                subject="Лиза / тестовый звонок",
                transcript=seed.transcript,
            )
        finally:
            await client.close()

        assert failed.mirror_status is FeedbackStatus.FAILED
        assert failed_record is not None
        assert failed_record.last_error == (
            "LPTrackerFeedbackError: feedback mirror failed"
        )
        assert failed_record.last_error is not None
        assert "ambiguous result" not in failed_record.last_error
        assert recovered.mirror_status is FeedbackStatus.MIRRORED
        recovered_record = inbox.get(recovered.feedback_id)
        assert recovered_record is not None
        assert recovered_record.lptracker_comment_id == "73"
        assert post_count == 1


@pytest.mark.anyio
async def test_comment_sink_requires_fresh_get_verification(tmp_path: Path) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        record = _record(inbox)

        def handler(request: httpx.Request) -> httpx.Response:
            result: object = {"id": 1} if request.method == "POST" else []
            return httpx.Response(
                200,
                json={"status": "success", "result": result},
            )

        client = LPTrackerDirectAPIClient(
            _credentials(),
            transport=httpx.MockTransport(handler),
        )
        try:
            with pytest.raises(LPTrackerVerificationError):
                await LPTrackerCommentSink(client, lead_id=42).mirror(record)
        finally:
            await client.close()


@pytest.mark.anyio
async def test_client_rejects_invalid_shapes_without_echoing_response() -> None:
    responses = iter(
        (
            httpx.Response(200, json={"status": "success", "result": {}}),
            httpx.Response(200, text="secret response payload"),
        )
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return next(responses)

    client = LPTrackerDirectAPIClient(
        _credentials(),
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(LPTrackerFeedbackError, match="invalid shape"):
            await client.list_comments(42)
        with pytest.raises(LPTrackerFeedbackError) as exc_info:
            await client.list_comments(42)
    finally:
        await client.close()

    assert "secret response payload" not in str(exc_info.value)


def test_comment_sink_rejects_marker_conflicts_and_invalid_configuration(
    tmp_path: Path,
) -> None:
    with _inbox(tmp_path / "feedback.sqlite3") as inbox:
        record = _record(inbox)
        with pytest.raises(LPTrackerVerificationError):
            LPTrackerCommentSink._find_exact_comment(
                [{"id": 1, "text": f"{record.marker}\nwrong"}],
                marker=record.marker,
                expected_text=_expected_comment(record),
            )
        with pytest.raises(LPTrackerVerificationError):
            LPTrackerCommentSink._find_exact_comment(
                [{"text": _expected_comment(record)}],
                marker=record.marker,
                expected_text=_expected_comment(record),
            )

    dummy_client = cast(LPTrackerDirectAPIClient, object())
    with pytest.raises(ValueError, match="lead_id must be positive"):
        LPTrackerCommentSink(dummy_client, lead_id=0)
    with pytest.raises(ValueError, match="subject must not be empty"):
        LPTrackerCommentSink(
            dummy_client,
            lead_id=1,
            subject=" ",
        )
