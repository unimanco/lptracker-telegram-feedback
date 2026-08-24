"""Durable Telegram feedback inbox with an optional LPTracker comment mirror.

The module is deliberately independent from the Telegram loop and application
settings.  Callers record a completed transcription first, then optionally
mirror it to a dedicated LPTracker lead.  A stable marker makes an ambiguous
network failure recoverable without blindly repeating the write.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, cast

import anyio
import httpx
from pydantic import SecretStr

_TELEGRAM_AUDIO_TEMP_PREFIX = "untether-telegram-voice-"
_TELEGRAM_AUDIO_TEMP_SUFFIX = ".ogg"


class FeedbackStatus(StrEnum):
    """Persisted processing state for one Telegram voice transcription."""

    TRANSCRIBED = "transcribed"
    MIRRORED = "mirrored"
    FAILED = "failed"


class AudioJobStatus(StrEnum):
    """Durable lifecycle for audio delegated to an external agent runtime."""

    RECEIVED = "received"
    DISPATCHING = "dispatching"
    COMPLETED = "completed"
    UNKNOWN = "unknown"


class FeedbackConflictError(RuntimeError):
    """The same Telegram message was recorded with different content."""


class AudioJobStateError(RuntimeError):
    """An audio job transition would violate the no-blind-retry contract."""


class LPTrackerFeedbackError(RuntimeError):
    """Base class for sanitised LPTracker feedback errors."""


class LPTrackerAuthenticationError(LPTrackerFeedbackError):
    """LPTracker credentials are absent, invalid, or expired."""


class LPTrackerVerificationError(LPTrackerFeedbackError):
    """A comment write could not be verified by a fresh read."""


@dataclass(frozen=True, slots=True)
class FeedbackRecord:
    """One durable feedback item."""

    feedback_id: str
    telegram_chat_id: int
    telegram_message_id: int
    telegram_update_id: int
    telegram_sender_id: int
    subject: str
    transcript: str
    status: FeedbackStatus
    created_at: str
    updated_at: str
    lptracker_comment_id: str | None = None
    last_error: str | None = None
    agent_dispatched: bool = False
    agent_dispatched_at: str | None = None

    @property
    def marker(self) -> str:
        """Return the stable, non-PII marker embedded in LPTracker comments."""

        return f"[TGFB v1 id={self.feedback_id}]"


@dataclass(frozen=True, slots=True)
class MirrorReceipt:
    """Result returned by a feedback mirror."""

    comment_id: str | None
    already_present: bool


@dataclass(frozen=True, slots=True)
class InboxWrite:
    """Result of inserting or deduplicating one Telegram message."""

    record: FeedbackRecord
    duplicate: bool


@dataclass(frozen=True, slots=True)
class FeedbackPipelineReceipt:
    """Loop-facing result of durable intake and optional mirroring."""

    feedback_id: str
    duplicate: bool
    mirror_status: FeedbackStatus
    should_dispatch: bool


@dataclass(frozen=True, slots=True)
class AudioJobRecord:
    """A Telegram audio input persisted before dispatch to an agent runtime."""

    feedback_id: str
    telegram_chat_id: int
    telegram_message_id: int
    telegram_update_id: int
    telegram_sender_id: int
    subject: str
    audio_path: str
    audio_sha256: str
    status: AudioJobStatus
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class AudioJobWrite:
    """Result of inserting or deduplicating an audio input."""

    record: AudioJobRecord
    duplicate: bool


@dataclass(frozen=True, slots=True)
class AudioDispatchClaim:
    """Atomic decision about whether an audio job may be dispatched now."""

    record: AudioJobRecord
    should_dispatch: bool


@dataclass(frozen=True, slots=True)
class AudioIntakeReceipt:
    """Loop-facing result after durable audio intake and atomic dispatch claim."""

    feedback_id: str
    duplicate: bool
    status: AudioJobStatus
    should_dispatch: bool


class FeedbackMirror(Protocol):
    """Interface implemented by optional remote feedback sinks."""

    async def mirror(self, record: FeedbackRecord) -> MirrorReceipt:
        """Mirror ``record`` idempotently and return its remote identity."""


def make_feedback_id(telegram_chat_id: int, telegram_message_id: int) -> str:
    """Derive a stable feedback ID without exposing the Telegram chat ID."""

    source = f"telegram:v1:{int(telegram_chat_id)}:{int(telegram_message_id)}"
    digest = hashlib.sha256(source.encode()).hexdigest()
    return f"tgfb_{digest}"


class SQLiteFeedbackInbox:
    """Small durable inbox keyed by Telegram ``(chat_id, message_id)``."""

    _SCHEMA = """
        CREATE TABLE IF NOT EXISTS feedback_inbox (
            feedback_id TEXT PRIMARY KEY,
            telegram_chat_id INTEGER NOT NULL,
            telegram_message_id INTEGER NOT NULL,
            telegram_update_id INTEGER NOT NULL,
            telegram_sender_id INTEGER NOT NULL,
            subject TEXT NOT NULL,
            transcript TEXT NOT NULL,
            status TEXT NOT NULL CHECK (
                status IN ('transcribed', 'mirrored', 'failed')
            ),
            lptracker_comment_id TEXT,
            last_error TEXT,
            agent_dispatched INTEGER NOT NULL DEFAULT 0 CHECK (
                agent_dispatched IN (0, 1)
            ),
            agent_dispatched_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (telegram_chat_id, telegram_message_id)
        )
    """

    _AUDIO_SCHEMA = """
        CREATE TABLE IF NOT EXISTS feedback_audio_jobs (
            feedback_id TEXT PRIMARY KEY,
            telegram_chat_id INTEGER NOT NULL,
            telegram_message_id INTEGER NOT NULL,
            telegram_update_id INTEGER NOT NULL,
            telegram_sender_id INTEGER NOT NULL,
            subject TEXT NOT NULL,
            audio_path TEXT NOT NULL,
            audio_sha256 TEXT NOT NULL,
            status TEXT NOT NULL CHECK (
                status IN ('received', 'dispatching', 'completed', 'unknown')
            ),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (telegram_chat_id, telegram_message_id)
        )
    """

    def __init__(
        self,
        path: str | Path,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.path = (
            Path(path).expanduser() if str(path) != ":memory:" else Path(":memory:")
        )
        self._clock = clock or (lambda: datetime.now(UTC))
        if str(self.path) != ":memory:":
            parent_was_missing = not self.path.parent.exists()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            parent_metadata = self.path.parent.lstat()
            if self.path.parent.is_symlink() or not stat.S_ISDIR(
                parent_metadata.st_mode
            ):
                raise ValueError("feedback inbox parent must be a real local directory")
            if parent_was_missing:
                self.path.parent.chmod(0o700)
                parent_metadata = self.path.parent.lstat()
            getuid = getattr(os, "getuid", None)
            if getuid is not None and parent_metadata.st_uid != getuid():
                raise ValueError("feedback inbox parent must be owned by this user")
            if stat.S_IMODE(parent_metadata.st_mode) & 0o077:
                raise ValueError(
                    "feedback inbox parent must not grant group or other permissions"
                )
            try:
                existing_metadata = self.path.lstat()
            except FileNotFoundError:
                existing_metadata = None
            if existing_metadata is not None and (
                self.path.is_symlink() or not stat.S_ISREG(existing_metadata.st_mode)
            ):
                raise ValueError(
                    "feedback inbox must be a private regular file, not a "
                    "directory or symbolic link"
                )
            flags = os.O_RDWR | os.O_CREAT
            flags |= getattr(os, "O_NOFOLLOW", 0)
            try:
                descriptor = os.open(self.path, flags, 0o600)
            except OSError as exc:
                raise ValueError(
                    "feedback inbox must be a private regular file, not a "
                    "directory or symbolic link"
                ) from exc
            try:
                metadata = os.fstat(descriptor)
                if not stat.S_ISREG(metadata.st_mode):
                    raise ValueError("feedback inbox must be a regular file")
                if getuid is not None and metadata.st_uid != getuid():
                    raise ValueError("feedback inbox must be owned by this user")
                os.fchmod(descriptor, 0o600)
            finally:
                os.close(descriptor)
        self._connection = sqlite3.connect(str(self.path), timeout=5.0)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA busy_timeout = 5000")
        if str(self.path) != ":memory:":
            self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute(self._SCHEMA)
        self._connection.execute(self._AUDIO_SCHEMA)
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> SQLiteFeedbackInbox:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def record_transcript(
        self,
        *,
        telegram_chat_id: int,
        telegram_message_id: int,
        telegram_update_id: int,
        telegram_sender_id: int,
        subject: str,
        transcript: str,
    ) -> InboxWrite:
        """Insert a transcript once and return the existing row on redelivery."""

        chat_id = int(telegram_chat_id)
        message_id = int(telegram_message_id)
        update_id = int(telegram_update_id)
        sender_id = int(telegram_sender_id)
        if chat_id == 0:
            raise ValueError("telegram_chat_id must be non-zero")
        if message_id <= 0:
            raise ValueError("telegram_message_id must be positive")
        if update_id < 0:
            raise ValueError("telegram_update_id must be non-negative")
        if sender_id <= 0:
            raise ValueError("telegram_sender_id must be positive")
        if not subject.strip():
            raise ValueError("subject must not be empty")
        if not transcript.strip():
            raise ValueError("transcript must not be empty")

        feedback_id = make_feedback_id(chat_id, message_id)
        timestamp = self._clock().astimezone(UTC).isoformat()
        with self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO feedback_inbox (
                    feedback_id,
                    telegram_chat_id,
                    telegram_message_id,
                    telegram_update_id,
                    telegram_sender_id,
                    subject,
                    transcript,
                    status,
                    created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (telegram_chat_id, telegram_message_id) DO NOTHING
                """,
                (
                    feedback_id,
                    chat_id,
                    message_id,
                    update_id,
                    sender_id,
                    subject,
                    transcript,
                    FeedbackStatus.TRANSCRIBED.value,
                    timestamp,
                    timestamp,
                ),
            )

        record = self.get_by_telegram(
            telegram_chat_id=chat_id,
            telegram_message_id=message_id,
        )
        if record is None:  # pragma: no cover - SQLite invariant guard
            raise RuntimeError("feedback insert did not produce a row")
        if (
            record.telegram_update_id != update_id
            or record.telegram_sender_id != sender_id
            or record.subject != subject
            or record.transcript != transcript
        ):
            raise FeedbackConflictError(
                "Telegram feedback was redelivered with different content or metadata"
            )
        return InboxWrite(record=record, duplicate=cursor.rowcount == 0)

    def record_audio_job(
        self,
        *,
        telegram_chat_id: int,
        telegram_message_id: int,
        telegram_update_id: int,
        telegram_sender_id: int,
        subject: str,
        audio_path: str | Path,
        audio_sha256: str,
    ) -> AudioJobWrite:
        """Persist audio metadata before any external agent call."""

        chat_id = int(telegram_chat_id)
        message_id = int(telegram_message_id)
        update_id = int(telegram_update_id)
        sender_id = int(telegram_sender_id)
        stored_audio_path = str(audio_path)
        stored_audio_sha256 = audio_sha256.strip().lower()
        if chat_id == 0:
            raise ValueError("telegram_chat_id must be non-zero")
        if message_id <= 0:
            raise ValueError("telegram_message_id must be positive")
        if update_id < 0:
            raise ValueError("telegram_update_id must be non-negative")
        if sender_id <= 0:
            raise ValueError("telegram_sender_id must be positive")
        if not subject.strip():
            raise ValueError("subject must not be empty")
        if not stored_audio_path.strip():
            raise ValueError("audio_path must not be empty")
        if len(stored_audio_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in stored_audio_sha256
        ):
            raise ValueError("audio_sha256 must be a 64-character hexadecimal digest")

        feedback_id = make_feedback_id(chat_id, message_id)
        timestamp = self._clock().astimezone(UTC).isoformat()
        with self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO feedback_audio_jobs (
                    feedback_id,
                    telegram_chat_id,
                    telegram_message_id,
                    telegram_update_id,
                    telegram_sender_id,
                    subject,
                    audio_path,
                    audio_sha256,
                    status,
                    created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (telegram_chat_id, telegram_message_id) DO NOTHING
                """,
                (
                    feedback_id,
                    chat_id,
                    message_id,
                    update_id,
                    sender_id,
                    subject,
                    stored_audio_path,
                    stored_audio_sha256,
                    AudioJobStatus.RECEIVED.value,
                    timestamp,
                    timestamp,
                ),
            )

        record = self.get_audio_job(feedback_id)
        if record is None:  # pragma: no cover - SQLite invariant guard
            raise RuntimeError("audio job insert did not produce a row")
        if (
            record.telegram_update_id != update_id
            or record.telegram_sender_id != sender_id
            or record.subject != subject
            or record.audio_sha256 != stored_audio_sha256
        ):
            raise FeedbackConflictError(
                "Telegram audio was redelivered with different content or metadata"
            )
        return AudioJobWrite(record=record, duplicate=cursor.rowcount == 0)

    def get_audio_job(self, feedback_id: str) -> AudioJobRecord | None:
        row = self._connection.execute(
            "SELECT * FROM feedback_audio_jobs WHERE feedback_id = ?",
            (feedback_id,),
        ).fetchone()
        return self._to_audio_record(row)

    def claim_audio_dispatch(self, feedback_id: str) -> AudioDispatchClaim:
        """Atomically claim only a newly received job for one external call."""

        timestamp = self._clock().astimezone(UTC).isoformat()
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE feedback_audio_jobs
                SET status = ?, updated_at = ?
                WHERE feedback_id = ? AND status = ?
                """,
                (
                    AudioJobStatus.DISPATCHING.value,
                    timestamp,
                    feedback_id,
                    AudioJobStatus.RECEIVED.value,
                ),
            )
        record = self.get_audio_job(feedback_id)
        if record is None:
            raise KeyError(feedback_id)
        return AudioDispatchClaim(record=record, should_dispatch=cursor.rowcount == 1)

    def mark_audio_completed(self, feedback_id: str) -> AudioJobRecord:
        """Accept a definite result, including one discovered after ``unknown``."""

        return self._transition_audio_job(
            feedback_id,
            target=AudioJobStatus.COMPLETED,
            allowed_from={AudioJobStatus.DISPATCHING, AudioJobStatus.UNKNOWN},
        )

    def mark_audio_unknown(self, feedback_id: str) -> AudioJobRecord:
        """Fence an ambiguous dispatch result against automatic retries."""

        return self._transition_audio_job(
            feedback_id,
            target=AudioJobStatus.UNKNOWN,
            allowed_from={AudioJobStatus.DISPATCHING},
        )

    def recover_dispatching_audio_as_unknown(self) -> int:
        """Fence crash-left jobs and remove their exact private temp files.

        Cleanup is deliberately narrow: only an absolute, owned, regular,
        non-symlink path with the Telegram downloader's generated name is
        unlinked.  Unsafe or already absent paths are left untouched, and no
        directory scan or glob is performed.
        """

        timestamp = self._clock().astimezone(UTC).isoformat()
        with self._connection:
            recovered_rows = self._connection.execute(
                """
                UPDATE feedback_audio_jobs
                SET status = ?, updated_at = ?
                WHERE status = ?
                RETURNING audio_path
                """,
                (
                    AudioJobStatus.UNKNOWN.value,
                    timestamp,
                    AudioJobStatus.DISPATCHING.value,
                ),
            ).fetchall()
            # Unlink before the DB commit: if the process crashes between the
            # two operations, SQLite rolls the row back to ``dispatching`` and
            # the next startup safely attempts the exact path again.
            for row in recovered_rows:
                self._unlink_recorded_temp_audio(str(row["audio_path"]))
        return len(recovered_rows)

    @staticmethod
    def _unlink_recorded_temp_audio(raw_path: str) -> bool:
        """Best-effort unlink of one exact downloader-owned temporary file."""

        path = Path(raw_path)
        if (
            not path.is_absolute()
            or not path.name.startswith(_TELEGRAM_AUDIO_TEMP_PREFIX)
            or path.suffix != _TELEGRAM_AUDIO_TEMP_SUFFIX
        ):
            return False
        try:
            metadata = path.lstat()
        except OSError:
            return False
        if not stat.S_ISREG(metadata.st_mode):
            return False
        getuid = getattr(os, "getuid", None)
        if getuid is not None and metadata.st_uid != getuid():
            return False
        try:
            path.unlink()
        except OSError:
            return False
        return True

    def _transition_audio_job(
        self,
        feedback_id: str,
        *,
        target: AudioJobStatus,
        allowed_from: set[AudioJobStatus],
    ) -> AudioJobRecord:
        current = self.get_audio_job(feedback_id)
        if current is None:
            raise KeyError(feedback_id)
        if current.status is target:
            return current
        if current.status not in allowed_from:
            raise AudioJobStateError(
                f"audio job cannot transition from {current.status} to {target}"
            )

        timestamp = self._clock().astimezone(UTC).isoformat()
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE feedback_audio_jobs
                SET status = ?, updated_at = ?
                WHERE feedback_id = ? AND status = ?
                """,
                (target.value, timestamp, feedback_id, current.status.value),
            )
        updated = self.get_audio_job(feedback_id)
        if updated is None:  # pragma: no cover - SQLite invariant guard
            raise RuntimeError("audio job transition lost its row")
        if cursor.rowcount != 1 and updated.status is not target:
            raise AudioJobStateError("audio job changed concurrently")
        return updated

    def get(self, feedback_id: str) -> FeedbackRecord | None:
        row = self._connection.execute(
            "SELECT * FROM feedback_inbox WHERE feedback_id = ?",
            (feedback_id,),
        ).fetchone()
        return self._to_record(row)

    def get_by_telegram(
        self,
        *,
        telegram_chat_id: int,
        telegram_message_id: int,
    ) -> FeedbackRecord | None:
        row = self._connection.execute(
            """
            SELECT * FROM feedback_inbox
            WHERE telegram_chat_id = ? AND telegram_message_id = ?
            """,
            (int(telegram_chat_id), int(telegram_message_id)),
        ).fetchone()
        return self._to_record(row)

    def list_records(
        self,
        *,
        status: FeedbackStatus | None = None,
        limit: int = 100,
    ) -> list[FeedbackRecord]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if status is None:
            rows = self._connection.execute(
                """
                SELECT * FROM feedback_inbox
                ORDER BY created_at, feedback_id
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT * FROM feedback_inbox
                WHERE status = ?
                ORDER BY created_at, feedback_id
                LIMIT ?
                """,
                (status.value, limit),
            ).fetchall()
        return [self._record_from_row(row) for row in rows]

    def mark_mirrored(
        self,
        feedback_id: str,
        *,
        comment_id: str | None,
    ) -> FeedbackRecord:
        return self._update_status(
            feedback_id,
            status=FeedbackStatus.MIRRORED,
            comment_id=comment_id,
            last_error=None,
        )

    def mark_failed(self, feedback_id: str, *, last_error: str) -> FeedbackRecord:
        return self._update_status(
            feedback_id,
            status=FeedbackStatus.FAILED,
            comment_id=None,
            last_error=last_error,
        )

    def mark_agent_dispatched(self, feedback_id: str) -> FeedbackRecord:
        """Persist that the agent dispatch completed; repeated calls are harmless."""

        timestamp = self._clock().astimezone(UTC).isoformat()
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE feedback_inbox
                SET agent_dispatched = 1,
                    agent_dispatched_at = COALESCE(agent_dispatched_at, ?),
                    updated_at = ?
                WHERE feedback_id = ?
                """,
                (timestamp, timestamp, feedback_id),
            )
        if cursor.rowcount != 1:
            raise KeyError(feedback_id)
        record = self.get(feedback_id)
        if record is None:  # pragma: no cover - SQLite invariant guard
            raise RuntimeError("feedback dispatch update lost its row")
        return record

    def _update_status(
        self,
        feedback_id: str,
        *,
        status: FeedbackStatus,
        comment_id: str | None,
        last_error: str | None,
    ) -> FeedbackRecord:
        timestamp = self._clock().astimezone(UTC).isoformat()
        with self._connection:
            cursor = self._connection.execute(
                """
                UPDATE feedback_inbox
                SET status = ?, lptracker_comment_id = ?, last_error = ?, updated_at = ?
                WHERE feedback_id = ?
                """,
                (status.value, comment_id, last_error, timestamp, feedback_id),
            )
        if cursor.rowcount != 1:
            raise KeyError(feedback_id)
        record = self.get(feedback_id)
        if record is None:  # pragma: no cover - SQLite invariant guard
            raise RuntimeError("feedback update lost its row")
        return record

    @staticmethod
    def _to_record(row: sqlite3.Row | None) -> FeedbackRecord | None:
        return None if row is None else SQLiteFeedbackInbox._record_from_row(row)

    @staticmethod
    def _to_audio_record(row: sqlite3.Row | None) -> AudioJobRecord | None:
        if row is None:
            return None
        return AudioJobRecord(
            feedback_id=str(row["feedback_id"]),
            telegram_chat_id=int(row["telegram_chat_id"]),
            telegram_message_id=int(row["telegram_message_id"]),
            telegram_update_id=int(row["telegram_update_id"]),
            telegram_sender_id=int(row["telegram_sender_id"]),
            subject=str(row["subject"]),
            audio_path=str(row["audio_path"]),
            audio_sha256=str(row["audio_sha256"]),
            status=AudioJobStatus(str(row["status"])),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> FeedbackRecord:
        return FeedbackRecord(
            feedback_id=str(row["feedback_id"]),
            telegram_chat_id=int(row["telegram_chat_id"]),
            telegram_message_id=int(row["telegram_message_id"]),
            telegram_update_id=int(row["telegram_update_id"]),
            telegram_sender_id=int(row["telegram_sender_id"]),
            subject=str(row["subject"]),
            transcript=str(row["transcript"]),
            status=FeedbackStatus(str(row["status"])),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            lptracker_comment_id=(
                str(row["lptracker_comment_id"])
                if row["lptracker_comment_id"] is not None
                else None
            ),
            last_error=(
                str(row["last_error"]) if row["last_error"] is not None else None
            ),
            agent_dispatched=bool(row["agent_dispatched"]),
            agent_dispatched_at=(
                str(row["agent_dispatched_at"])
                if row["agent_dispatched_at"] is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class LPTrackerCredentials:
    """Direct API credentials; secret values are redacted from ``repr``."""

    base_url: str = "https://direct.lptracker.ru"
    token: SecretStr | None = field(default=None, repr=False)
    login: SecretStr | None = field(default=None, repr=False)
    password: SecretStr | None = field(default=None, repr=False)
    service_name: str = "Untether LPTracker Feedback"
    timeout_seconds: float = 20.0

    def __post_init__(self) -> None:
        has_login = self.login is not None and bool(self.login.get_secret_value())
        has_password = self.password is not None
        if has_login != has_password:
            raise ValueError("LPTracker login and password must be provided together")
        if self.token is None and not (has_login and has_password):
            raise ValueError("LPTracker token or login/password is required")
        if self.timeout_seconds <= 0:
            raise ValueError("LPTracker timeout_seconds must be positive")


class LPTrackerDirectAPIClient:
    """Minimal Direct API client with one bounded authentication retry."""

    def __init__(
        self,
        credentials: LPTrackerCredentials,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._credentials = credentials
        self._token = credentials.token
        self._client = httpx.AsyncClient(
            base_url=credentials.base_url.rstrip("/") + "/",
            timeout=credentials.timeout_seconds,
            follow_redirects=False,
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> LPTrackerDirectAPIClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()

    async def list_comments(self, lead_id: int) -> list[dict[str, object]]:
        result = await self._request("GET", f"lead/{int(lead_id)}/comments")
        if not isinstance(result, list) or not all(
            isinstance(item, dict) for item in result
        ):
            raise LPTrackerFeedbackError(
                "LPTracker comments response has invalid shape"
            )
        return cast(list[dict[str, object]], result)

    async def add_comment(self, lead_id: int, text: str) -> dict[str, object]:
        result = await self._request(
            "POST",
            f"lead/{int(lead_id)}/comment",
            json={"text": text},
        )
        if not isinstance(result, dict):
            raise LPTrackerFeedbackError("LPTracker comment response has invalid shape")
        return cast(dict[str, object], result)

    async def _login_once(self) -> None:
        credentials = self._credentials
        if credentials.login is None or credentials.password is None:
            raise LPTrackerAuthenticationError(
                "LPTracker reauthentication is unavailable"
            )
        try:
            response = await self._client.post(
                "login",
                json={
                    "login": credentials.login.get_secret_value(),
                    "password": credentials.password.get_secret_value(),
                    "service": credentials.service_name,
                    "version": "1.0",
                },
            )
        except httpx.HTTPError as exc:
            raise LPTrackerAuthenticationError(
                "LPTracker authentication failed"
            ) from exc
        body = self._decode_json(response, authentication=True)
        if response.status_code >= 400 or not isinstance(body, dict):
            raise LPTrackerAuthenticationError("LPTracker authentication failed")
        result = body.get("result")
        token = result.get("token") if isinstance(result, dict) else None
        if body.get("status") != "success" or not isinstance(token, str) or not token:
            raise LPTrackerAuthenticationError("LPTracker authentication failed")
        self._token = SecretStr(token)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, object] | None = None,
    ) -> Any:
        if self._token is None:
            await self._login_once()

        for attempt in range(2):
            token = self._token
            if token is None:  # pragma: no cover - authentication invariant
                raise LPTrackerAuthenticationError("LPTracker authentication failed")
            try:
                response = await self._client.request(
                    method,
                    path.lstrip("/"),
                    headers={"token": token.get_secret_value()},
                    json=json,
                )
            except httpx.HTTPError as exc:
                # An ambiguous write failure is deliberately not retried here.
                raise LPTrackerFeedbackError("LPTracker request failed") from exc

            body = self._decode_json(response)
            if self._is_auth_failure(response, body):
                if attempt == 0 and self._credentials.login is not None:
                    await self._login_once()
                    continue
                raise LPTrackerAuthenticationError("LPTracker authentication failed")
            if response.status_code >= 400:
                raise LPTrackerFeedbackError(
                    f"LPTracker request failed with HTTP {response.status_code}"
                )
            if not isinstance(body, dict) or body.get("status") != "success":
                raise LPTrackerFeedbackError("LPTracker returned an application error")
            return body.get("result")

        raise LPTrackerAuthenticationError(  # pragma: no cover - loop invariant
            "LPTracker authentication failed"
        )

    @staticmethod
    def _decode_json(
        response: httpx.Response,
        *,
        authentication: bool = False,
    ) -> Any:
        try:
            return response.json()
        except ValueError as exc:
            error_type = (
                LPTrackerAuthenticationError
                if authentication
                else LPTrackerFeedbackError
            )
            raise error_type("LPTracker returned invalid JSON") from exc

    @staticmethod
    def _is_auth_failure(response: httpx.Response, body: Any) -> bool:
        if response.status_code in {401, 403}:
            return True
        if not isinstance(body, dict):
            return False
        errors = body.get("errors")
        if not isinstance(errors, list):
            return False
        return any(
            isinstance(item, dict) and str(item.get("code")) in {"401", "403"}
            for item in errors
        )


class LPTrackerCommentSink:
    """Idempotently mirror feedback as a comment on one dedicated lead."""

    def __init__(
        self,
        client: LPTrackerDirectAPIClient,
        *,
        lead_id: int,
        subject: str | None = None,
    ) -> None:
        if lead_id <= 0:
            raise ValueError("lead_id must be positive")
        if subject is not None and not subject.strip():
            raise ValueError("subject must not be empty")
        self._client = client
        self._lead_id = int(lead_id)
        self._subject = subject.strip() if subject is not None else None

    def render_comment(self, record: FeedbackRecord) -> str:
        return "\n".join(
            (
                record.marker,
                f"Объект: {self._subject or record.subject}",
                "Расшифровка:",
                record.transcript,
            )
        )

    async def mirror(self, record: FeedbackRecord) -> MirrorReceipt:
        expected_text = self.render_comment(record)
        comments = await self._client.list_comments(self._lead_id)
        existing_id = self._find_exact_comment(
            comments,
            marker=record.marker,
            expected_text=expected_text,
        )
        if existing_id is not None:
            return MirrorReceipt(comment_id=existing_id, already_present=True)

        # POST is attempted once.  Timeouts and 5xx responses are not retried;
        # a later pipeline call starts with the marker read above.
        await self._client.add_comment(self._lead_id, expected_text)

        fresh_comments = await self._client.list_comments(self._lead_id)
        comment_id = self._find_exact_comment(
            fresh_comments,
            marker=record.marker,
            expected_text=expected_text,
        )
        if comment_id is None:
            raise LPTrackerVerificationError(
                "LPTracker comment was not visible after a fresh read"
            )
        return MirrorReceipt(comment_id=comment_id, already_present=False)

    @staticmethod
    def _find_exact_comment(
        comments: list[dict[str, object]],
        *,
        marker: str,
        expected_text: str,
    ) -> str | None:
        marker_matches = [
            item
            for item in comments
            if isinstance(item.get("text"), str) and marker in str(item["text"])
        ]
        if not marker_matches:
            return None
        if len(marker_matches) != 1 or marker_matches[0].get("text") != expected_text:
            raise LPTrackerVerificationError(
                "LPTracker feedback marker is duplicated or has conflicting content"
            )
        comment_id = marker_matches[0].get("id")
        if comment_id is None:
            raise LPTrackerVerificationError("LPTracker comment is missing its ID")
        return str(comment_id)


class LPTrackerFeedbackPipeline:
    """Record transcripts durably and optionally mirror them to LPTracker."""

    def __init__(
        self,
        inbox: SQLiteFeedbackInbox,
        *,
        mirror: FeedbackMirror | None = None,
        dispatch_to_agent: bool = True,
        mirror_required: bool = False,
    ) -> None:
        if mirror_required and mirror is None:
            raise ValueError("mirror_required needs a configured feedback mirror")
        self._inbox = inbox
        self._mirror = mirror
        self._dispatch_to_agent = dispatch_to_agent
        self._mirror_required = mirror_required
        self._lock = anyio.Lock()

    async def record_audio_intake(
        self,
        chat_id: int,
        message_id: int,
        update_id: int,
        sender_id: int,
        subject: str,
        audio_path: str | Path,
        audio_sha256: str,
    ) -> AudioIntakeReceipt:
        """Persist audio, then atomically claim it before any App Server call."""

        async with self._lock:
            write = self._inbox.record_audio_job(
                telegram_chat_id=chat_id,
                telegram_message_id=message_id,
                telegram_update_id=update_id,
                telegram_sender_id=sender_id,
                subject=subject,
                audio_path=audio_path,
                audio_sha256=audio_sha256,
            )
            claim = self._inbox.claim_audio_dispatch(write.record.feedback_id)
            return AudioIntakeReceipt(
                feedback_id=claim.record.feedback_id,
                duplicate=write.duplicate,
                status=claim.record.status,
                should_dispatch=claim.should_dispatch,
            )

    def mark_audio_completed(self, feedback_id: str) -> AudioJobRecord:
        """Persist a definite App Server result."""

        return self._inbox.mark_audio_completed(feedback_id)

    def mark_audio_unknown(self, feedback_id: str) -> AudioJobRecord:
        """Fence an ambiguous App Server result against automatic retry."""

        return self._inbox.mark_audio_unknown(feedback_id)

    def recover_dispatching_audio_as_unknown(self) -> int:
        """Fence in-flight audio after startup recovery."""

        return self._inbox.recover_dispatching_audio_as_unknown()

    async def record_and_mirror(
        self,
        chat_id: int,
        message_id: int,
        update_id: int,
        sender_id: int,
        subject: str,
        transcript: str,
    ) -> FeedbackPipelineReceipt:
        """Persist first, then mirror once; failures remain available for retry."""

        async with self._lock:
            write = self._inbox.record_transcript(
                telegram_chat_id=chat_id,
                telegram_message_id=message_id,
                telegram_update_id=update_id,
                telegram_sender_id=sender_id,
                subject=subject,
                transcript=transcript,
            )
            record = write.record
            if (
                self._mirror is not None
                and record.status is not FeedbackStatus.MIRRORED
            ):
                try:
                    receipt = await self._mirror.mirror(record)
                except Exception as exc:  # noqa: BLE001 - store only a safe category
                    safe_error = f"{type(exc).__name__}: feedback mirror failed"
                    record = self._inbox.mark_failed(
                        record.feedback_id,
                        last_error=safe_error,
                    )
                else:
                    record = self._inbox.mark_mirrored(
                        record.feedback_id,
                        comment_id=receipt.comment_id,
                    )

            mirror_gate_passed = (
                not self._mirror_required or record.status is FeedbackStatus.MIRRORED
            )
            should_dispatch = (
                self._dispatch_to_agent
                and not record.agent_dispatched
                and mirror_gate_passed
            )
            return FeedbackPipelineReceipt(
                feedback_id=record.feedback_id,
                duplicate=write.duplicate,
                mirror_status=record.status,
                should_dispatch=should_dispatch,
            )

    def mark_agent_dispatched(self, feedback_id: str) -> FeedbackRecord:
        """Mark a successful agent hand-off so duplicates are not dispatched."""

        return self._inbox.mark_agent_dispatched(feedback_id)
