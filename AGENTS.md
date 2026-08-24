# Untether — Agent Instructions

Telegram bridge for AI coding agents. Control Claude Code, Codex, OpenCode, Pi, Gemini CLI, and Amp from your phone or any device — agents run on your machine in the background while you're away from the terminal. Features interactive permissions, voice input, cost tracking, and live progress streaming.

## Architecture

```
Telegram <-> TelegramPresenter <-> RunnerBridge <-> Runner (claude/codex/opencode/pi/gemini/amp)
                                       |
                                  ProgressTracker
```

- **Runners** (`src/untether/runners/`) — engine-specific subprocess managers
- **RunnerBridge** (`src/untether/runner_bridge.py`) — connects runners to Telegram presenter
- **TelegramPresenter** (`src/untether/telegram/bridge.py`) — renders progress, inline keyboards, answers
- **Commands** (`src/untether/telegram/commands/`) — command/callback handlers
- **Schemas** (`src/untether/schemas/`) — msgspec structs for JSONL parsing

## Key conventions

- Python 3.12+, anyio for async, msgspec for JSONL, structlog for logging
- Ruff for linting (`uv run ruff check src/`), pytest with 80% coverage threshold
- Australian English in user-facing text (realise, colour, behaviour, licence)
- Conventional commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`
- Feature branches: `feature/*`, `fix/*`, `docs/*`

## Runner 3-event contract

Every run MUST emit exactly:
1. `StartedEvent` — once, when session ID is known
2. `ActionEvent(s)` — zero or more
3. `CompletedEvent` — exactly once, always final

Use `EventFactory` for event construction. Never construct event dataclasses directly.

## Telegram transport rules

- ALL writes go through `TelegramOutbox` (never call Bot API directly)
- Callback data max 64 bytes, format: `prefix:action:id`
- Call `answerCallbackQuery` promptly to clear button spinners
- Message limit 4096 chars; Untether splits long responses across multiple messages by default

## LPTracker BotFather live-operation boundary

For the LPTracker native-audio deployment, the signed-in Telegram account is
not a general workspace. The only permitted account-side workflow is:

1. the user personally completes QR/OTP/2FA authentication;
2. open the verified `@BotFather` chat;
3. create exactly one new dedicated feedback bot after action-time confirmation;
4. open that newly created bot only to complete a harmless private acceptance
   test.

Do not open, read, reply to, search, forward, delete, or modify any other chat,
contact, group, channel, profile, device, privacy setting, or existing bot. Do
not revoke or rotate any existing bot. A username collision may be resolved
inside the same creation flow, but starting a second successful bot creation is
out of scope. Never print, commit, log, or persist the token anywhere except the
dedicated local `0600` runtime config. Native audio must remain one-owner,
private-chat-only, voice-only, exact-task-bound, and free of Telegram commands,
files, topics, triggers, and external transcription providers.

## Testing

```sh
uv run pytest                    # all tests
uv run pytest tests/test_*.py -x # specific file
```

- Use stub subprocess runners with fake CLI scripts
- Use `FakeTransport` protocol doubles (not real Telegram clients)
- Verify 3-event contract in all runner tests

## Commands

| Command | Description |
|---------|-------------|
| `/cancel` | Stop the running agent |
| `/agent` | Show or set engine for this chat |
| `/model` | Override the model for an engine |
| `/planmode` | Toggle plan mode (on/auto/off) |
| `/usage` | Show API costs for the current session |
| `/stats` | Per-engine session statistics (today/week/all-time) |
| `/auth` | Codex device re-authentication |
| `/export` | Export session transcript |
| `/browse` | Browse project files |
| `/config` | Interactive settings menu |
| `/verbose` | Toggle verbose progress mode |
| `/restart` | Gracefully restart Untether |

## Before committing

```sh
uv run ruff check src/
uv run pytest
uv lock --check
```
