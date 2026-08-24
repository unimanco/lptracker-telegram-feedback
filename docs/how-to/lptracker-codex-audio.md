# Send Telegram voice notes to one Codex task

This fork can deliver the original Telegram voice recording to one exact Codex
task. Codex receives the Telegram OGG as a stable App Server `localAudio` input,
so the primary path does not need OpenRouter, Whisper, or another transcription
API.

The intended LPTracker workflow is:

```text
Telegram voice note
  → private temporary OGG
  → durable SQLite intake and duplicate fence
  → codex app-server
  → thread/resume with the configured exact task id
  → turn/start with text + localAudio
  → result returned to Telegram
```

Use a dedicated Codex task for one business workflow, such as reviewing test
calls for the LPTracker voicebot “Лиза”. The task keeps its project context and
project instructions. The bridge does not use “last task” lookup and does not
create a new task for each recording.

## Requirements

- A Telegram bot token and exactly one `allowed_user_ids` entry. Its value must
  also be `chat_id`, binding the deployment to the owner's private chat.
- A local Codex CLI whose App Server schema supports `localAudio`. This fork is
  tested with Codex CLI 0.145.0.
- An existing, idle Codex task id. Do not commit this id or the bot token.
- The machine running Untether must have access to the same Codex account and
  local task store as the target task.

## Telegram account boundary

The authenticated Telegram account is used only to create this one bot through
the verified `@BotFather` chat and to open the newly created bot for a harmless
private acceptance test. The operator must not inspect or alter other chats,
contacts, groups, channels, account settings, devices, or existing bots.
QR/OTP/2FA is completed by the account owner. Creating the bot requires an
action-time confirmation that names the proposed display name and username.

The generated token is secret: never render it in a response, log, screenshot,
commit, fixture, or knowledge index. Store it only in the dedicated local
runtime config with mode `0600`. A username collision may be handled inside the
same BotFather creation flow; it does not authorise creation of a second bot.

You can check the installed protocol without starting a model turn:

```sh
codex --version
codex app-server generate-json-schema --out /tmp/codex-app-server-schema
rg 'localAudio' /tmp/codex-app-server-schema/v2/TurnStartParams.json
```

## Configuration

Keep this deployment isolated from any general Untether instance. Put its real
configuration at `~/.untether/lptracker-feedback/untether.toml`, keep the
directory at `0700` and the file at `0600`, and start it with that exact
`UNTETHER_CONFIG_PATH`:

```toml
default_engine = "codex"

[transports.telegram]
bot_token = "REPLACE_IN_PRIVATE_CONFIG"
chat_id = 123456789
allowed_user_ids = [123456789]
allow_any_user = false

voice_input_mode = "codex_audio"
voice_transcription = false
voice_max_bytes = 10485760
codex_audio_thread_id = "REPLACE_WITH_EXACT_CODEX_TASK_ID"
codex_audio_command = "codex"
codex_audio_timeout_seconds = 1800

# Explicit opt-in. With "process", voice notes received while the service was
# down are processed after restart. The default "discard" preserves upstream
# startup behaviour. Native mode ignores text and commands, so stale text is
# never replayed into Codex.
codex_audio_startup_backlog = "process"

[transports.telegram.lptracker_feedback]
enabled = true
inbox_path = "~/.untether/lptracker-feedback/feedback.sqlite3"
subject = "Лиза / тестовый звонок"
dispatch_to_agent = true

# Live CRM writes are intentionally off. In native audio mode the bound Codex
# task owns any LPTracker read/write work and must follow its normal approvals.
mirror_enabled = false
mirror_required = false
```

All native-audio fields and the feedback section are restart-only. Validate the
configuration and then restart the service:

```sh
chmod 700 ~/.untether/lptracker-feedback
chmod 600 ~/.untether/lptracker-feedback/untether.toml
UNTETHER_CONFIG_PATH=~/.untether/lptracker-feedback/untether.toml untether doctor
```

## Delivery and failure semantics

- Telegram metadata and the downloaded body are both checked against the
  configured size limit.
- The temporary OGG is created as a regular `0600` file and is removed after a
  terminal result.
- `(chat_id, message_id)` is recorded in SQLite before `turn/start`; duplicates
  do not create a second Codex turn.
- Configuration fails closed unless this is a stateless, single-owner private
  deployment with files, topics, cron/webhook triggers, public access, and the
  external transcription path disabled.
- Only one audio turn is dispatched at a time to the bound task.
- If the connection is lost after submission, the job becomes `unknown` and is
  not blindly retried. Check the Codex task before sending the recording again.
- The bridge never calls `turn/steer` or App Server shell-command methods.
- Interactive approval requests are declined by the bridge. The target task’s
  existing approval and sandbox policy is not overridden.

The final Codex response is returned to Telegram, truncated to a safe Telegram
message size. The full turn remains in the bound Codex task.

## LPTracker comment mirror (optional legacy path)

The fork also contains an opt-in Direct API comment sink for the existing
`transcribe` mode. It records the transcript first, uses a stable marker, reads
before writing, sends one POST, and verifies with a fresh GET. It is disabled by
default.

Direct mirroring is deliberately rejected in `codex_audio` mode because that
path has no separate structured transcript. For the “Лиза” workflow, let the
bound Codex task interpret the recording and perform LPTracker work under the
project’s existing human gates.

## Live acceptance

Do not call the integration live-ready until all of these are checked:

1. The bot belongs to the intended Telegram account; the sole allowlisted user
   id equals the private `chat_id`.
2. The exact target is the dedicated LPTracker/“Лиза” Codex task.
3. One harmless Russian voice fixture creates exactly one turn and returns its
   response to Telegram.
4. Restart replay creates no duplicate turn.
5. A forced App Server disconnect leaves an `unknown` job and does not retry.
6. No LPTracker write or test call occurs without the target task’s normal
   explicit approval and acceptance checks.
