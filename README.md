# cloudmini — isolated account client

This branch uses [discord.py-self](https://github.com/dolfies/discord.py-self) for a separate regular account. [Discord prohibits self-bots and may terminate the account](https://support.discord.com/hc/en-us/articles/115002192352). The supported bot integration stays on `main`. Do not install both clients in one Python environment: they share the `discord` import.

Only allow channels where participants consent to forwarding messages and images to the model endpoint. The client checks the signed-in account ID before opening the gateway, ignores its own messages, bots and webhooks, and requires an explicit channel list. It never requests message history.

## Features

- **Deadpan replies:** When someone teases mini directly with a short standalone question, the client can answer `yes` or `no` and react to its own reply with 💀 after the silence delay. This works in mention mode without opening the door to extra messages. Typing, a new message, the reaction cooldown, or disabling tools or silence follow-ups suppresses the skull. A custom `SYSTEM_PROMPT` bypasses this shortcut.

- **Native non-sequential group-chat timeline:** Coalesces rapid bursts into `[+Xs] [mK] author (replying to mJ): content` blocks with rolling context bounds (`MAX_HISTORY_TURNS`, `MAX_PROMPT_CHARS`).
- **Native cloudmini tools:**
  - `react(message_id, emoji)` — resolves explicit visible IDs, author names and reply links. Ambiguous names or missing targets are skipped. Silence ticks and explicit self-reaction requests can target the last bot bubble.
  - Automatic self-reactions are limited per channel to one per five bot replies. 💀 is eligible immediately; other emoji require 20 replies before the first and between uses. A multi-bubble reply counts once. Explicit requests and reactions to people are exempt.
  - `edit_message(message_id, new_content)` — edits one of its own previous messages (ownership-enforced).
  - `ignore()` — stays silent when a side conversation doesn't need a reply, without flashing a ghost typing indicator in `SHOW_TYPING=smart` mode.
  - Supports both OpenAI structured `tool_calls` (vLLM `--tool-call-parser gemma4`) and a raw Gemma 4 `<|tool_call>...<tool_call|>` fallback parser.
- **Native replies:** The first bubble replies without pinging the author. In a burst it targets the latest direct mention or reply to mini, otherwise the newest message. Later bubbles and silence follow-ups are sent without repeating the reference.
- **Human-paced multi-bubble delivery:** Splits casual multi-line replies into separate Discord messages with typing indicators between them (`SPLIT_NEWLINE_BUBBLES=true`), while preserving code blocks and markdown lists intact.
- **Silence continuation & double-texting:** Sends `[+Xs] (no new messages)` after speaking or reacting (up to `MAX_SILENCE_FOLLOWUPS`, cancelled immediately when any human starts typing or sends a message).
- **Multimodal vision:** Downloads and resizes image attachments/embeds (including first-frame animated GIFs) with Pillow and sends at most 1 active image per request to stay within vLLM's `image: 1` limit.
- **Focused replies:** Direct questions normally use text-only generation. Explicit read/OCR requests omit older chat from that request without erasing it. The bot checks standalone, directed two-integer sums, differences and products before posting.
- **Short-term recall:** When trimming by row count, the bot can carry forward up to two short human reminders or corrections from the oldest group. They stay within the character budget and expire as the window advances. Nothing is written to disk.
- **Mid-flight interruption queueing:** Messages that arrive while inference is running are queued into the immediate follow-up turn.
- **Delivery:** Suppresses mentions, runs as non-root UID 1000, and exposes **zero ports**.
- **Controls:** A separate trusted account can send `!mini mode mention`, `!mini mode ambient`, `!mini reset`, `!mini status` or `!mini ping` in an allowed channel. Replies are visible in that channel, not ephemeral. Leave `CONTROL_USER_ID` blank to disable. The dedicated account cannot control itself.

## Separate runtime configuration

Use a separate secret store. Do not supply `DISCORD_TOKEN` or `DISCORD_BOT_TOKEN`, paste credentials into chat, or put them in the repository. Keep the production bot on `main`.

| Variable | Required | Default / Example | Notes |
| --- | --- | --- | --- |
| `DISCORD_USER_TOKEN` | Yes | — | Dedicated account credential |
| `DISCORD_USER_ID` | Yes | — | Expected dedicated account ID |
| `CONTROL_USER_ID` | No | *(disabled)* | Separate controller account ID |
| `CLOUDMINI_API_URL` | Yes | `https://cloudmini.cloudwaddie.com/v1` | Aliases: `OPENAI_BASE_URL`, `API_URL` (trailing `/v1` optional) |
| `CLOUDMINI_API_KEY` | Yes | — | Aliases: `OPENAI_API_KEY`, `API_KEY` |
| `CLOUDMINI_MODEL` | No | `waddie/cloudmini-3.2-FP8` | Aliases: `OPENAI_MODEL`, `MODEL` |
| `SYSTEM_PROMPT` | No | *(blank)* | No system message unless you explicitly supply a prompt. |
| `RESPOND_MODE` | No | `ambient` | `ambient` (full group chat) or `mention` (servers and group DMs require an @mention or reply to mini; one-on-one DMs do not) |
| `ALLOWED_CHANNEL_IDS` | Yes | — | Exact comma-separated channel IDs, including individual threads and DMs |
| `ALLOWED_GUILD_IDS` | No | *(all visible)* | Comma-separated server IDs |
| `ALLOW_DMS` | No | `false` | Also permit explicitly listed DM channels |
| `SHOW_TYPING` | No | `smart` | `smart` (only when sending text), `always`, or `off` |
| `ENABLE_TOOLS` | No | `true` | Enable `react`, `edit_message`, `ignore` |
| `ENABLE_VISION` | No | `true` | Enable image attachment/embed vision |
| `ENABLE_SILENCE_FOLLOWUP` | No | `true` | Enable `[+Xs] (no new messages)` follow-up loop |
| `MODAL_PROXY_KEY` / `MODAL_PROXY_SECRET` | No | *(unset)* | Only needed if calling Modal directly instead of the Cloudflare Worker |

See [`.env.example`](.env.example) for all tuning knobs (debounce, silence delay, generation params, and timeouts).

## Local Development & Tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```
