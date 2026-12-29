# cloudmini-bot

Non-sequential, multimodal Discord bot for **cloudmini 3.x**, packaged as a zero-exposed-port Docker worker for **Coolify**. The cloudmini endpoint accepts the existing `waddie/cloudmini-3.2-FP8` alias for 3.3.

## Features

- **Deadpan replies:** When someone teases mini directly with a short standalone question, the client can answer `yes` or `no` and react to its own reply with 💀 after the silence delay. This works in mention mode without opening the door to extra messages. Typing, a new message, the reaction cooldown, or disabling tools or silence follow-ups suppresses the skull. A custom `SYSTEM_PROMPT` bypasses this shortcut.

- **Native non-sequential group-chat timeline:** Coalesces rapid bursts into `[+Xs] [mK] author (replying to mJ): content` blocks with rolling context bounds (`MAX_HISTORY_TURNS`, `MAX_PROMPT_CHARS`).
- **Native cloudmini tools:**
  - `react(message_id, emoji)` — resolves explicit visible IDs, author names and reply links. Ambiguous names or missing targets are skipped. Silence ticks and explicit self-reaction requests can target the last bot bubble.
  - Automatic self-reactions are limited per channel to one per five bot replies. 💀 is eligible immediately; other emoji require 20 replies before the first and between uses. A multi-bubble reply counts once. Explicit requests and reactions to people are exempt.
  - `edit_message(message_id, new_content)` — edits one of its own previous messages (ownership-enforced).
  - `ignore()` — stays silent when a side conversation doesn't need a reply, without flashing a ghost typing indicator in `SHOW_TYPING=smart` mode.
  - Supports both OpenAI structured `tool_calls` (vLLM `--tool-call-parser gemma4`) and a raw Gemma 4 `<|tool_call>...<tool_call|>` fallback parser.
- **Human-paced multi-bubble delivery:** Splits casual multi-line replies into separate Discord messages with typing indicators between them (`SPLIT_NEWLINE_BUBBLES=true`), while preserving code blocks and markdown lists intact.
- **Silence continuation & double-texting:** Sends `[+Xs] (no new messages)` after speaking or reacting (up to `MAX_SILENCE_FOLLOWUPS`, cancelled immediately when any human starts typing or sends a message).
- **Multimodal vision:** Downloads and resizes image attachments/embeds (including first-frame animated GIFs) with Pillow and sends at most 1 active image per request to stay within vLLM's `image: 1` limit.
- **Custom meme GIFs (keyless):** `make_meme` tool and `/meme` command overlay captions on animated GIF templates with Pillow. Templates are discovered live from Imgflip's free animated list and Reddit GIFs via meme-api.com (with Reddit's public JSON as fallback) — no API keys. New templates are auto-described with the existing vision model, deduped by perceptual hash, and stored in a local library (`MEME_LIBRARY_DIR`). GIFs posted in chat are auto-ingested as templates, `/meme-add` adds one manually, `/memes` searches the library, and `/meme-discover` triggers a discovery cycle. Reactions on sent memes boost templates in search. Ambient memes are rate-limited by `MEME_COOLDOWN_SECONDS`; explicit requests bypass it. Requires `ffmpeg` (MP4→GIF) and a bold font in the image; mount a volume at `/app/data` to persist the library.
- **Focused replies:** Direct questions normally use text-only generation. Explicit read/OCR requests omit older chat from that request without erasing it. The bot checks standalone, directed two-integer sums, differences and products before posting.
- **Short-term recall:** When trimming by row count, the bot can carry forward up to two short human reminders or corrections from the oldest group. They stay within the character budget and expire as the window advances. Nothing is written to disk.
- **Mid-flight interruption queueing:** Messages that arrive while inference is running are queued into the immediate follow-up turn.
- **Safe by default:** Never pings `@everyone`, `@here`, or roles; runs as non-root UID 1000; exposes **zero ports** (no `EXPOSE`, no HTTP server).
- **Slash commands:** `/mode`, `/reset`, `/status`, `/ping`, `/meme`, `/meme-add`, `/memes`, and `/meme-discover`.

## Coolify Deployment

1. Create a new **Public / Private Repository** resource in Coolify pointing to `CloudWaddie/cloudmini-bot` (`main`, Build Pack: **Dockerfile**).
2. Leave **Domains** empty and **Ports Exposes** empty (this is a pure outbound Discord Gateway worker with no listening port).
3. In the Discord Developer Portal, enable **Message Content Intent** under *Bot -> Privileged Gateway Intents*, and invite the bot with `bot` + `applications.commands` scopes (Send Messages, Read Message History, Add Reactions).
4. Set environment variables in Coolify:

| Variable | Required | Default / Example | Notes |
| --- | --- | --- | --- |
| `DISCORD_TOKEN` | Yes | — | Discord bot token |
| `CLOUDMINI_API_URL` | Yes | `https://cloudmini.cloudwaddie.com/v1` | Aliases: `OPENAI_BASE_URL`, `API_URL` (trailing `/v1` optional) |
| `CLOUDMINI_API_KEY` | Yes | — | Aliases: `OPENAI_API_KEY`, `API_KEY` |
| `CLOUDMINI_MODEL` | No | `waddie/cloudmini-3.2-FP8` | Aliases: `OPENAI_MODEL`, `MODEL` |
| `SYSTEM_PROMPT` | No | *(blank)* | No system message unless you explicitly supply a prompt. |
| `RESPOND_MODE` | No | `ambient` | `ambient` (full group chat) or `mention` (`@mention` / replies / DMs only) |
| `ALLOWED_CHANNEL_IDS` | No | *(all visible)* | Comma-separated channel IDs (threads inherit parent channel ID) |
| `ALLOWED_GUILD_IDS` | No | *(all visible)* | Comma-separated server IDs |
| `ALLOW_DMS` | No | `true` | Allow direct messages |
| `SHOW_TYPING` | No | `smart` | `smart` (only when sending text), `always`, or `off` |
| `ENABLE_TOOLS` | No | `true` | Enable `react`, `edit_message`, `ignore`, `make_meme` |
| `ENABLE_VISION` | No | `true` | Enable image attachment/embed vision |
| `ENABLE_MEMES` | No | `true` | Enable meme GIF templates, discovery, and `make_meme` |
| `MEME_LIBRARY_DIR` | No | `data/memes` | Template library directory (mount a volume at `/app/data` in Docker) |
| `MEME_DISCOVERY_ENABLED` | No | `true` | Run the background discovery loop |
| `MEME_DISCOVERY_INTERVAL_MINUTES` | No | `180` | Minutes between discovery cycles |
| `MEME_SOURCES` | No | `imgflip,reddit` | Comma-separated keyless sources |
| `MEME_REDDIT_SUBREDDITS` | No | `MemeTemplatesOfficial,reactiongifs` | Subreddits scanned for GIF templates |
| `MEME_COOLDOWN_SECONDS` | No | `120` | Per-channel cooldown for unprompted memes |
| `MEME_AUTO_DESCRIBE` | No | `true` | Describe new templates with the vision model |
| `MEME_AUTO_INGEST` | No | `true` | Auto-add GIFs posted in chat as templates |
| `MEME_MAX_BYTES` | No | `900000` | Rendered GIF size cap |
| `ENABLE_SILENCE_FOLLOWUP` | No | `true` | Enable `[+Xs] (no new messages)` follow-up loop |
| `MODAL_PROXY_KEY` / `MODAL_PROXY_SECRET` | No | *(unset)* | Only needed if calling Modal directly instead of the Cloudflare Worker |

See [`.env.example`](.env.example) for all tuning knobs (debounce, silence delay, generation params, and timeouts).

## Local Development & Tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```
