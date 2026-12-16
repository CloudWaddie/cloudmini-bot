"""Non-sequential multi-user channel timeline matching CloudMini 3.2's format.

Formats incoming bursts as:
    [+0s] [m1] alice: anyone down for val later
    [+3s] [m2] bob (replying to m1): yeah after 9

And silence continuation ticks as:
    [+2s] (no new messages)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .media import PreparedImage

DISCORD_CUSTOM_EMOJI_RE = re.compile(r"<a?:([a-zA-Z0-9_]{1,32}):\d+>")
SHORTCODE_EMOJI_RE = re.compile(r"(?<!\S):([a-zA-Z0-9_]{2,32}):(?!\S)")
CODE_SEGMENT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass
class TrackedMessage:
    short_id: str
    discord_id: int
    author: str
    content: str
    timestamp: float
    is_self: bool = False
    reply_to_short_id: str | None = None


@dataclass
class IncomingMessage:
    discord_id: int
    author: str
    content: str
    timestamp: float
    reply_to_discord_id: int | None = None
    mentioned_bot: bool = False
    replied_to_bot: bool = False
    image_urls: list[tuple[str, str]] = field(default_factory=list)
    image_attachments: list[Any] = field(default_factory=list)


def sanitize_author_name(name: str) -> str:
    cleaned = re.sub(r"[\r\n\t:]+", " ", (name or "user")).strip()
    cleaned = MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned[:32] or "user"


def format_discord_text(text: str) -> str:
    """Normalize incoming Discord text so custom emoji tags don't pollute prompts."""
    if not text:
        return ""
    out = DISCORD_CUSTOM_EMOJI_RE.sub(lambda m: f"[{m.group(1)}]", text)
    out = out.replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return " / ".join(lines) if len(lines) > 1 else (lines[0] if lines else "")


def sanitize_outgoing_text(text: str, *, strip_shortcodes: bool = True) -> str:
    """Strip leaked special tokens and stray Discord :shortcode: tokens outside code spans."""
    if not text:
        return ""
    out = text
    out = re.sub(r"<\|channel>thought[\s\S]*?<channel\|>", "", out)
    out = out.split("<turn|>")[0].split("<eos>")[0]
    out = DISCORD_CUSTOM_EMOJI_RE.sub("", out)

    if strip_shortcodes:
        parts = CODE_SEGMENT_RE.split(out)
        for i in range(0, len(parts), 2):
            parts[i] = SHORTCODE_EMOJI_RE.sub("", parts[i])
        out = "".join(parts)

    cleaned_lines = [MULTI_SPACE_RE.sub(" ", ln).strip() for ln in out.splitlines()]
    out = "\n".join(cleaned_lines)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


class ChannelTimeline:
    """Maintains rolling non-sequential chat history and short mK ID mappings for one channel."""

    def __init__(
        self,
        channel_id: int,
        *,
        max_turns: int = 18,
        max_prompt_chars: int = 4800,
        idle_reset_seconds: float = 1200.0,
    ) -> None:
        self.channel_id = channel_id
        self.max_turns = max_turns
        self.max_prompt_chars = max_prompt_chars
        self.idle_reset_seconds = idle_reset_seconds

        self._seq: int = 0
        self._tool_call_seq: int = 0
        self._last_event_ts: float | None = None
        self._messages: list[dict[str, Any]] = []
        self._by_short_id: dict[str, TrackedMessage] = {}
        self._by_discord_id: dict[int, TrackedMessage] = {}
        self._last_bot_short_id: str | None = None
        self._last_human_short_id: str | None = None

    @property
    def turn_count(self) -> int:
        return len(self._messages)

    @property
    def last_bot_message(self) -> TrackedMessage | None:
        if self._last_bot_short_id is None:
            return None
        return self._by_short_id.get(self._last_bot_short_id)

    @property
    def last_human_message(self) -> TrackedMessage | None:
        if self._last_human_short_id is None:
            return None
        return self._by_short_id.get(self._last_human_short_id)

    def reset(self) -> None:
        self._seq = 0
        self._tool_call_seq = 0
        self._last_event_ts = None
        self._messages.clear()
        self._by_short_id.clear()
        self._by_discord_id.clear()
        self._last_bot_short_id = None
        self._last_human_short_id = None

    def _next_short_id(self) -> str:
        self._seq += 1
        return f"m{self._seq}"

    def _delta_tag(self, ts: float) -> str:
        if self._last_event_ts is None:
            delta = 0
        else:
            delta = max(0, int(round(ts - self._last_event_ts)))
        delta = min(delta, 999)
        self._last_event_ts = ts
        return f"[+{delta}s]"

    def append_user_burst(
        self,
        incoming: list[IncomingMessage],
        *,
        image_note: str | None = None,
    ) -> str:
        """Append one or more human messages as a CloudMini timeline block."""
        if (
            incoming
            and self.idle_reset_seconds > 0
            and self._last_event_ts is not None
            and (incoming[0].timestamp - self._last_event_ts) >= self.idle_reset_seconds
        ):
            self.reset()

        self._compact_stale_tool_noise()
        lines: list[str] = []
        for idx, msg in enumerate(incoming):
            short_id = self._next_short_id()
            reply_short: str | None = None
            if msg.reply_to_discord_id is not None:
                ref = self._by_discord_id.get(msg.reply_to_discord_id)
                if ref is not None:
                    reply_short = ref.short_id

            author = sanitize_author_name(msg.author)
            body = format_discord_text(msg.content)
            has_img = bool(msg.image_attachments or msg.image_urls)
            if not body:
                if image_note and idx == len(incoming) - 1:
                    body = "look at this"
                elif has_img:
                    body = "[shared an image]"
                else:
                    body = "[attachment]"

            delta = self._delta_tag(msg.timestamp)
            reply_part = f" (replying to {reply_short})" if reply_short else ""
            line = f"{delta} [{short_id}] {author}{reply_part}: {body}"
            lines.append(line)

            tracked = TrackedMessage(
                short_id=short_id,
                discord_id=msg.discord_id,
                author=author,
                content=body,
                timestamp=msg.timestamp,
                is_self=False,
                reply_to_short_id=reply_short,
            )
            self._by_short_id[short_id] = tracked
            self._by_discord_id[msg.discord_id] = tracked
            self._last_human_short_id = short_id

        block = "\n".join(lines)
        if self._messages and self._messages[-1]["role"] == "user":
            self._messages[-1]["content"] = f"{self._messages[-1]['content']}\n{block}"
        else:
            self._messages.append({"role": "user", "content": block})

        self.trim()
        return block

    def append_silence_tick(self, elapsed_seconds: float, *, now: float | None = None) -> str:
        """Append a `[+Xs] (no new messages)` silence continuation turn."""
        sec = max(1, int(round(elapsed_seconds)))
        self._last_event_ts = time.time() if now is None else now
        block = f"[+{sec}s] (no new messages)"
        if self._messages and self._messages[-1]["role"] == "user":
            self._messages[-1]["content"] = f"{self._messages[-1]['content']}\n{block}"
        else:
            self._messages.append({"role": "user", "content": block})
        self.trim()
        return block

    def record_assistant_text(
        self,
        content: str,
        *,
        discord_id: int | None = None,
        sent_bubbles: list[tuple[int, str]] | None = None,
        author: str = "assistant",
        timestamp: float | None = None,
    ) -> TrackedMessage | None:
        ts = time.time() if timestamp is None else timestamp
        self._last_event_ts = ts
        self._messages.append({"role": "assistant", "content": content})

        tracked: TrackedMessage | None = None
        items: list[tuple[int, str]] = []
        if sent_bubbles:
            items = sent_bubbles
        elif discord_id is not None:
            items = [(discord_id, content)]

        for did, bubble_text in items:
            short_id = self._next_short_id()
            tracked = TrackedMessage(
                short_id=short_id,
                discord_id=did,
                author=author,
                content=bubble_text,
                timestamp=ts,
                is_self=True,
            )
            self._by_short_id[short_id] = tracked
            self._by_discord_id[did] = tracked
            self._last_bot_short_id = short_id

        self.trim()
        return tracked

    def record_assistant_tool_call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        tool_result: str = "ok",
        timestamp: float | None = None,
    ) -> None:
        ts = time.time() if timestamp is None else timestamp
        self._last_event_ts = ts
        # Roll back dead no-op `[+Xs] (no new messages)` -> `ignore()` silence ticks so they never bloat context.
        if (
            name == "ignore"
            and self._messages
            and self._messages[-1]["role"] == "user"
            and isinstance(self._messages[-1].get("content"), str)
            and self._messages[-1]["content"].strip().endswith("(no new messages)")
            and "\n" not in self._messages[-1]["content"].strip()
        ):
            self._messages.pop()
            return
        self._tool_call_seq += 1
        call_id = f"call_{self._tool_call_seq}"
        self._messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }
                ],
            }
        )
        self._messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": tool_result,
            }
        )
        self.trim()

    def update_tracked_content(self, short_id: str, new_content: str) -> None:
        entry = self._by_short_id.get(short_id)
        if entry is not None:
            entry.content = new_content

    def resolve_message(self, target_id: str) -> TrackedMessage | None:
        key = (target_id or "").strip().lower()
        if not key:
            return None
        if key == "self":
            return self.last_bot_message
        if key in self._by_short_id:
            return self._by_short_id[key]
        if key.isdigit():
            maybe = f"m{key}"
            if maybe in self._by_short_id:
                return self._by_short_id[maybe]
        return None

    def build_api_messages(
        self,
        *,
        system_prompt: str = "",
        active_image: PreparedImage | None = None,
    ) -> list[dict[str, Any]]:
        """Return OpenAI-format messages with at most one active image on the latest user turn."""
        out: list[dict[str, Any]] = []
        if system_prompt:
            out.append({"role": "system", "content": system_prompt})

        for idx, msg in enumerate(self._messages):
            is_last = idx == len(self._messages) - 1
            if is_last and active_image is not None and msg["role"] == "user":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": active_image.data_url}},
                            {"type": "text", "text": str(msg["content"])},
                        ],
                    }
                )
            else:
                out.append(dict(msg))
        return out

    def _estimate_chars(self) -> int:
        total = 0
        for m in self._messages:
            c = m.get("content")
            if isinstance(c, str):
                total += len(c)
            if "tool_calls" in m:
                total += len(json.dumps(m["tool_calls"], ensure_ascii=False))
        return total

    def _drop_oldest_group(self) -> bool:
        """Drop the oldest logical turn group without breaking tool_call/tool pairs."""
        if len(self._messages) <= 1:
            return False
        self._messages.pop(0)
        while len(self._messages) > 1 and self._messages[0]["role"] != "user":
            self._messages.pop(0)
        return True

    def _compact_stale_tool_noise(self, keep_recent: int = 4) -> None:
        """Drop old silence-tick tool triplets & stale ignore/react clutter outside recent tail."""
        if len(self._messages) <= keep_recent:
            return
        cutoff = len(self._messages) - keep_recent
        out: list[dict[str, Any]] = []
        i = 0
        while i < len(self._messages):
            m = self._messages[i]
            if i < cutoff:
                # Pattern 1: old pure `(no new messages)` user turn followed by assistant(tool_calls) + tool
                if (
                    m["role"] == "user"
                    and isinstance(m.get("content"), str)
                    and "(no new messages)" in m["content"]
                    and "\n" not in m["content"].strip()
                    and i + 2 < len(self._messages)
                    and self._messages[i + 1]["role"] == "assistant"
                    and "tool_calls" in self._messages[i + 1]
                    and self._messages[i + 2]["role"] == "tool"
                ):
                    i += 3
                    continue
                # Pattern 2: old standalone assistant(tool_calls) + tool pair
                if (
                    m["role"] == "assistant"
                    and "tool_calls" in m
                    and i + 1 < len(self._messages)
                    and self._messages[i + 1]["role"] == "tool"
                ):
                    i += 2
                    continue
            # Preserve strict user/assistant alternation if compacting placed two user or assistant turns adjacent.
            if out and out[-1]["role"] == m["role"] and m["role"] in ("user", "assistant"):
                if isinstance(out[-1].get("content"), str) and isinstance(m.get("content"), str):
                    out[-1] = {**out[-1], "content": f"{out[-1]['content']}\n{m['content']}"}
                    i += 1
                    continue
            out.append(m)
            i += 1
        # Never start history with an orphan assistant/tool turn.
        while len(out) > 1 and out[0]["role"] != "user":
            out.pop(0)
        self._messages = out

    def trim(self) -> None:
        while len(self._messages) > self.max_turns:
            if not self._drop_oldest_group():
                break
        while len(self._messages) > 1 and self._estimate_chars() > self.max_prompt_chars:
            if not self._drop_oldest_group():
                break
        if len(self._by_short_id) > 250:
            keep = sorted(self._by_short_id.values(), key=lambda x: x.timestamp)[-200:]
            self._by_short_id = {m.short_id: m for m in keep}
            self._by_discord_id = {m.discord_id: m for m in keep}
