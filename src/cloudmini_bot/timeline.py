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
SELF_REACTION_GAP = 5
OTHER_SELF_REACTION_GAP = 20
CONTEXT_ANCHOR_RE = re.compile(
    r"\b(?:remember (?:that |our |my |the )|small change|correction:|actually[, ]|moved to |changed to |is now )",
    re.IGNORECASE,
)


@dataclass
class TrackedMessage:
    short_id: str
    discord_id: int
    author: str
    content: str
    timestamp: float
    is_self: bool = False
    reply_to_short_id: str | None = None
    image_only: bool = False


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

    parts = CODE_SEGMENT_RE.split(out)
    for i in range(0, len(parts), 2):
        if strip_shortcodes:
            parts[i] = SHORTCODE_EMOJI_RE.sub("", parts[i])
        parts[i] = re.sub(r"\n{3,}", "\n\n", MULTI_SPACE_RE.sub(" ", parts[i]))
    return "".join(parts).strip()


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
        self._before_silence: list[dict[str, Any]] | None = None
        self._by_short_id: dict[str, TrackedMessage] = {}
        self._by_discord_id: dict[int, TrackedMessage] = {}
        self._last_bot_short_id: str | None = None
        self._last_human_short_id: str | None = None
        self._reply_count = 0
        self._next_self_reaction = 1
        self._next_other_self_reaction = OTHER_SELF_REACTION_GAP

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
        self._before_silence = None
        self._by_short_id.clear()
        self._by_discord_id.clear()
        self._last_bot_short_id = None
        self._last_human_short_id = None
        self._reply_count = 0
        self._next_self_reaction = 1
        self._next_other_self_reaction = OTHER_SELF_REACTION_GAP

    def _next_short_id(self) -> str:
        self._seq += 1
        return f"m{self._seq}"

    def _advance_clock(self, ts: float) -> None:
        self._last_event_ts = ts if self._last_event_ts is None else max(ts, self._last_event_ts)

    @staticmethod
    def _line(entry: TrackedMessage, previous: float | None, reply_to: str | None, active: bool = False) -> str:
        delta = 0 if previous is None else min(999, max(0, round(entry.timestamp - previous)))
        reply = f" (replying to {reply_to})" if reply_to else ""
        body = "look at this" if active and entry.image_only else entry.content
        return f"[+{delta}s] [{entry.short_id}] {entry.author}{reply}: {body}"

    def append_user_burst(
        self,
        incoming: list[IncomingMessage],
        *,
        image_note: str | None = None,
        image_source_id: int | None = None,
    ) -> str:
        """Append one or more human messages as a CloudMini timeline block."""
        if not incoming:
            return ""
        self.discard_silence_tick()
        if (
            self.idle_reset_seconds > 0
            and self._last_event_ts is not None
            and (incoming[0].timestamp - self._last_event_ts) >= self.idle_reset_seconds
        ):
            self.reset()

        if self._messages and self._messages[-1].get("name") == "ignore" and self._messages[-1]["role"] == "tool":
            del self._messages[-2:]
        self._compact_stale_tool_noise()
        lines: list[str] = []
        entries = []
        if image_source_id is None and image_note:
            image_source_id = incoming[-1].discord_id
        for msg in incoming:
            short_id = self._next_short_id()
            reply_short: str | None = None
            if msg.reply_to_discord_id is not None:
                ref = self._by_discord_id.get(msg.reply_to_discord_id)
                if ref is not None:
                    reply_short = ref.short_id

            author = sanitize_author_name(msg.author)
            body = format_discord_text(msg.content)
            has_img = bool(msg.image_attachments or msg.image_urls)
            image_only = not body and has_img
            if not body:
                body = "[shared an image]" if has_img else "[attachment]"

            tracked = TrackedMessage(
                short_id=short_id,
                discord_id=msg.discord_id,
                author=author,
                content=body,
                timestamp=msg.timestamp,
                is_self=False,
                reply_to_short_id=reply_short,
                image_only=image_only,
            )
            entries.append(tracked)
            lines.append(self._line(tracked, self._last_event_ts, reply_short))
            self._advance_clock(msg.timestamp)
            self._by_short_id[short_id] = tracked
            self._by_discord_id[msg.discord_id] = tracked
            self._last_human_short_id = short_id

        block = "\n".join(lines)
        if self._messages and self._messages[-1]["role"] == "user":
            prior = self._messages.pop()
            entries = prior["_entries"] + entries
            lines = prior["content"].split("\n") + lines
        used = len(lines[-1])
        start = len(lines) - 1
        while start and used + 1 + len(lines[start - 1]) <= self.max_prompt_chars:
            start -= 1
            used += 1 + len(lines[start])
        self._messages.append({
            "role": "user",
            "content": "\n".join(lines[start:])[:self.max_prompt_chars],
            "_entries": entries[start:],
            "_image_id": image_source_id,
        })
        self.trim()
        return block

    def append_silence_tick(self, elapsed_seconds: float, *, now: float | None = None) -> str:
        """Append a `[+Xs] (no new messages)` silence continuation turn."""
        self.discard_silence_tick()
        sec = max(1, int(round(elapsed_seconds)))
        block = f"[+{sec}s] (no new messages)"
        self._before_silence = self._messages
        tick = {"role": "user", "content": block, "_silence": True, "_time": time.time() if now is None else now}
        self._messages = [*self._messages, tick]
        self.trim()
        if len(self._messages) > self.max_turns or self._estimate_chars() > self.max_prompt_chars:
            self.discard_silence_tick()
            return ""
        return block

    def discard_silence_tick(self) -> None:
        if self._before_silence is not None:
            self._messages = self._before_silence
            self._before_silence = None

    def allows_auto_self_reaction(self, target: TrackedMessage, emoji: str) -> bool:
        if not self._before_silence or target is not self.last_bot_message:
            return False
        previous = self._before_silence[-1]
        if previous["role"] != "assistant" or not previous.get("content"):
            return False
        if self._reply_count < self._next_self_reaction:
            return False
        return emoji.rstrip("\ufe0f") == "💀" or self._reply_count >= self._next_other_self_reaction

    def record_auto_self_reaction(self, emoji: str) -> None:
        self._next_self_reaction = self._reply_count + SELF_REACTION_GAP
        if emoji.rstrip("\ufe0f") != "💀":
            self._next_other_self_reaction = self._reply_count + OTHER_SELF_REACTION_GAP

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
        self._before_silence = None
        self._advance_clock(ts)

        tracked: TrackedMessage | None = None
        items: list[tuple[int, str]] = []
        if sent_bubbles:
            items = sent_bubbles
        elif discord_id is not None:
            items = [(discord_id, content)]

        bubbles = []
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
            bubbles.append(tracked)

        if bubbles:
            self._reply_count += 1
        self._messages.append({"role": "assistant", "content": content, "_entries": bubbles or [content], "_time": ts})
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
        if name == "ignore" and self._before_silence is not None:
            self.discard_silence_tick()
            return
        self._before_silence = None
        ts = time.time() if timestamp is None else timestamp
        self._advance_clock(ts)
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
                "_time": ts,
            }
        )
        self.trim()

    def update_tracked_content(self, short_id: str, new_content: str) -> None:
        entry = self._by_short_id.get(short_id)
        if entry is not None:
            entry.content = new_content
            for message in self._messages:
                bubbles = message.get("_entries", [])
                if entry.is_self and any(b is entry for b in bubbles):
                    message["content"] = "\n".join(b if isinstance(b, str) else b.content for b in bubbles)
                    break

    def resolve_message(self, target_id: str) -> TrackedMessage | None:
        key = (target_id or "").strip().lower()
        if not key:
            return None
        if key.isdigit():
            key = f"m{key}"
        target = self.last_bot_message if key == "self" else self._by_short_id.get(key)
        if target and any(target is e for e in self.visible_messages()):
            return target
        return None

    def visible_messages(self) -> list[TrackedMessage]:
        return [
            entry for message in self._messages for entry in message.get("_entries", [])
            if isinstance(entry, TrackedMessage)
        ]

    def build_api_messages(
        self,
        *,
        system_prompt: str = "",
        active_image: PreparedImage | None = None,
        focus_ids: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Return OpenAI-format messages with at most one active image on the latest user turn."""
        out: list[dict[str, Any]] = []
        if system_prompt:
            out.append({"role": "system", "content": system_prompt})

        visible: set[str] = set()
        previous: float | None = None
        history = self._messages if focus_ids is None else self._messages[-1:]
        for idx, stored in enumerate(history):
            msg = {k: v for k, v in stored.items() if not k.startswith("_")}
            is_last = idx == len(history) - 1
            image_id = stored.get("_image_id") if is_last and active_image is not None else None
            lines = []
            for entry in stored.get("_entries", []):
                if not isinstance(entry, TrackedMessage):
                    continue
                if focus_ids is not None and entry.discord_id not in focus_ids:
                    continue
                if not entry.is_self:
                    ref = entry.reply_to_short_id
                    lines.append(self._line(entry, previous, ref if ref in visible else None, entry.discord_id == image_id))
                    previous = entry.timestamp if previous is None else max(previous, entry.timestamp)
                visible.add(entry.short_id)
            if lines:
                msg["content"] = "\n".join(lines)[:self.max_prompt_chars]
            if "_time" in stored:
                previous = stored["_time"] if previous is None else max(previous, stored["_time"])
            retained = image_id is None or any(
                e.discord_id == image_id and e.short_id in visible for e in stored["_entries"]
            )
            if is_last and active_image is not None and msg["role"] == "user" and retained:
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
                out.append(msg)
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

    def _drop_oldest_group(self, *, keep_context: bool = False) -> bool:
        """Drop the oldest logical turn group without breaking tool_call/tool pairs."""
        next_user = next(
            (i for i, m in enumerate(self._messages) if i and m["role"] == "user" and not m.get("_silence")),
            None,
        )
        if next_user is None:
            return False
        if keep_context and self._estimate_chars() <= self.max_prompt_chars:
            anchors = [
                e for e in self._messages[0].get("_entries", [])
                if self._seq - int(e.short_id[1:]) <= 32 and len(e.content) <= 160
                and "?" not in e.content and CONTEXT_ANCHOR_RE.search(e.content)
            ][-2:]
            if anchors:
                following = self._messages[next_user]
                prefix = "\n".join(self._line(e, None, None) for e in anchors)
                self._messages[next_user] = {
                    **following,
                    "_entries": anchors + following["_entries"],
                    "content": prefix + "\n" + following["content"],
                }
        del self._messages[:next_user]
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
                    m.get("_silence")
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
                    and (i + 2 == len(self._messages) or not self._messages[i + 2].get("_silence"))
                ):
                    i += 2
                    continue
            # Preserve strict user/assistant alternation if compacting placed two user or assistant turns adjacent.
            if out and out[-1]["role"] == m["role"] and m["role"] in ("user", "assistant"):
                if isinstance(out[-1].get("content"), str) and isinstance(m.get("content"), str):
                    out[-1] = {**out[-1], "content": f"{out[-1]['content']}\n{m['content']}"}
                    out[-1]["_entries"] = out[-1].get("_entries", []) + m.get("_entries", [])
                    if "_time" in m:
                        out[-1]["_time"] = m["_time"]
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
            if not self._drop_oldest_group(keep_context=True):
                break
        while len(self._messages) > 1 and self._estimate_chars() > self.max_prompt_chars:
            if not self._drop_oldest_group():
                break
        if len(self._by_short_id) > 250:
            keep = sorted(self._by_short_id.values(), key=lambda x: x.timestamp)[-200:]
            self._by_short_id = {m.short_id: m for m in keep}
            self._by_discord_id = {m.discord_id: m for m in keep}
