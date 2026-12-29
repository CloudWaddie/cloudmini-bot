"""Discord client implementing CloudMini 3.2 non-sequential group-chat behavior."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import discord
import httpx
from discord import app_commands

from .config import BotConfig
from .llm import CloudMiniClient, LLMResult, ParsedToolCall
from .media import PreparedImage, encode_image_bytes, fetch_and_prepare_image, is_image_attachment
from .memes import (
    DiscoveryResult,
    MemeDiscoverer,
    MemeLibrary,
    MemeTemplate,
    describe_template,
    derive_tags,
    is_gif_attachment,
    render_meme,
    safe_filename,
    sanitize_meme_text,
    upload_template_id,
)
from .timeline import ChannelTimeline, IncomingMessage, sanitize_outgoing_text

logger = logging.getLogger(__name__)

SAFE_MENTIONS = discord.AllowedMentions(
    everyone=False,
    roles=False,
    users=True,
    replied_user=False,
)

SHORTCODE_TO_UNICODE = {
    ":skull:": "💀",
    ":joy:": "😂",
    ":sob:": "😭",
    ":fire:": "🔥",
    ":100:": "💯",
    ":eyes:": "👀",
    ":thumbsup:": "👍",
    ":+1:": "👍",
    ":thumbsdown:": "👎",
    ":heart:": "❤️",
    ":clown:": "🤡",
    ":saluting_face:": "🫡",
    ":melting_face:": "🫠",
    ":pray:": "🙏",
    ":thinking:": "🤔",
}


def normalize_reaction_emoji(raw: str) -> str | None:
    s = (raw or "").strip()
    if not s:
        return None
    low = s.lower()
    if low in SHORTCODE_TO_UNICODE:
        return SHORTCODE_TO_UNICODE[low]
    if (s.startswith(":") and s.endswith(":")) or " " in s or len(s) > 16:
        return None
    return s


def split_discord_message(text: str, limit: int = 2000) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    return [c for c in chunks if c]


_STRUCTURED_LINE_RE = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+|#{1,6}\s+|\||>\s+)")
_IMAGE_QUESTION_RE = re.compile(
    r"(\?|\b(?:what|read|ocr|transcribe|extract|explain|describe|translate|who|where|how|why|check|tell me|can you see|does this say)\b)",
    re.IGNORECASE,
)
_REACTION_RE = re.compile(r"\b(?:react(?:ion)?|(?:self[- ])?skull|(?:add|put|drop)\b.{1,40}?\b(?:on|to))\b", re.I)
_SELF_RE = re.compile(r"\b(?:yourself|your (?:own|last|message|msg|reply)|self[- ]skull|react to self)\b", re.I)
_TARGET_RE = re.compile(r"\b(?:react(?: with .{1,24}?)? to|(?:add|put|drop)\b.{1,40}?\b(?:on|to))\s+(.+)", re.I)
_BOT_NAME_RE = re.compile(r"^(?:(?:yo|hey|hi)[ ,]+)?@?(?:mini|cloudmini)\b", re.I)
_TEASE_RE = re.compile(
    r"(?:(?:bro|mate|be honest)[, ]+)?(?:(?:are|r) )?(?:you|u) "
    r"(?:actually |really |fully )?(?:cooked|washed|broken|stupid|dumb|autistic|a clown|a bot in denial|taking the piss)"
    r"(?: (?:bro|mate|lmao|lol|fr))?[?!. ]*(?:💀|😭)?",
    re.I,
)
_NO_BRAIN_RE = re.compile(
    r"do (?:you|u) (?:even )?(?:have a brain|think before (?:you|u) (?:speak|type)|read before (?:you|u) reply)[?!. ]*",
    re.I,
)
_QUESTION_RE = re.compile(r"\?|\b(?:what|which|how|when|where|why|who|can you|could you|explain|tell me|calculate)\b", re.I)
_STOP_RE = re.compile(r"\b(?:no need (?:for more|to (?:reply|respond))|that['’]?s all|then stop|stop replying)\b", re.I)
_INTEGER_QUESTION_RE = re.compile(
    r"(?:what(?:['’]?s| is)|how much is|calculate)\s+([+-]?\d{1,12})\s*"
    r"(plus|minus|times|[+*×-])\s*([+-]?\d{1,12})[?!. ]*", re.I,
)
_MEME_REQUEST_RE = re.compile(
    r"\b(?:make|create|send|generate|caption|add|turn)\b.{0,40}\b(?:meme|gif|template)\b"
    r"|\b(?:meme|gif)\s+this\b|\bcaption\s+this\b",
    re.I,
)


def is_direct_image_question(burst: list[IncomingMessage]) -> bool:
    text = " ".join((m.content or "").strip() for m in burst if m.content).strip()
    if _MEME_REQUEST_RE.search(text):
        return False
    return bool(text and _IMAGE_QUESTION_RE.search(text))


def deadpan_reply(message: IncomingMessage, *, private: bool, display_name: str) -> str | None:
    text = message.content.strip()
    if message.image_urls or message.image_attachments:
        return None
    addressed = _BOT_NAME_RE.match(text)
    if not (addressed or message.mentioned_bot or message.replied_to_bot or private):
        return None
    if message.mentioned_bot and display_name and text.startswith("@" + display_name):
        text = text[len(display_name) + 1:]
    elif addressed:
        text = text[addressed.end():]
    text = " ".join(text.lstrip(" ,:").split())
    if _TEASE_RE.fullmatch(text):
        return "yes"
    if _NO_BRAIN_RE.fullmatch(text):
        return "no"
    return None


def wants_text(message: IncomingMessage) -> bool:
    text = message.content.strip()
    direct = message.mentioned_bot or message.replied_to_bot or _BOT_NAME_RE.search(text)
    return bool(direct and _QUESTION_RE.search(text) and not (
        _REACTION_RE.search(text)
        or _MEME_REQUEST_RE.search(text)
        or re.search(r"\b(?:edit|correct|fix your|ignore|skull)\b", text, re.I)
    ))


def check_arithmetic(message: IncomingMessage, answer: str) -> str:
    if not wants_text(message):
        return answer
    question = _BOT_NAME_RE.sub("", message.content.strip()).lstrip(" ,:")
    match = _INTEGER_QUESTION_RE.fullmatch(question)
    if not match:
        return answer
    left, op, right = match.groups()
    a, b = int(left), int(right)
    if op.lower() in ("plus", "+"):
        value = a + b
    elif op.lower() in ("minus", "-"):
        value = a - b
    else:
        value = a * b
    return answer if answer.rstrip(".! ") == str(value) else str(value)


def split_message_bubbles(
    text: str,
    *,
    split_newlines: bool = True,
    max_bubbles: int = 5,
    limit: int = 2000,
) -> list[str]:
    """Split casual multi-line chat replies into separate Discord bubbles without breaking code/lists."""
    if not text:
        return []
    if not split_newlines or "```" in text:
        return split_discord_message(text, limit=limit)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return split_discord_message(text, limit=limit)

    if any(_STRUCTURED_LINE_RE.match(ln) for ln in lines):
        return split_discord_message(text, limit=limit)

    cap = max(1, max_bubbles)
    if len(lines) > cap:
        grouped = lines[: cap - 1] + ["\n".join(lines[cap - 1 :])]
    else:
        grouped = lines

    bubbles: list[str] = []
    for item in grouped:
        bubbles.extend(split_discord_message(item, limit=limit))
    return bubbles


@dataclass
class ChannelRuntime:
    channel_id: int
    timeline: ChannelTimeline
    mode: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending: list[IncomingMessage] = field(default_factory=list)
    discord_messages: dict[int, discord.Message] = field(default_factory=dict)
    debounce_task: asyncio.Task[None] | None = None
    silence_task: asyncio.Task[None] | None = None
    silence_count: int = 0
    last_response_at: float = 0.0
    last_typing_at: float = 0.0
    last_meme_at: float = 0.0
    needs_followup_turn: bool = False

    def remember_discord_message(self, msg: discord.Message) -> None:
        self.discord_messages[msg.id] = msg
        if len(self.discord_messages) > 250:
            oldest_keys = list(self.discord_messages.keys())[:-200]
            for k in oldest_keys:
                self.discord_messages.pop(k, None)

    def reaction_target(self, proposed: str, burst: list[IncomingMessage] | None) -> str | None:
        if not burst:
            return proposed
        request = next((m for m in reversed(burst) if _REACTION_RE.search(m.content)), None)
        if request is not None:
            text = request.content
            match = _TARGET_RE.search(text)
            ids = set(re.findall(r"\bm\d+\b", (match[1] if match else text).lower()))
            if ids:
                return ids.pop() if len(ids) == 1 else None
            if _SELF_RE.search(text) and (not match or re.match(r"(?:your|yourself|self)\b", match[1], re.I)):
                return "self"
            visible = self.timeline.visible_messages()
            parent = next((m for m in visible if m.discord_id == request.reply_to_discord_id), None)
            if match:
                target = match[1].casefold().lstrip("@")
                if re.match(r"^(?:me|myself|my)\b", target):
                    return next((m.short_id for m in visible if m.discord_id == request.discord_id), None)
                if not re.match(r"^(?:this|that|it|the message)\b", target):
                    candidates = [
                        m for m in visible if not m.is_self and m.discord_id != request.discord_id
                        and re.match(re.escape(m.author.casefold()) + r"(?=$|[\s'’.,!?:])", target)
                    ]
                    if parent in candidates:
                        return parent.short_id
                    if not candidates:
                        return None
                    if len(candidates) > 1:
                        owners = [self.discord_messages.get(m.discord_id) for m in candidates]
                        if not all(owners) or len({msg.author.id for msg in owners if msg}) != 1:
                            return None
                    return candidates[-1].short_id
            if request.reply_to_discord_id is not None:
                return parent.short_id if parent else None
        if proposed.strip().lower() == "self":
            last = self.timeline.last_human_message
            return last.short_id if last else None
        return proposed

    def cancel_silence(self) -> None:
        if self.silence_task is not None and not self.silence_task.done():
            self.silence_task.cancel()
        self.silence_task = None

    def cancel_debounce(self) -> None:
        if self.debounce_task is not None and not self.debounce_task.done():
            self.debounce_task.cancel()
        self.debounce_task = None


class CloudMiniBot(discord.Client):
    def __init__(self, config: BotConfig) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.messages = True
        intents.guilds = True
        intents.dm_messages = True
        intents.typing = True
        super().__init__(intents=intents, allowed_mentions=SAFE_MENTIONS)

        self.config = config
        self.llm = CloudMiniClient(config)
        # Dedicated headerless client for downloading external embed images (never sends API keys).
        self._media_http = httpx.AsyncClient(
            headers={"User-Agent": "cloudmini-bot/1.0"},
            timeout=httpx.Timeout(connect=15.0, read=25.0, write=15.0, pool=15.0),
            follow_redirects=True,
        )
        self.tree = app_commands.CommandTree(self)
        self._channels: dict[int, ChannelRuntime] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._last_latency_ms: float | None = None
        self.memes: MemeLibrary | None = None
        self._discoverer: MemeDiscoverer | None = None
        if config.enable_memes:
            try:
                self.memes = MemeLibrary(config.meme_library_dir, max_templates=config.meme_max_templates)
                self._discoverer = MemeDiscoverer(self.memes, config, self._media_http)
            except Exception as exc:
                logger.warning("Meme library unavailable (%s); memes disabled", exc)
                self.memes = None
                self._discoverer = None
        self._discovery_lock = asyncio.Lock()
        self._meme_messages: dict[int, str] = {}
        self._register_slash_commands()

    def _get_runtime(self, channel_id: int) -> ChannelRuntime:
        rt = self._channels.get(channel_id)
        if rt is None:
            rt = ChannelRuntime(
                channel_id=channel_id,
                timeline=ChannelTimeline(
                    channel_id,
                    max_turns=self.config.max_history_turns,
                    max_prompt_chars=self.config.max_prompt_chars,
                    idle_reset_seconds=self.config.idle_reset_minutes * 60.0,
                ),
                mode=self.config.respond_mode,
            )
            self._channels[channel_id] = rt
        return rt

    def _track_task(self, task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    def _is_channel_allowed(self, channel: discord.abc.Messageable, guild: discord.Guild | None) -> bool:
        if guild is None:
            return self.config.allow_dms
        if self.config.allowed_guild_ids and guild.id not in self.config.allowed_guild_ids:
            return False
        if self.config.allowed_channel_ids:
            cid = getattr(channel, "id", None)
            parent_id = getattr(channel, "parent_id", None)
            if cid not in self.config.allowed_channel_ids and parent_id not in self.config.allowed_channel_ids:
                return False
        return True

    def _extract_image_sources(self, message: discord.Message) -> tuple[list[Any], list[tuple[str, str]]]:
        if not self.config.enable_vision:
            return [], []
        attachments: list[Any] = []
        urls: list[tuple[str, str]] = []
        for att in message.attachments:
            if is_image_attachment(att.content_type, att.filename):
                attachments.append(att)
                urls.append((att.url, att.filename or "image"))
        for emb in message.embeds:
            if emb.image and emb.image.url:
                urls.append((emb.image.url, "embed_image"))
            elif emb.thumbnail and emb.thumbnail.url and emb.type == "image":
                urls.append((emb.thumbnail.url, "embed_thumbnail"))
        return attachments, urls

    def _resolve_mentions(self, message: discord.Message) -> str:
        text = message.content or ""
        if self.user is not None:
            bot_name = self.user.display_name or self.user.name
            text = text.replace(f"<@{self.user.id}>", f"@{bot_name}")
            text = text.replace(f"<@!{self.user.id}>", f"@{bot_name}")
        for user in message.mentions:
            if self.user is not None and user.id == self.user.id:
                continue
            uname = user.display_name or user.name
            text = text.replace(f"<@{user.id}>", f"@{uname}")
            text = text.replace(f"<@!{user.id}>", f"@{uname}")
        for ch in message.channel_mentions:
            text = text.replace(f"<#{ch.id}>", f"#{ch.name}")
        for role in message.role_mentions:
            text = text.replace(f"<@&{role.id}>", f"@{role.name}")
        return text

    async def setup_hook(self) -> None:
        if self.config.sync_slash_commands:
            try:
                synced = await self.tree.sync()
                logger.info("Synced %d slash command(s)", len(synced))
            except Exception as exc:
                logger.warning("Slash command sync failed: %s", exc)
        if (
            self.config.enable_memes
            and self.config.meme_discovery_enabled
            and self._discoverer is not None
        ):
            self._track_task(asyncio.create_task(self._meme_discovery_loop()))

    async def on_ready(self) -> None:
        assert self.user is not None
        logger.info(
            "CloudMini bot online as %s (%d) | config=%s",
            self.user,
            self.user.id,
            self.config.redacted_summary(),
        )

    async def close(self) -> None:
        for rt in self._channels.values():
            rt.pending.clear()
            rt.cancel_debounce()
            rt.cancel_silence()
        for task in list(self._background_tasks):
            if not task.done():
                task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        await self._media_http.aclose()
        await self.llm.close()
        await super().close()

    async def on_typing(
        self,
        channel: discord.abc.Messageable,
        user: discord.User | discord.Member,
        when: Any,
    ) -> None:
        if user.bot:
            return
        cid = getattr(channel, "id", None)
        if cid is None:
            return
        rt = self._channels.get(cid)
        if rt is None:
            return
        rt.last_typing_at = time.monotonic()
        rt.cancel_silence()

    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent) -> None:
        if self.user is not None and payload.user_id == self.user.id:
            return
        template_id = self._meme_messages.get(payload.message_id)
        if template_id and self.memes is not None:
            self.memes.record_reaction(template_id)

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return
        if self.user is not None and message.author.id == self.user.id:
            return
        if not self._is_channel_allowed(message.channel, message.guild):
            return

        rt = self._get_runtime(message.channel.id)
        rt.remember_discord_message(message)
        rt.cancel_silence()
        rt.silence_count = 0

        if self.config.enable_memes and self.config.meme_auto_ingest and self.memes is not None:
            for att in message.attachments:
                if is_gif_attachment(getattr(att, "content_type", None), getattr(att, "filename", None)):
                    self._track_task(asyncio.create_task(self._ingest_gif_attachment(att, message)))

        is_dm = message.guild is None
        mentioned_bot = self.user is not None and self.user in message.mentions
        reply_to_id: int | None = None
        replied_to_bot = False
        if message.reference and message.reference.message_id:
            reply_to_id = message.reference.message_id
            ref_entry = rt.timeline._by_discord_id.get(reply_to_id)
            if ref_entry is not None and ref_entry.is_self:
                replied_to_bot = True
            elif (
                isinstance(message.reference.resolved, discord.Message)
                and self.user is not None
                and message.reference.resolved.author.id == self.user.id
            ):
                replied_to_bot = True

        img_atts, img_urls = self._extract_image_sources(message)
        incoming = IncomingMessage(
            discord_id=message.id,
            author=message.author.display_name or message.author.name,
            content=self._resolve_mentions(message),
            timestamp=message.created_at.timestamp() if message.created_at else time.time(),
            reply_to_discord_id=reply_to_id,
            mentioned_bot=mentioned_bot,
            replied_to_bot=replied_to_bot,
            image_urls=img_urls,
            image_attachments=img_atts,
        )

        # In mention mode inside guild channels, record room context without replying yet.
        if not is_dm and rt.mode == "mention" and not (mentioned_bot or replied_to_bot):
            if rt.pending:
                rt.pending.append(incoming)
                return
            async with rt.lock:
                rt.timeline.append_user_burst([incoming])
            return

        rt.pending.append(incoming)
        urgent = is_dm or mentioned_bot or replied_to_bot
        delay = self.config.mention_debounce_seconds if urgent else self.config.debounce_seconds

        if rt.lock.locked():
            rt.needs_followup_turn = True
            return

        self._schedule_debounce(message.channel, rt, delay)

    def _resume_pending(self, channel: discord.abc.Messageable, rt: ChannelRuntime) -> None:
        if rt.pending and rt.needs_followup_turn:
            rt.needs_followup_turn = False
            self._schedule_debounce(channel, rt, self.config.mention_debounce_seconds)

    def _schedule_debounce(
        self,
        channel: discord.abc.Messageable,
        rt: ChannelRuntime,
        delay: float,
    ) -> None:
        rt.cancel_debounce()

        async def _runner() -> None:
            try:
                if delay > 0:
                    await asyncio.sleep(delay)
                    if (
                        self.config.typing_extend_seconds > 0
                        and rt.mode == "ambient"
                        and (time.monotonic() - rt.last_typing_at) < 1.2
                        and not any(m.mentioned_bot or m.replied_to_bot for m in rt.pending)
                    ):
                        await asyncio.sleep(self.config.typing_extend_seconds)
                try:
                    await self._process_pending(channel, rt)
                finally:
                    self._resume_pending(channel, rt)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Unhandled error processing channel %d", rt.channel_id)

        rt.debounce_task = self._track_task(asyncio.create_task(_runner()))

    async def _prepare_latest_image(self, burst: list[IncomingMessage]) -> tuple[PreparedImage | None, int | None]:
        if not self.config.enable_vision:
            return None, None
        for msg in reversed(burst):
            # Prefer Discord's native attachment reader (authenticated cleanly, zero API-key leak).
            if msg.image_attachments:
                att = msg.image_attachments[-1]
                name = getattr(att, "filename", None) or "image"
                try:
                    if getattr(att, "size", 0) <= 12 * 1024 * 1024:
                        raw = await att.read()
                        prepared = encode_image_bytes(
                            raw,
                            max_edge=self.config.max_image_edge,
                            max_bytes=self.config.max_image_bytes,
                            source_name=name,
                        )
                        logger.info(
                            "Prepared Discord attachment %s (%dx%d, %d bytes, %s)",
                            name,
                            prepared.width,
                            prepared.height,
                            prepared.byte_size,
                            prepared.mime_type,
                        )
                        return prepared, msg.discord_id
                except Exception as exc:
                    logger.warning("Native att.read() failed for %s: %s; falling back to HTTP", name, exc)

            if msg.image_urls:
                url, name = msg.image_urls[-1]
                prepared = await fetch_and_prepare_image(
                    self._media_http,
                    url,
                    max_edge=self.config.max_image_edge,
                    max_bytes=self.config.max_image_bytes,
                    source_name=name,
                )
                if prepared is not None:
                    logger.info(
                        "Prepared external image %s (%dx%d, %d bytes, %s)",
                        name,
                        prepared.width,
                        prepared.height,
                        prepared.byte_size,
                        prepared.mime_type,
                    )
                    return prepared, msg.discord_id
        return None, None

    async def _process_pending(self, channel: discord.abc.Messageable, rt: ChannelRuntime) -> None:
        async with rt.lock:
            if not rt.pending:
                return

            since_last = time.monotonic() - rt.last_response_at
            if self.config.channel_cooldown_seconds > 0 and since_last < self.config.channel_cooldown_seconds:
                await asyncio.sleep(self.config.channel_cooldown_seconds - since_last)

            burst = rt.pending[:]
            rt.pending.clear()
            rt.needs_followup_turn = False

            active_image, image_source_id = await self._prepare_latest_image(burst)
            rt.timeline.append_user_burst(burst, image_source_id=image_source_id)
            if len(burst) == 1 and not self.config.system_prompt:
                joke = deadpan_reply(
                    burst[0],
                    private=getattr(channel, "type", None) == discord.ChannelType.private,
                    display_name=self.user.display_name if self.user else "",
                )
                if joke:
                    rt.last_response_at = time.monotonic()
                    await self._apply_llm_result(channel, rt, LLMResult(joke, None, 0), trigger_burst=burst)
                    if (
                        not rt.pending and rt.last_typing_at < rt.last_response_at
                        and self.config.enable_tools and self.config.enable_silence_followup
                        and self.config.max_silence_followups > 0
                    ):
                        self._schedule_silence_followup(channel, rt, skull_only=True)
                    return
            image_question = active_image is not None and is_direct_image_question(burst)
            focus = None
            if image_question:
                reads = {m.discord_id for m in burst if re.search(r"\b(?:read|ocr|transcribe|extract)\b", m.content, re.I)}
                if reads and image_source_id is not None:
                    focus = reads | {image_source_id}
            api_messages = rt.timeline.build_api_messages(
                system_prompt=self.config.system_prompt,
                active_image=active_image,
                focus_ids=focus,
            )

            use_tools = self.config.enable_tools and not (image_question or wants_text(burst[-1]))
            result = await self._call_llm_with_typing(channel, api_messages, include_tools=use_tools)
            if result is None:
                return

            rt.last_response_at = time.monotonic()
            spoke_or_acted = await self._apply_llm_result(channel, rt, result, trigger_burst=burst)

            if (
                not rt.pending
                and spoke_or_acted
                and not _STOP_RE.search(burst[-1].content)
                and self.config.enable_silence_followup
                and rt.mode == "ambient"
                and rt.silence_count < self.config.max_silence_followups
            ):
                self._schedule_silence_followup(channel, rt)

    def _schedule_silence_followup(
        self,
        channel: discord.abc.Messageable,
        rt: ChannelRuntime,
        *,
        skull_only: bool = False,
    ) -> None:
        rt.cancel_silence()
        wait_s = self.config.silence_followup_seconds

        async def _runner() -> None:
            try:
                await asyncio.sleep(wait_s)
                async with rt.lock:
                    if rt.pending:
                        return
                    if rt.silence_count >= self.config.max_silence_followups:
                        return
                    rt.silence_count += 1
                    if not rt.timeline.append_silence_tick(wait_s):
                        return
                    try:
                        if skull_only:
                            await self._execute_tool_call(
                                rt, ParsedToolCall("react", {"message_id": "self", "emoji": "💀"})
                            )
                            return
                        api_messages = rt.timeline.build_api_messages(system_prompt=self.config.system_prompt)
                        result = await self._call_llm_with_typing(channel, api_messages, allow_eager_typing=False)
                        if result is None:
                            return
                        rt.last_response_at = time.monotonic()
                        acted = await self._apply_llm_result(channel, rt, result, trigger_burst=None)
                    finally:
                        rt.timeline.discard_silence_tick()
                        self._resume_pending(channel, rt)
                    if not rt.pending and acted and rt.silence_count < self.config.max_silence_followups:
                        self._schedule_silence_followup(channel, rt)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Unhandled error in silence follow-up for channel %d", rt.channel_id)

        rt.silence_task = self._track_task(asyncio.create_task(_runner()))

    async def _call_llm_with_typing(
        self,
        channel: discord.abc.Messageable,
        api_messages: list[dict[str, Any]],
        *,
        allow_eager_typing: bool = True,
        include_tools: bool | None = None,
    ) -> LLMResult | None:
        tools_on = self.config.enable_tools if include_tools is None else include_tools
        try:
            if self.config.show_typing == "always" and allow_eager_typing:
                async with channel.typing():
                    result = await self.llm.complete(api_messages, include_tools=tools_on)
            else:
                result = await self.llm.complete(api_messages, include_tools=tools_on)
            self._last_latency_ms = result.latency_ms
            if not tools_on and result.tool_call is not None:
                logger.warning("Dropping tool call from text-only turn")
                return None
            return result
        except Exception as exc:
            logger.error("CloudMini API request failed: %s", exc)
            return None

    async def _apply_llm_result(
        self,
        channel: discord.abc.Messageable,
        rt: ChannelRuntime,
        result: LLMResult,
        *,
        trigger_burst: list[IncomingMessage] | None,
    ) -> bool:
        """Execute a tool call or send text. Returns True if bot spoke/acted (eligible for silence loop)."""
        if result.tool_call is not None:
            return await self._execute_tool_call(
                rt, result.tool_call, trigger_burst=trigger_burst, channel=channel
            )

        cleaned = sanitize_outgoing_text(
            result.text,
            strip_shortcodes=self.config.enable_custom_emoji_sanitize,
        )
        if trigger_burst:
            cleaned = check_arithmetic(trigger_burst[-1], cleaned)
        if not cleaned:
            return False

        reply_target: discord.Message | None = None
        if trigger_burst:
            direct = [m for m in trigger_burst if m.mentioned_bot or m.replied_to_bot]
            if direct and len(trigger_burst) > 1:
                reply_target = rt.discord_messages.get(direct[-1].discord_id)

        bubbles = split_message_bubbles(
            cleaned,
            split_newlines=self.config.split_newline_bubbles,
            max_bubbles=self.config.max_bubbles_per_turn,
        )
        sent_bubbles: list[tuple[int, str]] = []
        try:
            for idx, bubble in enumerate(bubbles):
                if idx == 0:
                    if self.config.show_typing == "smart":
                        pace = min(max(len(bubble) * 0.012, 0.2), 0.9)
                        try:
                            async with channel.typing():
                                await asyncio.sleep(pace)
                        except Exception:
                            pass
                else:
                    base_delay = self.config.bubble_delay_seconds
                    pace = min(base_delay * (1.0 + len(bubble) * 0.03), 1.35) if base_delay > 0 else 0.0
                    if pace > 0:
                        if self.config.show_typing != "off":
                            try:
                                async with channel.typing():
                                    await asyncio.sleep(pace)
                            except Exception:
                                await asyncio.sleep(pace)
                        else:
                            await asyncio.sleep(pace)
                kwargs: dict[str, Any] = {"allowed_mentions": SAFE_MENTIONS}
                if idx == 0 and reply_target is not None:
                    kwargs["reference"] = reply_target
                    kwargs["mention_author"] = False
                sent_msg = await channel.send(bubble, **kwargs)
                rt.remember_discord_message(sent_msg)
                sent_bubbles.append((sent_msg.id, bubble))
        finally:
            if sent_bubbles:
                rt.timeline.record_assistant_text(
                    "\n".join(text for _, text in sent_bubbles),
                    sent_bubbles=sent_bubbles,
                    author=self.user.display_name if self.user else "assistant",
                )
        # Skip silence follow-up on bare 1-word greetings, but allow it after real/multi-line replies so self-reacts work.
        short_greetings = {"hi", "hey", "hello", "yo", "sup", "hola", "heya", "ok", "okay", "k", "lol", "lmao"}
        brief = cleaned.lower().strip("!.? ")
        return brief not in short_greetings and not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", brief)

    async def _execute_tool_call(
        self,
        rt: ChannelRuntime,
        tc: ParsedToolCall,
        *,
        trigger_burst: list[IncomingMessage] | None = None,
        channel: discord.abc.Messageable | None = None,
    ) -> bool:
        if tc.name == "make_meme":
            return await self._execute_make_meme(rt, tc, trigger_burst=trigger_burst, channel=channel)

        if tc.name == "ignore":
            logger.info("Channel %d tool: ignore()", rt.channel_id)
            rt.timeline.record_assistant_tool_call("ignore", {}, tool_result="ok")
            return False

        if tc.name == "react":
            target_id = rt.reaction_target(str(tc.arguments.get("message_id", "")), trigger_burst)
            emoji = normalize_reaction_emoji(str(tc.arguments.get("emoji", "")))
            tracked = rt.timeline.resolve_message(target_id) if target_id else None
            if not trigger_burst and tracked is None:
                rt.timeline.discard_silence_tick()
                return False
            if emoji is None or tracked is None:
                logger.debug("Skipping invalid react target=%r emoji=%r", target_id, tc.arguments.get("emoji"))
                rt.timeline.record_assistant_tool_call("react", tc.arguments, tool_result="ignored")
                return False
            auto_self = tracked.is_self and not any(_REACTION_RE.search(m.content) for m in trigger_burst or ())
            if auto_self and not rt.timeline.allows_auto_self_reaction(tracked, emoji):
                rt.timeline.discard_silence_tick()
                return False
            dmsg = rt.discord_messages.get(tracked.discord_id)
            if dmsg is None:
                rt.timeline.record_assistant_tool_call("react", tc.arguments, tool_result="not_found")
                return False
            try:
                await dmsg.add_reaction(emoji)
                if auto_self:
                    rt.timeline.record_auto_self_reaction(emoji)
                logger.info("Channel %d tool: react(%s -> %s, %s)", rt.channel_id, target_id, tracked.short_id, emoji)
                rt.timeline.record_assistant_tool_call(
                    "react",
                    {"message_id": target_id, "emoji": emoji},
                    tool_result="ok",
                )
                return True
            except discord.HTTPException as exc:
                logger.warning("Failed to add reaction %r on %s: %s", emoji, target_id, exc)
                rt.timeline.record_assistant_tool_call("react", tc.arguments, tool_result="error")
                return False

        if tc.name == "edit_message":
            target_id = str(tc.arguments.get("message_id", ""))
            new_text = sanitize_outgoing_text(
                str(tc.arguments.get("new_content", "")),
                strip_shortcodes=self.config.enable_custom_emoji_sanitize,
            )
            tracked = rt.timeline.resolve_message(target_id)
            if not new_text or tracked is None or not tracked.is_self:
                logger.debug("Refusing edit_message target=%r (ownership/empty check)", target_id)
                rt.timeline.record_assistant_tool_call("edit_message", tc.arguments, tool_result="ignored")
                return False
            if new_text[:2000].strip() == tracked.content.strip():
                logger.info("Channel %d tool: edit_message(%s -> %s) skipped (no change)", rt.channel_id, target_id, tracked.short_id)
                rt.timeline.record_assistant_tool_call("edit_message", tc.arguments, tool_result="no_change")
                return False
            dmsg = rt.discord_messages.get(tracked.discord_id)
            if dmsg is None:
                rt.timeline.record_assistant_tool_call("edit_message", tc.arguments, tool_result="not_found")
                return False
            try:
                edited = await dmsg.edit(content=new_text[:2000], allowed_mentions=SAFE_MENTIONS)
                if edited is not None:
                    rt.remember_discord_message(edited)
                logger.info("Channel %d tool: edit_message(%s -> %s)", rt.channel_id, target_id, tracked.short_id)
                rt.timeline.update_tracked_content(tracked.short_id, new_text[:2000])
                rt.timeline.record_assistant_tool_call(
                    "edit_message",
                    {"message_id": target_id, "new_content": new_text[:2000]},
                    tool_result="ok",
                )
                return True
            except discord.HTTPException as exc:
                logger.warning("Failed to edit message %s: %s", target_id, exc)
                rt.timeline.record_assistant_tool_call("edit_message", tc.arguments, tool_result="error")
                return False

        return False

    @staticmethod
    def _split_meme_texts(raw: str, slot_count: int, *, max_chars: int = 80) -> list[str]:
        parts = [sanitize_meme_text(part, max_chars=max_chars) for part in str(raw or "").split("|")]
        parts = [part for part in parts if part]
        if not parts:
            return []
        if slot_count <= 1:
            return [" ".join(parts)[:max_chars]]
        return parts[:slot_count]

    def _render_template_gif(self, template: MemeTemplate, texts: list[str]) -> bytes | None:
        if self.memes is None:
            return None
        return render_meme(
            self.memes.path_for(template),
            template.slots,
            texts,
            max_width=self.config.meme_render_max_width,
            max_bytes=self.config.meme_max_bytes,
            font_path=self.config.meme_font_path,
        )

    async def _discover_memes(
        self,
        *,
        max_new: int | None = None,
        describe: bool = True,
    ) -> DiscoveryResult:
        if self._discoverer is None or self.memes is None:
            return DiscoveryResult()
        async with self._discovery_lock:
            result = await self._discoverer.discover(max_new=max_new)
        if describe and result.templates and self.config.meme_auto_describe:
            limit = self.config.meme_describe_max_per_cycle
            for template in result.templates[:limit]:
                try:
                    raw = await asyncio.to_thread(self.memes.path_for(template).read_bytes)
                except OSError:
                    continue
                description, tags = await describe_template(
                    self.llm,
                    raw,
                    fallback_name=template.name,
                    fallback_tags=template.tags,
                )
                if description != template.name or tags != template.tags:
                    self.memes.update_metadata(template.id, description=description, tags=tags)
        return result

    async def _meme_discovery_loop(self) -> None:
        try:
            await asyncio.sleep(self.config.meme_discovery_initial_delay_seconds)
            while True:
                try:
                    result = await self._discover_memes()
                    if result.added or result.errors:
                        logger.info(
                            "Meme discovery cycle: +%d added, %d skipped, %d errors (library=%d)",
                            result.added,
                            result.skipped,
                            result.errors,
                            len(self.memes) if self.memes else 0,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Meme discovery cycle failed")
                await asyncio.sleep(self.config.meme_discovery_interval_minutes * 60.0)
        except asyncio.CancelledError:
            return

    async def _ingest_gif_attachment(self, attachment: Any, message: discord.Message) -> None:
        if self.memes is None:
            return
        try:
            if getattr(attachment, "size", 0) > self.config.meme_max_download_bytes:
                return
            raw = await attachment.read()
        except Exception as exc:
            logger.debug("GIF attachment read failed: %s", exc)
            return
        filename = getattr(attachment, "filename", None) or "gif"
        name = Path(filename).stem[:60] or "uploaded gif"
        caption = sanitize_meme_text(message.content or "", max_chars=120)
        template = await asyncio.to_thread(
            self.memes.add,
            template_id=upload_template_id(raw),
            name=name,
            description=caption or name,
            tags=derive_tags(f"{name} {caption}"),
            source="upload",
            source_id="",
            gif_bytes=raw,
            box_count=2,
            max_width=self.config.meme_max_width,
            max_duration=self.config.meme_max_duration_seconds,
            max_bytes=self.config.meme_template_max_bytes,
        )
        if template is None:
            return
        logger.info("Auto-ingested GIF template %s (%s)", template.id, template.name)
        if self.config.meme_auto_describe:
            description, tags = await describe_template(
                self.llm,
                raw,
                fallback_name=template.name,
                fallback_tags=template.tags,
            )
            self.memes.update_metadata(template.id, description=description, tags=tags)

    async def _execute_make_meme(
        self,
        rt: ChannelRuntime,
        tc: ParsedToolCall,
        *,
        trigger_burst: list[IncomingMessage] | None,
        channel: discord.abc.Messageable | None,
    ) -> bool:
        if not self.config.enable_memes or self.memes is None or channel is None:
            rt.timeline.record_assistant_tool_call("make_meme", tc.arguments, tool_result="disabled")
            return False
        template_ref = str(tc.arguments.get("template", "")).strip()
        raw_text = str(tc.arguments.get("text", "")).strip()
        if not template_ref or not raw_text:
            rt.timeline.record_assistant_tool_call("make_meme", tc.arguments, tool_result="invalid")
            return False
        explicit = any(_MEME_REQUEST_RE.search(m.content or "") for m in (trigger_burst or []))
        now = time.monotonic()
        if not explicit and (now - rt.last_meme_at) < self.config.meme_cooldown_seconds:
            logger.info("Channel %d make_meme skipped (cooldown)", rt.channel_id)
            rt.timeline.record_assistant_tool_call("make_meme", tc.arguments, tool_result="cooldown")
            return False
        template = self.memes.resolve(template_ref)
        if template is None:
            await self._discover_memes(max_new=min(4, self.config.meme_discovery_max_new), describe=False)
            template = self.memes.resolve(template_ref)
        if template is None:
            fallback = self.memes.search("", limit=1)
            template = fallback[0] if fallback else None
        if template is None:
            rt.timeline.record_assistant_tool_call("make_meme", tc.arguments, tool_result="no_template")
            return False
        texts = self._split_meme_texts(raw_text, len(template.slots), max_chars=self.config.meme_max_text_chars)
        if not texts:
            rt.timeline.record_assistant_tool_call("make_meme", tc.arguments, tool_result="invalid")
            return False
        try:
            gif_bytes = await asyncio.to_thread(self._render_template_gif, template, texts)
        except Exception as exc:
            logger.warning("Meme render failed for %s: %s", template.id, exc)
            gif_bytes = None
        if not gif_bytes:
            rt.timeline.record_assistant_tool_call("make_meme", tc.arguments, tool_result="render_error")
            return False
        filename = f"{safe_filename(template.name)}.gif"
        try:
            sent = await channel.send(
                content=None,
                file=discord.File(io.BytesIO(gif_bytes), filename=filename),
                allowed_mentions=SAFE_MENTIONS,
            )
        except Exception as exc:
            logger.warning("Failed to send meme GIF %s: %s", template.id, exc)
            rt.timeline.record_assistant_tool_call("make_meme", tc.arguments, tool_result="send_error")
            return False
        rt.last_meme_at = time.monotonic()
        rt.remember_discord_message(sent)
        self._meme_messages[sent.id] = template.id
        if len(self._meme_messages) > 500:
            for key in list(self._meme_messages)[:100]:
                self._meme_messages.pop(key, None)
        self.memes.record_use(template.id)
        summary = " / ".join(texts)
        rt.timeline.record_assistant_tool_call(
            "make_meme",
            {"template": template.id, "text": raw_text},
            tool_result="ok",
        )
        rt.timeline.record_assistant_text(
            f'[sent a meme GIF: {template.name} — "{summary}"]',
            sent_bubbles=[(sent.id, f"[sent a meme GIF: {template.name}]")],
            author=self.user.display_name if self.user else "assistant",
        )
        logger.info("Channel %d tool: make_meme(%s, %s)", rt.channel_id, template.id, texts)
        return True

    @staticmethod
    def _can_manage(interaction: discord.Interaction) -> bool:
        if interaction.guild is None or not isinstance(interaction.user, discord.Member):
            return True
        perms = interaction.user.guild_permissions
        return bool(perms.manage_channels or perms.manage_guild or perms.administrator)

    def _register_slash_commands(self) -> None:
        @self.tree.command(name="reset", description="Clear cloudmini's rolling memory for this channel")
        async def cmd_reset(interaction: discord.Interaction) -> None:
            if interaction.channel is None:
                await interaction.response.send_message("No active channel.", ephemeral=True)
                return
            rt = self._get_runtime(interaction.channel.id)
            async with rt.lock:
                rt.cancel_debounce()
                rt.cancel_silence()
                rt.pending.clear()
                rt.discord_messages.clear()
                rt.timeline.reset()
                rt.silence_count = 0
            await interaction.response.send_message("Cleared channel context.", ephemeral=True)

        @self.tree.command(name="mode", description="Switch cloudmini between ambient group-chat and mention-only")
        @app_commands.describe(mode="ambient = full group chat with react/ignore; mention = @mentions/replies only")
        @app_commands.choices(
            mode=[
                app_commands.Choice(name="ambient (group chat)", value="ambient"),
                app_commands.Choice(name="mention (@mentions & replies only)", value="mention"),
            ]
        )
        async def cmd_mode(interaction: discord.Interaction, mode: app_commands.Choice[str]) -> None:
            if interaction.channel is None:
                await interaction.response.send_message("No active channel.", ephemeral=True)
                return
            if interaction.guild is not None and isinstance(interaction.user, discord.Member):
                perms = interaction.user.guild_permissions
                if not (perms.manage_channels or perms.manage_guild or perms.administrator):
                    await interaction.response.send_message(
                        "You need Manage Channels permission to change bot mode here.",
                        ephemeral=True,
                    )
                    return
            rt = self._get_runtime(interaction.channel.id)
            rt.mode = mode.value
            if rt.mode == "mention":
                rt.cancel_silence()
            await interaction.response.send_message(f"Channel mode set to **{rt.mode}**.", ephemeral=True)

        @self.tree.command(name="status", description="Show cloudmini model, mode, and channel stats")
        async def cmd_status(interaction: discord.Interaction) -> None:
            cid = interaction.channel.id if interaction.channel else 0
            rt = self._get_runtime(cid)
            lat = f"{self._last_latency_ms:.0f} ms" if self._last_latency_ms is not None else "n/a"
            tools_s = "on" if self.config.enable_tools else "off"
            vis_s = "on" if self.config.enable_vision else "off"
            sil_s = "on" if self.config.enable_silence_followup else "off"
            meme_s = f"on ({len(self.memes)} templates)" if self.memes is not None else "off"
            lines = [
                f"**Model:** `{self.config.model}`",
                f"**Mode:** `{rt.mode}`",
                f"**Tools:** `{tools_s}` | **Vision:** `{vis_s}` | **Silence loop:** `{sil_s}`",
                f"**Memes:** `{meme_s}`",
                f"**Channel turns in memory:** `{rt.timeline.turn_count}`",
                f"**Last API latency:** `{lat}`",
            ]
            await interaction.response.send_message("\n".join(lines), ephemeral=True)

        @self.tree.command(name="ping", description="Check cloudmini API connectivity and latency")
        async def cmd_ping(interaction: discord.Interaction) -> None:
            await interaction.response.defer(ephemeral=True)
            ok, ms, models, detail = await self.llm.health_check()
            if ok:
                model_note = ", ".join(models[:4]) if models else self.config.model
                await interaction.followup.send(
                    f"API reachable in **{ms:.0f} ms** (`{model_note}`).",
                    ephemeral=True,
                )
            else:
                await interaction.followup.send(
                    f"API check failed after **{ms:.0f} ms** (`{detail}`).",
                    ephemeral=True,
                )

        @self.tree.command(name="meme", description="Make a meme GIF from the template library")
        @app_commands.describe(
            text="Caption text; separate slots with | (top | bottom)",
            template="Template id or search phrase (optional)",
        )
        async def cmd_meme(
            interaction: discord.Interaction,
            text: str,
            template: str | None = None,
        ) -> None:
            if not self.config.enable_memes or self.memes is None:
                await interaction.response.send_message("Meme generation is disabled.", ephemeral=True)
                return
            await interaction.response.defer()
            resolved = self.memes.resolve(template or "")
            if resolved is None:
                await self._discover_memes(max_new=min(4, self.config.meme_discovery_max_new), describe=False)
                resolved = self.memes.resolve(template or "")
            if resolved is None:
                await interaction.followup.send(
                    "No meme templates available yet. Try again in a bit or add one with /meme-add.",
                    ephemeral=True,
                )
                return
            texts = self._split_meme_texts(text, len(resolved.slots), max_chars=self.config.meme_max_text_chars)
            if not texts:
                await interaction.followup.send("Give me some text to put on the meme.", ephemeral=True)
                return
            try:
                gif_bytes = await asyncio.to_thread(self._render_template_gif, resolved, texts)
            except Exception as exc:
                logger.warning("Slash meme render failed for %s: %s", resolved.id, exc)
                gif_bytes = None
            if not gif_bytes:
                await interaction.followup.send("Couldn't render that meme.", ephemeral=True)
                return
            self.memes.record_use(resolved.id)
            sent = await interaction.followup.send(
                file=discord.File(io.BytesIO(gif_bytes), filename=f"{safe_filename(resolved.name)}.gif"),
                allowed_mentions=SAFE_MENTIONS,
            )
            if interaction.channel is not None and sent is not None:
                rt = self._get_runtime(interaction.channel.id)
                rt.remember_discord_message(sent)
                self._meme_messages[sent.id] = resolved.id
                rt.timeline.record_assistant_text(
                    f'[sent a meme GIF: {resolved.name} — "{" / ".join(texts)}"]',
                    sent_bubbles=[(sent.id, f"[sent a meme GIF: {resolved.name}]")],
                    author=self.user.display_name if self.user else "assistant",
                )

        @self.tree.command(name="meme-add", description="Add a GIF as a meme template")
        @app_commands.describe(gif="GIF attachment to use as a template", name="Optional template name")
        async def cmd_meme_add(
            interaction: discord.Interaction,
            gif: discord.Attachment,
            name: str | None = None,
        ) -> None:
            if not self.config.enable_memes or self.memes is None:
                await interaction.response.send_message("Meme generation is disabled.", ephemeral=True)
                return
            if not self._can_manage(interaction):
                await interaction.response.send_message(
                    "You need Manage Channels permission to add meme templates.",
                    ephemeral=True,
                )
                return
            if not is_gif_attachment(gif.content_type, gif.filename):
                await interaction.response.send_message("Attach a GIF file to add as a template.", ephemeral=True)
                return
            if gif.size > self.config.meme_max_download_bytes:
                await interaction.response.send_message("That GIF is too large to add.", ephemeral=True)
                return
            await interaction.response.defer(ephemeral=True)
            try:
                raw = await gif.read()
            except Exception as exc:
                await interaction.followup.send(f"Couldn't read that GIF: {exc}", ephemeral=True)
                return
            template_name = sanitize_meme_text(name or Path(gif.filename or "gif").stem, max_chars=60)
            template = await asyncio.to_thread(
                self.memes.add,
                template_id=upload_template_id(raw),
                name=template_name or "uploaded gif",
                description=template_name,
                tags=derive_tags(template_name),
                source="upload",
                source_id="",
                gif_bytes=raw,
                box_count=2,
                max_width=self.config.meme_max_width,
                max_duration=self.config.meme_max_duration_seconds,
                max_bytes=self.config.meme_template_max_bytes,
            )
            if template is None:
                await interaction.followup.send(
                    "Couldn't add that GIF (duplicate, invalid, or library full).",
                    ephemeral=True,
                )
                return
            if self.config.meme_auto_describe:
                description, tags = await describe_template(
                    self.llm,
                    raw,
                    fallback_name=template.name,
                    fallback_tags=template.tags,
                )
                self.memes.update_metadata(template.id, description=description, tags=tags)
            await interaction.followup.send(
                f"Added template `{template.id}` — **{template.name}**.",
                ephemeral=True,
            )

        @self.tree.command(name="memes", description="Search or list meme templates")
        @app_commands.describe(query="Optional search phrase")
        async def cmd_memes(interaction: discord.Interaction, query: str | None = None) -> None:
            if self.memes is None:
                await interaction.response.send_message("Meme generation is disabled.", ephemeral=True)
                return
            results = self.memes.search(query or "", limit=10)
            if not results:
                await interaction.response.send_message("No templates found.", ephemeral=True)
                return
            lines = [
                f"`{tpl.id}` — **{tpl.name}** ({len(tpl.slots)} slot{'s' if len(tpl.slots) != 1 else ''})"
                + (f": {tpl.description}" if tpl.description and tpl.description != tpl.name else "")
                for tpl in results
            ]
            await interaction.response.send_message("\n".join(lines)[:2000], ephemeral=True)

        @self.tree.command(name="meme-discover", description="Fetch fresh meme templates now")
        async def cmd_meme_discover(interaction: discord.Interaction) -> None:
            if not self.config.enable_memes or self.memes is None:
                await interaction.response.send_message("Meme generation is disabled.", ephemeral=True)
                return
            if not self._can_manage(interaction):
                await interaction.response.send_message(
                    "You need Manage Channels permission to run meme discovery.",
                    ephemeral=True,
                )
                return
            await interaction.response.defer(ephemeral=True)
            result = await self._discover_memes()
            await interaction.followup.send(
                f"Discovery done: **+{result.added}** added, {result.skipped} skipped, "
                f"{result.errors} errors. Library has **{len(self.memes)}** templates.",
                ephemeral=True,
            )
