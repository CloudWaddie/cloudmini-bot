from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cloudmini_bot.bot import (
    CloudMiniBot,
    normalize_reaction_emoji,
    split_discord_message,
)
from cloudmini_bot.config import BotConfig
from cloudmini_bot.llm import LLMResult, ParsedToolCall


def _make_cfg(**overrides: str) -> BotConfig:
    env = {
        "DISCORD_TOKEN": "fake-token",
        "CLOUDMINI_API_URL": "https://cloudmini.cloudwaddie.com/v1",
        "CLOUDMINI_API_KEY": "fake-key",
        "DEBOUNCE_SECONDS": "0.02",
        "MENTION_DEBOUNCE_SECONDS": "0.01",
        "TYPING_EXTEND_SECONDS": "0.0",
        "SILENCE_FOLLOWUP_SECONDS": "0.5",
        "MAX_SILENCE_FOLLOWUPS": "2",
        "CHANNEL_COOLDOWN_SECONDS": "0.0",
        "SHOW_TYPING": "off",
        "SYNC_SLASH_COMMANDS": "false",
    }
    env.update(overrides)
    return BotConfig.from_env(env)


class FakeTyping:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeDiscordMessage:
    def __init__(self, msg_id: int, content: str, author_id: int, author_name: str, channel, guild=None, mentions=None):
        self.id = msg_id
        self.content = content
        self.author = SimpleNamespace(id=author_id, name=author_name, display_name=author_name, bot=False)
        self.channel = channel
        self.guild = guild
        self.mentions = mentions or []
        self.channel_mentions = []
        self.role_mentions = []
        self.attachments = []
        self.embeds = []
        self.reference = None
        self.created_at = datetime.now(timezone.utc)
        self.reactions_added: list[str] = []
        self.edits: list[str] = []

    async def add_reaction(self, emoji: str) -> None:
        self.reactions_added.append(emoji)

    async def edit(self, *, content: str, **kwargs) -> None:
        self.content = content
        self.edits.append(content)


class FakeChannel:
    def __init__(self, channel_id: int = 999) -> None:
        self.id = channel_id
        self.parent_id = None
        self.sent: list[FakeDiscordMessage] = []
        self._next_id = 5000

    def typing(self) -> FakeTyping:
        return FakeTyping()

    async def send(self, content: str, **kwargs) -> FakeDiscordMessage:
        self._next_id += 1
        m = FakeDiscordMessage(self._next_id, content, author_id=777, author_name="cloudmini", channel=self)
        self.sent.append(m)
        return m


def test_emoji_and_splitting_helpers() -> None:
    assert normalize_reaction_emoji("💀") == "💀"
    assert normalize_reaction_emoji(":skull:") == "💀"
    assert normalize_reaction_emoji(":pepecry:") is None
    assert normalize_reaction_emoji("not an emoji") is None

    chunks = split_discord_message("hello world " * 250, limit=2000)
    assert len(chunks) == 2
    assert all(len(c) <= 2000 for c in chunks)


@pytest.mark.asyncio
async def test_burst_coalescing_react_edit_and_ignore_ownership() -> None:
    cfg = _make_cfg(ENABLE_SILENCE_FOLLOWUP="false")
    bot = CloudMiniBot(cfg)
    try:
        ch = FakeChannel(42)
        guild = SimpleNamespace(id=10)
        m1 = FakeDiscordMessage(1001, "bro i deleted prod", 11, "kyle", ch, guild=guild)
        m2 = FakeDiscordMessage(1002, "wait fr??", 12, "maya", ch, guild=guild)

        # Turn 1: bot replies with text after coalescing both messages.
        bot.llm.complete = AsyncMock(return_value=LLMResult(text="pack your desk", tool_call=None, latency_ms=50.0))
        await bot.on_message(m1)
        await bot.on_message(m2)
        await asyncio.sleep(0.08)

        assert bot.llm.complete.await_count == 1
        sent_payload = bot.llm.complete.await_args.args[0]
        assert "[m1] kyle: bro i deleted prod" in sent_payload[0]["content"]
        assert "[m2] maya: wait fr??" in sent_payload[0]["content"]
        assert len(ch.sent) == 1
        assert ch.sent[0].content == "pack your desk"

        # Turn 2: bot reacts to m1 with 💀.
        bot.llm.complete = AsyncMock(
            return_value=LLMResult(
                text="",
                tool_call=ParsedToolCall(name="react", arguments={"message_id": "m1", "emoji": "💀"}),
                latency_ms=40.0,
            )
        )
        m3 = FakeDiscordMessage(1003, "the ceo is walking over", 11, "kyle", ch, guild=guild)
        await bot.on_message(m3)
        await asyncio.sleep(0.08)
        assert m1.reactions_added == ["💀"]

        # Turn 3: bot edits its OWN message via "self".
        rt = bot._get_runtime(42)
        acted = await bot._execute_tool_call(
            rt,
            ParsedToolCall(name="edit_message", arguments={"message_id": "self", "new_content": "pack two desks"}),
        )
        assert acted is True
        assert ch.sent[0].edits == ["pack two desks"]

        # Ownership enforcement: attempting to edit human message m1 must be refused.
        refused = await bot._execute_tool_call(
            rt,
            ParsedToolCall(name="edit_message", arguments={"message_id": "m1", "new_content": "hacked"}),
        )
        assert refused is False
        assert m1.edits == []

        # ignore() stays silent and returns False.
        ignored = await bot._execute_tool_call(rt, ParsedToolCall(name="ignore", arguments={}))
        assert ignored is False
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_silence_followup_double_text_and_terminal_stop() -> None:
    cfg = _make_cfg(ENABLE_SILENCE_FOLLOWUP="true", SILENCE_FOLLOWUP_SECONDS="0.5", MAX_SILENCE_FOLLOWUPS="2")
    bot = CloudMiniBot(cfg)
    try:
        ch = FakeChannel(77)
        guild = SimpleNamespace(id=10)
        # First reply -> text; silence tick 1 -> double text; silence tick 2 -> ignore (terminal stop).
        bot.llm.complete = AsyncMock(
            side_effect=[
                LLMResult(text="spent 4h debugging nginx", tool_call=None, latency_ms=30.0),
                LLMResult(
                    text="",
                    tool_call=ParsedToolCall(name="react", arguments={"message_id": "self", "emoji": "💀"}),
                    latency_ms=25.0,
                ),
                LLMResult(text="", tool_call=ParsedToolCall(name="ignore", arguments={}), latency_ms=20.0),
            ]
        )
        m1 = FakeDiscordMessage(2001, "dumbest bug?", 11, "mira", ch, guild=guild)
        await bot.on_message(m1)
        await asyncio.sleep(1.35)

        assert bot.llm.complete.await_count == 3
        assert len(ch.sent) == 1
        assert ch.sent[0].reactions_added == ["💀"]
        last_msgs = bot.llm.complete.await_args_list[-1].args[0]
        assert "(no new messages)" in last_msgs[-1]["content"]
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_mention_mode_records_context_without_replying_until_mentioned() -> None:
    cfg = _make_cfg(RESPOND_MODE="mention", ENABLE_SILENCE_FOLLOWUP="false")
    bot = CloudMiniBot(cfg)
    try:
        ch = FakeChannel(88)
        guild = SimpleNamespace(id=10)
        bot.llm.complete = AsyncMock(return_value=LLMResult(text="definitely ramen", tool_call=None, latency_ms=30.0))

        m1 = FakeDiscordMessage(3001, "should we get ramen or tacos", 11, "alice", ch, guild=guild)
        await bot.on_message(m1)
        await asyncio.sleep(0.06)
        assert bot.llm.complete.await_count == 0

        # Simulate mentioning bot by patching bot._connection.user.
        fake_bot_user = SimpleNamespace(id=777, name="cloudmini", display_name="cloudmini")
        bot._connection.user = fake_bot_user
        m2 = FakeDiscordMessage(
            3002,
            "<@777> thoughts?",
            12,
            "bob",
            ch,
            guild=guild,
            mentions=[fake_bot_user],
        )
        await bot.on_message(m2)
        await asyncio.sleep(0.08)

        assert bot.llm.complete.await_count == 1
        sent_payload = bot.llm.complete.await_args.args[0]
        assert "[m1] alice: should we get ramen or tacos" in sent_payload[0]["content"]
        assert "[m2] bob: @cloudmini thoughts?" in sent_payload[0]["content"]
        assert ch.sent[0].content == "definitely ramen"
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_silence_cancelled_by_human_and_midflight_interruption_queued() -> None:
    cfg = _make_cfg(ENABLE_SILENCE_FOLLOWUP="true", SILENCE_FOLLOWUP_SECONDS="0.5", MAX_SILENCE_FOLLOWUPS="2")
    bot = CloudMiniBot(cfg)
    try:
        ch = FakeChannel(99)
        guild = SimpleNamespace(id=10)
        gate = asyncio.Event()
        calls: list[list[dict]] = []

        async def slow_first(messages, include_tools=True):
            calls.append(messages)
            if len(calls) == 1:
                await gate.wait()
                return LLMResult(text="first reply", tool_call=None, latency_ms=20.0)
            return LLMResult(text="saw your interrupt", tool_call=None, latency_ms=20.0)

        bot.llm.complete = AsyncMock(side_effect=slow_first)

        # Send first message; let inference start and pause on `gate`.
        m1 = FakeDiscordMessage(4001, "starting story", 11, "riley", ch, guild=guild)
        await bot.on_message(m1)
        await asyncio.sleep(0.06)
        assert len(calls) == 1

        # Human sends interruption while first LLM call is still in-flight!
        m2 = FakeDiscordMessage(4002, "wait nvm plot twist", 11, "riley", ch, guild=guild)
        await bot.on_message(m2)
        gate.set()
        await asyncio.sleep(0.12)

        # Bot immediately runs a follow-up turn with m2 (no silence tick fired yet).
        assert len(calls) == 2
        assert "[m3] riley: wait nvm plot twist" in calls[1][-1]["content"]
        assert [m.content for m in ch.sent] == ["first reply", "saw your interrupt"]

        # Human starts typing before 0.5s silence timer fires -> cancels silence follow-up.
        await bot.on_typing(ch, SimpleNamespace(bot=False, id=11), datetime.now(timezone.utc))
        await asyncio.sleep(0.6)
        assert len(calls) == 2
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_multi_bubble_newline_splitting_and_code_block_preservation() -> None:
    from cloudmini_bot.bot import split_message_bubbles

    assert split_message_bubbles("well\ndeepseek k3\nis very good") == ["well", "deepseek k3", "is very good"]
    assert split_message_bubbles("```python\nx = 1\ny = 2\n```") == ["```python\nx = 1\ny = 2\n```"]
    assert split_message_bubbles("- item one\n- item two") == ["- item one\n- item two"]
    assert split_message_bubbles("a\nb\nc\nd", max_bubbles=3) == ["a", "b", "c\nd"]

    cfg = _make_cfg(
        ENABLE_SILENCE_FOLLOWUP="true",
        SILENCE_FOLLOWUP_SECONDS="0.5",
        MAX_SILENCE_FOLLOWUPS="1",
        SPLIT_NEWLINE_BUBBLES="true",
        BUBBLE_DELAY_SECONDS="0.01",
    )
    bot = CloudMiniBot(cfg)
    try:
        ch = FakeChannel(123)
        guild = SimpleNamespace(id=10)
        bot.llm.complete = AsyncMock(
            side_effect=[
                LLMResult(text="well\ndeepseek k3\nis very good", tool_call=None, latency_ms=25.0),
                LLMResult(
                    text="",
                    tool_call=ParsedToolCall(name="react", arguments={"message_id": "self", "emoji": "💀"}),
                    latency_ms=20.0,
                ),
            ]
        )
        m1 = FakeDiscordMessage(6001, "wtf", 11, "cloud", ch, guild=guild)
        await bot.on_message(m1)
        await asyncio.sleep(0.12)

        assert [m.content for m in ch.sent] == ["well", "deepseek k3", "is very good"]
        rt = bot._get_runtime(123)
        # All 3 bubbles are tracked as self messages; "self" resolves to latest bubble.
        assert rt.timeline.resolve_message("self").discord_id == ch.sent[-1].id
        assert rt.timeline._by_discord_id[ch.sent[0].id].is_self is True
        # Silence follow-up can still fire after a multi-bubble reply to drop a self-skull reaction.
        await asyncio.sleep(0.6)
        assert bot.llm.complete.await_count == 2
        assert ch.sent[-1].reactions_added == ["💀"]
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_discord_attachment_uses_native_read_and_image_first() -> None:
    import io
    from PIL import Image

    img = Image.new("RGB", (120, 80), (40, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class FakeAttachment:
        def __init__(self) -> None:
            self.content_type = "image/png"
            self.filename = "screen.png"
            self.url = "https://cdn.discordapp.com/attachments/1/2/screen.png"
            self.size = len(png_bytes)
            self.read_called = False

        async def read(self) -> bytes:
            self.read_called = True
            return png_bytes

    cfg = _make_cfg(ENABLE_SILENCE_FOLLOWUP="true", SILENCE_FOLLOWUP_SECONDS="0.5", MAX_SILENCE_FOLLOWUPS="1")
    bot = CloudMiniBot(cfg)
    try:
        ch = FakeChannel(321)
        guild = SimpleNamespace(id=10)
        att = FakeAttachment()
        m1 = FakeDiscordMessage(7001, "", 11, "cloud", ch, guild=guild)
        m1.attachments = [att]
        bot.llm.complete = AsyncMock(return_value=LLMResult(text="hello", tool_call=None, latency_ms=25.0))

        await bot.on_message(m1)
        await asyncio.sleep(0.08)

        assert att.read_called is True
        assert "Authorization" not in bot._media_http.headers
        sent_msgs = bot.llm.complete.await_args.args[0]
        content_parts = sent_msgs[-1]["content"]
        assert isinstance(content_parts, list)
        assert content_parts[0]["type"] == "image_url"
        assert content_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert content_parts[1]["type"] == "text"
        assert "[image:" not in content_parts[1]["text"]

        # Bare greeting "hello" should NOT schedule a silence follow-up monologue.
        await asyncio.sleep(0.6)
        assert bot.llm.complete.await_count == 1
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_direct_image_question_disables_tools_to_answer() -> None:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 10, 10)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    class FakeAtt:
        content_type = "image/png"
        filename = "ocr.png"
        url = "https://cdn.discordapp.com/attachments/1/2/ocr.png"
        size = len(png_bytes)

        async def read(self) -> bytes:
            return png_bytes

    cfg = _make_cfg(ENABLE_SILENCE_FOLLOWUP="false")
    bot = CloudMiniBot(cfg)
    try:
        ch = FakeChannel(456)
        guild = SimpleNamespace(id=10)
        m1 = FakeDiscordMessage(8001, "what does this screenshot say?", 11, "cloud", ch, guild=guild)
        m1.attachments = [FakeAtt()]
        bot.llm.complete = AsyncMock(return_value=LLMResult(text="CAPY-7392", tool_call=None, latency_ms=20.0))

        await bot.on_message(m1)
        await asyncio.sleep(0.08)

        assert bot.llm.complete.await_count == 1
        assert bot.llm.complete.await_args.kwargs["include_tools"] is False
        assert ch.sent[0].content == "CAPY-7392"
    finally:
        await bot.close()
