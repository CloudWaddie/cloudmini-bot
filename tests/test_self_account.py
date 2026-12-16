from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest

from cloudmini_bot.bot import CloudMiniBot, SAFE_MENTIONS
from cloudmini_bot.config import BotConfig
from cloudmini_bot.llm import LLMResult, ParsedToolCall
from test_bot_logic import FakeChannel, FakeDiscordMessage


def account_config(**overrides):
    return BotConfig.from_account_env({
        "DISCORD_USER_TOKEN": "dummy-account-credential",
        "DISCORD_USER_ID": "777",
        "ALLOWED_CHANNEL_IDS": "42, 43",
        "CLOUDMINI_API_URL": "https://example.invalid",
        "CLOUDMINI_API_KEY": "dummy-model-credential",
        "ENABLE_SILENCE_FOLLOWUP": "false",
        "DEBOUNCE_SECONDS": "0",
        "BUBBLE_DELAY_SECONDS": "0",
        "SHOW_TYPING": "off",
        **overrides,
    })


@pytest.mark.parametrize("overrides", [
    {"DISCORD_USER_TOKEN": ""},
    {"DISCORD_TOKEN": "bot-only"},
    {"DISCORD_BOT_TOKEN": "bot-only"},
    {"DISCORD_USER_ID": ""},
    {"DISCORD_USER_ID": "-1"},
    {"ALLOWED_CHANNEL_IDS": ""},
    {"ALLOWED_CHANNEL_IDS": " , "},
    {"ALLOWED_CHANNEL_IDS": "42,0"},
    {"ALLOWED_CHANNEL_IDS": "42,invalid"},
    {"CONTROL_USER_ID": "777"},
])
def test_account_requires_isolated_credentials_and_exact_scope(overrides):
    with pytest.raises(ValueError):
        account_config(**overrides)


def test_account_defaults_and_redaction():
    config = account_config(MODAL_PROXY_KEY="dummy-proxy-key", MODAL_PROXY_SECRET="dummy-proxy-secret")
    assert config.allowed_channel_ids == {42, 43}
    assert not config.allow_dms and config.control_user_id is None
    assert "dummy-" not in repr(config)
    assert "dummy-" not in repr(config.redacted_summary())
    assert SAFE_MENTIONS.to_dict()["parse"] == []


@pytest.mark.parametrize("user_id, is_bot", [(777, False), (778, False), (777, True)])
async def test_account_verified_before_gateway(user_id, is_bot):
    async with CloudMiniBot(account_config()) as bot:
        assert bot._connection.max_messages is None
        bot.http.static_login = AsyncMock(return_value={
            "id": str(user_id), "username": "mini", "discriminator": "0", "avatar": None, "bot": is_bot,
        })
        bot.connect = AsyncMock()
        if user_id == 777 and not is_bot:
            await bot.start(bot.config.discord_token)
            bot.connect.assert_awaited_once()
        else:
            with pytest.raises(RuntimeError, match="dedicated user"):
                await bot.start(bot.config.discord_token)
            bot.connect.assert_not_awaited()


def message(channel, text="hello", author=11, guild=10, msg_id=101):
    return FakeDiscordMessage(msg_id, text, author, "alex", channel, SimpleNamespace(id=guild) if guild else None)


@pytest.fixture
async def client():
    async with CloudMiniBot(account_config(CONTROL_USER_ID="22", ALLOWED_GUILD_IDS="10")) as bot:
        bot._connection.user = SimpleNamespace(id=777, bot=False, name="mini", display_name="mini")
        bot.llm.complete = AsyncMock()
        bot.llm.health_check = AsyncMock(return_value=(True, 13.0, [], ""))
        yield bot


async def test_filtered_messages_never_enter_context(client):
    ch = FakeChannel(42)
    thread = FakeChannel(99)
    thread.parent_id = ch.id
    bot_message, webhook, system = message(ch), message(ch), message(ch)
    bot_message.author.bot = True
    webhook.webhook_id = 32
    system.type = discord.MessageType.pins_add
    for event in (
        bot_message, webhook, system, message(ch, author=777), message(ch, guild=None),
        message(ch, guild=12), message(thread), message(thread, "!mini ping", author=22),
        message(ch, "!MINI mode mention"), message(ch, "!mini ping"),
    ):
        await client.on_message(event)
    assert not client._channels
    assert not ch.sent and not thread.sent
    client.llm.complete.assert_not_awaited()
    client.llm.health_check.assert_not_awaited()


async def test_dm_requires_opt_in_and_exact_id():
    async with CloudMiniBot(account_config(ALLOW_DMS="true")) as bot:
        assert bot._is_channel_allowed(FakeChannel(42), None)
        assert not bot._is_channel_allowed(FakeChannel(99), None)
        await bot.on_message(message(FakeChannel(42), "!mini status", guild=None))
        assert not bot._channels


async def test_controller_commands_are_channel_local_and_skip_model(client):
    ch = FakeChannel(42)
    await client.on_message(message(ch, "!mini mode mention", author=22))
    rt = client._channels[ch.id]
    assert rt.mode == "mention"
    assert client._get_runtime(43).mode == "ambient"
    await client.on_message(message(ch))
    assert rt.timeline.turn_count == 1
    await client.on_message(message(ch, "!mini status", author=22))
    assert "context rows: 1" in ch.sent[-1].content
    await client.on_message(message(ch, "!mini ping", author=22))
    assert ch.sent[-1].content == "api reachable in 13 ms"
    await client.on_message(message(ch, "!mini reset", author=22))
    assert not rt.timeline.turn_count and not rt.discord_messages
    await client.on_message(message(ch, "!mini mode ambient", author=22))
    assert rt.mode == "ambient"
    client.llm.complete.assert_not_awaited()


async def test_group_reply_edit_and_reaction_without_feedback(client):
    ch = FakeChannel(42)
    client.llm.complete.return_value = LLMResult(text="wait\nwhat happened", tool_call=None, latency_ms=5)
    event = message(ch)
    event.type = discord.MessageType.reply
    await client.on_message(event)
    rt = client._channels[ch.id]
    await rt.debounce_task
    assert [msg.content for msg in ch.sent] == ["wait", "what happened"]
    await client.on_typing(ch, client.user, None)
    assert rt.last_typing_at == 0
    for bubble in ch.sent:
        bubble.guild = event.guild
        await client.on_message(bubble)
    assert not rt.pending
    client.llm.complete.assert_awaited_once()
    assert rt.timeline.append_silence_tick(2)
    assert await client._execute_tool_call(rt, ParsedToolCall("react", {"message_id": "self", "emoji": "💀"}))
    assert await client._execute_tool_call(rt, ParsedToolCall("edit_message", {"message_id": "self", "new_content": "what?"}))
    assert ch.sent[-1].reactions_added == ["💀"]
    assert ch.sent[-1].edits == ["what?"]
