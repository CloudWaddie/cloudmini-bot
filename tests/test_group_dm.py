from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest

from cloudmini_bot.bot import CloudMiniBot
from cloudmini_bot.llm import LLMResult
from test_bot_logic import FakeChannel
from test_self_account import account_config, message


async def test_group_dm_requires_mention_or_reply_to_mini_in_mention_mode():
    config = account_config(
        ALLOW_DMS="true", RESPOND_MODE="mention", MENTION_DEBOUNCE_SECONDS="0", CHANNEL_COOLDOWN_SECONDS="0",
    )
    async with CloudMiniBot(config) as bot:
        bot._connection.user = SimpleNamespace(id=777, name="mini", display_name="mini")
        bot.llm.complete = AsyncMock(return_value=LLMResult("yeah", None, 5))
        channel = FakeChannel(42)
        channel.type = discord.ChannelType.group
        await bot.on_message(message(channel, "anyone here?", guild=None))
        other_reply = message(channel, "yep", guild=None, msg_id=102)
        other_reply.reference = SimpleNamespace(message_id=101, resolved=None)
        await bot.on_message(other_reply)
        rt = bot._channels[channel.id]
        assert rt.debounce_task is None and not rt.pending
        bot.llm.complete.assert_not_awaited()

        mention = message(channel, "<@777> you too?", guild=None, msg_id=103)
        mention.mentions = [bot.user]
        await bot.on_message(mention)
        await rt.debounce_task
        assert len(channel.sent) == 1
        assert "anyone here?" in bot.llm.complete.await_args.args[0][0]["content"]

        reply = message(channel, "still here?", guild=None, msg_id=104)
        reply.type = discord.MessageType.reply
        reply.reference = SimpleNamespace(message_id=channel.sent[0].id, resolved=None)
        await bot.on_message(reply)
        await rt.debounce_task
        assert len(channel.sent) == 2


@pytest.mark.parametrize("channel_type, mode", [
    (discord.ChannelType.private, "mention"),
    (discord.ChannelType.group, "ambient"),
])
async def test_ordinary_dm_messages_still_trigger_when_expected(channel_type, mode):
    config = account_config(ALLOW_DMS="true", RESPOND_MODE=mode, MENTION_DEBOUNCE_SECONDS="0")
    async with CloudMiniBot(config) as bot:
        bot.llm.complete = AsyncMock(return_value=LLMResult("hi", None, 5))
        channel = FakeChannel(42)
        channel.type = channel_type
        await bot.on_message(message(channel, guild=None))
        await bot._channels[channel.id].debounce_task
        assert len(channel.sent) == 1
