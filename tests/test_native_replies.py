from unittest.mock import AsyncMock

import pytest

from cloudmini_bot.bot import CloudMiniBot
from cloudmini_bot.llm import LLMResult
from cloudmini_bot.timeline import IncomingMessage
from test_bot_logic import FakeChannel
from test_self_account import account_config, message


@pytest.mark.parametrize("guild", [10, None])
async def test_single_message_gets_one_native_reply_without_ping(guild):
    async with CloudMiniBot(account_config(ALLOW_DMS="true", MENTION_DEBOUNCE_SECONDS="0")) as bot:
        channel = FakeChannel(42)
        channel.send = AsyncMock(wraps=channel.send)
        bot.llm.complete = AsyncMock(return_value=LLMResult("wait\nreally?", None, 5))
        incoming = message(channel, guild=guild)
        await bot.on_message(incoming)
        rt = bot._channels[channel.id]
        await rt.debounce_task
        await bot._apply_llm_result(channel, rt, LLMResult("one more thing", None, 5), trigger_burst=None)

        first, second, followup = channel.send.await_args_list
        reference = first.kwargs["reference"].to_message_reference_dict()
        assert reference["message_id"] == incoming.id
        assert reference["channel_id"] == channel.id
        assert first.kwargs["mention_author"] is False
        assert "reference" not in second.kwargs
        assert "reference" not in followup.kwargs


@pytest.mark.parametrize("mention, reply, expected", [
    (False, False, 103),
    (True, False, 101),
    (True, True, 102),
])
async def test_burst_prefers_latest_direct_message_over_unrelated_chatter(mention, reply, expected):
    async with CloudMiniBot(account_config()) as bot:
        channel = FakeChannel(42)
        channel.send = AsyncMock(wraps=channel.send)
        rt = bot._get_runtime(channel.id)
        burst = [
            IncomingMessage(101, "alex", "hey", 1, mentioned_bot=mention),
            IncomingMessage(102, "sam", "you there?", 2, replied_to_bot=reply),
            IncomingMessage(103, "lee", "brb", 3),
        ]
        rt.timeline.append_user_burst(burst)
        await bot._apply_llm_result(channel, rt, LLMResult("yeah", None, 5), trigger_burst=burst)
        assert channel.send.await_args.kwargs["reference"].message_id == expected


async def test_control_answer_replies_to_command():
    async with CloudMiniBot(account_config(CONTROL_USER_ID="22")) as bot:
        channel = FakeChannel(42)
        channel.send = AsyncMock(wraps=channel.send)
        command = message(channel, "!mini status", author=22)
        await bot.on_message(command)
        assert channel.send.await_args.kwargs["reference"] is command
        assert channel.send.await_args.kwargs["mention_author"] is False
