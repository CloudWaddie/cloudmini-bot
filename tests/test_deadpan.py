from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest

from cloudmini_bot.bot import CloudMiniBot, deadpan_reply
from cloudmini_bot.llm import LLMResult
from cloudmini_bot.timeline import IncomingMessage
from test_bot_logic import FakeChannel, FakeDiscordMessage, _make_cfg


@pytest.mark.parametrize("text,reply,expected", [
    ("mini are you autistic", False, "yes"),
    ("@mini r u cooked??", False, "yes"),
    ("do you even have a brain?", True, "no"),
    ("are you dumb", False, None),
    ("mini are you broken or is the service down?", False, None),
    ("mini am i autistic?", False, None),
    ("is sam autistic?", True, None),
    ("are you autistic? i need help with something", True, None),
    ("mini are you able to explain autism?", False, None),
    ("mini are you cooked then stop", False, None),
])
def test_only_direct_standalone_teases(text, reply, expected):
    msg = IncomingMessage(1, "ren", text, 1, replied_to_bot=reply)
    assert deadpan_reply(msg, private=False, display_name="mini") == expected


def test_private_chat_and_image():
    msg = IncomingMessage(1, "ren", "are you cooked", 1)
    assert deadpan_reply(msg, private=True, display_name="mini") == "yes"
    msg.image_urls = [("image", "file")]
    assert deadpan_reply(msg, private=True, display_name="mini") is None


def setup_bot(**env):
    bot = CloudMiniBot(_make_cfg(RESPOND_MODE="mention", SILENCE_FOLLOWUP_SECONDS="0.4", **env))
    bot._connection.user = SimpleNamespace(id=777, name="mini", display_name="mini")
    bot.llm.complete = AsyncMock(return_value=LLMResult("still here", None, 1))
    ch = FakeChannel()
    ch.type = discord.ChannelType.group
    return bot, ch


async def tease(bot, ch, n):
    m = FakeDiscordMessage(n, "<@777> are you autistic?", 88, "ren", ch, mentions=[bot.user])
    await bot.on_message(m)
    rt = bot._get_runtime(ch.id)
    await rt.debounce_task
    return rt


async def test_mention_mode_lands_one_reaction_and_keeps_the_thread():
    bot, ch = setup_bot()
    try:
        rt = await tease(bot, ch, 1)
        assert [m.content for m in ch.sent] == ["yes"]
        assert not ch.sent[0].reactions_added
        await rt.silence_task
        assert ch.sent[0].reactions_added == ["💀"]
        assert not rt.silence_task or rt.silence_task.done()
        assert rt.timeline.last_bot_message.discord_id == ch.sent[0].id
        await tease(bot, ch, 2)
        await rt.silence_task
        assert not ch.sent[1].reactions_added
        bot.llm.complete.assert_not_awaited()
        follow = FakeDiscordMessage(3, "what did you just say?", 88, "ren", ch)
        follow.reference = SimpleNamespace(message_id=ch.sent[1].id, resolved=None)
        await bot.on_message(follow)
        await rt.debounce_task
        messages = bot.llm.complete.await_args.args[0]
        assert messages[-2] == {"role":"assistant", "content":"yes"}
        assert "replying to m4" in messages[-1]["content"]
        assert ch.sent[-1].content == "still here"
    finally:
        await bot.close()


@pytest.mark.parametrize("event", ["typing", "message"])
async def test_interruption_cancels_the_skull(event):
    bot, ch = setup_bot()
    try:
        rt = await tease(bot, ch, 1)
        if event == "typing":
            await bot.on_typing(ch, SimpleNamespace(id=88, bot=False), None)
        else:
            await bot.on_message(FakeDiscordMessage(2, "hold on", 88, "ren", ch, guild=SimpleNamespace(id=10)))
        assert rt.silence_task is None
        assert len(ch.sent) == 1 and not ch.sent[0].reactions_added
    finally:
        await bot.close()


@pytest.mark.parametrize("env", [
    {"ENABLE_TOOLS":"false"}, {"ENABLE_SILENCE_FOLLOWUP":"false"},
    {"MAX_SILENCE_FOLLOWUPS":"0"}, {"SYSTEM_PROMPT":"reply formally"},
])
async def test_settings_control_the_shortcut(env):
    bot, ch = setup_bot(**env)
    try:
        rt = await tease(bot, ch, 1)
        assert rt.silence_task is None
        assert ch.sent[0].content == ("still here" if "SYSTEM_PROMPT" in env else "yes")
    finally:
        await bot.close()
