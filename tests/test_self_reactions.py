import pytest

from cloudmini_bot.bot import CloudMiniBot
from cloudmini_bot.llm import LLMResult, ParsedToolCall
from cloudmini_bot.timeline import IncomingMessage
from test_bot_logic import FakeChannel, FakeDiscordMessage, _make_cfg


async def reply(bot, ch, number, text="one\ntwo\nthree"):
    rt = bot._get_runtime(ch.id)
    human = FakeDiscordMessage(number, "hello", 1, "sam", ch)
    rt.remember_discord_message(human)
    burst = [IncomingMessage(number, "sam", human.content, human.created_at.timestamp())]
    rt.timeline.append_user_burst(burst)
    await bot._apply_llm_result(ch, rt, LLMResult(text, None, 1), trigger_burst=burst)
    return rt


async def automatic(bot, rt, emoji, target="self"):
    before = rt.timeline.build_api_messages()
    assert rt.timeline.append_silence_tick(2)
    action = ParsedToolCall("react", {"message_id": target, "emoji": emoji})
    acted = await bot._execute_tool_call(rt, action)
    if not acted:
        assert rt.timeline.build_api_messages() == before
    return acted


@pytest.mark.asyncio
@pytest.mark.parametrize(("emoji", "expected"), [
    ("💀", [1, 6, 11, 16, 21, 26, 31, 36]),
    ("🔥", [20, 40]),
])
async def test_attempt_after_every_reply_counts_turns_not_bubbles(emoji, expected):
    bot = CloudMiniBot(_make_cfg(BUBBLE_DELAY_SECONDS="0"))
    try:
        ch = FakeChannel()
        reacted = []
        for n in range(1, 41):
            rt = await reply(bot, ch, n)
            target = "self" if n % 2 else rt.timeline.last_bot_message.short_id
            if await automatic(bot, rt, emoji, target):
                reacted.append(n)
        assert reacted == expected
        assert len(ch.sent) == 120
        assert [i for i, msg in enumerate(ch.sent, 1) if msg.reactions_added] == [3 * n for n in expected]
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_other_emoji_share_overall_limit_and_only_success_counts():
    bot = CloudMiniBot(_make_cfg(BUBBLE_DELAY_SECONDS="0"))
    try:
        ch = FakeChannel()
        for n in range(1, 20):
            rt = await reply(bot, ch, n)
            assert not await automatic(bot, rt, "✅")
        assert await automatic(bot, rt, ":skull:")
        for n in range(20, 24):
            rt = await reply(bot, ch, n)
            assert not await automatic(bot, rt, "😂")
        rt = await reply(bot, ch, 24)
        assert await automatic(bot, rt, "😂")
        rt = await reply(bot, ch, 25)
        assert not await automatic(bot, rt, "💀")
        other = await reply(bot, FakeChannel(888), 1)
        assert await automatic(bot, other, "💀")
        rt.timeline.reset()
        rt = await reply(bot, ch, 26)
        assert await automatic(bot, rt, "💀")
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_cooldown_allows_requested_reactions_edits_and_double_texts():
    bot = CloudMiniBot(_make_cfg(BUBBLE_DELAY_SECONDS="0"))
    try:
        ch = FakeChannel()
        rt = await reply(bot, ch, 1)
        assert await automatic(bot, rt, "💀")
        rt = await reply(bot, ch, 2, "example")
        assert not await automatic(bot, rt, "💀")
        burst = [IncomingMessage(3, "sam", "react to your own last message with 🔥", 3)]
        rt.timeline.append_user_burst(burst)
        react = ParsedToolCall("react", {"message_id": "self", "emoji": "🔥"})
        assert await bot._execute_tool_call(rt, react, trigger_burst=burst)
        assert ch.sent[-1].reactions_added == ["🔥"]
        rt.timeline.append_silence_tick(2)
        edit = ParsedToolCall("edit_message", {"message_id": "self", "new_content": "corrected"})
        assert await bot._execute_tool_call(rt, edit)
        assert ch.sent[-1].edits == ["corrected"]
        rt.timeline.append_silence_tick(2)
        assert await bot._apply_llm_result(ch, rt, LLMResult("also this", None, 1), trigger_burst=None)
        assert ch.sent[-1].content == "also this"
        human = rt.timeline._by_discord_id[2]
        tc = ParsedToolCall("react", {"message_id": human.short_id, "emoji": "😂"})
        assert await bot._execute_tool_call(rt, tc)
        assert rt.discord_messages[2].reactions_added == ["😂"]
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_silence_never_reacts_to_stale_own_bubble_or_after_a_tool():
    bot = CloudMiniBot(_make_cfg(BUBBLE_DELAY_SECONDS="0"))
    try:
        ch = FakeChannel()
        rt = await reply(bot, ch, 1)
        assert not await automatic(bot, rt, "💀", "m2")
        rt.timeline.record_assistant_tool_call("react", {"message_id": "m1", "emoji": "🔥"})
        assert not await automatic(bot, rt, "💀")
        assert not any(m.reactions_added for m in ch.sent)
    finally:
        await bot.close()
