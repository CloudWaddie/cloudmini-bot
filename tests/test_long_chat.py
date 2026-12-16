import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cloudmini_bot.bot import CloudMiniBot
from cloudmini_bot.llm import LLMResult, ParsedToolCall, parse_chat_completion_response
from cloudmini_bot.media import PreparedImage
from cloudmini_bot.timeline import ChannelTimeline, IncomingMessage
from test_bot_logic import FakeChannel, FakeDiscordMessage, _make_cfg


def human(timeline, ts, text="hi", reply=None):
    timeline.append_user_burst([IncomingMessage(ts, "a", text, ts, reply)])


def test_null_structured_edit_cannot_overwrite_self_with_none():
    fn = {"name": "edit_message", "arguments": json.dumps({"message_id": "self", "new_content": None})}
    payload = {"choices": [{"message": {"tool_calls": [{"function": fn}]}}]}
    assert parse_chat_completion_response(payload, 1).tool_call is None


def test_edit_duplicate_bubble_and_keep_correction_after_compaction():
    tl = ChannelTimeline(1)
    human(tl, 100)
    tl.record_assistant_text("same\nsame\nlast", sent_bubbles=[(2, "same"), (3, "same"), (4, "last")], timestamp=101)
    tl.append_silence_tick(2, now=103)
    tl.update_tracked_content("m3", "changed\nagain")
    tl.record_assistant_tool_call("edit_message", {"message_id": "m3", "new_content": "changed\nagain"}, timestamp=104)
    assert tl.build_api_messages()[1]["content"] == "same\nchanged\nagain\nlast"
    human(tl, 105)
    tl.record_assistant_text("done", discord_id=5, timestamp=106)
    human(tl, 110)
    api = tl.build_api_messages()
    assert "edit_message" not in json.dumps(api)
    assert api[1] == {"role": "assistant", "content": "same\nchanged\nagain\nlast"}
    assert tl.resolve_message("m3").discord_id == 3
    assert tl.resolve_message("m4").content == "last"


def test_synthetic_tick_rollback_is_atomic_at_history_limit():
    tl = ChannelTimeline(1, max_turns=4)
    for i in (100, 110):
        human(tl, i)
        tl.record_assistant_text("response", discord_id=i + 1, timestamp=i + 1)
    before = tl.build_api_messages()
    tl.append_silence_tick(2, now=113)
    tl.record_assistant_tool_call("ignore", {}, timestamp=115)
    assert tl.build_api_messages() == before
    human(tl, 121)
    assert tl.build_api_messages()[-1]["content"].startswith("[+10s]")
    tl.record_assistant_text("ok", discord_id=122, timestamp=122)
    tl.append_silence_tick(2, now=124)
    tl.record_assistant_tool_call("ignore", {}, timestamp=128)
    human(tl, 1322)
    assert tl.build_api_messages() == [{"role": "user", "content": "[+0s] [m1] a: hi"}]


def test_literal_tick_text_is_not_a_synthetic_event():
    tl = ChannelTimeline(1)
    human(tl, 100, "bot says (no new messages)")
    tl.record_assistant_tool_call("ignore", {}, timestamp=108)
    human(tl, 110)
    tl.record_assistant_text("done", discord_id=111, timestamp=111)
    human(tl, 114)
    tl.record_assistant_text("sure", discord_id=115, timestamp=115)
    human(tl, 120)
    assert tl.build_api_messages()[0]["content"] == "[+0s] [m1] a: bot says (no new messages)\n[+10s] [m2] a: hi"


@pytest.mark.parametrize("tool", [True, False])
def test_growing_user_block_is_bounded_and_never_leaves_an_orphan(tool):
    tl = ChannelTimeline(1, max_prompt_chars=1000)
    for i in range(100, 135):
        human(tl, i, "x" * 210)
    api = tl.build_api_messages()
    assert len(api) == 1 and len(api[0]["content"]) <= 1000
    assert api[0]["content"].startswith("[+0s]") and "[m35]" in api[0]["content"]
    assert tl.resolve_message("m1") is None and tl.resolve_message("m35").discord_id == 134
    if tool:
        tl.record_assistant_tool_call("react", {"message_id": "m35", "emoji": "💀"}, timestamp=135)
    else:
        tl.record_assistant_text("y" * 200, discord_id=135, timestamp=135)
    human(tl, 136, "new", 100)
    api = tl.build_api_messages()
    assert api[0]["role"] == "user" and "replying to m1" not in api[-1]["content"]


def test_post_reaction_silence_text_stays_separate_from_human_block():
    tl = ChannelTimeline(1)
    human(tl, 100)
    tl.record_assistant_tool_call("react", {"message_id": "m1", "emoji": "😂"}, timestamp=101)
    tl.append_silence_tick(2, now=103)
    tl.record_assistant_text("followup", discord_id=105, timestamp=105)
    human(tl, 110)
    tl.record_assistant_text("done", discord_id=111, timestamp=111)
    human(tl, 115)
    api = tl.build_api_messages()
    assert api[3] == {"role": "user", "content": "[+2s] (no new messages)"}
    assert api[4] == {"role": "assistant", "content": "followup"}


def test_active_photo_caption_belongs_to_source_and_does_not_persist():
    tl = ChannelTimeline(1)
    tl.append_user_burst([
        IncomingMessage(1, "ada", "", 100, image_urls=[("u", "x.png")]),
        IncomingMessage(2, "ben", "", 101),
    ], image_source_id=1)
    image = PreparedImage("data:image/png;base64,AA==", "image/png", 1, 1, 1, "x.png")
    api = tl.build_api_messages(active_image=image)
    assert "ada: look at this\n[+1s] [m2] ben: [attachment]" in api[-1]["content"][1]["text"]
    tl.record_assistant_text("nice", discord_id=3, timestamp=102)
    human(tl, 105)
    old = tl.build_api_messages()[0]["content"]
    assert "ada: [shared an image]" in old and "look at this" not in old


@pytest.mark.asyncio
@pytest.mark.parametrize("silence", [True, False])
async def test_pending_human_drains_after_cancelled_silence_or_failed_inference(silence):
    bot = CloudMiniBot(_make_cfg(ENABLE_SILENCE_FOLLOWUP=str(silence), SILENCE_FOLLOWUP_SECONDS="0.4"))
    try:
        ch = FakeChannel()
        started, release, resumed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        calls = []

        async def generate(messages, include_tools=True):
            calls.append(messages)
            if len(calls) == (2 if silence else 1):
                started.set()
                await release.wait()
                raise RuntimeError("offline failure")
            if len(calls) > 1:
                resumed.set()
            return LLMResult("a reply", None, 1)

        bot.llm.complete = generate
        await bot.on_message(FakeDiscordMessage(1, "first", 1, "a", ch))
        await asyncio.wait_for(started.wait(), 2)
        await bot.on_message(FakeDiscordMessage(2, "second", 2, "b", ch))
        release.set()
        await asyncio.wait_for(resumed.wait(), 2)
        assert "second" in calls[-1][-1]["content"]
        assert "(no new messages)" not in json.dumps(calls[-1])
        assert not bot._get_runtime(ch.id).pending
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_disabled_tools_cannot_execute_and_partial_sends_are_recorded():
    bot = CloudMiniBot(_make_cfg(BUBBLE_DELAY_SECONDS="0"))
    try:
        ch = FakeChannel()
        rt = bot._get_runtime(ch.id)
        human(rt.timeline, 100)
        tc = ParsedToolCall("react", {"message_id": "m1", "emoji": "💀"})
        bot.llm.complete = AsyncMock(return_value=LLMResult("", tc, 1))
        assert await bot._call_llm_with_typing(ch, rt.timeline.build_api_messages(), include_tools=False) is None
        ch.send = AsyncMock(side_effect=[SimpleNamespace(id=101), RuntimeError("fail")])
        with pytest.raises(RuntimeError, match="fail"):
            await bot._apply_llm_result(ch, rt, LLMResult("first\nsecond", None, 1), trigger_burst=None)
        assert rt.timeline.build_api_messages()[-1] == {"role": "assistant", "content": "first"}
        assert rt.timeline.resolve_message("self").discord_id == 101
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_noop_edit_message_skips_discord_edit():
    bot = CloudMiniBot(_make_cfg(BUBBLE_DELAY_SECONDS="0"))
    try:
        ch = FakeChannel()
        rt = bot._get_runtime(ch.id)
        human(rt.timeline, 100)
        dmsg = FakeDiscordMessage(101, "exact same text", 999, "cloudmini", ch)
        dmsg.edit = AsyncMock()
        rt.remember_discord_message(dmsg)
        rt.timeline.record_assistant_text("exact same text", discord_id=101, timestamp=101)
        tc = ParsedToolCall("edit_message", {"message_id": "self", "new_content": "exact same text"})
        acted = await bot._apply_llm_result(ch, rt, LLMResult("", tc, 1), trigger_burst=None)
        assert acted is False
        dmsg.edit.assert_not_awaited()
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_react_self_on_human_banter_targets_human_while_silence_targets_self():
    bot = CloudMiniBot(_make_cfg(BUBBLE_DELAY_SECONDS="0"))
    try:
        ch = FakeChannel()
        rt = bot._get_runtime(ch.id)
        hmsg = FakeDiscordMessage(100, "just accidentally pushed to main", 1, "edward", ch)
        hmsg.add_reaction = AsyncMock()
        rt.remember_discord_message(hmsg)
        burst = [IncomingMessage(100, "edward", "just accidentally pushed to main", 100)]
        rt.timeline.append_user_burst(burst)
        # Turn-1 banter where model emits react("self", "💀") should react to the human's m1 instead of silently dropping!
        tc = ParsedToolCall("react", {"message_id": "self", "emoji": "💀"})
        acted = await bot._apply_llm_result(ch, rt, LLMResult("", tc, 1), trigger_burst=burst)
        assert acted is True
        hmsg.add_reaction.assert_awaited_once_with("💀")

        # Silence tick (trigger_burst=None) after bot speaks MUST still react to bot's own last message!
        bmsg = FakeDiscordMessage(101, "blame the intern", 999, "cloudmini", ch)
        bmsg.add_reaction = AsyncMock()
        rt.remember_discord_message(bmsg)
        rt.timeline.record_assistant_text("blame the intern", discord_id=101, timestamp=101)
        rt.timeline.append_silence_tick(2, now=103)
        acted2 = await bot._apply_llm_result(ch, rt, LLMResult("", tc, 1), trigger_burst=None)
        assert acted2 is True
        bmsg.add_reaction.assert_awaited_once_with("💀")
    finally:
        await bot.close()
