import asyncio
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from cloudmini_bot.bot import CloudMiniBot, check_arithmetic
from cloudmini_bot.llm import LLMResult, ParsedToolCall
from cloudmini_bot.media import encode_image_bytes
from cloudmini_bot.timeline import ChannelTimeline, IncomingMessage, sanitize_outgoing_text
from test_bot_logic import FakeChannel, FakeDiscordMessage, _make_cfg


@pytest.mark.asyncio
@pytest.mark.parametrize(("request_text", "target", "reply"), [
    ("mini react to jess with 🎉", 1, None),
    ("mini react to @Jess with 🎉", 1, None),
    ("mini react with 🎉 to Jess", 1, None),
    ("mini react to m1 with 🎉", 1, None),
    ("mini add 🎉 to Jess’s update", 1, 1),
    ("mini react to this", 1, 1),
    ("i locked myself out", 2, None),
    ("self checkout just crashed", 2, None),
    ("mini react to m999", None, None),
    ("mini react to this", None, 999),
    ("mini react to alex", None, None),
    ("mini react to yourself", None, None),
])
async def test_human_reaction_resolution(request_text, target, reply):
    bot = CloudMiniBot(_make_cfg())
    try:
        ch = FakeChannel()
        rt = bot._get_runtime(ch.id)
        burst = [
            IncomingMessage(1, "Jess", "i passed my driving test", 100),
            IncomingMessage(2, "Sam", request_text, 101, reply),
        ]
        rt.timeline.append_user_burst(burst)
        for item in burst:
            rt.remember_discord_message(FakeDiscordMessage(item.discord_id, item.content, item.discord_id, item.author, ch))
        tc = ParsedToolCall("react", {"message_id": "self", "emoji": "🎉"})
        acted = await bot._execute_tool_call(rt, tc, trigger_burst=burst)
        assert acted == (target is not None)
        for did, msg in rt.discord_messages.items():
            assert msg.reactions_added == (["🎉"] if did == target else [])
        if target:
            call = rt.timeline.build_api_messages()[-2]["tool_calls"][0]
            assert json.loads(call["function"]["arguments"])["message_id"] == f"m{target}"
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_ambiguous_author_fails_closed_and_explicit_self_stays_self():
    bot = CloudMiniBot(_make_cfg())
    try:
        ch = FakeChannel()
        rt = bot._get_runtime(ch.id)
        people = [IncomingMessage(i, "jess", "hi", i) for i in (1, 2)]
        for i in (1, 2):
            rt.remember_discord_message(FakeDiscordMessage(i, "hi", i, "jess", ch))
        rt.timeline.append_user_burst(people)
        rt.timeline.record_assistant_text("my punchline", discord_id=3, timestamp=3)
        command = IncomingMessage(4, "sam", "react to jess", 4)
        rt.timeline.append_user_burst([command])
        assert rt.reaction_target("self", [command]) is None
        command.reply_to_discord_id = 1
        assert rt.reaction_target("self", [command]) == "m1"
        assert rt.reaction_target("self", [IncomingMessage(5, "sam", "put a skull on your own last message", 5)]) == "self"
        assert rt.reaction_target("self", None) == "self"
        assert rt.reaction_target("m1", [IncomingMessage(5, "sam", "hi", 5)]) == "m1"
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_direct_question_after_side_chat_and_explicit_tool_request():
    bot = CloudMiniBot(_make_cfg(ENABLE_SILENCE_FOLLOWUP="false"))
    try:
        ch = FakeChannel()
        rt = bot._get_runtime(ch.id)
        rt.timeline.append_user_burst([IncomingMessage(1, "kai", "brb", 1)])
        rt.timeline.record_assistant_tool_call("ignore", {}, timestamp=2)
        bot.llm.complete = AsyncMock(return_value=LLMResult("25. What is 8 times 6 minus 12?", None, 1))
        rt.pending.append(IncomingMessage(2, "sam", "mini what's 9 plus 14?", 3))
        await bot._process_pending(ch, rt)
        args = bot.llm.complete.await_args
        assert not args.kwargs["include_tools"]
        assert "ignore" not in json.dumps(args.args[0]) and "brb" in str(args.args[0])
        assert [m.content for m in ch.sent] == ["23"]
        assert rt.timeline.last_bot_message.content == "23"
        rt.pending.append(IncomingMessage(3, "sam", "@mini can you edit your answer?", 4, mentioned_bot=True))
        await bot._process_pending(ch, rt)
        assert bot.llm.complete.await_args.kwargs["include_tools"]
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_ocr_omits_chat_distractors_without_erasing_them():
    bot = CloudMiniBot(_make_cfg(ENABLE_SILENCE_FOLLOWUP="false", SYSTEM_PROMPT="short answers"))
    try:
        ch = FakeChannel()
        rt = bot._get_runtime(ch.id)
        rt.timeline.append_user_burst([IncomingMessage(1, "maya", "movie in room 42", 1)])
        rt.timeline.record_assistant_text("room 42", discord_id=2, timestamp=2)
        rt.pending.append(IncomingMessage(3, "maya", "read the exact ticket code and room from this picture", 3))
        buf = io.BytesIO()
        Image.new("RGB", (40, 40)).save(buf, format="PNG")
        bot._prepare_latest_image = AsyncMock(return_value=(encode_image_bytes(buf.getvalue()), 3))
        bot.llm.complete = AsyncMock(return_value=LLMResult("MINT-2847 B19", None, 1))
        await bot._process_pending(ch, rt)
        args = bot.llm.complete.await_args
        assert not args.kwargs["include_tools"]
        system, user = args.args[0]
        assert system == {"role": "system", "content": "short answers"}
        image, text = user["content"]
        assert image["type"] == "image_url" and "ticket" in text["text"] and "42" not in text["text"]
        assert "room 42" in str(rt.timeline.build_api_messages())
    finally:
        await bot.close()


def test_short_human_corrections_survive_row_trim_but_expire():
    tl = ChannelTimeline(1)
    for i in range(1, 13):
        text = {1: "remember our project is Orbit", 3: "small change, demo is now monday not friday",
                12: "what day did we move the demo to?"}.get(i, "unrelated")
        tl.append_user_burst([IncomingMessage(2*i, "ada", text, 2*i)])
        if i < 12:
            tl.record_assistant_text("sounds good", discord_id=2*i+1, timestamp=2*i+1)
    prompt = tl.build_api_messages()
    assert len(prompt) <= 18 and "monday" in prompt[0]["content"] and "Orbit" in prompt[0]["content"]
    assert tl._estimate_chars() <= tl.max_prompt_chars
    for i in range(13, 35):
        tl.record_assistant_text("ok", discord_id=2*i-1, timestamp=2*i-1)
        tl.append_user_burst([IncomingMessage(2*i, "ada", "unrelated", 2*i)])
    assert "monday" not in str(tl.build_api_messages())
    assert tl.resolve_message("m1") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "answer"), [("what is 6 times 7?", "42"), ("one city and then stop", "tokyo")])
async def test_finished_turn_does_not_schedule_extra_followup(text, answer):
    bot = CloudMiniBot(_make_cfg())
    try:
        ch = FakeChannel()
        bot.llm.complete = AsyncMock(return_value=LLMResult(answer, None, 1))
        await bot.on_message(FakeDiscordMessage(5, text, 1, "kai", ch))
        rt = bot._get_runtime(ch.id)
        await asyncio.wait_for(rt.debounce_task, 1)
        assert ch.sent[0].content == answer and rt.silence_task is None
    finally:
        await bot.close()


def test_multiline_code_preserves_indentation():
    code = "```python\ndef double(n):\n    return n * 2\n```"
    assert sanitize_outgoing_text(code) == code


@pytest.mark.parametrize(("question", "answer", "expected"), [
    ("@mini calculate 8 times -6", "49", "-48"),
    ("mini what is -3 - 2?", "5", "-5"),
    ("yo mini, how much is 3×9?", "27!", "27!"),
    ("mini what is 3+5 in binary?", "1000", "1000"),
    ("what is 9 plus 14?", "lol", "lol"),
    ("mini what is 1 + 2 * 3?", "7", "7"),
])
def test_arithmetic_is_limited_to_direct_standalone_questions(question, answer, expected):
    assert check_arithmetic(IncomingMessage(1, "user", question, 1), answer) == expected
