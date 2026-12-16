from __future__ import annotations

from cloudmini_bot.media import PreparedImage
from cloudmini_bot.timeline import (
    ChannelTimeline,
    IncomingMessage,
    format_discord_text,
    sanitize_outgoing_text,
)


def test_non_sequential_burst_formatting_and_replies() -> None:
    tl = ChannelTimeline(channel_id=1)
    block = tl.append_user_burst(
        [
            IncomingMessage(discord_id=100, author="alice", content="anyone down for val", timestamp=1000.0),
            IncomingMessage(
                discord_id=101,
                author="bob",
                content="yeah after 9",
                timestamp=1003.0,
                reply_to_discord_id=100,
            ),
        ]
    )
    assert block == "[+0s] [m1] alice: anyone down for val\n[+3s] [m2] bob (replying to m1): yeah after 9"
    assert tl.resolve_message("m1").discord_id == 100
    assert tl.resolve_message("m2").reply_to_short_id == "m1"

    bot_entry = tl.record_assistant_text("bet ill hop on", discord_id=102, author="cloudmini", timestamp=1005.0)
    assert bot_entry is not None
    assert bot_entry.short_id == "m3"
    assert bot_entry.is_self is True
    assert tl.resolve_message("self").discord_id == 102

    tick = tl.append_silence_tick(2.4, now=1007.4)
    assert tick == "[+2s] (no new messages)"

    tl.record_assistant_tool_call("react", {"message_id": "self", "emoji": "💀"}, timestamp=1008.0)
    msgs = tl.build_api_messages()
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "tool"]
    assert msgs[-1]["content"] == "ok"


def test_consecutive_user_turns_merge_cleanly() -> None:
    tl = ChannelTimeline(channel_id=2)
    tl.append_user_burst([IncomingMessage(discord_id=1, author="a", content="first", timestamp=10.0)])
    tl.append_user_burst([IncomingMessage(discord_id=2, author="b", content="second", timestamp=14.0)])
    msgs = tl.build_api_messages()
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert "[+0s] [m1] a: first\n[+4s] [m2] b: second" == msgs[0]["content"]


def test_trim_never_orphans_tool_turn() -> None:
    tl = ChannelTimeline(channel_id=3, max_turns=4, max_prompt_chars=5000)
    for i in range(6):
        tl.append_user_burst([IncomingMessage(discord_id=i * 10 + 1, author="u", content=f"msg {i}", timestamp=float(i * 5))])
        tl.record_assistant_tool_call("ignore", {}, timestamp=float(i * 5 + 1))
    msgs = tl.build_api_messages()
    assert msgs[0]["role"] == "user"
    for idx, m in enumerate(msgs):
        if m["role"] == "tool":
            assert idx > 0 and msgs[idx - 1]["role"] == "assistant" and "tool_calls" in msgs[idx - 1]


def test_active_image_only_attached_to_latest_user_turn() -> None:
    tl = ChannelTimeline(channel_id=4)
    tl.append_user_burst(
        [IncomingMessage(discord_id=1, author="a", content="pic 1", timestamp=10.0, image_urls=[("u1", "a.png")])]
    )
    tl.record_assistant_text("nice", discord_id=2, timestamp=11.0)
    tl.append_user_burst(
        [IncomingMessage(discord_id=3, author="a", content="pic 2", timestamp=15.0, image_urls=[("u2", "b.png")])]
    )
    img = PreparedImage(
        data_url="data:image/png;base64,AAAA",
        mime_type="image/png",
        width=64,
        height=64,
        byte_size=4,
        source_name="b.png",
    )
    msgs = tl.build_api_messages(active_image=img)
    assert isinstance(msgs[0]["content"], str)
    assert isinstance(msgs[-1]["content"], list)
    assert msgs[-1]["content"][0]["image_url"]["url"] == "data:image/png;base64,AAAA"
    assert msgs[-1]["content"][1]["type"] == "text"


def test_emoji_and_special_token_sanitization() -> None:
    assert format_discord_text("bro <:pepecry:123456789>") == "bro [pepecry]"
    cleaned = sanitize_outgoing_text(
        "<|channel>thought\nsecret<channel|>nah bro :pepecry: keep `:code_token:` ok<turn|>"
    )
    assert cleaned == "nah bro keep `:code_token:` ok"


def test_silence_ignore_rollback_and_stale_tool_compaction() -> None:
    tl = ChannelTimeline(channel_id=9, max_turns=18, max_prompt_chars=4800, idle_reset_seconds=1200.0)
    # 8 turns where every turn has a [+2s] (no new messages) -> ignore() tick
    for i in range(8):
        t = float(100 + i * 10)
        tl.append_user_burst([IncomingMessage(discord_id=i * 10 + 1, author="cloud", content=f"msg {i}", timestamp=t)])
        tl.record_assistant_text(f"reply {i}", discord_id=i * 10 + 2, timestamp=t + 1)
        tl.append_silence_tick(2.2, now=t + 3.2)
        tl.record_assistant_tool_call("ignore", {}, timestamp=t + 3.5)

    msgs = tl.build_api_messages()
    # Zero `(no new messages)` or `ignore` bloat should remain!
    assert len(msgs) == 16
    assert all(m["role"] in ("user", "assistant") for m in msgs)
    assert all("(no new messages)" not in str(m.get("content", "")) for m in msgs)
    # Strict user/assistant alternation
    assert [m["role"] for m in msgs] == ["user", "assistant"] * 8


def test_idle_gap_resets_stale_channel_history() -> None:
    tl = ChannelTimeline(channel_id=10, idle_reset_seconds=600.0)
    tl.append_user_burst([IncomingMessage(discord_id=1, author="a", content="old topic", timestamp=1000.0)])
    tl.record_assistant_text("old reply", discord_id=2, timestamp=1002.0)
    # 15 minutes later -> resets cleanly
    tl.append_user_burst([IncomingMessage(discord_id=3, author="a", content="brand new topic", timestamp=1905.0)])
    msgs = tl.build_api_messages()
    assert len(msgs) == 1
    assert "old topic" not in msgs[0]["content"]
    assert "[+0s] [m1] a: brand new topic" == msgs[0]["content"]
