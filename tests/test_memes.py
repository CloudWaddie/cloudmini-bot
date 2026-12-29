from __future__ import annotations

import asyncio
import io
import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image

from cloudmini_bot.bot import CloudMiniBot, is_direct_image_question, wants_text
from cloudmini_bot.config import BotConfig
from cloudmini_bot.llm import LLMResult, ParsedToolCall, _validate_tool_call, parse_gemma4_raw_tool_call
from cloudmini_bot.memes import (
    MemeDiscoverer,
    MemeLibrary,
    TextSlot,
    convert_video_to_gif,
    default_slots,
    derive_tags,
    describe_template,
    is_gif_attachment,
    parse_imgflip_memes,
    parse_meme_api_payload,
    parse_reddit_posts,
    render_meme,
    safe_filename,
    sanitize_meme_text,
)
from cloudmini_bot.timeline import IncomingMessage


def _make_gif(*, width: int = 160, height: int = 90, pattern: str = "left", frames: int = 2) -> bytes:
    images: list[Image.Image] = []
    for idx in range(frames):
        img = Image.new("RGB", (width, height), (20, 20, 24))
        if pattern == "left":
            img.paste((240, 60, 60), (0, 0, width // 2, height))
        elif pattern == "right":
            img.paste((60, 120, 240), (width // 2, 0, width, height))
        elif pattern == "top":
            img.paste((240, 220, 60), (0, 0, width, height // 2))
        else:
            img.paste((80, 220, 120), (width // 4, height // 4, 3 * width // 4, 3 * height // 4))
        if idx % 2:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        images.append(img)
    buf = io.BytesIO()
    images[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=100,
        loop=0,
        disposal=2,
    )
    return buf.getvalue()


def _make_cfg(tmp_path: Path, **overrides: str) -> BotConfig:
    env = {
        "DISCORD_TOKEN": "fake-token",
        "CLOUDMINI_API_URL": "https://cloudmini.cloudwaddie.com/v1",
        "CLOUDMINI_API_KEY": "fake-key",
        "DEBOUNCE_SECONDS": "0.01",
        "MENTION_DEBOUNCE_SECONDS": "0.01",
        "TYPING_EXTEND_SECONDS": "0.0",
        "SILENCE_FOLLOWUP_SECONDS": "0.5",
        "MAX_SILENCE_FOLLOWUPS": "0",
        "CHANNEL_COOLDOWN_SECONDS": "0.0",
        "SHOW_TYPING": "off",
        "SYNC_SLASH_COMMANDS": "false",
        "ENABLE_SILENCE_FOLLOWUP": "false",
        "MEME_LIBRARY_DIR": str(tmp_path / "memes"),
        "MEME_AUTO_DESCRIBE": "false",
        "MEME_DISCOVERY_ENABLED": "false",
    }
    env.update(overrides)
    return BotConfig.from_env(env)


class FakeTyping:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeDiscordMessage:
    def __init__(self, msg_id: int, content: str, author_id: int, author_name: str, channel, guild=None):
        self.id = msg_id
        self.content = content
        self.author = SimpleNamespace(id=author_id, name=author_name, display_name=author_name, bot=False)
        self.channel = channel
        self.guild = guild
        self.mentions = []
        self.channel_mentions = []
        self.role_mentions = []
        self.attachments = []
        self.embeds = []
        self.reference = None
        self.created_at = datetime.now(timezone.utc)
        self.reactions_added: list[str] = []

    async def add_reaction(self, emoji: str) -> None:
        self.reactions_added.append(emoji)


class MemeChannel:
    def __init__(self, channel_id: int = 555) -> None:
        self.id = channel_id
        self.parent_id = None
        self.sent: list[FakeDiscordMessage] = []
        self.files: list[tuple[str | None, bytes | None]] = []
        self._next_id = 9000

    def typing(self) -> FakeTyping:
        return FakeTyping()

    async def send(self, content: str | None = None, **kwargs) -> FakeDiscordMessage:
        self._next_id += 1
        file_obj = kwargs.get("file")
        data = None
        filename = None
        if file_obj is not None:
            filename = getattr(file_obj, "filename", None)
            fp = getattr(file_obj, "fp", None)
            if fp is not None:
                data = fp.getvalue() if hasattr(fp, "getvalue") else fp.read()
        self.files.append((filename, data))
        msg = FakeDiscordMessage(self._next_id, content or "", 777, "cloudmini", self)
        self.sent.append(msg)
        return msg


def test_slots_sanitize_tags_and_helpers() -> None:
    assert [s.name for s in default_slots(1)] == ["bottom"]
    assert [s.name for s in default_slots(2)] == ["top", "bottom"]
    assert [s.name for s in default_slots(3)] == ["top", "middle", "bottom"]

    assert sanitize_meme_text("  hello   @everyone <@123> world  ") == "hello world"
    assert sanitize_meme_text("a" * 100, max_chars=20).endswith("…")
    assert len(sanitize_meme_text("a" * 100, max_chars=20)) == 20

    tags = derive_tags("Confused John Travolta Pulp Fiction")
    assert "confused" in tags and "john" in tags and "the" not in tags

    assert is_gif_attachment("image/gif", None)
    assert is_gif_attachment("image/png", "dance.GIF")
    assert not is_gif_attachment("image/png", "dance.png")
    assert safe_filename("Confused Monkey!") == "confused-monkey"


def test_render_meme_draws_text_and_respects_caps(tmp_path: Path) -> None:
    template = tmp_path / "template.gif"
    template.write_bytes(_make_gif(width=320, height=180, pattern="left", frames=2))
    slots = default_slots(2)
    out = render_meme(template, slots, ["when the code compiles", "ship it"], max_width=240, max_bytes=200_000)
    assert out is not None
    assert out.startswith(b"GIF8")
    assert len(out) <= 200_000
    with Image.open(io.BytesIO(out)) as img:
        assert img.width <= 240
        assert getattr(img, "n_frames", 1) >= 1
        frame = img.convert("RGB")
        pixels = list(frame.get_flattened_data()) if hasattr(frame, "get_flattened_data") else list(frame.getdata())
        bright = sum(1 for px in pixels if px[0] > 220 and px[1] > 220 and px[2] > 220)
        assert bright > 50

    long_text = "this is a very long caption that should wrap and shrink to fit the box without crashing"
    tight = render_meme(template, slots, [long_text, "ok"], max_width=200, max_bytes=20_000)
    assert tight is not None
    assert len(tight) <= 20_000

    single = render_meme(template, default_slots(1), ["only one slot"], max_width=200)
    assert single is not None and single.startswith(b"GIF8")


def test_library_add_search_dedupe_persist(tmp_path: Path) -> None:
    lib = MemeLibrary(tmp_path / "lib")
    gif_a = _make_gif(pattern="left")
    gif_b = _make_gif(pattern="right")
    gif_c = _make_gif(pattern="top")

    tpl = lib.add(
        template_id="upload:aaa",
        name="Confused Monkey",
        description="monkey looking confused",
        tags=["confused", "monkey"],
        gif_bytes=gif_a,
    )
    assert tpl is not None
    assert len(lib) == 1
    assert lib.path_for(tpl).is_file()
    assert tpl.width > 0 and tpl.height > 0 and tpl.phash

    # Same bytes under a different id is deduped by perceptual hash.
    assert lib.add(template_id="upload:bbb", name="dupe", gif_bytes=gif_a) is None

    other = lib.add(
        template_id="imgflip:123",
        name="This Is Fine",
        description="dog in fire",
        tags=["fire", "fine"],
        gif_bytes=gif_b,
        box_count=1,
    )
    assert other is not None
    assert [s.name for s in other.slots] == ["bottom"]

    assert lib.search("confused")[0].id == "upload:aaa"
    assert lib.search("fire")[0].id == "imgflip:123"
    assert lib.resolve("confused monkey").id == "upload:aaa"
    assert lib.resolve("123").id == "imgflip:123"
    assert lib.resolve("nope") is None

    lib.record_use("upload:aaa")
    lib.record_reaction("upload:aaa", 2)
    lib.update_metadata("upload:aaa", description="updated description", tags=["newtag"])

    reloaded = MemeLibrary(tmp_path / "lib")
    loaded = reloaded.get("upload:aaa")
    assert loaded is not None
    assert loaded.uses == 1 and loaded.score == 2
    assert loaded.description == "updated description"
    assert loaded.tags == ["newtag"]
    assert reloaded.remove("upload:aaa") is True
    assert reloaded.get("upload:aaa") is None


def test_parse_imgflip_and_reddit() -> None:
    imgflip = parse_imgflip_memes(
        {
            "success": True,
            "data": {
                "memes": [
                    {"id": "1", "name": "Confused Monkey", "url": "https://i.imgflip.com/a.mp4", "box_count": 1},
                    {"id": "2", "name": "No URL", "url": ""},
                    {"id": "3", "name": "Talking Wall", "url": "https://i.imgflip.com/b.mp4", "box_count": 2},
                ]
            },
        }
    )
    assert [m["source_id"] for m in imgflip] == ["1", "3"]
    assert imgflip[0]["box_count"] == 1

    reddit = parse_reddit_posts(
        {
            "data": {
                "children": [
                    {"data": {"id": "a", "title": "Dancing cat", "url": "https://i.redd.it/a.gif"}},
                    {"data": {"id": "b", "title": "Video meme", "url": "https://i.redd.it/b.gifv"}},
                    {"data": {"id": "c", "title": "NSFW", "url": "https://i.redd.it/c.gif", "over_18": True}},
                    {"data": {"id": "d", "title": "Stickied", "url": "https://i.redd.it/d.gif", "stickied": True}},
                    {"data": {"id": "e", "title": "Still", "url": "https://i.redd.it/e.jpg"}},
                    {"data": {"id": "f", "title": "Direct mp4", "url": "https://i.redd.it/f.mp4"}},
                ]
            }
        }
    )
    assert [p["source_id"] for p in reddit] == ["a", "b", "f"]
    assert reddit[1]["url"] == "https://i.redd.it/b.mp4"

    meme_api = parse_meme_api_payload(
        {
            "count": 4,
            "memes": [
                {"title": "Dancing cat", "url": "https://i.redd.it/a.gif", "postLink": "https://redd.it/abc123", "ups": 50},
                {"title": "NSFW", "url": "https://i.redd.it/b.gif", "postLink": "https://redd.it/b", "nsfw": True},
                {"title": "Still", "url": "https://i.redd.it/c.png", "postLink": "https://redd.it/c"},
                {"title": "Video", "url": "https://i.redd.it/d.gifv", "postLink": "https://redd.it/d"},
            ],
        }
    )
    assert [p["source_id"] for p in meme_api] == ["abc123", "d"]
    assert meme_api[1]["url"] == "https://i.redd.it/d.mp4"
    assert parse_meme_api_payload({"title": "Single", "url": "https://i.redd.it/x.gif", "postLink": "https://redd.it/solo"})[0]["source_id"] == "solo"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_convert_video_to_gif(tmp_path: Path) -> None:
    mp4 = tmp_path / "in.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=red:s=160x90:d=1",
            "-pix_fmt", "yuv420p", str(mp4),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    gif = convert_video_to_gif(mp4.read_bytes(), max_width=120, fps=8, max_duration=2.0)
    assert gif is not None
    assert gif.startswith(b"GIF8")
    with Image.open(io.BytesIO(gif)) as img:
        assert img.width <= 120
        assert getattr(img, "n_frames", 1) >= 1


def test_make_meme_tool_validation() -> None:
    tc = _validate_tool_call("make_meme", {"template": "confused monkey", "text": "when it works | ship it"})
    assert tc is not None
    assert tc.name == "make_meme"
    assert tc.arguments == {"template": "confused monkey", "text": "when it works | ship it"}

    assert _validate_tool_call("make_meme", {"template": "", "text": "x"}) is None
    assert _validate_tool_call("make_meme", {"template": "x", "text": ""}) is None
    assert _validate_tool_call("make_meme", {"template": "x", "text": ["a"]}) is None

    raw = (
        '<|tool_call>call:make_meme{template:<|"|>confused monkey<|"|>,'
        'text:<|"|>when it works | ship it<|"|>}<tool_call|>'
    )
    parsed = parse_gemma4_raw_tool_call(raw)
    assert parsed is not None
    assert parsed.name == "make_meme"
    assert parsed.arguments["text"] == "when it works | ship it"


@pytest.mark.asyncio
async def test_discoverer_imgflip_and_reddit_keyless(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    imgflip_gifs = [_make_gif(pattern="left"), _make_gif(pattern="top")]
    reddit_gif = _make_gif(pattern="right")
    converted = iter(imgflip_gifs)
    monkeypatch.setattr("cloudmini_bot.memes.convert_video_to_gif", lambda raw, **kwargs: next(converted))

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith("https://api.imgflip.com/get_memes"):
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "data": {
                        "memes": [
                            {"id": "1", "name": "Confused Monkey", "url": "https://i.imgflip.com/a.mp4", "box_count": 1},
                            {"id": "2", "name": "Talking Wall", "url": "https://i.imgflip.com/b.mp4", "box_count": 2},
                        ]
                    },
                },
            )
        if url.startswith("https://i.imgflip.com/"):
            return httpx.Response(200, content=b"fake-mp4")
        if url.startswith("https://meme-api.com/gimme/MemeTemplatesOfficial/"):
            return httpx.Response(
                200,
                json={
                    "count": 1,
                    "memes": [
                        {
                            "title": "Dancing cat",
                            "url": "https://i.redd.it/r1.gif",
                            "postLink": "https://redd.it/r1",
                            "ups": 10,
                        }
                    ],
                },
            )
        if url.startswith("https://i.redd.it/r1.gif"):
            return httpx.Response(200, content=reddit_gif)
        return httpx.Response(404)

    cfg = _make_cfg(
        tmp_path,
        MEME_SOURCES="imgflip,reddit",
        MEME_REDDIT_SUBREDDITS="MemeTemplatesOfficial",
        MEME_DISCOVERY_MAX_NEW="5",
    )
    lib = MemeLibrary(tmp_path / "lib")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        discoverer = MemeDiscoverer(lib, cfg, client)
        first = await discoverer.discover(max_new=5)
        assert first.added == 3
        assert {t.id for t in first.templates} == {"imgflip:1", "imgflip:2", "reddit:r1"}
        assert lib.get("imgflip:1").slots[0].name == "bottom"
        assert len(lib.get("imgflip:2").slots) == 2

        second = await discoverer.discover(max_new=5)
        assert second.added == 0
        assert len(lib) == 3


@pytest.mark.asyncio
async def test_bot_make_meme_tool_sends_gif_and_records_timeline(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, MEME_COOLDOWN_SECONDS="60")
    bot = CloudMiniBot(cfg)
    try:
        assert bot.memes is not None
        tpl = bot.memes.add(
            template_id="upload:test",
            name="Confused Monkey",
            description="confused monkey",
            tags=["confused", "monkey"],
            gif_bytes=_make_gif(pattern="left"),
        )
        assert tpl is not None
        ch = MemeChannel(555)
        rt = bot._get_runtime(555)
        explicit = [IncomingMessage(discord_id=1, author="ed", content="make a meme of this", timestamp=time.time())]
        acted = await bot._execute_tool_call(
            rt,
            ParsedToolCall(name="make_meme", arguments={"template": "confused monkey", "text": "when it works | ship it"}),
            trigger_burst=explicit,
            channel=ch,
        )
        assert acted is True
        assert len(ch.files) == 1
        filename, data = ch.files[0]
        assert filename == "confused-monkey.gif"
        assert data is not None and data.startswith(b"GIF8")
        assert bot.memes.get("upload:test").uses == 1
        assert bot._meme_messages[ch.sent[0].id] == "upload:test"
        assistant_msgs = [m for m in rt.timeline._messages if m.get("role") == "assistant" and m.get("content")]
        assert any("sent a meme GIF" in str(m["content"]) for m in assistant_msgs)

        # Unprompted memes hit the cooldown; explicit requests bypass it.
        casual = [IncomingMessage(discord_id=2, author="ed", content="lol", timestamp=time.time())]
        blocked = await bot._execute_tool_call(
            rt,
            ParsedToolCall(name="make_meme", arguments={"template": "upload:test", "text": "again"}),
            trigger_burst=casual,
            channel=ch,
        )
        assert blocked is False
        assert len(ch.files) == 1

        explicit2 = [IncomingMessage(discord_id=3, author="ed", content="gif this", timestamp=time.time())]
        acted2 = await bot._execute_tool_call(
            rt,
            ParsedToolCall(name="make_meme", arguments={"template": "upload:test", "text": "again"}),
            trigger_burst=explicit2,
            channel=ch,
        )
        assert acted2 is True
        assert len(ch.files) == 2

        await bot.on_raw_reaction_add(SimpleNamespace(message_id=ch.sent[0].id, user_id=42))
        assert bot.memes.get("upload:test").score == 1
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_on_message_make_meme_tool_flow(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, MEME_COOLDOWN_SECONDS="0")
    bot = CloudMiniBot(cfg)
    try:
        assert bot.memes is not None
        assert bot.memes.add(
            template_id="upload:flow",
            name="Confused Monkey",
            tags=["confused"],
            gif_bytes=_make_gif(pattern="left"),
        )
        bot.llm.complete = AsyncMock(
            return_value=LLMResult(
                text="",
                tool_call=ParsedToolCall(
                    name="make_meme",
                    arguments={"template": "confused monkey", "text": "when it works | ship it"},
                ),
                latency_ms=10.0,
            )
        )
        ch = MemeChannel(557)
        guild = SimpleNamespace(id=10)
        msg = FakeDiscordMessage(9901, "make a meme", 11, "ed", ch, guild=guild)
        await bot.on_message(msg)
        for _ in range(20):
            if ch.files:
                break
            await asyncio.sleep(0.02)
        assert len(ch.files) == 1
        assert ch.files[0][0] == "confused-monkey.gif"
        assert ch.files[0][1] is not None and ch.files[0][1].startswith(b"GIF8")
        rt = bot._get_runtime(557)
        assert any(entry.is_self for entry in rt.timeline.visible_messages())
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_bot_auto_ingests_chat_gif(tmp_path: Path) -> None:
    gif_bytes = _make_gif(pattern="top")

    class FakeGifAttachment:
        content_type = "image/gif"
        filename = "dancing cat.gif"
        url = "https://cdn.discordapp.com/attachments/1/2/dancing-cat.gif"
        size = len(gif_bytes)

        async def read(self) -> bytes:
            return gif_bytes

    cfg = _make_cfg(tmp_path, MEME_AUTO_INGEST="true")
    bot = CloudMiniBot(cfg)
    try:
        assert bot.memes is not None
        bot.llm.complete = AsyncMock(
            return_value=LLMResult(text="", tool_call=ParsedToolCall(name="ignore", arguments={}), latency_ms=5.0)
        )
        ch = MemeChannel(556)
        guild = SimpleNamespace(id=10)
        msg = FakeDiscordMessage(8801, "dancing cat", 11, "ed", ch, guild=guild)
        msg.attachments = [FakeGifAttachment()]
        await bot.on_message(msg)
        for _ in range(20):
            if len(bot.memes) == 1:
                break
            await asyncio.sleep(0.02)
        assert len(bot.memes) == 1
        tpl = bot.memes.all()[0]
        assert tpl.name == "dancing cat"
        assert "dancing" in tpl.tags and "cat" in tpl.tags
    finally:
        await bot.close()


@pytest.mark.asyncio
async def test_describe_template_parses_json_and_falls_back() -> None:
    gif_bytes = _make_gif(pattern="left")
    llm = SimpleNamespace(
        complete=AsyncMock(
            return_value=LLMResult(
                text='```json\n{"description": "confused monkey looking at phone", "tags": ["confused", "monkey"]}\n```',
                tool_call=None,
                latency_ms=10.0,
            )
        )
    )
    desc, tags = await describe_template(llm, gif_bytes, fallback_name="fallback", fallback_tags=["x"])
    assert desc == "confused monkey looking at phone"
    assert tags == ["confused", "monkey"]

    llm.complete = AsyncMock(return_value=LLMResult(text="not json", tool_call=None, latency_ms=10.0))
    desc2, tags2 = await describe_template(llm, gif_bytes, fallback_name="fallback", fallback_tags=["x"])
    assert desc2 == "fallback"
    assert tags2 == ["x"]


def test_config_meme_env(tmp_path: Path) -> None:
    cfg = BotConfig.from_env(
        {
            "DISCORD_TOKEN": "t",
            "CLOUDMINI_API_URL": "https://x.test",
            "CLOUDMINI_API_KEY": "k",
            "ENABLE_MEMES": "false",
            "MEME_LIBRARY_DIR": str(tmp_path / "m"),
            "MEME_DISCOVERY_ENABLED": "false",
            "MEME_DISCOVERY_INTERVAL_MINUTES": "30",
            "MEME_SOURCES": "imgflip",
            "MEME_COOLDOWN_SECONDS": "5",
            "MEME_AUTO_INGEST": "false",
        }
    )
    assert cfg.enable_memes is False
    assert cfg.meme_library_dir == str(tmp_path / "m")
    assert cfg.meme_discovery_enabled is False
    assert cfg.meme_discovery_interval_minutes == 30.0
    assert cfg.meme_sources == "imgflip"
    assert cfg.meme_cooldown_seconds == 5.0
    assert cfg.meme_auto_ingest is False
    assert cfg.meme_max_bytes == 900_000
    assert "enable_memes" in cfg.redacted_summary()


def test_split_meme_texts() -> None:
    assert CloudMiniBot._split_meme_texts("top | bottom", 2) == ["top", "bottom"]
    assert CloudMiniBot._split_meme_texts("top | bottom", 1) == ["top bottom"]
    assert CloudMiniBot._split_meme_texts("a | b | c", 2) == ["a", "b"]
    assert CloudMiniBot._split_meme_texts("  |  ", 2) == []
    assert CloudMiniBot._split_meme_texts("@everyone hi | <@1> bye", 2) == ["hi", "bye"]


def test_meme_requests_keep_tools_enabled() -> None:
    request = IncomingMessage(
        discord_id=1, author="ed", content="can you make a meme of this?", timestamp=0.0, mentioned_bot=True
    )
    assert wants_text(request) is False
    assert is_direct_image_question([request]) is False

    gif_this = IncomingMessage(
        discord_id=2, author="ed", content="gif this", timestamp=0.0, mentioned_bot=True
    )
    assert wants_text(gif_this) is False

    question = IncomingMessage(
        discord_id=3, author="ed", content="what is this meme?", timestamp=0.0, mentioned_bot=True
    )
    assert wants_text(question) is True
    assert is_direct_image_question([question]) is True
