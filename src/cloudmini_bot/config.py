"""Environment-driven configuration with strict validation and safe redaction."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


def _first_env(env: Mapping[str, str], *names: str, default: str = "") -> str:
    for name in names:
        val = env.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def _parse_bool(val: str, default: bool) -> bool:
    if not val:
        return default
    low = val.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def _parse_int(val: str, default: int, *, min_value: int | None = None) -> int:
    out = int(val) if val else default
    if min_value is not None and out < min_value:
        raise ValueError(f"Value {out} must be >= {min_value}")
    return out


def _parse_float(val: str, default: float, *, min_value: float | None = None) -> float:
    out = float(val) if val else default
    if min_value is not None and out < min_value:
        raise ValueError(f"Value {out} must be >= {min_value}")
    return out


def _parse_id_set(val: str) -> frozenset[int]:
    if not val:
        return frozenset()
    ids: set[int] = set()
    for part in val.split(","):
        s = part.strip()
        if s:
            ids.add(int(s))
    return frozenset(ids)


def normalize_api_base_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    if not url:
        raise ValueError("API URL is required (set CLOUDMINI_API_URL or OPENAI_BASE_URL)")
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError(f"API URL must start with http:// or https://, got {raw!r}")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


@dataclass(frozen=True)
class BotConfig:
    discord_token: str
    api_base_url: str
    api_key: str
    model: str
    modal_proxy_key: str | None = None
    modal_proxy_secret: str | None = None

    respond_mode: str = "ambient"
    allowed_channel_ids: frozenset[int] = frozenset()
    allowed_guild_ids: frozenset[int] = frozenset()
    allow_dms: bool = True

    debounce_seconds: float = 1.2
    mention_debounce_seconds: float = 0.35
    typing_extend_seconds: float = 1.5
    enable_silence_followup: bool = True
    silence_followup_seconds: float = 2.2
    max_silence_followups: int = 1

    enable_tools: bool = True
    enable_vision: bool = True
    enable_memes: bool = True
    enable_custom_emoji_sanitize: bool = True
    split_newline_bubbles: bool = True
    max_bubbles_per_turn: int = 5
    bubble_delay_seconds: float = 0.45
    show_typing: str = "smart"
    sync_slash_commands: bool = True

    temperature: float = 0.75
    top_p: float = 0.95
    top_k: int = 64
    min_p: float = 0.07
    repetition_penalty: float = 1.08
    frequency_penalty: float = 0.15
    presence_penalty: float = 0.10
    max_tokens: int = 180
    max_history_turns: int = 18
    max_prompt_chars: int = 4800
    idle_reset_minutes: float = 20.0
    max_image_edge: int = 1024
    max_image_bytes: int = 2 * 1024 * 1024

    meme_library_dir: str = "data/memes"
    meme_discovery_enabled: bool = True
    meme_discovery_interval_minutes: float = 180.0
    meme_discovery_initial_delay_seconds: float = 15.0
    meme_discovery_max_new: int = 8
    meme_sources: str = "imgflip,reddit"
    meme_reddit_subreddits: str = "MemeTemplatesOfficial,reactiongifs"
    meme_reddit_user_agent: str = "cloudmini-bot/1.0 (meme discovery)"
    meme_max_templates: int = 300
    meme_max_download_bytes: int = 12 * 1024 * 1024
    meme_template_max_bytes: int = 1_200_000
    meme_max_bytes: int = 900_000
    meme_max_width: int = 420
    meme_render_max_width: int = 480
    meme_fps: int = 10
    meme_max_duration_seconds: float = 6.0
    meme_max_text_chars: int = 80
    meme_cooldown_seconds: float = 120.0
    meme_auto_describe: bool = True
    meme_describe_max_per_cycle: int = 4
    meme_auto_ingest: bool = True
    meme_font_path: str = ""
    meme_ffmpeg_path: str = "ffmpeg"

    api_timeout_seconds: float = 150.0
    api_max_retries: int = 2
    channel_cooldown_seconds: float = 0.5
    system_prompt: str = ""
    log_level: str = "INFO"

    @property
    def chat_completions_url(self) -> str:
        return f"{self.api_base_url}/chat/completions"

    @property
    def models_url(self) -> str:
        return f"{self.api_base_url}/models"

    def redacted_summary(self) -> dict[str, object]:
        return {
            "api_base_url": self.api_base_url,
            "model": self.model,
            "respond_mode": self.respond_mode,
            "enable_tools": self.enable_tools,
            "enable_vision": self.enable_vision,
            "enable_memes": self.enable_memes,
            "meme_discovery_enabled": self.meme_discovery_enabled,
            "enable_silence_followup": self.enable_silence_followup,
            "show_typing": self.show_typing,
            "allow_dms": self.allow_dms,
            "allowed_channels": len(self.allowed_channel_ids),
            "allowed_guilds": len(self.allowed_guild_ids),
            "has_modal_proxy_auth": bool(self.modal_proxy_key and self.modal_proxy_secret),
        }

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "BotConfig":
        src = os.environ if env is None else env
        discord_token = _first_env(src, "DISCORD_TOKEN", "DISCORD_BOT_TOKEN")
        if not discord_token:
            raise ValueError("Missing required environment variable: DISCORD_TOKEN")

        raw_url = _first_env(src, "CLOUDMINI_API_URL", "OPENAI_BASE_URL", "API_URL", "BASE_URL")
        api_base_url = normalize_api_base_url(raw_url)

        api_key = _first_env(src, "CLOUDMINI_API_KEY", "OPENAI_API_KEY", "API_KEY")
        if not api_key:
            raise ValueError("Missing required environment variable: CLOUDMINI_API_KEY (or OPENAI_API_KEY)")

        model = _first_env(
            src,
            "CLOUDMINI_MODEL",
            "OPENAI_MODEL",
            "MODEL",
            default="waddie/cloudmini-3.2-FP8",
        )

        modal_key = _first_env(src, "MODAL_PROXY_KEY", "MODAL_KEY") or None
        modal_secret = _first_env(src, "MODAL_PROXY_SECRET", "MODAL_SECRET") or None

        respond_mode = _first_env(src, "RESPOND_MODE", default="ambient").lower()
        if respond_mode not in ("ambient", "mention"):
            raise ValueError(f"RESPOND_MODE must be 'ambient' or 'mention', got {respond_mode!r}")

        show_typing = _first_env(src, "SHOW_TYPING", default="smart").lower()
        if show_typing not in ("smart", "always", "off"):
            raise ValueError(f"SHOW_TYPING must be 'smart', 'always', or 'off', got {show_typing!r}")

        return cls(
            discord_token=discord_token,
            api_base_url=api_base_url,
            api_key=api_key,
            model=model,
            modal_proxy_key=modal_key,
            modal_proxy_secret=modal_secret,
            respond_mode=respond_mode,
            allowed_channel_ids=_parse_id_set(_first_env(src, "ALLOWED_CHANNEL_IDS")),
            allowed_guild_ids=_parse_id_set(_first_env(src, "ALLOWED_GUILD_IDS")),
            allow_dms=_parse_bool(_first_env(src, "ALLOW_DMS"), True),
            debounce_seconds=_parse_float(_first_env(src, "DEBOUNCE_SECONDS"), 1.2, min_value=0.0),
            mention_debounce_seconds=_parse_float(_first_env(src, "MENTION_DEBOUNCE_SECONDS"), 0.35, min_value=0.0),
            typing_extend_seconds=_parse_float(_first_env(src, "TYPING_EXTEND_SECONDS"), 1.5, min_value=0.0),
            enable_silence_followup=_parse_bool(_first_env(src, "ENABLE_SILENCE_FOLLOWUP"), True),
            silence_followup_seconds=_parse_float(_first_env(src, "SILENCE_FOLLOWUP_SECONDS"), 2.2, min_value=0.4),
            max_silence_followups=_parse_int(_first_env(src, "MAX_SILENCE_FOLLOWUPS"), 1, min_value=0),
            enable_tools=_parse_bool(_first_env(src, "ENABLE_TOOLS"), True),
            enable_vision=_parse_bool(_first_env(src, "ENABLE_VISION"), True),
            enable_memes=_parse_bool(_first_env(src, "ENABLE_MEMES"), True),
            enable_custom_emoji_sanitize=_parse_bool(_first_env(src, "ENABLE_CUSTOM_EMOJI_SANITIZE"), True),
            split_newline_bubbles=_parse_bool(_first_env(src, "SPLIT_NEWLINE_BUBBLES"), True),
            max_bubbles_per_turn=_parse_int(_first_env(src, "MAX_BUBBLES_PER_TURN"), 5, min_value=1),
            bubble_delay_seconds=_parse_float(_first_env(src, "BUBBLE_DELAY_SECONDS"), 0.45, min_value=0.0),
            show_typing=show_typing,
            sync_slash_commands=_parse_bool(_first_env(src, "SYNC_SLASH_COMMANDS"), True),
            temperature=_parse_float(_first_env(src, "TEMPERATURE"), 0.75, min_value=0.0),
            top_p=_parse_float(_first_env(src, "TOP_P"), 0.95, min_value=0.0),
            top_k=_parse_int(_first_env(src, "TOP_K"), 64, min_value=0),
            min_p=_parse_float(_first_env(src, "MIN_P"), 0.07, min_value=0.0),
            repetition_penalty=_parse_float(_first_env(src, "REPETITION_PENALTY"), 1.08, min_value=0.5),
            frequency_penalty=_parse_float(_first_env(src, "FREQUENCY_PENALTY"), 0.15, min_value=-2.0),
            presence_penalty=_parse_float(_first_env(src, "PRESENCE_PENALTY"), 0.10, min_value=-2.0),
            max_tokens=_parse_int(_first_env(src, "MAX_TOKENS"), 180, min_value=1),
            max_history_turns=_parse_int(_first_env(src, "MAX_HISTORY_TURNS"), 18, min_value=4),
            max_prompt_chars=_parse_int(_first_env(src, "MAX_PROMPT_CHARS"), 4800, min_value=1000),
            idle_reset_minutes=_parse_float(_first_env(src, "IDLE_RESET_MINUTES"), 20.0, min_value=0.0),
            max_image_edge=_parse_int(_first_env(src, "MAX_IMAGE_EDGE"), 1024, min_value=128),
            max_image_bytes=_parse_int(_first_env(src, "MAX_IMAGE_BYTES"), 2 * 1024 * 1024, min_value=16384),
            meme_library_dir=_first_env(src, "MEME_LIBRARY_DIR", default="data/memes"),
            meme_discovery_enabled=_parse_bool(_first_env(src, "MEME_DISCOVERY_ENABLED"), True),
            meme_discovery_interval_minutes=_parse_float(
                _first_env(src, "MEME_DISCOVERY_INTERVAL_MINUTES"), 180.0, min_value=1.0
            ),
            meme_discovery_initial_delay_seconds=_parse_float(
                _first_env(src, "MEME_DISCOVERY_INITIAL_DELAY_SECONDS"), 15.0, min_value=0.0
            ),
            meme_discovery_max_new=_parse_int(_first_env(src, "MEME_DISCOVERY_MAX_NEW"), 8, min_value=1),
            meme_sources=_first_env(src, "MEME_SOURCES", default="imgflip,reddit").lower(),
            meme_reddit_subreddits=_first_env(
                src, "MEME_REDDIT_SUBREDDITS", default="MemeTemplatesOfficial,reactiongifs"
            ),
            meme_reddit_user_agent=_first_env(
                src, "MEME_REDDIT_USER_AGENT", default="cloudmini-bot/1.0 (meme discovery)"
            ),
            meme_max_templates=_parse_int(_first_env(src, "MEME_MAX_TEMPLATES"), 300, min_value=1),
            meme_max_download_bytes=_parse_int(
                _first_env(src, "MEME_MAX_DOWNLOAD_BYTES"), 12 * 1024 * 1024, min_value=65536
            ),
            meme_template_max_bytes=_parse_int(
                _first_env(src, "MEME_TEMPLATE_MAX_BYTES"), 1_200_000, min_value=65536
            ),
            meme_max_bytes=_parse_int(_first_env(src, "MEME_MAX_BYTES"), 900_000, min_value=65536),
            meme_max_width=_parse_int(_first_env(src, "MEME_MAX_WIDTH"), 420, min_value=120),
            meme_render_max_width=_parse_int(_first_env(src, "MEME_RENDER_MAX_WIDTH"), 480, min_value=120),
            meme_fps=_parse_int(_first_env(src, "MEME_FPS"), 10, min_value=1),
            meme_max_duration_seconds=_parse_float(
                _first_env(src, "MEME_MAX_DURATION_SECONDS"), 6.0, min_value=0.5
            ),
            meme_max_text_chars=_parse_int(_first_env(src, "MEME_MAX_TEXT_CHARS"), 80, min_value=8),
            meme_cooldown_seconds=_parse_float(_first_env(src, "MEME_COOLDOWN_SECONDS"), 120.0, min_value=0.0),
            meme_auto_describe=_parse_bool(_first_env(src, "MEME_AUTO_DESCRIBE"), True),
            meme_describe_max_per_cycle=_parse_int(
                _first_env(src, "MEME_DESCRIBE_MAX_PER_CYCLE"), 4, min_value=0
            ),
            meme_auto_ingest=_parse_bool(_first_env(src, "MEME_AUTO_INGEST"), True),
            meme_font_path=_first_env(src, "MEME_FONT_PATH", default=""),
            meme_ffmpeg_path=_first_env(src, "MEME_FFMPEG_PATH", default="ffmpeg"),
            api_timeout_seconds=_parse_float(_first_env(src, "API_TIMEOUT_SECONDS"), 150.0, min_value=5.0),
            api_max_retries=_parse_int(_first_env(src, "API_MAX_RETRIES"), 2, min_value=0),
            channel_cooldown_seconds=_parse_float(_first_env(src, "CHANNEL_COOLDOWN_SECONDS"), 0.5, min_value=0.0),
            system_prompt=_first_env(src, "SYSTEM_PROMPT", default=""),
            log_level=_first_env(src, "LOG_LEVEL", default="INFO").upper(),
        )
