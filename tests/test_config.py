from __future__ import annotations

import pytest

from cloudmini_bot.config import BotConfig, normalize_api_base_url


def test_normalize_api_base_url_variants() -> None:
    assert normalize_api_base_url("https://cloudmini.cloudwaddie.com") == "https://cloudmini.cloudwaddie.com/v1"
    assert normalize_api_base_url("https://cloudmini.cloudwaddie.com/") == "https://cloudmini.cloudwaddie.com/v1"
    assert normalize_api_base_url("https://cloudmini.cloudwaddie.com/v1/") == "https://cloudmini.cloudwaddie.com/v1"
    assert (
        normalize_api_base_url("https://cloudmini.cloudwaddie.com/v1/chat/completions")
        == "https://cloudmini.cloudwaddie.com/v1"
    )
    with pytest.raises(ValueError):
        normalize_api_base_url("cloudmini.cloudwaddie.com")


def test_config_from_env_primary_and_aliases() -> None:
    cfg = BotConfig.from_env(
        {
            "DISCORD_TOKEN": "tok-123",
            "CLOUDMINI_API_URL": "https://cloudmini.cloudwaddie.com",
            "CLOUDMINI_API_KEY": "sk-secret",
            "CLOUDMINI_MODEL": "waddie/cloudmini-3.2-FP8",
            "ALLOWED_CHANNEL_IDS": "111, 222",
            "RESPOND_MODE": "ambient",
        }
    )
    assert cfg.api_base_url == "https://cloudmini.cloudwaddie.com/v1"
    assert cfg.chat_completions_url == "https://cloudmini.cloudwaddie.com/v1/chat/completions"
    assert cfg.allowed_channel_ids == frozenset({111, 222})
    summary = cfg.redacted_summary()
    assert "sk-secret" not in str(summary)
    assert "tok-123" not in str(summary)

    alias_cfg = BotConfig.from_env(
        {
            "DISCORD_BOT_TOKEN": "tok-abc",
            "OPENAI_BASE_URL": "https://cloudmini.cloudwaddie.com/v1",
            "OPENAI_API_KEY": "sk-alias",
            "OPENAI_MODEL": "llm",
            "RESPOND_MODE": "mention",
        }
    )
    assert alias_cfg.discord_token == "tok-abc"
    assert alias_cfg.api_key == "sk-alias"
    assert alias_cfg.model == "llm"
    assert alias_cfg.respond_mode == "mention"


def test_config_validation_errors() -> None:
    with pytest.raises(ValueError, match="DISCORD_TOKEN"):
        BotConfig.from_env({"CLOUDMINI_API_URL": "https://x.test", "CLOUDMINI_API_KEY": "k"})
    with pytest.raises(ValueError, match="RESPOND_MODE"):
        BotConfig.from_env(
            {
                "DISCORD_TOKEN": "t",
                "CLOUDMINI_API_URL": "https://x.test",
                "CLOUDMINI_API_KEY": "k",
                "RESPOND_MODE": "invalid",
            }
        )
