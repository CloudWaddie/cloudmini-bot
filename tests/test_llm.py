from __future__ import annotations

import json
import httpx
import pytest

from cloudmini_bot.config import BotConfig
from cloudmini_bot.llm import (
    CloudMiniClient,
    parse_chat_completion_response,
    parse_gemma4_raw_tool_call,
)


def test_parse_openai_structured_tool_call() -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "react",
                                "arguments": json.dumps({"message_id": "m3", "emoji": "💀"}),
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 9},
    }
    res = parse_chat_completion_response(payload, 123.4)
    assert res.tool_call is not None
    assert res.tool_call.name == "react"
    assert res.tool_call.arguments == {"message_id": "m3", "emoji": "💀"}
    assert res.text == ""


def test_parse_gemma4_raw_tool_call_fallback() -> None:
    raw = '<|tool_call>call:edit_message{message_id:<|"|>self<|"|>,new_content:<|"|>meant 5090<|"|>}<tool_call|><turn|>'
    tc = parse_gemma4_raw_tool_call(raw)
    assert tc is not None
    assert tc.name == "edit_message"
    assert tc.arguments == {"message_id": "self", "new_content": "meant 5090"}

    tc_ign = parse_gemma4_raw_tool_call("<|tool_call>call:ignore{}<tool_call|>")
    assert tc_ign is not None
    assert tc_ign.name == "ignore"
    assert tc_ign.arguments == {}

    # Malformed tag in content is dropped silently rather than sent verbatim.
    malformed = parse_chat_completion_response(
        {"choices": [{"message": {"content": "<|tool_call>call:react{broken}"}}]},
        10.0,
    )
    assert malformed.tool_call is None
    assert malformed.text == ""


@pytest.mark.asyncio
async def test_client_headers_retries_and_request_body() -> None:
    seen_requests: list[httpx.Request] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        seen_requests.append(request)
        calls += 1
        if calls == 1:
            return httpx.Response(524, text="Cloudflare origin timeout")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "yo"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 2},
            },
        )

    cfg = BotConfig.from_env(
        {
            "DISCORD_TOKEN": "t",
            "CLOUDMINI_API_URL": "https://cloudmini.cloudwaddie.com",
            "CLOUDMINI_API_KEY": "sk-test",
            "CLOUDMINI_MODEL": "waddie/cloudmini-3.2-FP8",
            "MODAL_PROXY_KEY": "mk-1",
            "MODAL_PROXY_SECRET": "ms-2",
            "API_MAX_RETRIES": "2",
        }
    )
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        transport=transport,
        headers={
            "Authorization": f"Bearer {cfg.api_key}",
            "Modal-Key": cfg.modal_proxy_key or "",
            "Modal-Secret": cfg.modal_proxy_secret or "",
        },
    ) as http_client:
        client = CloudMiniClient(cfg, client=http_client)
        res = await client.complete([{"role": "user", "content": "[+0s] [m1] u: hi"}], include_tools=True)

    assert calls == 2
    assert res.text == "yo"
    body = json.loads(seen_requests[-1].content.decode("utf-8"))
    assert body["model"] == "waddie/cloudmini-3.2-FP8"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["top_k"] == 64
    assert body["min_p"] == 0.07
    assert body["repetition_penalty"] == 1.08
    assert body["frequency_penalty"] == 0.15
    assert body["presence_penalty"] == 0.10
    assert len(body["tools"]) == 4
    assert {tool["function"]["name"] for tool in body["tools"]} == {
        "react",
        "edit_message",
        "ignore",
        "make_meme",
    }
    assert seen_requests[-1].headers["Authorization"] == "Bearer sk-test"
    assert seen_requests[-1].headers["Modal-Key"] == "mk-1"


@pytest.mark.asyncio
async def test_client_drops_chat_template_kwargs_on_400() -> None:
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if "chat_template_kwargs" in body:
            return httpx.Response(400, text="Unknown parameter: chat_template_kwargs")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    cfg = BotConfig.from_env(
        {
            "DISCORD_TOKEN": "t",
            "CLOUDMINI_API_URL": "https://strict-openai.example/v1",
            "CLOUDMINI_API_KEY": "sk-test",
        }
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = CloudMiniClient(cfg, client=http_client)
        res = await client.complete([{"role": "user", "content": "hi"}], include_tools=False)

    assert res.text == "ok"
    assert len(seen_bodies) == 2
    assert "chat_template_kwargs" in seen_bodies[0]
    assert "chat_template_kwargs" not in seen_bodies[1]
