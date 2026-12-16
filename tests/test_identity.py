import json

import httpx
import pytest

from cloudmini_bot.llm import CloudMiniClient
from test_bot_logic import _make_cfg


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [True, False])
@pytest.mark.parametrize("env", [{}, {"SYSTEM_PROMPT": ""}, {"SYSTEM_PROMPT": "   "}])
async def test_no_implicit_system_message(tools, env):
    messages = [{"role": "user", "content": "[+0s] [m1] kai: who are you?"}]

    def handle(request):
        body = json.loads(request.content)
        assert body["messages"] == [{"role": "user", "content": "[+0s] [m1] kai: who are you?"}]
        assert ("tools" in body) == tools
        return httpx.Response(200, json={"choices": [{"message": {"content": "hey"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        await CloudMiniClient(_make_cfg(**env), client=client).complete(messages, include_tools=tools)
    assert len(messages) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [True, False])
async def test_default_identity_is_lowercase_and_does_not_mutate_history(tools):
    identity = (
        "your name is cloudmini. your nickname is mini. you were made by cloudwaddie. "
        "always write those names in lowercase. only introduce yourself when asked."
    )
    messages = [{"role": "user", "content": "[+0s] [m1] kai: who are you?"}]

    def handle(request):
        system, user = json.loads(request.content)["messages"]
        assert system["role"] == "system"
        assert system["content"] == identity
        assert "your name is cloudmini. your nickname is mini. you were made by cloudwaddie." in system["content"]
        assert system["content"].islower()
        assert user == messages[0]
        return httpx.Response(200, json={"choices": [{"message": {"content": "cloudmini"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        await CloudMiniClient(_make_cfg(SYSTEM_PROMPT=identity), client=client).complete(messages, include_tools=tools)
    assert len(messages) == 1


@pytest.mark.asyncio
async def test_existing_prompt_takes_precedence_without_duplicate_identity():
    messages = [{"role": "user", "content": "hi"}]
    seen = []

    def handle(request):
        seen.append(json.loads(request.content)["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "hey"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        llm = CloudMiniClient(_make_cfg(SYSTEM_PROMPT="custom"), client=client)
        await llm.complete(messages)
        await llm.complete([{"role": "system", "content": "explicit"}, *messages])
    assert seen == [[{"role": "system", "content": prompt}, *messages] for prompt in ("custom", "explicit")]
