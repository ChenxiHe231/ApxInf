"""HTTP contract tests with the OpenAI and OpenAI Agents SDKs.

Install openai-agents, start tool_protocol_fixture (xml or json), then run:
python scripts/test_openai_agent_compatibility.py --base-url http://127.0.0.1:18090/v1
The deterministic fixture exercises the real serving router without a GPU.
"""
import argparse
import asyncio
import json

from openai import AsyncOpenAI
from agents import (
    Agent, ModelSettings, OpenAIChatCompletionsModel, Runner,
    function_tool, set_tracing_disabled,
)


async def verify(base_url):
    set_tracing_disabled(True)
    executed = []

    @function_tool
    def lookup(id: str) -> str:
        """Look up the item with the given ID."""
        assert isinstance(id, str) and id == "5000", repr(id)
        executed.append(id)
        return "Item 5000 is available."

    async with AsyncOpenAI(base_url=base_url, api_key="fixture", max_retries=0) as client:
        model = (await client.models.list()).data[0].id
        tools = [{"type": "function", "function": {
            "name": "lookup", "description": "Look up an item.",
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}},
                           "required": ["id"], "additionalProperties": False},
        }}]
        messages = [{"role": "user", "content": "Look up item 5000."}]
        for stream in (False, True):
            response = await client.chat.completions.create(
                model=model, messages=messages, tools=tools, tool_choice="required",
                parallel_tool_calls=False, stream=stream,
                **({"stream_options": {"include_usage": True}} if stream else {}),
            )
            if stream:
                calls = {}
                content = ""
                finish = None
                usage = None
                async for chunk in response:
                    assert chunk.object == "chat.completion.chunk"
                    if chunk.usage:
                        usage = chunk.usage
                    for choice in chunk.choices:
                        content += choice.delta.content or ""
                        finish = choice.finish_reason or finish
                        for call in choice.delta.tool_calls or []:
                            current = calls.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                            current["id"] += call.id or ""
                            if call.function:
                                current["name"] += call.function.name or ""
                                current["arguments"] += call.function.arguments or ""
                assert usage and usage.total_tokens > 0
                assert len(calls) == 1 and 0 in calls
                call = calls[0]
                assert finish == "tool_calls" and not content
            else:
                assert response.object == "chat.completion"
                choice = response.choices[0]
                assert choice.finish_reason == "tool_calls" and choice.message.content is None
                assert len(choice.message.tool_calls) == 1
                item = choice.message.tool_calls[0]
                assert item.type == "function"
                call = {"id": item.id, "name": item.function.name, "arguments": item.function.arguments}
            assert call["id"] and call["name"] == "lookup"
            assert json.loads(call["arguments"]) == {"id": "5000"}
            print(f"PASS OpenAI SDK tool call stream={stream}")

        for stream in (False, True):
            agent = Agent(
                name="Protocol compatibility agent",
                instructions="Call lookup for item 5000, then report the tool result.",
                model=OpenAIChatCompletionsModel(model=model, openai_client=client),
                model_settings=ModelSettings(parallel_tool_calls=False), tools=[lookup],
            )
            before = len(executed)
            if stream:
                result = Runner.run_streamed(agent, "Look up item 5000.", max_turns=3)
                async for _ in result.stream_events():
                    pass
            else:
                result = await Runner.run(agent, "Look up item 5000.", max_turns=3)
            assert len(executed) == before + 1, "agent did not execute exactly one tool"
            assert result.final_output and "5000" in result.final_output
            assert "<tool_call" not in result.final_output
            assert len(result.raw_responses) == 2, "expected tool call and final response"
            print(f"PASS OpenAI Agents SDK tool/result/final round trip stream={stream}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18090/v1")
    asyncio.run(verify(parser.parse_args().base_url))
