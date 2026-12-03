# OpenAI Chat Completions compatibility

The server exposes `/v1/models` and `/v1/chat/completions`. Its public response
format follows [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat).
The checkpoint's native chat template remains responsible for prompting and
history rendering. Qwen XML parameters and JSON bodies inside `<tool_call>`
are internal generation formats, converted by the server before delivery.

A non-streaming tool response has this shape:

```json
{
  "id": "chatcmpl-0000000000000001",
  "object": "chat.completion",
  "created": 1796256000,
  "model": "your-served-model",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call-0000000000000001-0",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{\"id\":\"5000\"}"}
      }]
    },
    "finish_reason": "tool_calls"
  }],
  "usage": {"prompt_tokens": 9, "completion_tokens": 10, "total_tokens": 19}
}
```

`function.arguments` is a JSON-encoded **string**. A string-typed parameter
retains its type even when its XML text looks like a number, boolean, or null.
Streaming uses `text/event-stream` with `chat.completion.chunk` JSON data,
`delta.tool_calls[].index`, a final `finish_reason`, and `data: [DONE]`.
Tool markers split across generation callbacks are withheld. Malformed calls
produce an OpenAI error object (an SSE error object after streaming starts),
rather than exposing incomplete tool protocol in `delta.content`.
Schema validation, `tool_choice`, and `parallel_tool_calls` still apply.

## Repeatable protocol regression

Run the Rust parser, router, and Anthropic adapter tests without GPU inference:

```bash
cargo test --locked -p apxinf-serving
```

For a real HTTP and SDK round trip, install `openai-agents` in your existing
Python 3.10+ environment. Start the deterministic fixture in one terminal:

```bash
cargo run --locked -p apxinf-serving --example tool_protocol_fixture -- xml 18090
```

In another terminal:

```bash
python scripts/test_openai_agent_compatibility.py --base-url http://127.0.0.1:18090/v1
```

Repeat with `json` in place of `xml`. The script checks the OpenAI client's
non-streaming and streaming calls, then runs both modes of the
[OpenAI Agents SDK](https://openai.github.io/openai-agents-python/models/)
through tool selection, local execution, tool-result history, and a final
answer. The fixture sends one character per engine callback and uses the
production HTTP router, worker, parser, and serializers. It replaces inference
only: this proves protocol handling and agent interoperability, not model
quality, GPU behavior, or an entire AIOS benchmark.

ApxInf serves Chat Completions; configure Agents with
`OpenAIChatCompletionsModel` and the server's `/v1` base URL.

Verified on 2026-12-03 with Python 3.12, `openai==3.62.2` and
`openai-agents==0.26.2`: 36 Rust tests and 8 HTTP SDK checks passed.

## Full AIOS online scenario run

On 2026-12-03, source `2455829` also completed all 11 steps of the existing
AIOS online suite using real Qwen3.6-35B-A3B-NVFP4 inference on Jetson Thor.
The scenarios cover navigation, coffee ordering, music recommendation and
pause/next/previous, video, rear-screen mirroring, weather, news, and Lark
forwarding. Nine scenarios used Harness; next/previous used the normal SOP
route. All 11 returned HTTP 200 and nonempty replies.

The 32 model requests and 25 tool calls passed protocol inspection: valid
OpenAI SSE envelopes, JSON argument strings, matching tool-result IDs,
terminal `[DONE]`, and no leaked native XML or stream errors. Four observed
scalar-looking string arguments retained their string types. This run used
AIOS's bundled `openai==3.30.0`, strict server parsing without
`APXINF_TOOL_CALL_LENIENT`, and a pass-through capture proxy.

The AIOS image does not include a pytest suite (`--collect-only` found zero
tests). This result covers its complete online scenario suite. Maps, search,
and video lookup used existing read-only services; vehicle actions, music,
ordering, and message sending used local mocks. No real order or message was
created. The server input limit was 65,536 tokens and the Harness context
window was 32,768; a 20,000-token server limit rejected the full tool catalog
at 20,614 tokens during setup.

Protocol compatibility passed; business acceptance still has four issues:

- Navigation reversed the fuel stop and quiet destination.
- Ordering skipped user confirmation and order preview.
- Music recommendation also attempted an unrequested Lark send, rejected by
  the mock.
- Forwarding omitted 18 trailing characters from the preceding reply. The
  existing Lark mock substitutes the saved news, so its success cannot prove
  verbatim model forwarding.

These are model/workflow observations, outside this server-format fix. The
[validation receipt](evidence/openai-aios-20261203.json) records the image,
binary, configuration, scenario outcomes, and capture hashes. The isolated
service and container were stopped, recipes and hugepage settings were
unchanged, and no clock settings were modified.
