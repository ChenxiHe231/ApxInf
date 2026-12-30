#!/usr/bin/env python3
"""Audit AIOS fixtures before attributing model/tool failures to recipe numerics.

Accept a frozen {"calls": [{"request": JSON, "reference_response": ...}]} corpus
or a directory of *.request.json / *.response.sse captures. Reports no prompts,
arguments, credentials, performance claims, or business-success claims.
"""
import argparse
import json
from pathlib import Path


def response_from_sse(data):
    calls, errors = {}, []
    for line in data.splitlines():
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        chunk = json.loads(line[5:])
        if chunk.get("error"):
            errors.append("SSE error")
        for choice in chunk.get("choices", []):
            message = choice.get("delta", choice.get("message", {}))
            for call in message.get("tool_calls", []):
                item = calls.setdefault(call.get("index", 0), {"name": "", "arguments": ""})
                function = call.get("function", {})
                for key in item:
                    item[key] += function.get(key, "") or ""
    return {"choices": [{"message": {"tool_calls": [{"function": v} for v in calls.values()]}}]}, errors


def read_calls(path):
    if path.is_file():
        corpus = json.loads(path.read_text())
        return corpus["calls"]
    calls = []
    for request in sorted(path.glob("*.request.json")):
        row = {"request": json.loads(request.read_text()), "capture": request.name}
        response = request.with_name(request.name.replace(".request.json", ".response.sse"))
        if response.exists():
            row["reference_response"], row["response_errors"] = response_from_sse(response.read_text())
        calls.append(row)
    return calls


def audit(calls, required_prefixes=(), required_names=()):
    fixture, protocol, history = [], [], []
    response_count = 0
    counts = set()
    for index, row in enumerate(calls):
        def issue(target, reason, **details):
            target.append({"call": index, "reason": reason, **details})
        try:
            request = row["request"]
            if isinstance(request, str):
                request = json.loads(request)
            if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
                raise ValueError("request must contain a messages list")
            tools = request.get("tools", [])
            names = [tool["function"]["name"] for tool in tools]
            if any(not isinstance(name, str) or not name for name in names):
                raise ValueError("tool names must be nonempty strings")
        except (KeyError, TypeError, ValueError) as error:
            issue(fixture, "malformed request/tool registry", detail=str(error))
            continue
        registry = set(names)
        counts.add(len(names))
        if len(registry) != len(names):
            issue(fixture, "duplicate tool name")
        for prefix in required_prefixes:
            if not any(name.startswith(prefix) for name in names):
                issue(fixture, "required tool provider absent", prefix=prefix)
        for name in required_names:
            if name not in registry:
                issue(fixture, "required tool absent", tool=name)
        for message in request["messages"]:
            for call in message.get("tool_calls", []) or []:
                name = call.get("function", {}).get("name")
                if name not in registry:
                    issue(history, "history contains an unregistered tool", tool=name)
        response = row.get("reference_response")
        if response is None:
            continue
        response_count += 1
        if isinstance(response, str):
            try:
                if response.lstrip().startswith("data:"):
                    response, stream_errors = response_from_sse(response)
                    for _ in stream_errors:
                        issue(protocol, "model response contains an SSE error")
                else:
                    response = json.loads(response)
            except ValueError:
                issue(protocol, "model response is not JSON")
                continue
        if not isinstance(response, dict):
            issue(protocol, "model response must be a JSON object")
            continue
        for _ in row.get("response_errors", []):
            issue(protocol, "model response contains an SSE error")
        if response.get("error"):
            issue(protocol, "model response contains an API error")
        for choice in response.get("choices", []):
            for call in choice.get("message", {}).get("tool_calls", []) or []:
                function = call.get("function", {})
                name = function.get("name")
                if name not in registry:
                    issue(protocol, "response calls an unregistered tool", tool=name)
                try:
                    arguments = function.get("arguments")
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("arguments must encode an object")
                except (TypeError, ValueError):
                    issue(protocol, "response tool arguments are not a JSON object", tool=name)
    if not calls:
        fixture.append({"reason": "fixture has no calls"})
    return {
        "calls": len(calls), "responses_checked": response_count,
        "tool_schema_counts": sorted(counts), "fixture_valid": not fixture,
        "model_protocol_valid": not protocol if response_count else "not-evaluated",
        "model_numerical_accuracy": "not-evaluated", "business_success": "not-evaluated",
        "performance_acceptance": "not-evaluated", "fixture_issues": fixture,
        "response_protocol_issues": protocol, "unregistered_history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--require-tool-prefix", action="append", default=[])
    parser.add_argument("--require-tool-name", action="append", default=[],
                        help="Require a concrete capability; a provider prefix alone is insufficient")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(read_calls(args.input), args.require_tool_prefix, args.require_tool_name)
    body = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(body)
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}, ensure_ascii=False))
    raise SystemExit(2 if not result["fixture_valid"] else 1 if result["model_protocol_valid"] is False else 0)


if __name__ == "__main__":
    main()
