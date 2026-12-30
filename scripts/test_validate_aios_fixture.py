import json
import unittest
from validate_aios_fixture import audit, response_from_sse


def call():
    return {"request": {"messages": [{"role": "user", "content": "weather"}],
                        "tools": [{"type": "function", "function": {"name": "mcp__amap__weather"}}]},
            "reference_response": {"choices": [{"message": {"tool_calls": [
                {"function": {"name": "mcp__amap__weather", "arguments": '{"city":"上海"}'}}
            ]}}]}}


class FixtureGate(unittest.TestCase):
    def test_valid_registry_and_response(self):
        result = audit([call()], ["mcp__amap__"])
        self.assertTrue(result["fixture_valid"])
        self.assertTrue(result["model_protocol_valid"])
        self.assertEqual(result["model_numerical_accuracy"], "not-evaluated")

    def test_frozen_json_string_fields(self):
        row = call()
        row["request"] = json.dumps(row["request"])
        row["reference_response"] = json.dumps(row["reference_response"])
        self.assertTrue(audit([row])["model_protocol_valid"])

    def test_missing_provider_invalidates_fixture(self):
        result = audit([call()], ["mcp__bocha__"])
        self.assertFalse(result["fixture_valid"])
        self.assertEqual(result["fixture_issues"][0]["prefix"], "mcp__bocha__")

    def test_provider_presence_does_not_prove_required_capability(self):
        result = audit([call()], ["mcp__amap__"], ["mcp__amap__routing"])
        self.assertFalse(result["fixture_valid"])
        self.assertEqual(result["fixture_issues"][0]["tool"], "mcp__amap__routing")
        self.assertTrue(result["model_protocol_valid"])

    def test_required_capability_does_not_whitelist_unknown_response(self):
        row = call()
        row["reference_response"]["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "unknown"
        result = audit([row], required_names=["mcp__amap__weather"])
        self.assertTrue(result["fixture_valid"])
        self.assertFalse(result["model_protocol_valid"])

    def test_unknown_response_is_model_failure_not_missing_fixture(self):
        row = call()
        row["reference_response"]["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "unknown"
        result = audit([row], ["mcp__amap__"])
        self.assertTrue(result["fixture_valid"])
        self.assertFalse(result["model_protocol_valid"])

    def test_unknown_history_is_distinct_from_response(self):
        row = call()
        row["request"]["messages"].append({"role": "assistant", "tool_calls": [
            {"function": {"name": "old-tool"}}]})
        result = audit([row])
        self.assertTrue(result["fixture_valid"])
        self.assertTrue(result["model_protocol_valid"])
        self.assertEqual(len(result["unregistered_history"]), 1)

    def test_duplicate_and_malformed_arguments(self):
        row = call()
        row["request"]["tools"] *= 2
        row["reference_response"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "[]"
        result = audit([row])
        self.assertFalse(result["fixture_valid"])
        self.assertFalse(result["model_protocol_valid"])

    def test_stream_fragments_and_api_errors(self):
        chunks = [
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "mcp__amap__", "arguments": "{"}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "weather", "arguments": "}"}}]}}]},
            {"error": {"message": "bad tool XML"}},
        ]
        response, errors = response_from_sse("\n".join("data: " + json.dumps(x) for x in chunks) + "\ndata: [DONE]")
        row = call()
        row.update(reference_response=response, response_errors=errors)
        self.assertEqual(response["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "mcp__amap__weather")
        self.assertFalse(audit([row])["model_protocol_valid"])
        row["reference_response"] = "data: " + json.dumps(chunks[0]) + "\ndata: " + json.dumps(chunks[1]) + "\ndata: [DONE]"
        row.pop("response_errors")
        self.assertTrue(audit([row])["model_protocol_valid"])


if __name__ == "__main__":
    unittest.main()
