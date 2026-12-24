"""flatten_tool_messages must keep the information of tool calls as plain text."""

from npcpy.tools import flatten_tool_messages


def _call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_text_next_to_tool_calls_is_kept():
    flat = flatten_tool_messages([
        {"role": "assistant", "content": "Let me check.", "tool_calls": [_call("a", "weather", '{"city": "Paris"}')]},
        {"role": "assistant", "content": None, "tool_calls": [_call("b", "clock", "{}")]},
    ])

    assert flat == [
        {"role": "assistant", "content": 'Let me check.\nCalled weather with: {"city": "Paris"}'},
        {"role": "assistant", "content": "Called clock with: {}"},
    ]


def test_results_without_name_are_matched_by_id():
    flat = flatten_tool_messages([
        {"role": "assistant", "content": "", "tool_calls": [_call("a", "weather", "{}"), _call("b", "clock", "{}")]},
        {"role": "tool", "tool_call_id": "b", "content": "9:30"},
        {"role": "tool", "tool_call_id": "a", "content": "sunny"},
        {"role": "tool", "content": "orphan"},
    ])

    assert [msg["content"] for msg in flat[1:]] == [
        "Result of clock: 9:30", "Result of weather: sunny", "Result of tool: orphan",
    ]
