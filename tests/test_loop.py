"""Tests for the loop, using a fake model that follows a script.

No API keys or network needed. Each test is one path through the loop.
"""

from types import SimpleNamespace

import agent
from prompts import LAST_CHANCE, NUDGE

GOOD_ESTIMATE = {
    "question": "How many?",
    "estimate": 200,
    "low": 100,
    "high": 400,
    "unit": "tuners",
    "assumptions": [
        {"factor": "pianos", "value": "1000", "source_url_or_assumed": "assumed"}
    ],
    "most_sensitive_assumption": "pianos",
    "reasoning_summary": "Because.",
}


def calls(name, arguments):
    """A model turn that asks for one tool."""
    block = SimpleNamespace(type="tool_use", id="id1", name=name, input=arguments)
    return turn("tool_use", block)


def says(text, stop_reason="end_turn"):
    """A model turn that is just text."""
    return turn(stop_reason, SimpleNamespace(type="text", text=text))


def turn(stop_reason, block):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5)
    return SimpleNamespace(stop_reason=stop_reason, content=[block], usage=usage)


class FakeClient:
    """Stands in for anthropic.Anthropic() and plays back scripted turns."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.requests = []  # the messages sent on each call
        self.messages = self  # so that client.messages.create(...) works

    def create(self, messages, **_):
        self.requests.append(list(messages))
        return self.turns.pop(0)

    def last_reply(self):
        """What the harness sent back just before the most recent call."""
        return self.requests[-1][-1]["content"]


def run(client):
    return agent.run_agent(client, "fake-model", "How many?", verbose=True)


def test_tool_call_then_submit():
    client = FakeClient(
        calls("calculate", {"expression": "2 * 100"}),
        calls("submit_estimate", GOOD_ESTIMATE),
    )
    assert run(client) == (GOOD_ESTIMATE, 20, 10)
    assert client.last_reply() == [
        {
            "type": "tool_result",
            "tool_use_id": "id1",
            "content": "200.0",
            "is_error": False,
        }
    ]


def test_tool_error_goes_back_to_the_model():
    client = FakeClient(
        calls("calculate", {"expression": "1 / 0"}),
        calls("submit_estimate", GOOD_ESTIMATE),
    )
    estimate, _, _ = run(client)
    assert client.last_reply()[0]["is_error"] is True
    assert estimate == GOOD_ESTIMATE


def test_impossible_range_is_sent_back_for_correction():
    client = FakeClient(
        calls("submit_estimate", {**GOOD_ESTIMATE, "low": 300}),
        calls("submit_estimate", GOOD_ESTIMATE),
    )
    estimate, _, _ = run(client)
    assert client.last_reply()[0]["is_error"] is True
    assert estimate == GOOD_ESTIMATE


def test_plain_text_gets_one_nudge():
    client = FakeClient(says("About 200."), calls("submit_estimate", GOOD_ESTIMATE))
    estimate, _, _ = run(client)
    assert client.last_reply() == [{"type": "text", "text": NUDGE}]
    assert estimate == GOOD_ESTIMATE


def test_gives_up_after_the_nudge_is_ignored():
    client = FakeClient(says("About 200."), says("Still about 200."))
    estimate, _, _ = run(client)
    assert estimate is None
    assert len(client.requests) == 2


def test_cut_off_reply_stops_the_loop():
    client = FakeClient(says("I was about to", stop_reason="max_tokens"))
    estimate, _, _ = run(client)
    assert estimate is None
    assert len(client.requests) == 1


def test_iteration_limit():
    client = FakeClient(*[calls("calculate", {"expression": "1 + 1"})] * 20)
    estimate, _, _ = run(client)
    assert estimate is None
    assert len(client.requests) == agent.MAX_ITERATIONS
    assert client.last_reply()[-1] == {"type": "text", "text": LAST_CHANCE}
