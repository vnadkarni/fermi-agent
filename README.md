# Fermi agent

A command-line agent that answers Fermi questions such as "How many piano
tuners are there in London?". It breaks the question into factors, searches the
web for figures, does the arithmetic in code, and reports an estimate with a
range, its assumptions and their sources.

It is a learning project: the agent loop calls the Anthropic SDK directly, with
no agent framework, so you can see how control passes between the model and the
code around it.

## Setup

You need [uv](https://docs.astral.sh/uv/), an Anthropic API key and a Tavily
API key.

```
uv venv                                # uses the version in .python-version
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env                   # then fill in the two keys
```

## Use

```
python agent.py "How many piano tuners are there in London?"
python agent.py "How many piano tuners are there in London?" --verbose
```

`--verbose` prints every step: the model's notes, each tool call and a shortened
version of each result.

The agent uses `claude-sonnet-5-5` by default. To use another Claude model, set
`FERMI_MODEL` in `.env`.

## How it works

The model decides what to do but can't do anything itself. The harness
(`agent.py`) runs what the model asks for and reports back. Each time round the
loop:

1. The harness sends the whole conversation so far to the model.
2. The model replies, and `stop_reason` says why it stopped:
   - **It wants tools:** the harness runs them. If one was a valid
     `submit_estimate`, the loop ends and the report is printed.
   - **It finished with plain text:** the harness reminds it once to submit. If
     it does this again, the loop ends without an estimate.
   - **It was cut off or refused:** the loop ends without an estimate.
3. The harness adds the tool results, or the reminder, to the conversation and
   goes round again, up to 15 times.

The API remembers nothing between calls. The `messages` list is the agent's
entire memory.

| File | What it holds |
|---|---|
| `agent.py` | The loop, the report and the command line |
| `tools.py` | The tools: what the model is told about them, and their code |
| `prompts.py` | The system prompt and the two reminders |
| `tests/test_loop.py` | Each path through the loop, using a scripted fake model |
| `tests/test_calculate.py` | The calculator, including inputs it must reject |

## Tracing (optional)

If `BRAINTRUST_API_KEY` is set in `.env`, each run is sent to the `fermi-agent`
project in [Braintrust](https://www.braintrust.dev/) as a tree of spans:

```
run_agent                      the whole run: question, answer, model, iterations
├── anthropic.messages.create  one per call to Claude, with its token counts
├── run_tool                   one per tool call
│   └── web_search / calculate / submit_estimate
└── ...
```

This sends everything in the run to Braintrust: the question, the prompts, the
search results and the answer. With no key, nothing is sent.

## Tests

```
python -m pytest
```

They need no API keys or network.

## Limits

- Answers vary between runs, because the model picks different searches and
  assumptions each time. Read the range, not just the estimate.
- Nothing checks that a cited URL supports its figure. Open the sources that
  matter.
- The model sees only the first 500 characters of each search result, so it can
  miss figures further down a page.
