# Fermi estimator agent: build brief

## Goal

A command-line Python agent that answers Fermi questions (for example, "How many piano tuners are there in London?"). It should:

1. Break the question into factors.
2. Search the web for real figures for each factor.
3. Do all arithmetic in code.
4. Return an estimate with a low–high range, its assumptions and their sources.

This is a learning project. Write the agent loop by hand so the flow of control between the model and the harness stays visible. Don't use agent frameworks (LangChain, LlamaIndex and so on).

## Stack

- Python 3.11+
- The Anthropic Python SDK (`anthropic`), using the Messages API with tool use
- Tavily search through the official `tavily-python` SDK (`TavilyClient`)
- API keys come from environment variables `ANTHROPIC_API_KEY` and `TAVILY_API_KEY`, loaded from a `.env` file with `python-dotenv`. Add `.env` to `.gitignore` and provide a `.env.example`.
- The model is set by an env var (`FERMI_MODEL`), defaulting to a current Claude Sonnet model.

## Tools

1. **`web_search(query: str, max_results: int = 5)`**
   - Calls Tavily search with `include_answer` off, so the agent reasons from the sources itself.
   - Returns a compact list of `{title, url, content}`, with `content` cut to about 500 characters per result to keep the context small.

2. **`calculate(expression: str)`**
   - Evaluates arithmetic safely. Never use `eval` or `exec`.
   - Use a small `ast`-based evaluator that allows only numbers, `+ - * / ** %`, parentheses, unary minus, and the functions `round`, `min`, `max`, `sqrt` and `log10`.
   - Returns the result, or a clear error message for anything else.

3. **`submit_estimate(...)`**: the final-answer tool. Calling it ends the loop.
   - Fields: `question`, `estimate` (number), `low`, `high`, `unit`, `assumptions` (a list of `{factor, value, source_url_or_assumed}`), `most_sensitive_assumption`, `reasoning_summary`.
   - The harness prints this as a readable report.

Optional later: **`read_page(url)`** using Tavily Extract, for when a search snippet is too short to contain the figure.

## Agent loop (`agent.py`)

- Start with `messages = [user question]`. Then loop:
  - Call the model with the system prompt and the tool definitions.
  - If `stop_reason == "tool_use"`, run every `tool_use` block. Append the assistant message, then one user message containing all the `tool_result` blocks.
  - If `submit_estimate` was called, print the report and exit.
  - If the model ends its turn with plain text and hasn't called `submit_estimate`, prompt it once to do so.
- Stop after at most 15 iterations. On the last one, tell the model to submit its best estimate now.
- When a tool fails, return the error as a `tool_result` with `is_error: true` so the model can recover. Don't let exceptions crash the loop.
- A `--verbose` flag prints every step: the model's text, each tool call with its arguments, and a shortened version of each result. Seeing the control flow is the point of the project.
- At the end, print the total input and output tokens used.

## System prompt (`prompts.py`)

Tell the model to:

1. Break the question into 3–6 factors before searching.
2. Search for each factor separately, with short, specific queries.
3. Prefer recent, authoritative sources (government statistics, industry bodies) and note the year of each figure.
4. Do ALL arithmetic with `calculate`, never in its head.
5. Where no data can be found, make an explicit, labelled assumption rather than inventing a source.
6. Give a low–high range as well as a point estimate, and name the single assumption that most affects the result.
7. Finish by calling `submit_estimate`.

## Files

```
fermi-agent/
  agent.py           # CLI + loop
  tools.py           # tool schemas + implementations
  prompts.py         # system prompt
  requirements.txt
  .env.example
  .gitignore
  README.md
  tests/
    test_calculate.py
```

## Done when

- `python agent.py "How many piano tuners are there in London?" --verbose` runs end to end and prints a report with sources.
- The `calculate` tests pass, including rejecting inputs such as `__import__('os').system('ls')` and attribute access.
- Two or three different questions each end with a `submit_estimate` report.
