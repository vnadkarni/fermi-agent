"""A Fermi-question agent whose loop is written without an agent framework.

Usage: python agent.py "How many piano tuners are there in London?" --verbose

Two sides take turns:
  - the MODEL decides what to do next, but can't do anything itself
  - the HARNESS (this file) runs the tools the model asks for and reports back

The API remembers nothing between calls, so `messages` is the agent's whole
memory: we add to it every turn and send all of it every time.
"""

import argparse
import os
import sys

import anthropic
from braintrust import auto_instrument, current_span, flush, init_logger, traced
from dotenv import load_dotenv

from prompts import LAST_CHANCE, NUDGE, SYSTEM_PROMPT
from tools import TOOL_SCHEMAS, run_tool

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_ITERATIONS = 15


# One span for the whole run. Every other span nests inside it.
# notrace_io stops it recording its arguments, which include the client and
# therefore the API key. We log the question and the answer ourselves instead.
@traced(type="task", notrace_io=True)
def run_agent(client, model: str, question: str, verbose: bool = False):
    """Run the loop. Returns (estimate or None, input tokens, output tokens)."""
    current_span().log(input=question, metadata={"model": model})
    messages = [{"role": "user", "content": question}]
    estimate = None
    nudged = False
    input_tokens = output_tokens = 0

    for iteration in range(1, MAX_ITERATIONS + 1):
        current_span().log(metadata={"iterations": iteration})
        if verbose:
            print(f"\n=== Iteration {iteration} ===")

        # 1. The model's turn: send everything so far, get its next move.
        response = client.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": "high"},
        )
        input_tokens += response.usage.input_tokens
        output_tokens += response.usage.output_tokens
        messages.append({"role": "assistant", "content": response.content})
        if verbose:
            print_model_turn(response)

        # 2. The harness's turn: stop_reason says why the model stopped, and
        #    that decides what we send back.
        if response.stop_reason == "tool_use":
            # It wants tools. Run them all and collect the results.
            reply = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                result, failed = run_tool(block.name, block.input)
                if verbose:
                    print(f"[{'error' if failed else 'result'}] {shorten(result)}")
                reply.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                        "is_error": failed,
                    }
                )
                if block.name == "submit_estimate" and not failed:
                    estimate = block.input
            if estimate:
                break  # EXIT: we have an answer.

        elif response.stop_reason == "end_turn" and not nudged:
            # It stopped without submitting. Remind it, but only once.
            reply = [{"type": "text", "text": NUDGE}]
            nudged = True

        else:
            # EXIT: it ignored the reminder, was cut off, or refused.
            print(f"Stopped without an estimate ({response.stop_reason}).")
            break

        # 3. Add our reply to the conversation and go round again.
        if iteration == MAX_ITERATIONS - 1:
            reply.append({"type": "text", "text": LAST_CHANCE})
        messages.append({"role": "user", "content": reply})

    else:
        # EXIT: the for loop ran out of iterations without reaching a break.
        print(f"No estimate after {MAX_ITERATIONS} iterations.")

    current_span().log(output=estimate)
    return estimate, input_tokens, output_tokens


# --- Printing ----------------------------------------------------------------


def shorten(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[:limit] + "..."


def print_model_turn(response) -> None:
    for block in response.content:
        if block.type == "thinking" and block.thinking:
            print(f"[thinking] {block.thinking}")
        elif block.type == "text":
            print(f"[text] {block.text}")
        elif block.type == "tool_use":
            print(f"[tool call] {block.name} {block.input}")
    print(f"[stop reason] {response.stop_reason}")


def print_report(e: dict) -> None:
    print(f"\n{e['question']}")
    print(f"\nEstimate: {e['estimate']:,} {e['unit']}")
    print(f"Range:    {e['low']:,} to {e['high']:,}")
    print("\nAssumptions:")
    for a in e["assumptions"]:
        print(f"  - {a['factor']}: {a['value']}")
        print(f"    {a['source_url_or_assumed']}")
    print(f"\nMost sensitive assumption: {e['most_sensitive_assumption']}")
    print(f"\nReasoning: {e['reasoning_summary']}")


# --- Command line ------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a Fermi question.")
    parser.add_argument("question")
    parser.add_argument("--verbose", action="store_true", help="print every step")
    args = parser.parse_args()

    load_dotenv()
    for key in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY"):
        if not os.getenv(key):
            sys.exit(f"{key} is not set. Add it to your .env file.")

    # Tracing is optional: it is switched on only if there is a Braintrust key.
    if os.getenv("BRAINTRUST_API_KEY"):
        init_logger(project="fermi-agent")  # where the spans are sent
        auto_instrument()  # gives each call to Claude its own span

    try:
        estimate, input_tokens, output_tokens = run_agent(
            client=anthropic.Anthropic(),
            model=os.getenv("FERMI_MODEL") or DEFAULT_MODEL,
            question=args.question,
            verbose=args.verbose,
        )
    except anthropic.APIError as error:
        sys.exit(f"Claude API error: {error}")
    finally:
        flush()  # send any spans still waiting, before the program exits

    if estimate:
        print_report(estimate)
    print(f"\nTokens used: {input_tokens:,} input, {output_tokens:,} output")
    if not estimate:
        sys.exit(1)


if __name__ == "__main__":
    main()
