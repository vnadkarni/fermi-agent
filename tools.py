"""The tools: what the model is told about them, and the code that runs them.

The model never runs anything itself. It only sees TOOL_SCHEMAS and replies
with "please call this tool with these arguments". agent.py then calls
run_tool(), which does the actual work.
"""

import ast
import json
import math
import operator

from braintrust import traced
from tavily import TavilyClient

# --- calculate ---------------------------------------------------------------

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

FUNCTIONS = {
    "round": lambda x, digits=0: round(x, int(digits)),
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log10": math.log10,
}


@traced(type="tool")
def calculate(expression: str) -> float:
    """Work out an arithmetic expression without using eval().

    ast.parse() turns the text into a tree but doesn't run it. We then walk the
    tree and compute only the kinds of node we recognise.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError:
        raise ValueError(f"Not a valid arithmetic expression: {expression!r}")

    result = _evaluate(tree.body)
    if isinstance(result, complex) or not math.isfinite(result):
        raise ValueError("The result is not a finite real number")
    return result


def _evaluate(node: ast.AST) -> float:
    # A number. Everything is a float, so something huge like 9**9**9 fails
    # at once with an overflow error instead of hanging the program.
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)

    # left <operator> right
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))

    # -something
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate(node.operand)

    # One of the allowed functions, e.g. sqrt(2)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS
        and not node.keywords
    ):
        return FUNCTIONS[node.func.id](*[_evaluate(arg) for arg in node.args])

    raise ValueError(
        f"Not allowed: {ast.unparse(node)!r}. Use only numbers without commas, "
        "+ - * / ** %, parentheses, and round, min, max, sqrt, log10."
    )


# --- web_search --------------------------------------------------------------


@traced(type="tool")
def web_search(query: str, max_results: int = 5) -> str:
    client = TavilyClient()  # reads TAVILY_API_KEY from the environment
    response = client.search(query, max_results=max_results, include_answer=False)
    results = [
        {"title": r["title"], "url": r["url"], "content": r["content"][:500]}
        for r in response["results"]
    ]
    return json.dumps(results, ensure_ascii=False)


# --- submit_estimate ---------------------------------------------------------


@traced(type="tool")
def submit_estimate(**estimate) -> str:
    """Check the final answer. agent.py prints it and ends the loop."""
    if not estimate["low"] <= estimate["estimate"] <= estimate["high"]:
        raise ValueError("low must be <= estimate, and estimate must be <= high")
    return "Estimate accepted"


# --- Running a tool ----------------------------------------------------------

TOOL_FUNCTIONS = {
    "web_search": web_search,
    "calculate": calculate,
    "submit_estimate": submit_estimate,
}


@traced(type="function")
def run_tool(name: str, arguments: dict) -> tuple[str, bool]:
    """Run one tool. Returns (result text, whether it failed).

    Errors are returned, not raised, so the model can read them and try again.
    """
    try:
        return str(TOOL_FUNCTIONS[name](**arguments)), False
    except Exception as error:
        return f"{type(error).__name__}: {error}", True


# --- What the model sees -----------------------------------------------------

# "strict" makes the API guarantee that arguments match the schema.
TOOL_SCHEMAS = [
    {
        "name": "web_search",
        "description": (
            "Search the web for a real-world figure. Returns a list of results, "
            "each with a title, url and short content extract."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A short, specific query"},
                "max_results": {"type": "integer", "description": "Default 5"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "calculate",
        "description": (
            "Evaluate an arithmetic expression. Supports numbers (no thousands "
            "separators), + - * / ** %, parentheses, and the functions round, "
            "min, max, sqrt and log10. Example: 8900000 / 2.4 * 0.05"
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_estimate",
        "description": "Submit the final answer. This ends the task.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "estimate": {"type": "number", "description": "The point estimate"},
                "low": {"type": "number", "description": "Low end of the range"},
                "high": {"type": "number", "description": "High end of the range"},
                "unit": {"type": "string", "description": "e.g. piano tuners"},
                "assumptions": {
                    "type": "array",
                    "description": "One entry per factor used in the estimate",
                    "items": {
                        "type": "object",
                        "properties": {
                            "factor": {"type": "string"},
                            "value": {
                                "type": "string",
                                "description": "The figure, with its unit and year",
                            },
                            "source_url_or_assumed": {
                                "type": "string",
                                "description": (
                                    "The URL of the search result the figure came "
                                    "from, or the word 'assumed'"
                                ),
                            },
                        },
                        "required": ["factor", "value", "source_url_or_assumed"],
                        "additionalProperties": False,
                    },
                },
                "most_sensitive_assumption": {"type": "string"},
                "reasoning_summary": {"type": "string"},
            },
            "required": [
                "question",
                "estimate",
                "low",
                "high",
                "unit",
                "assumptions",
                "most_sensitive_assumption",
                "reasoning_summary",
            ],
            "additionalProperties": False,
        },
    },
]
