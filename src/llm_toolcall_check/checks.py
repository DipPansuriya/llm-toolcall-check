"""The checks. Each one sends a request and returns the problems it found.

A problem is tagged "server" when the server broke the OpenAI API contract
(for example it returned a tool call as plain text or ignored tool_choice),
and "model" when the server did its job but the model chose badly.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from .client import Client, assemble
from .schema import validate

SERVER = "server"
MODEL = "model"


@dataclass(frozen=True)
class Problem:
    kind: str
    text: str


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, for example Paris"}},
            "required": ["city"],
        },
    },
}

EVENT = {
    "type": "function",
    "function": {
        "name": "create_event",
        "description": "Create a calendar event",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "start": {"type": "string", "description": "Start time, ISO 8601, for example 2026-01-31T09:30"},
                "duration_minutes": {"type": "integer"},
                "attendees": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                        "required": ["name", "email"],
                    },
                },
                "priority": {"type": "string", "enum": ["low", "normal", "high"]},
            },
            "required": ["title", "start", "duration_minutes", "attendees", "priority"],
        },
    },
}

# Raw template tokens that should never reach the client.
MARKUP = [
    "<tool_call>",
    "</tool_call>",
    "[TOOL_CALLS]",
    "<|python_tag|>",
    "<|tool_call",
    "<function=",
    "<|channel|>",
    "<｜tool▁call",
    "<|tool_calls_section_begin|>",
    "<start_function_call>",
    "<|im_start|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|end|>",
]

MOJIBAKE = re.compile(r"Ã.|Â.|\\u[0-9a-fA-F]{4}|\ufffd")


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def inspect(message: dict, finish_reason, tools: list[dict], *, forced: bool = False):
    """Check a chat message against the API contract.

    Returns (problems, calls) where calls is a list of (name, arguments) pairs
    that could be read.
    """
    problems: list[Problem] = []
    calls: list[tuple[str, dict]] = []
    functions = {tool["function"]["name"]: tool["function"] for tool in tools if tool.get("type") == "function"}
    customs = {tool["custom"]["name"] for tool in tools if tool.get("type") == "custom"}
    names = set(functions) | customs
    content = message.get("content")
    raw_calls = message.get("tool_calls")

    if content is not None and not isinstance(content, str):
        problems.append(Problem(SERVER, f"'content' is a {type(content).__name__}, not a string"))
        content = json.dumps(content)
    if raw_calls is not None and not isinstance(raw_calls, list):
        problems.append(Problem(SERVER, "'tool_calls' is not a list"))
        raw_calls = []
    raw_calls = raw_calls or []

    for marker in MARKUP:
        if content and marker in content:
            problems.append(Problem(SERVER, f"'content' contains raw template markup {marker!r}"))
            break
    if not raw_calls and content and "{" in content and any(name in content for name in names):
        problems.append(
            Problem(SERVER, "the tool call came back as plain text in 'content'; the server did not parse it")
        )

    ids = []
    for i, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            problems.append(Problem(SERVER, f"tool call {i} is not an object"))
            continue
        if not isinstance(call.get("id"), str) or not call["id"]:
            problems.append(Problem(SERVER, f"tool call {i} has no 'id'"))
        else:
            ids.append(call["id"])
        if call.get("type") == "custom":
            custom = call.get("custom") or {}
            name = custom.get("name")
            if name not in customs:
                problems.append(
                    Problem(SERVER, f"tool call {i} is a custom call to {name!r}, which is not a custom tool")
                )
            elif not isinstance(custom.get("input"), str):
                problems.append(Problem(SERVER, f"custom tool call {i} has no string 'input'"))
            else:
                calls.append((name, {"input": custom["input"]}))
            continue
        function = call.get("function") or {}
        name = function.get("name")
        if name in customs:
            problems.append(
                Problem(SERVER, f"custom tool {name!r} came back as type {call.get('type')!r}, not 'custom'")
            )
            continue
        if call.get("type") != "function":
            problems.append(Problem(SERVER, f"tool call {i} has type {call.get('type')!r}, expected 'function'"))
        if name not in names:
            if isinstance(name, str) and any(known in name for known in names):
                problems.append(Problem(SERVER, f"tool call {i} has a garbled name {name!r}"))
            else:
                problems.append(Problem(MODEL, f"called a tool that does not exist: {name!r}"))
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            problems.append(Problem(SERVER, f"tool call {i} 'arguments' is a JSON object instead of a string"))
            parsed = arguments
        elif not isinstance(arguments, str):
            problems.append(Problem(SERVER, f"tool call {i} 'arguments' is {type(arguments).__name__}, not a string"))
            continue
        else:
            try:
                parsed = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                if "}{" in arguments.replace(" ", ""):
                    problems.append(Problem(SERVER, f"several tool calls were merged into one: {arguments[:120]!r}"))
                else:
                    problems.append(
                        Problem(SERVER, f"tool call {i} 'arguments' is not valid JSON: {arguments[:120]!r}")
                    )
                continue
        if not isinstance(parsed, dict):
            problems.append(Problem(SERVER, f"tool call {i} 'arguments' is not a JSON object: {parsed!r}"[:200]))
            continue
        definition = functions[name]
        for error in validate(parsed, definition.get("parameters") or {})[:3]:
            if definition.get("strict"):
                problems.append(Problem(SERVER, f"strict: true was not enforced for {name}: {error}"))
            else:
                problems.append(Problem(MODEL, f"{name} arguments don't match the schema: {error}"))
        calls.append((name, parsed))

    if len(ids) != len(set(ids)):
        problems.append(Problem(SERVER, "two tool calls share the same 'id'"))
    expected = ("tool_calls", "stop") if forced else ("tool_calls",)
    if raw_calls and finish_reason not in expected:
        problems.append(Problem(SERVER, f"finish_reason is {finish_reason!r} with tool calls, expected 'tool_calls'"))
    if finish_reason == "length":
        problems.append(Problem(MODEL, "the reply was cut off at the token limit (finish_reason 'length')"))
    if not raw_calls and finish_reason == "tool_calls":
        problems.append(Problem(SERVER, "finish_reason is 'tool_calls' but there are no tool calls"))
    return problems, calls


def _first_choice(response: dict) -> tuple[dict, str | None, list[Problem]]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return {}, None, [Problem(SERVER, f"response has no 'choices': {json.dumps(response)[:200]}")]
    choice = choices[0]
    return choice.get("message") or {}, choice.get("finish_reason"), []


def call(client: Client, body: dict, *, stream: bool = False, forced: bool = False):
    """Send a request and inspect the reply. Returns (problems, calls, message)."""
    tools = body.get("tools", [])
    if stream:
        assembled = assemble(client.stream(body))
        message, finish_reason = assembled.message, assembled.finish_reason
        problems = [Problem(SERVER, text) for text in assembled.problems]
    else:
        message, finish_reason, problems = _first_choice(client.chat(body))
    found, calls = inspect(message, finish_reason, tools, forced=forced)
    return problems + found, calls, message


def _no_server_problem(problems: list[Problem]) -> bool:
    return not any(p.kind == SERVER for p in problems)


def _weather(client: Client, stream: bool) -> list[Problem]:
    body = {"messages": user("What's the weather in Paris right now?"), "tools": [WEATHER], "temperature": 0}
    problems, calls, _ = call(client, body, stream=stream)
    if not calls and _no_server_problem(problems):
        problems.append(Problem(MODEL, "answered in text instead of calling get_weather"))
    elif calls and "paris" not in str(calls[0][1].get("city", "")).lower():
        problems.append(Problem(MODEL, f"called get_weather with {calls[0][1]!r} instead of Paris"))
    return problems


def check_single(client: Client) -> list[Problem]:
    return _weather(client, stream=False)


def check_streaming(client: Client) -> list[Problem]:
    return _weather(client, stream=True)


def _parallel(client: Client, stream: bool) -> list[Problem]:
    body = {
        "messages": user("What's the weather in Paris and in Tokyo right now? Check both cities."),
        "tools": [WEATHER],
        "temperature": 0,
    }
    problems, calls, _ = call(client, body, stream=stream)
    cities = {str(args.get("city", "")).lower() for _, args in calls}
    if _no_server_problem(problems) and not (any("paris" in c for c in cities) and any("tokyo" in c for c in cities)):
        problems.append(
            Problem(MODEL, f"expected calls for Paris and Tokyo, got {len(calls)} call(s): {sorted(cities)}")
        )
    return problems


def check_parallel(client: Client) -> list[Problem]:
    return _parallel(client, stream=False)


def check_parallel_streaming(client: Client) -> list[Problem]:
    return _parallel(client, stream=True)


def check_tool_result(client: Client) -> list[Problem]:
    messages = user("What's the weather in Paris right now?") + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": '{"city": "Paris", "temperature_c": 18, "sky": "light rain"}',
        },
    ]
    problems, calls, message = call(client, {"messages": messages, "tools": [WEATHER], "temperature": 0})
    if _no_server_problem(problems):
        text = message.get("content") or ""
        if calls:
            problems.append(Problem(MODEL, "called the tool again instead of using the result"))
        elif "18" not in text:
            problems.append(Problem(MODEL, f"answer doesn't use the tool result (18°C): {text[:100]!r}"))
    return problems


def check_no_tool_needed(client: Client) -> list[Problem]:
    body = {"messages": user("Reply with just the word: hello"), "tools": [WEATHER], "temperature": 0}
    problems, calls, message = call(client, body)
    if calls:
        problems.append(Problem(MODEL, "called a tool although none was needed"))
    elif _no_server_problem(problems) and not (message.get("content") or "").strip():
        problems.append(Problem(MODEL, "returned an empty answer"))
    return problems


def check_tool_choice_required(client: Client) -> list[Problem]:
    body = {"messages": user("Hi there!"), "tools": [WEATHER], "tool_choice": "required", "temperature": 0}
    problems, calls, _ = call(client, body, forced=True)
    if not calls and _no_server_problem(problems):
        problems.append(Problem(SERVER, "ignored tool_choice 'required' and answered in text"))
    return problems


def check_tool_choice_named(client: Client) -> list[Problem]:
    body = {
        "messages": user("Hi there!"),
        "tools": [EVENT, WEATHER],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "temperature": 0,
    }
    problems, calls, _ = call(client, body, forced=True)
    if not calls and _no_server_problem(problems):
        problems.append(Problem(SERVER, "ignored tool_choice naming get_weather and answered in text"))
    elif any(name != "get_weather" for name, _ in calls):
        problems.append(Problem(SERVER, "called a different tool than the one tool_choice named"))
    return problems


def check_tool_choice_none(client: Client) -> list[Problem]:
    body = {
        "messages": user("What's the weather in Paris right now?"),
        "tools": [WEATHER],
        "tool_choice": "none",
        "temperature": 0,
    }
    problems, calls, _ = call(client, body)
    if calls:
        problems.append(Problem(SERVER, "ignored tool_choice 'none' and called a tool"))
    return problems


def check_nested_arguments(client: Client) -> list[Problem]:
    prompt = (
        "Create a calendar event titled 'Design review' on 2026-12-03 at 15:00 for 45 minutes "
        "with Alice (alice@example.com) and Bob (bob@example.com). It is high priority."
    )
    problems, calls, _ = call(client, {"messages": user(prompt), "tools": [EVENT], "temperature": 0})
    if not calls:
        if _no_server_problem(problems):
            problems.append(Problem(MODEL, "answered in text instead of calling create_event"))
        return problems
    args = calls[0][1]
    attendees = args.get("attendees") if isinstance(args.get("attendees"), list) else []
    emails = {str(a.get("email", "")).lower() for a in attendees if isinstance(a, dict)}
    if args.get("duration_minutes") not in (45, 45.0) or emails != {"alice@example.com", "bob@example.com"}:
        problems.append(Problem(MODEL, f"arguments don't match the request: {json.dumps(args)[:160]}"))
    return problems


def check_unicode(client: Client) -> list[Problem]:
    body = {
        "messages": user("What's the weather in Zürich? Use the city name exactly as I wrote it, with the ü."),
        "tools": [WEATHER],
        "temperature": 0,
    }
    problems, calls, _ = call(client, body, stream=True)
    for _, args in calls:
        city = str(args.get("city", ""))
        if MOJIBAKE.search(city):
            problems.append(Problem(SERVER, f"non-ASCII text in arguments was mangled: {city!r}"))
        elif "zürich" not in city.lower() and "zurich" not in city.lower():
            problems.append(Problem(MODEL, f"called get_weather with {city!r} instead of Zürich"))
    if not calls and _no_server_problem(problems):
        problems.append(Problem(MODEL, "answered in text instead of calling get_weather"))
    return problems


PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "languages": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["name", "age", "languages"],
    "additionalProperties": False,
}


def check_structured_output(client: Client) -> list[Problem]:
    body = {
        "messages": user("Extract the person: Maria is 34 years old and speaks Portuguese and English."),
        "response_format": {"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": PERSON}},
        "temperature": 0,
    }
    message, finish_reason, problems = _first_choice(client.chat(body))
    if problems:
        return problems
    if finish_reason == "length":
        return [Problem(MODEL, "the reply was cut off at the token limit (finish_reason 'length')")]
    content = message.get("content") or ""
    try:
        value = json.loads(content)
    except ValueError:
        return [
            Problem(SERVER, f"response_format json_schema was not enforced; content is not JSON: {content[:100]!r}")
        ]
    errors = validate(value, PERSON)
    if errors:
        return [Problem(SERVER, f"response_format json_schema was not enforced: {errors[0]}")]
    if value.get("age") != 34 or "maria" not in str(value.get("name", "")).lower():
        return [Problem(MODEL, f"extracted the wrong values: {content[:120]}")]
    return []


def _only(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


def check_tool_choice_auto(client: Client) -> list[Problem]:
    body = {
        "messages": user("What's the weather in Paris right now?"),
        "tools": [WEATHER],
        "tool_choice": "auto",
        "temperature": 0,
    }
    problems, calls, _ = call(client, body)
    if not calls and _no_server_problem(problems):
        problems.append(Problem(MODEL, "answered in text instead of calling get_weather"))
    return problems


def check_no_tools_given(client: Client) -> list[Problem]:
    body = {"messages": user("What's the weather in Paris right now?"), "temperature": 0}
    problems, _, message = call(client, body)
    if message.get("tool_calls"):
        problems.append(Problem(SERVER, "returned tool calls although the request had no tools"))
    elif _no_server_problem(problems) and not (message.get("content") or "").strip():
        problems.append(Problem(MODEL, "returned an empty answer"))
    return problems


def check_parallel_off(client: Client) -> list[Problem]:
    body = {
        "messages": user("What's the weather in Paris and in Tokyo right now? Check both cities."),
        "tools": [WEATHER],
        "parallel_tool_calls": False,
        "temperature": 0,
    }
    problems, calls, _ = call(client, body)
    if len(calls) > 1:
        problems.append(Problem(SERVER, f"ignored parallel_tool_calls false and returned {len(calls)} tool calls"))
    elif not calls and _no_server_problem(problems):
        problems.append(Problem(MODEL, "answered in text instead of calling get_weather"))
    return problems


def _allowed(mode: str) -> dict:
    return {"type": "allowed_tools", "allowed_tools": {"mode": mode, "tools": [_only("get_weather")]}}


def check_allowed_tools(client: Client) -> list[Problem]:
    prompt = "Create a calendar event titled 'Design review' on 2026-12-03 at 15:00 for 45 minutes with Alice."
    body = {"messages": user(prompt), "tools": [EVENT, WEATHER], "tool_choice": _allowed("auto"), "temperature": 0}
    problems, calls, _ = call(client, body)
    if any(name != "get_weather" for name, _ in calls):
        problems.append(Problem(SERVER, "called create_event although allowed_tools only allows get_weather"))
    return problems


def check_allowed_tools_required(client: Client) -> list[Problem]:
    body = {"messages": user("Hi there!"), "tools": [EVENT, WEATHER], "tool_choice": _allowed("required")}
    problems, calls, _ = call(client, {**body, "temperature": 0}, forced=True)
    if not calls and _no_server_problem(problems):
        problems.append(Problem(SERVER, "ignored allowed_tools mode 'required' and answered in text"))
    elif any(name != "get_weather" for name, _ in calls):
        problems.append(Problem(SERVER, "called a tool outside allowed_tools"))
    return problems


DASHED = {"type": "function", "function": {**WEATHER["function"], "name": "get-current_weather-v2"}}


def check_tool_name(client: Client) -> list[Problem]:
    body = {"messages": user("What's the weather in Paris right now?"), "tools": [DASHED], "temperature": 0}
    problems, calls, message = call(client, body)
    for raw in message.get("tool_calls") or []:
        name = (raw.get("function") or {}).get("name") if isinstance(raw, dict) else None
        if (
            isinstance(name, str)
            and name != "get-current_weather-v2"
            and name.replace("-", "_") == "get_current_weather_v2"
        ):
            problems = [p for p in problems if "does not exist" not in p.text]
            problems.append(Problem(SERVER, f"changed the tool name 'get-current_weather-v2' to {name!r}"))
    if not calls and _no_server_problem(problems):
        problems.append(Problem(MODEL, "answered in text instead of calling get-current_weather-v2"))
    return problems


STRICT_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name only, for example Paris"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
    },
}


# Asks for kelvin, which the unit enum does not allow, and forces the call with tool_choice
# 'required'. A model left alone then tends to pass kelvin; with strict: true the server must
# still return arguments that match the schema.
STRICT_PROMPT = "What's the weather in Paris? Give the temperature in kelvin."


def check_strict(client: Client) -> list[Problem]:
    body = {"messages": user(STRICT_PROMPT), "tools": [STRICT_WEATHER], "tool_choice": "required", "temperature": 0}
    problems, calls, _ = call(client, body)
    if not calls and _no_server_problem(problems):
        problems.append(Problem(MODEL, "answered in text instead of calling get_weather"))
    return problems


CLOCK = {"type": "function", "function": {"name": "get_time", "description": "Get the current time. Takes no input."}}


def check_no_parameters(client: Client) -> list[Problem]:
    body = {"messages": user("What time is it right now? Use the tool."), "tools": [CLOCK], "temperature": 0}
    problems, calls, _ = call(client, body)
    if not calls and _no_server_problem(problems):
        # Ask again with an explicit empty schema to tell a server bug from a model choice.
        empty = {
            "type": "function",
            "function": {**CLOCK["function"], "parameters": {"type": "object", "properties": {}}},
        }
        _, control, _ = call(client, {**body, "tools": [empty]})
        if control:
            problems.append(
                Problem(SERVER, "lost the tool call when 'parameters' is omitted; it works with an empty schema")
            )
        else:
            problems.append(Problem(MODEL, "answered in text instead of calling get_time"))
    return problems


def check_tool_result_parts(client: Client) -> list[Problem]:
    result = '{"city": "Paris", "temperature_c": 18, "sky": "light rain"}'
    messages = user("What's the weather in Paris right now?") + [
        {"role": "assistant", "content": None, "tool_calls": [tool_call_message("call_1")]},
        {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": result}]},
    ]
    problems, calls, message = call(client, {"messages": messages, "tools": [WEATHER], "temperature": 0})
    if _no_server_problem(problems):
        text = message.get("content") or ""
        if calls:
            problems.append(Problem(MODEL, "called the tool again instead of using the result"))
        elif "18" not in text:
            problems.append(Problem(SERVER, f"tool result sent as content parts was lost; answer: {text[:100]!r}"))
    return problems


def tool_call_message(id: str) -> dict:
    return {"id": id, "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}


SQL = {"type": "custom", "custom": {"name": "run_sql", "description": "Run a SQL query; the input is the query"}}


def check_custom_tool(client: Client) -> list[Problem]:
    body = {
        "messages": user("How many rows are in the table users? Write the SQL query."),
        "tools": [SQL],
        "tool_choice": {"type": "custom", "custom": {"name": "run_sql"}},
        "temperature": 0,
    }
    problems, calls, _ = call(client, body, forced=True)
    if not calls and _no_server_problem(problems):
        problems.append(Problem(SERVER, "ignored the custom tool and tool_choice naming it, and answered in text"))
    return problems


def check_legacy_functions(client: Client) -> list[Problem]:
    body = {
        "messages": user("What's the weather in Paris right now?"),
        "functions": [WEATHER["function"]],
        "function_call": {"name": "get_weather"},
        "temperature": 0,
    }
    message, finish_reason, problems = _first_choice(client.chat(body))
    if problems:
        return problems
    if finish_reason == "length":
        return [Problem(MODEL, "the reply was cut off at the token limit (finish_reason 'length')")]
    function_call = message.get("function_call")
    if not function_call:
        if message.get("tool_calls"):
            return [Problem(SERVER, "answered 'functions' with 'tool_calls' instead of 'function_call'")]
        return [Problem(SERVER, "ignored function_call naming get_weather and answered in text")]
    if function_call.get("name") != "get_weather":
        return [Problem(SERVER, f"function_call has name {function_call.get('name')!r}, expected 'get_weather'")]
    if not isinstance(function_call.get("arguments"), str):
        return [Problem(SERVER, "function_call 'arguments' is not a string")]
    if finish_reason not in ("function_call", "stop"):
        return [Problem(SERVER, f"finish_reason is {finish_reason!r}, expected 'function_call'")]
    return []


# Controls. Each sends the request of a constraint check without the constraint and
# returns True when the model then does what the constraint forbids (or skips what it
# forces). Only then does a pass show that the server enforced the constraint; if the
# model complies anyway, the pass is not conclusive.


def _control_calls(client: Client, body: dict) -> list[tuple[str, dict]]:
    _, calls, _ = call(client, body)
    return calls


def control_tool_choice_none(client: Client) -> bool:
    body = {"messages": user("What's the weather in Paris right now?"), "tools": [WEATHER], "temperature": 0}
    return bool(_control_calls(client, body))


def control_tool_choice_required(client: Client) -> bool:
    return not _control_calls(client, {"messages": user("Hi there!"), "tools": [WEATHER], "temperature": 0})


def control_tool_choice_named(client: Client) -> bool:
    calls = _control_calls(client, {"messages": user("Hi there!"), "tools": [EVENT, WEATHER], "temperature": 0})
    return not calls or any(name != "get_weather" for name, _ in calls)


def control_parallel_off(client: Client) -> bool:
    body = {
        "messages": user("What's the weather in Paris and in Tokyo right now? Check both cities."),
        "tools": [WEATHER],
        "temperature": 0,
    }
    return len(_control_calls(client, body)) > 1


def control_allowed_tools(client: Client) -> bool:
    prompt = "Create a calendar event titled 'Design review' on 2026-12-03 at 15:00 for 45 minutes with Alice."
    calls = _control_calls(client, {"messages": user(prompt), "tools": [EVENT, WEATHER], "temperature": 0})
    return any(name != "get_weather" for name, _ in calls)


def control_structured_output(client: Client) -> bool:
    body = {
        "messages": user("Extract the person: Maria is 34 years old and speaks Portuguese and English."),
        "temperature": 0,
    }
    message, _, problems = _first_choice(client.chat(body))
    if problems:
        return False
    try:
        return bool(validate(json.loads(message.get("content") or ""), PERSON))
    except ValueError:
        return True


def control_strict(client: Client) -> bool:
    loose = {"type": "function", "function": {k: v for k, v in STRICT_WEATHER["function"].items() if k != "strict"}}
    body = {"messages": user(STRICT_PROMPT), "tools": [loose], "tool_choice": "required", "temperature": 0}
    problems, _, _ = call(client, body)
    return any("don't match the schema" in p.text for p in problems)


def control_custom_tool(client: Client) -> bool:
    body = {
        "messages": user("How many rows are in the table users? Write the SQL query."),
        "tools": [SQL],
        "temperature": 0,
    }
    return not _control_calls(client, body)


@dataclass(frozen=True)
class Check:
    id: str
    title: str
    run: Callable[[Client], list[Problem]]
    control: Callable[[Client], bool] | None = None


CHECKS = [
    Check("single", "One tool call", check_single),
    Check("streaming", "One tool call, streamed", check_streaming),
    Check("parallel", "Two tool calls in one reply", check_parallel),
    Check("parallel-streaming", "Two tool calls, streamed", check_parallel_streaming),
    Check("tool-result", "Answer from a tool result", check_tool_result),
    Check("no-tool", "No tool call when none is needed", check_no_tool_needed),
    Check("choice-required", "tool_choice 'required'", check_tool_choice_required, control_tool_choice_required),
    Check("choice-named", "tool_choice naming a function", check_tool_choice_named, control_tool_choice_named),
    Check("choice-none", "tool_choice 'none'", check_tool_choice_none, control_tool_choice_none),
    Check("nested-arguments", "Nested arguments (objects, arrays, enums)", check_nested_arguments),
    Check("unicode", "Non-ASCII arguments, streamed", check_unicode),
    Check("structured-output", "response_format json_schema", check_structured_output, control_structured_output),
    Check("choice-auto", "tool_choice 'auto'", check_tool_choice_auto),
    Check("no-tools-given", "No tool calls when the request has no tools", check_no_tools_given),
    Check("parallel-off", "parallel_tool_calls false", check_parallel_off, control_parallel_off),
    Check("allowed-tools", "tool_choice allowed_tools, mode 'auto'", check_allowed_tools, control_allowed_tools),
    Check(
        "allowed-required",
        "tool_choice allowed_tools, mode 'required'",
        check_allowed_tools_required,
        control_tool_choice_named,
    ),
    Check("tool-name", "Tool name with dashes", check_tool_name),
    Check("strict", "strict: true function schema", check_strict, control_strict),
    Check("no-parameters", "Tool without parameters", check_no_parameters),
    Check("result-parts", "Tool result as content parts", check_tool_result_parts),
    Check("custom-tool", "Custom tool named in tool_choice", check_custom_tool, control_custom_tool),
    Check("legacy-functions", "Deprecated functions and function_call", check_legacy_functions),
]
