import json
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class QuickServer(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind does a reverse DNS lookup that can take seconds.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


from llm_toolcall_check.checks import SERVER, WEATHER, inspect
from llm_toolcall_check.cli import main
from llm_toolcall_check.client import Stream, assemble
from llm_toolcall_check.schema import validate


def tool_call(name="get_weather", arguments='{"city": "Paris"}', id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def completion(message, finish_reason="stop"):
    return {"choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish_reason}]}


def chunk(delta, finish_reason=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def good_server(body):
    """Behaves like a correct server for the weather checks."""
    if body.get("stream"):
        return [
            chunk({"role": "assistant", "tool_calls": [{"index": 0, **tool_call(arguments="")}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}),
            chunk({}, "tool_calls"),
        ]
    return completion({"content": None, "tool_calls": [tool_call()]}, "tool_calls")


def text_server(body):
    """Returns the model's raw tool call as text, a common parser failure."""
    text = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    if body.get("stream"):
        return [chunk({"content": text}), chunk({}, "stop")]
    return completion({"content": text})


@pytest.fixture
def serve():
    servers = []

    def start(respond):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self._send(200, {"data": [{"id": "fake-model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                reply = respond(body)
                if isinstance(reply, tuple):
                    self._send(*reply)
                elif isinstance(reply, list):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for item in reply:
                        self.wfile.write(f"data: {json.dumps(item)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self._send(200, reply)

            def _send(self, status, data):
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = QuickServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/v1"

    yield start
    for server in servers:
        server.shutdown()


def run_json(url, *args, capsys):
    code = main(["--base-url", url, "-n", "1", "--json", *args])
    return code, json.loads(capsys.readouterr().out)


def test_good_server_passes_and_model_is_picked_from_the_list(serve, capsys):
    url = serve(good_server)
    code, report = run_json(url, "--only", "single,streaming", capsys=capsys)
    assert code == 0
    assert report["model"] == "fake-model"
    assert [r["status"] for r in report["results"]] == ["pass", "pass"]


def test_unparsed_tool_call_is_a_server_problem(serve, capsys):
    url = serve(text_server)
    code, report = run_json(url, "-m", "x", "--only", "single,streaming", capsys=capsys)
    assert code == 1
    assert report["summary"]["server_problems"] == ["single", "streaming"]
    texts = [p["text"] for p in report["results"][0]["problems"]]
    assert "'content' contains raw template markup '<tool_call>'" in texts
    assert any("did not parse it" in t for t in texts)


def test_model_problems_only_fail_with_flag(serve, capsys):
    url = serve(lambda body: completion({"content": "It is sunny in Paris."}))
    code, report = run_json(url, "-m", "x", "--only", "single", capsys=capsys)
    assert code == 0
    assert report["results"][0]["problems"][0]["kind"] == "model"
    assert main(["--base-url", url, "-m", "x", "-n", "1", "--only", "single", "--fail-on-model"]) == 1


def test_http_error_is_reported_per_check(serve, capsys):
    url = serve(lambda body: (500, {"error": {"message": "template error"}}))
    code, report = run_json(url, "-m", "x", "--only", "single", capsys=capsys)
    assert code == 1
    problem = report["results"][0]["problems"][0]
    assert problem["kind"] == SERVER
    assert "HTTP 500" in problem["text"] and "template error" in problem["text"]


def test_unreachable_server_exits_2(capsys):
    assert main(["--base-url", "http://127.0.0.1:9/v1", "-m", "x", "-n", "1"]) == 2
    assert "cannot reach" in capsys.readouterr().err


def test_assemble_catches_stream_bugs():
    stream = Stream(
        chunks=[
            chunk({"tool_calls": [{"index": 0, "id": "a", "type": "function", "function": {"name": "get_weather"}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}),
            chunk({}, "tool_calls"),
        ],
        done=False,
    )
    result = assemble(stream)
    assert result.message["tool_calls"][0]["function"]["name"] == "get_weatherget_weather"
    assert "stream ended without 'data: [DONE]'" in result.problems
    assert "streamed 'arguments' is a JSON object instead of a string" in result.problems
    assert any("sent its name in 2 chunks" in p for p in result.problems)


@pytest.mark.parametrize(
    ("message", "finish", "expected"),
    [
        (
            {"tool_calls": [tool_call(arguments={"city": "Paris"})]},
            "tool_calls",
            "is a JSON object instead of a string",
        ),
        ({"tool_calls": [tool_call(arguments='{"city":"Paris"}{"city":"Tokyo"}')]}, "tool_calls", "were merged"),
        ({"tool_calls": [tool_call()]}, "stop", "finish_reason is 'stop'"),
        ({"tool_calls": [tool_call(id=""), tool_call(id="")]}, "tool_calls", "has no 'id'"),
        ({"content": "Sure!<|im_end|>"}, "stop", "raw template markup '<|im_end|>'"),
    ],
)
def test_inspect_flags_server_problems(message, finish, expected):
    problems, _ = inspect(message, finish, [WEATHER])
    assert any(p.kind == SERVER and expected in p.text for p in problems), problems


def test_validate():
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}},
        "required": ["n"],
        "additionalProperties": False,
    }
    assert validate({"n": 3, "tags": ["a"]}, schema) == []
    assert validate({"n": True, "x": 1, "tags": [1]}, schema) == [
        "$.n should be integer, got bool True",
        "$ has unexpected key 'x'",
        "$.tags[0] should be string, got int 1",
    ]


def test_strict_schema_violation_is_a_server_problem():
    from llm_toolcall_check.checks import STRICT_WEATHER

    message = {"tool_calls": [tool_call(arguments='{"city": "Paris", "unit": "kelvin", "country": "FR"}')]}
    problems, _ = inspect(message, "tool_calls", [STRICT_WEATHER])
    assert any(p.kind == SERVER and "strict: true was not enforced" in p.text for p in problems), problems


def test_custom_and_parameterless_tool_calls_are_read():
    from llm_toolcall_check.checks import CLOCK, SQL

    custom = {"id": "c1", "type": "custom", "custom": {"name": "run_sql", "input": "SELECT count(*) FROM users"}}
    problems, calls = inspect({"tool_calls": [custom]}, "tool_calls", [SQL])
    assert problems == [] and calls == [("run_sql", {"input": "SELECT count(*) FROM users"})]
    problems, _ = inspect({"tool_calls": [tool_call(name="run_sql", arguments="{}")]}, "tool_calls", [SQL])
    assert any("came back as type 'function'" in p.text for p in problems), problems
    problems, calls = inspect({"tool_calls": [tool_call(name="get_time", arguments="{}")]}, "tool_calls", [CLOCK])
    assert problems == [] and calls == [("get_time", {})]


def test_request_options_that_servers_ignore(serve, capsys):
    def ignores_options(body):
        if "functions" in body:
            return completion({"content": None, "tool_calls": [tool_call()]}, "tool_calls")
        calls = [tool_call(id="a"), tool_call(arguments='{"city": "Tokyo"}', id="b")]
        if body.get("tool_choice", {}) == "auto" or "allowed_tools" in str(body.get("tool_choice")):
            calls = [tool_call(name="create_event", arguments="{}", id="a")]
        return completion({"content": None, "tool_calls": calls}, "tool_calls")

    url = serve(ignores_options)
    code, report = run_json(url, "-m", "x", "--only", "parallel-off,allowed-tools,legacy-functions", capsys=capsys)
    assert code == 1
    texts = {r["id"]: [p["text"] for p in r["problems"]] for r in report["results"]}
    assert "ignored parallel_tool_calls false and returned 2 tool calls" in texts["parallel-off"]
    assert "called create_event although allowed_tools only allows get_weather" in texts["allowed-tools"]
    assert texts["legacy-functions"] == ["answered 'functions' with 'tool_calls' instead of 'function_call'"]


def test_legacy_function_call_reply_passes(serve, capsys):
    reply = {"content": None, "function_call": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    url = serve(lambda body: completion(reply, "function_call"))
    code, report = run_json(url, "-m", "x", "--only", "legacy-functions", capsys=capsys)
    assert code == 0 and report["results"][0]["status"] == "pass"


def test_cut_off_reply_never_passes(serve, capsys):
    url = serve(lambda body: completion({"content": ""}, "length"))
    _, report = run_json(url, "-m", "x", "--only", "allowed-tools,choice-none", capsys=capsys)
    assert [r["status"] for r in report["results"]] == ["fail", "fail"]
    assert "cut off at the token limit" in report["results"][0]["problems"][0]["text"]


def test_adapts_to_reasoning_model_restrictions(serve, capsys):
    seen = []

    def reasoning_model(body):
        seen.append(sorted(k for k in body if "tokens" in k or k == "temperature"))
        if "max_tokens" in body:
            return 400, {
                "error": {"message": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."}
            }
        if "temperature" in body:
            return 400, {"error": {"message": "Unsupported value: 'temperature' does not support 0 with this model."}}
        return good_server(body)

    url = serve(reasoning_model)
    code, report = run_json(url, "-m", "x", "--only", "single", capsys=capsys)
    assert code == 0 and report["results"][0]["status"] == "pass"
    assert seen[:3] == [
        ["max_tokens", "temperature"],
        ["max_completion_tokens", "temperature"],
        ["max_completion_tokens"],
    ]
    assert all(keys == ["max_completion_tokens"] for keys in seen[3:])
    assert report["request_adjustments"] == ["sent max_completion_tokens instead of max_tokens", "left out temperature"]


def test_save_exchanges_writes_request_and_reply_per_check(serve, capsys, tmp_path):
    url = serve(good_server)
    run_json(url, "-m", "x", "--only", "single,streaming", "--save-exchanges", str(tmp_path), capsys=capsys)
    single = json.loads((tmp_path / "single.json").read_text())
    streamed = json.loads((tmp_path / "streaming.json").read_text())
    assert single[0]["request"]["tools"] and single[0]["response"]["choices"]
    assert streamed[0]["request"]["stream"] is True and streamed[0]["done"] is True


def test_controls_tell_enforcement_from_a_model_that_complies_anyway(serve, capsys, tmp_path):
    two_calls = [tool_call(id="a"), tool_call(arguments='{"city": "Tokyo"}', id="b")]

    def enforcing(body):
        if body.get("parallel_tool_calls") is False:
            return completion({"content": None, "tool_calls": two_calls[:1]}, "tool_calls")
        return completion({"content": None, "tool_calls": two_calls}, "tool_calls")

    url = serve(enforcing)
    args = ("-m", "x", "-n", "2", "--only", "parallel-off,single", "--controls", "--save-exchanges", str(tmp_path))
    _, report = run_json(url, *args, capsys=capsys)
    results = {r["id"]: r for r in report["results"]}
    assert results["parallel-off"]["status"] == "pass"
    assert results["parallel-off"]["control"] == {"runs": 2, "positive": 2}
    assert "control" not in results["single"]
    assert report["summary"]["inconclusive_passes"] == []
    control = json.loads((tmp_path / "parallel-off.control.json").read_text())
    assert len(control) == 2 and "parallel_tool_calls" not in control[0]["request"]

    url = serve(lambda body: completion({"content": None, "tool_calls": two_calls[:1]}, "tool_calls"))
    _, report = run_json(url, "-m", "x", "--only", "parallel-off", "--controls", capsys=capsys)
    assert report["results"][0]["control"] == {"runs": 1, "positive": 0}
    assert report["summary"]["inconclusive_passes"] == ["parallel-off"]
