"""A small client for the OpenAI chat completions API, built on the standard library.

It returns raw JSON on purpose: the point is to see exactly what the server sent.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field


class HTTPProblem(Exception):
    """The server answered with an error status."""

    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


class Unreachable(Exception):
    """The server could not be reached at all."""


@dataclass
class Stream:
    chunks: list[dict] = field(default_factory=list)
    done: bool = False
    bad_lines: list[str] = field(default_factory=list)


class Client:
    def __init__(
        self, base_url: str, model: str, api_key: str | None = None, timeout: float = 120, max_tokens: int = 4096
    ):
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        # Most servers know only the older 'max_tokens'; OpenAI's reasoning models accept only the newer name.
        self.max_tokens_field = "max_tokens"
        # Reasoning models reject any temperature but the default; checks only use it to reduce randomness.
        self.send_temperature = True
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        # When a list, every exchange is appended to it, tagged with `label` (the running check).
        self.exchanges: list[dict] | None = None
        self.label: str | None = None
        self._payload: dict = {}

    def _record(self, **reply) -> None:
        if self.exchanges is not None:
            self.exchanges.append({"check": self.label, "request": self._payload, **reply})

    def _open(self, body: dict):
        for _ in range(3):
            if not self.send_temperature:
                body = {k: v for k, v in body.items() if k != "temperature"}
            try:
                return self._send(body)
            except HTTPProblem as problem:
                if problem.status != 400:
                    raise
                if self.max_tokens_field == "max_tokens" and "max_completion_tokens" in problem.body:
                    self.max_tokens_field = "max_completion_tokens"
                elif self.send_temperature and "temperature" in body and "'temperature'" in problem.body:
                    self.send_temperature = False
                else:
                    raise
        return self._send(body)

    def adjustments(self) -> list[str]:
        """Request changes made because the server rejected the defaults."""
        notes = []
        if self.max_tokens_field != "max_tokens":
            notes.append("sent max_completion_tokens instead of max_tokens")
        if not self.send_temperature:
            notes.append("left out temperature")
        return notes

    def _send(self, body: dict):
        self._payload = {"model": self.model, self.max_tokens_field: self.max_tokens, **body}
        payload = json.dumps(self._payload).encode()
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(f"{self.base_url}/chat/completions", data=payload, headers=headers)
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            text = error.read().decode("utf-8", errors="replace").strip()
            raise HTTPProblem(error.code, text[:500]) from None
        except urllib.error.URLError as error:
            raise Unreachable(f"cannot reach {self.base_url}: {error.reason}") from None
        except TimeoutError:
            raise HTTPProblem(0, f"no response within {self.timeout:g}s") from None
        except (http.client.HTTPException, ConnectionError) as error:
            raise HTTPProblem(0, f"connection closed without a response ({type(error).__name__})") from None

    def models(self) -> list[str]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        request = urllib.request.Request(f"{self.base_url}/models", headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=min(self.timeout, 15)) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            raise HTTPProblem(error.code, error.read().decode("utf-8", errors="replace")[:200]) from None
        except (urllib.error.URLError, TimeoutError) as error:
            raise Unreachable(f"cannot reach {self.base_url}: {getattr(error, 'reason', error)}") from None
        except ValueError:
            return []
        return [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]

    def chat(self, body: dict) -> dict:
        try:
            try:
                with self._open(body) as response:
                    raw = response.read()
            except (http.client.HTTPException, ConnectionError) as error:
                raise HTTPProblem(0, f"response was cut off ({type(error).__name__})") from None
            try:
                data = json.loads(raw)
            except ValueError:
                raise HTTPProblem(response.status, f"response is not JSON: {raw[:200]!r}") from None
        except HTTPProblem as problem:
            self._record(error={"status": problem.status, "body": problem.body})
            raise
        self._record(response=data)
        return data

    def stream(self, body: dict) -> Stream:
        try:
            result = self._stream(body)
        except HTTPProblem as problem:
            self._record(error={"status": problem.status, "body": problem.body})
            raise
        self._record(stream=result.chunks, done=result.done, bad_lines=result.bad_lines)
        return result

    def _stream(self, body: dict) -> Stream:
        result = Stream()
        try:
            with self._open({**body, "stream": True}) as response:
                for raw in response:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        result.done = True
                        break
                    try:
                        result.chunks.append(json.loads(data))
                    except ValueError:
                        result.bad_lines.append(data[:200])
        except TimeoutError:
            raise HTTPProblem(0, f"stream stalled for more than {self.timeout:g}s") from None
        except (http.client.HTTPException, ConnectionError) as error:
            raise HTTPProblem(0, f"stream was cut off ({type(error).__name__})") from None
        return result


@dataclass
class Assembled:
    """A streamed response put back together the way client SDKs do it."""

    message: dict
    finish_reason: str | None
    problems: list[str]


def assemble(stream: Stream) -> Assembled:
    content = ""
    calls: dict[int, dict] = {}
    name_parts: dict[int, int] = {}
    finish_reason = None
    problems: list[str] = []

    if stream.bad_lines:
        problems.append(f"stream had {len(stream.bad_lines)} line(s) that are not JSON, e.g. {stream.bad_lines[0]!r}")
    if not stream.done:
        problems.append("stream ended without 'data: [DONE]'")

    for chunk in stream.chunks:
        if chunk.get("error"):
            problems.append(f"stream contained an error: {json.dumps(chunk['error'])[:200]}")
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content += delta.get("content") or ""
            for part in delta.get("tool_calls") or []:
                index = part.get("index")
                if not isinstance(index, int):
                    problems.append("a tool call delta has no integer 'index'")
                    index = max(calls, default=0) if not part.get("id") else len(calls)
                call = calls.setdefault(index, {"id": None, "type": None, "function": {"name": "", "arguments": ""}})
                if part.get("id"):
                    if call["id"] and call["id"] != part["id"]:
                        problems.append(f"tool call {index} changed its id mid-stream ({call['id']} -> {part['id']})")
                    call["id"] = part["id"]
                if part.get("type"):
                    call["type"] = part["type"]
                function = part.get("function") or {}
                if function.get("name"):
                    # SDKs concatenate every string they receive, so a repeated name breaks them.
                    call["function"]["name"] += function["name"]
                    name_parts[index] = name_parts.get(index, 0) + 1
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    call["function"]["arguments"] += arguments
                elif arguments is not None:
                    problems.append("streamed 'arguments' is a JSON object instead of a string")
                    call["function"]["arguments"] += json.dumps(arguments)
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

    for index, count in name_parts.items():
        if count > 1:
            problems.append(
                f"tool call {index} sent its name in {count} chunks, so SDKs read it as '{calls[index]['function']['name']}'"
            )

    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    return Assembled(message, finish_reason, problems)
