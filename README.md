# llm-toolcall-check

Check whether your local LLM server handles **tool calling** correctly.

Ollama, vLLM, SGLang, llama.cpp, LM Studio and mlx-lm all offer an OpenAI-compatible API, but tool calling is where they
break most often: the tool call comes back as plain text, streamed arguments arrive broken, parallel calls get
merged, or `tool_choice` is ignored. Your agent then fails with an error that looks like the model's fault.

`llm-toolcall-check` sends a set of small, realistic requests and tells you exactly what went wrong, and **whose fault
it is**: the server's (a bug to report) or the model's (pick another model).

```console
$ llm-toolcall-check --server ollama --model qwen3:4b
Checking qwen3:4b at http://localhost:11434/v1 (3 runs per check)

  ✔ single              3/3  One tool call
  ✔ streaming           3/3  One tool call, streamed
  ...
  ✖ choice-required     0/3  tool_choice 'required'
      server: ignored tool_choice 'required' and answered in text (3x)
  ✖ choice-none         0/3  tool_choice 'none'
      server: ignored tool_choice 'none' and called a tool (3x)
  ✖ parallel-off        0/3  parallel_tool_calls false
      server: ignored parallel_tool_calls false and returned 2 tool calls (3x)
  ✖ allowed-tools       0/3  tool_choice allowed_tools, mode 'auto'
      server: called create_event although allowed_tools only allows get_weather (3x)
  ✖ no-parameters       0/3  Tool without parameters
      server: lost the tool call when 'parameters' is omitted; it works with an empty schema (3x)
  ...

Passed 14 of 23 checks.
Server problems in: choice-required, choice-named, choice-none, parallel-off, allowed-tools, allowed-required, no-parameters, custom-tool, legacy-functions. These are bugs to report to the server.
```

## Install

```sh
pip install llm-toolcall-check
```

Python 3.10 or newer. No dependencies.

## Usage

Start your server, then point `llm-toolcall-check` at it:

```sh
llm-toolcall-check --server ollama --model qwen3:4b
llm-toolcall-check --server vllm                     # uses the only model the server lists
llm-toolcall-check --base-url http://gpu-box:8000/v1 --model Qwen/Qwen3-8B
```

| Option | Meaning |
| --- | --- |
| `--server NAME` | Default local URL for `ollama`, `vllm`, `sglang`, `llama.cpp` or `lmstudio` |
| `--base-url URL` | Any OpenAI-compatible base URL (default: `$OPENAI_BASE_URL`, then Ollama) |
| `-m, --model NAME` | Model to test (default: the only model the server lists) |
| `--api-key KEY` | API key (default: `$LLM_TOOLCALL_CHECK_API_KEY`, then `$OPENAI_API_KEY`) |
| `-n, --runs N` | Runs per check (default: 3). Models are not fully deterministic, so failures show as `2/3` |
| `--only IDS`, `--skip IDS` | Comma-separated check ids, see `--list` |
| `--markdown` | Print a Markdown table you can paste into a bug report |
| `--json` | Print JSON |
| `--fail-on-model` | Also exit 1 when only the model made mistakes |
| `--timeout SECONDS` | Per request (default: 120) |
| `--max-tokens N` | `max_tokens` sent with each request (default: 4096), so short server defaults don't cut replies off |
| `--save-exchanges DIR` | Save every request and reply as `DIR/<check>.json`, to attach to bug reports |
| `--controls` | Also send each constraint check without its constraint, to tell real enforcement from a model that complies anyway (see below) |

Exit codes: `0` no server problems, `1` server problems found, `2` the check could not run (for example the server
is not reachable).

## The checks

| Id | What it sends | What it catches |
| --- | --- | --- |
| `single` | "What's the weather in Paris?" with one tool | Tool call returned as text, missing `id`, `arguments` as an object instead of a string, wrong `finish_reason` |
| `streaming` | The same, with `stream: true` | Broken deltas, missing `index`, name sent twice, no `[DONE]` |
| `parallel` | Two cities in one question | Calls merged into one, duplicate ids |
| `parallel-streaming` | The same, streamed | Arguments of two calls glued together |
| `tool-result` | A conversation with a tool result | Server rejects `role: tool` or `content: null` |
| `no-tool` | A question that needs no tool | Model calls tools anyway |
| `choice-required` | `tool_choice: "required"` | Server ignores it |
| `choice-named` | `tool_choice` naming one function | Server ignores it or calls another tool |
| `choice-none` | `tool_choice: "none"` | Server still calls tools, or leaks raw tool markup |
| `nested-arguments` | A tool with objects, arrays and enums | Arguments that don't match the schema |
| `unicode` | "Zürich", streamed | Mangled non-ASCII text such as `ZÃ¼rich` or `\u00fc` |
| `structured-output` | `response_format: json_schema` | Server doesn't enforce the schema |
| `choice-auto` | `tool_choice: "auto"` | Server rejects or mishandles the explicit default |
| `no-tools-given` | A weather question with no `tools` | Server invents tool calls |
| `parallel-off` | `parallel_tool_calls: false` with two cities | Server still returns several calls |
| `allowed-tools` | `tool_choice: allowed_tools` (mode `auto`) limited to one of two tools | Server lets the model call a tool outside the list |
| `allowed-required` | `allowed_tools` with mode `required` | Server ignores it |
| `tool-name` | A tool named `get-current_weather-v2` | Server rewrites dashes or other valid characters in the name |
| `strict` | A function with `strict: true` and a unit enum, forced with `tool_choice: "required"`, asking for kelvin | Arguments that break the schema although `strict` promises they can't |
| `no-parameters` | A tool with no `parameters` field | Server rejects the tool or loses the call (checked against the same tool with an empty schema) |
| `result-parts` | A tool result sent as `[{"type": "text", ...}]` | Server drops content-part tool results |
| `custom-tool` | A `type: "custom"` tool named in `tool_choice` | Server ignores custom tools or returns them as function calls |
| `legacy-functions` | Deprecated `functions` and `function_call` | Server ignores them or answers with `tool_calls` |

### Does a pass prove enforcement?

Not always. If the model never calls two tools, `parallel_tool_calls: false` passes whether or not the server
enforces it. With `--controls`, each of the nine constraint checks (`choice-*`, `allowed-*`, `parallel-off`,
`structured-output`, `strict`, `custom-tool`) is sent a second time without the constraint, and the tool records
whether the model then shows the behavior the constraint forbids, for example two calls, a call under `none`, or
arguments that break the schema. A pass counts as evidence of enforcement only if that control was positive at
least once; otherwise the pass is reported as not conclusive. JSON output adds
`"control": {"runs": N, "positive": K}` to those checks and `summary.inconclusive_passes`.

Every response is also scanned for raw template tokens such as `<tool_call>`, `[TOOL_CALLS]`, `<|python_tag|>` or
`<|im_end|>`, which mean the server's parser missed something.

### Server problem or model problem?

- **server**: the server broke the OpenAI API contract. The model may have produced a perfect tool call, but the
  server returned it as text, mangled it while streaming, or ignored a request option. Report these to the server
  project; `--markdown` gives you a ready table.
- **model**: the server did its job, but the model chose badly: no tool call, the wrong tool, or arguments that
  don't match the schema. Try a bigger model or a different quantization.

## Results across servers

The research study behind this tool is in a separate repository,
[toolcall-conformance](https://github.com/DipPansuriya/toolcall-conformance), which contains the paper, every
request and response, and the analysis scripts. That repository's `data/v4` dataset was produced with
llm-toolcall-check 0.3.0 (23 checks, ten runs per check, control probes). The numbers below summarize that dataset.
They are not a guarantee for other versions or models, so run the checker against your own setup.

The study covers six servers and four model families (19 configurations in the main set). OpenAI's API is the
reference: gpt-5-mini passes all 23 checks. gpt-4.1-mini passes 22; the exception is custom tools, which OpenAI
documents for GPT-5 models only. Every open configuration has at least 3 server failures. In the 18 configurations
other than mlx-lm with gpt-oss-20b, 107 of 414 configuration–check combinations fail:
- 67 silently ignore the option. The server returns a successful response, but the option has no effect.
- 28 are clear rejections.
- 7 are broken output.
- 5 are crashes.

Every one of these failures happens in all ten runs.

| Check | llama.cpp | LM Studio | mlx-lm | Ollama | SGLang | vLLM |
| --- | --- | --- | --- | --- | --- | --- |
| choice-none | ✖ leaks markup | ✔ | ✖ ignored | ✖ ignored | ✔ | ✖ leaks markup |
| choice-named | ✖ ignored | ✖ rejected | ✖ ignored | ✖ ignored | ✔ | ✔ |
| choice-required | ✔ | ✖ ignored | ✖ ignored | ✖ ignored | ✔ | ✔ |
| no-parameters | ✔ | ✔ | ✔ | ✖ lost call | ✔ | ✔ |
| parallel-off | ✖ ignored | ✖ ignored | ✖ ignored | ✖ ignored | ✖ ignored | ✔ |
| structured-output | ✔ | ✔ | ✖ ignored | ✖ ignored | ✔ | ✔ |
| strict | ✔ | ✔ | ✔ | ✖ ignored | ✔ | ✔ |
| allowed-tools | ✖ ignored | ✖ rejected | ✖ ignored | ✖ ignored | ✖ rejected | ✖ rejected |
| custom-tool | ✖ HTTP 500 | ✖ rejected | ✖ broken | ✖ ignored | ✖ rejected | ✖ rejected |
| legacy-functions | ✖ ignored | ✖ ignored | ✖ ignored | ✖ ignored | ✖ ignored | ✖ ignored |

The table shows the worst result across the main-set models for each server. The mlx-lm gpt-oss-20b configuration
is left out because mlx-lm does not parse gpt-oss output, so that configuration fails every check. The
`allowed-required` row would match `allowed-tools`, and checks that every server passes are omitted. A ✔ on a
constraint check means only that no failure was seen: the paper reports which passes have a conclusive control
probe. Versions: llama.cpp build 12774, LM Studio 0.4.29, mlx-lm 0.32.2, Ollama 0.40.19, SGLang 0.5.23 and vLLM
0.34.0. The exact model and image digests are in `data/v4/artifacts.json` in the study repository.

Some of these are known upstream, for example [ollama#17921](https://github.com/ollama/ollama/issues/17921),
[llama.cpp#30434](https://github.com/ggml-org/llama.cpp/pull/30434) and
[mlx-lm#875](https://github.com/ml-explore/mlx-lm/issues/875).

## Use in CI

Test a model and server combination before you deploy it:

```yaml
- run: pip install llm-toolcall-check
- run: llm-toolcall-check --base-url http://localhost:8000/v1 --model my-model --markdown >> "$GITHUB_STEP_SUMMARY"
```

## How it works

`llm-toolcall-check` talks to `/v1/chat/completions` with the Python standard library and looks at the raw JSON, not at
what an SDK makes of it. Streamed replies are put back together the way the OpenAI SDKs do it (string fields are
concatenated), so it reports what your agent would actually see. Requests use `temperature: 0`.

Nothing is sent anywhere except the server you point it at.

## License

MIT
