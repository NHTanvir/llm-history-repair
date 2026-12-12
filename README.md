# llm-history-repair

`llm-history-repair` is a Python library and CLI that fixes broken tool-call history for the Anthropic and OpenAI APIs.

When an agent crashes mid-tool, is trimmed, or resumes an old session, its saved history can hold a tool call with no result, or a result with no call. Every later request then fails with HTTP 400:

- Anthropic: ``messages.16: `tool_use` ids were found without `tool_result` blocks immediately after``
- OpenAI Chat Completions: `An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'`
- OpenAI Responses: `No tool output found for function call call_...`

Sending the same request again never clears the error. The history has to be repaired first.

## Install

```bash
pip install git+https://github.com/NHTanvir/llm-history-repair
```

Python 3.11+, no dependencies.

## Use it in code

```python
from llm_history_repair import repair, validate

for issue in validate(messages, api="anthropic"):
    print(issue)

result = repair(messages, api="anthropic")
result.messages   # safe to send
result.issues     # everything that was changed
```

`api` is `"anthropic"`, `"openai-chat"` or `"openai-responses"`. Your input is never modified.

## Use it from the shell

```bash
llm-history-repair check history.json --api anthropic
llm-history-repair fix history.json --api openai-chat -o fixed.json
```

The file can be a message list or a whole request body with `messages` or `input`. Use `-` for stdin. Exit codes: `0` clean, `1` problems found by `check`, `2` bad input.

## What it fixes

| Problem | Anthropic | Chat | Responses | Repair |
|---|---|---|---|---|
| call without a result | HR101 | HR201 | HR301 | adds an "interrupted" result |
| result without a call | HR102 | HR202 | HR302 | drops it |
| result in the wrong place | HR110 | HR203 | - | moves it next to its call |
| duplicate result | HR111 | HR204 | HR304 | keeps the first |
| other content before `tool_result` | HR103 | - | - | puts results first |
| reasoning item with nothing after it | - | - | HR303 | drops it |

It never calls an API, needs no key, and never rewrites assistant text or tool arguments.

## License

MIT
