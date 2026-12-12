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

## What it fixes

| Code | Problem | Repair |
|---|---|---|
| HR101 | tool call without a result | adds an "interrupted" result |
| HR102 | result without a call | drops it |
| HR103 | result in the wrong place | moves it next to its call |
| HR104 | duplicate result | keeps the first |
| HR105 | Anthropic: text before `tool_result` | puts results first |
| HR303 | Responses: reasoning item with nothing after it | drops it |

It never calls an API, needs no key, and never rewrites assistant text or tool arguments.

## License

MIT
