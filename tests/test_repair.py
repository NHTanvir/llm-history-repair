import copy
import unittest

from llm_history_repair import repair, validate


def use(ref):
    return {"type": "tool_use", "id": ref, "name": "t", "input": {}}


def res(ref, text="ok"):
    return {"type": "tool_result", "tool_use_id": ref, "content": text}


def codes(issues):
    return [issue.code for issue in issues]


class Anthropic(unittest.TestCase):
    def fix(self, messages):
        before = copy.deepcopy(messages)
        result = repair(messages, "anthropic")
        self.assertEqual(messages, before, "input was modified")
        self.assertEqual(validate(result.messages, "anthropic"), [])
        return result

    def test_valid_history_is_unchanged(self):
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [use("a"), use("b")]},
            {"role": "user", "content": [res("a")]},
            {"role": "user", "content": [res("b")]},
        ]
        self.assertEqual(self.fix(history).messages, history)

    def test_missing_result(self):
        result = self.fix([{"role": "assistant", "content": [use("a")]}, {"role": "user", "content": "go on"}])
        self.assertEqual(codes(result.issues), ["HR101"])
        first, second = result.messages[1]["content"]
        self.assertTrue(first["is_error"])
        self.assertEqual(second["text"], "go on")

    def test_orphan_result_is_dropped(self):
        result = self.fix([{"role": "user", "content": [res("gone"), {"type": "text", "text": "x"}]}])
        self.assertEqual(codes(result.issues), ["HR102"])
        self.assertEqual(len(result.messages[0]["content"]), 1)

    def test_late_result_keeps_its_content(self):
        result = self.fix([
            {"role": "assistant", "content": [use("a")]},
            {"role": "user", "content": "wait"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [res("a", "real")]},
        ])
        self.assertEqual(codes(result.issues), ["HR110"])
        self.assertEqual(result.messages[1]["content"][0]["content"], "real")

    def test_text_before_result(self):
        result = self.fix([
            {"role": "assistant", "content": [use("a")]},
            {"role": "user", "content": [{"type": "text", "text": "x"}, res("a")]},
        ])
        self.assertEqual(codes(result.issues), ["HR103"])
        self.assertEqual(result.messages[1]["content"][0]["type"], "tool_result")


class Chat(unittest.TestCase):
    call = {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}, {"id": "b"}]}

    def tool(self, ref):
        return {"role": "tool", "tool_call_id": ref, "content": "ok"}

    def test_valid(self):
        self.assertEqual(validate([self.call, self.tool("b"), self.tool("a")], "openai-chat"), [])

    def test_missing_and_misplaced(self):
        result = repair([self.call, {"role": "user", "content": "x"}, self.tool("b")], "openai-chat")
        self.assertEqual(codes(result.issues), ["HR201", "HR203"])
        self.assertEqual([m["role"] for m in result.messages], ["assistant", "tool", "tool", "user"])
        self.assertEqual(validate(result.messages, "openai-chat"), [])

    def test_duplicate_and_orphan(self):
        result = repair([self.call, self.tool("a"), self.tool("b"), self.tool("b"), self.tool("z")], "openai-chat")
        self.assertEqual(codes(result.issues), ["HR204", "HR202"])

    def test_unknown_api(self):
        with self.assertRaises(ValueError):
            repair([], "nope")


class Responses(unittest.TestCase):
    call = {"type": "function_call", "call_id": "a", "name": "t", "arguments": "{}"}

    def test_valid(self):
        items = [{"type": "reasoning", "id": "rs_1"}, self.call,
                 {"type": "function_call_output", "call_id": "a", "output": "ok"}]
        self.assertEqual(validate(items, "openai-responses"), [])

    def test_missing_output(self):
        result = repair([self.call, {"role": "user", "content": "x"}], "openai-responses")
        self.assertEqual(codes(result.issues), ["HR301"])
        self.assertEqual(result.messages[1]["type"], "function_call_output")
        self.assertEqual(validate(result.messages, "openai-responses"), [])

    def test_orphan_output_and_dangling_reasoning(self):
        items = [{"type": "function_call_output", "call_id": "z", "output": "?"},
                 {"role": "user", "content": "x"}, {"type": "reasoning", "id": "rs_1"}]
        result = repair(items, "openai-responses")
        self.assertEqual(codes(result.issues), ["HR302", "HR303"])
        self.assertEqual(result.messages, [items[1]])


if __name__ == "__main__":
    unittest.main()
