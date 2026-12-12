import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from llm_history_repair.cli import main


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Cli(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "h.json")

    def test_check_and_fix_a_request_body(self):
        body = {"model": "m", "messages": [{"role": "assistant", "tool_calls": [{"id": "a"}]}]}
        self.path.write_text(json.dumps(body))
        code, out, _ = run("check", str(self.path), "--api", "openai-chat")
        self.assertEqual(code, 1)
        self.assertIn("HR201", out)
        code, _, _ = run("fix", str(self.path), "--api", "openai-chat", "-o", str(self.path))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(self.path.read_text())["model"], "m")
        self.assertEqual(run("check", str(self.path), "--api", "openai-chat")[0], 0)

    def test_bad_input(self):
        self.path.write_text("{oops")
        self.assertEqual(run("check", str(self.path), "--api", "anthropic")[0], 2)
        self.path.write_text("{}")
        self.assertIn("no 'messages'", run("check", str(self.path), "--api", "anthropic")[2])


if __name__ == "__main__":
    unittest.main()
