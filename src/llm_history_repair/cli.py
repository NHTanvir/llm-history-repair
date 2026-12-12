"""Command line: ``llm-history-repair check|fix FILE --api NAME``."""

import argparse
import json
import sys
from pathlib import Path

from . import APIS, __version__, repair


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-history-repair", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("check", "list problems"), ("fix", "write a repaired copy")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("file", help="JSON file, or - for stdin")
        sub.add_argument("--api", required=True, choices=list(APIS))
        if name == "fix":
            sub.add_argument("-o", "--output", help="output file (default: stdout)")
    args = parser.parse_args(argv)

    try:
        text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text("utf-8")
        data = json.loads(text)
        key = None
        if isinstance(data, dict):
            key = "input" if args.api == "openai-responses" else "messages"
            if key not in data:
                raise ValueError(f"request body has no {key!r}")
        result = repair(data[key] if key else data, args.api)
    except (OSError, ValueError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    for issue in result.issues:
        print(issue, file=sys.stdout if args.command == "check" else sys.stderr)
    if args.command == "check":
        if not result.issues:
            print("ok")
        return 1 if result.issues else 0

    fixed = {**data, key: result.messages} if key else result.messages
    rendered = json.dumps(fixed, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        Path(args.output).write_text(rendered, "utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
