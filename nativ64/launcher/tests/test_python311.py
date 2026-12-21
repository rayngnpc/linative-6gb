"""The launcher runs on Python 3.11: no f-string syntax that needs 3.12 or later."""

import sys
import tokenize
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parent.parent


def f_string_problems(path: Path) -> list[str]:
    """Backslashes and reused quotes inside the replacement fields of f-strings."""
    if sys.version_info < (3, 12):
        return []
    problems = []
    quotes = []
    with path.open("rb") as f:
        for tok in tokenize.tokenize(f.readline):
            if tok.type == tokenize.FSTRING_START:
                if quotes and quotes[-1] in tok.string:
                    problems.append(f"{path.name}:{tok.start[0]}: nested f-string reuses its quote")
                quotes.append(tok.string.lstrip("rRfFbB")[0])
            elif tok.type == tokenize.FSTRING_END:
                quotes.pop()
            elif quotes and tok.type == tokenize.STRING:
                if "\\" in tok.string:
                    problems.append(f"{path.name}:{tok.start[0]}: backslash in an f-string field")
                if quotes[-1] in tok.string:
                    problems.append(f"{path.name}:{tok.start[0]}: f-string field reuses its quote")
    return problems


class Python311(unittest.TestCase):
    @unittest.skipIf(sys.version_info < (3, 12), "Python 3.11 refuses the file itself")
    def test_f_strings_parse_on_python_311(self):
        files = sorted((LAUNCHER / "nativ64_launcher").rglob("*.py")) + [LAUNCHER / "nativ64-launcher"]
        problems = [p for f in files for p in f_string_problems(f)]
        self.assertEqual(problems, [])

    def test_the_check_finds_both_kinds(self):
        if sys.version_info < (3, 12):
            self.skipTest("the tokens of f-strings exist from 3.12")
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.py"
            bad.write_text("import re\nx = f\"{re.sub(r'\\s', '', 'a b')}\"\ny = f'{'a'}'\n")
            self.assertEqual(len(f_string_problems(bad)), 2, f_string_problems(bad))


if __name__ == "__main__":
    unittest.main()
