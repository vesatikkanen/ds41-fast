#!/usr/bin/env python3
"""Copy methods out of an engine source file, so that a host test can compile the code that ships.

ClusterMesh needs CUDA and verbs as a whole, but single methods do not. Usage:
    extract_methods.py [--launches] SOURCE OUTPUT 'signature start' ['signature start' ...]
    extract_methods.py --each SOURCE DIRECTORY NAME 'signature start' [NAME 'signature start' ...]
Each signature start must match exactly one place in SOURCE; `\\n` in it stands for a line break and the indentation behind
it. The copy ends at the closing brace of the body, or of its last `else`, and
starts at the `template <...>` line right above the signature, if there is one.
A start that ends with `=` is a statement: the copy ends at its semicolon.
--each writes every copy to a file of its own, DIRECTORY/NAME.inc.
--launches turns `kernel<<<grid, block, shmem, stream>>>(args)` into `launch(grid, block, shmem, stream), kernel(args)`.
"""
import os
import re
import sys

TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[{};]', re.S)


LAUNCH = re.compile(r"([\w:]+(?:<[\w:()]+>)?)<<<([^;{}]*?)>>>\(")


def method(text: str, start: str) -> str:
    places = [m.start() for m in re.finditer(r"\n[ \t]*".join(map(re.escape, start.split("\\n"))), text)]
    if len(places) != 1:
        raise SystemExit(f"{start!r} matches {len(places)} places, want 1")
    begin = places[0]
    head = re.search(r"^[ \t]*template <[^\n]*>\n[ \t]*\Z", text[:begin], re.M)
    if head:
        begin = head.start()
    depth = 0
    statement = start.endswith("=")
    for token in TOKEN.finditer(text, begin):
        if statement and token.group() == ";" and depth == 0:
            return text[begin:token.end()]
        if token.group() == "{":
            depth += 1
        elif token.group() == "}":
            depth -= 1
            if depth == 0 and not statement and not re.match(r"\s*else\b", text[token.end():]):
                return text[begin:token.end()]
    raise SystemExit(f"{start!r} has no end")


def main() -> None:
    args = sys.argv[1:]
    launches = args[0] == "--launches"
    each = args[0] == "--each"
    source, output, *starts = args[launches or each:]
    with open(source, encoding="utf-8") as f:
        text = f.read()
    if each:
        for name, part in [(n, method(text, s)) for n, s in zip(starts[::2], starts[1::2])]:
            with open(os.path.join(output, name + ".inc"), "w", encoding="utf-8") as f:
                f.write(f"// Generated from {source} by tests/extract_methods.py\n{part}\n")
        return
    parts = [method(text, s) for s in starts]
    if launches:
        parts = [LAUNCH.sub(r"launch(\2), \1(", p) for p in parts]
        if any("<<<" in p or ">>>" in p for p in parts):
            raise SystemExit("a kernel launch was not converted")
    with open(output, "w", encoding="utf-8") as f:
        f.write(f"// Generated from {source} by tests/extract_methods.py\n\n" + "\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
