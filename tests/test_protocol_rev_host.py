#!/usr/bin/env python3
"""The startup protocol of a version in progress is above that of the last release.

Two branches that both raise it from the same number merge without a conflict, and then old and new Sparks start together.
"In progress" = CHANGELOG.md has "## Unreleased". The last release and its number are in docs/running.md.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def problem(changelog, running, launcher, header):
    version = re.search(r'^VERSION="(v[\d.]+)"', launcher, re.M)
    revision = re.search(r"^inline constexpr uint64_t kStartupProtocolRev = (\d+)ULL;", header, re.M)
    if not version or not revision:
        return "VERSION or kStartupProtocolRev not found"
    released = re.search(r"\*\*" + re.escape(version[1]) + r" has startup protocol revision (\d+)", running)
    if not released:
        return f"docs/running.md does not name the startup protocol revision of {version[1]}"
    now, last = int(revision[1]), int(released[1])
    if re.search(r"^## Unreleased", changelog, re.M):
        return None if now > last else f"startup protocol {now} is not above {last} of {version[1]}: raise it"
    return None if now == last else f"docs/running.md says {last} for {version[1]}, the code has {now}"


def main():
    texts = [(ROOT / f).read_text() for f in
             ("CHANGELOG.md", "docs/running.md", "scripts/cluster_start.sh", "include/ds41_startup_agree.hpp")]
    bad = problem(*texts)
    if bad:
        sys.exit(f"FAIL {bad}")
    # The check itself: the number of the last release is refused while something is unreleased.
    doc, launcher = "**v1.2.3 has startup protocol revision 29, v1.2.2 has 28.**", 'VERSION="v1.2.3"\n'
    code = "inline constexpr uint64_t kStartupProtocolRev = {}ULL;\n".format
    assert problem("## Unreleased\n", doc, launcher, code(29)) and problem("## Unreleased\n", doc, launcher, code(28))
    assert problem("## Unreleased\n", doc, launcher, code(30)) is None and problem("## v1.2.3\n", doc, launcher, code(29)) is None
    assert problem("## v1.2.3\n", doc, launcher, code(30)) and problem("", "", launcher, code(30)) and problem("", doc, "", code(30))
    print("[ALL PASS] test_protocol_rev_host")


if __name__ == "__main__":
    main()
