#!/usr/bin/env python3
"""Check the since: mark of every node page against a released version of the Engine.

Usage:  python scripts/docs/check_since.py RELEASE_TAG RELEASED NEXT [--list] [--fix]
        python scripts/docs/check_since.py cyxwiz-installer-alpha-20261018.1 1.0.7 1.0.8

The website marks a page "new" when its since is newer than the released version, so a node page must say:

- NEXT when the release does not have the node, or lists it but cannot run it while today's Engine can;
- RELEASED (or an older version) in every other case, also for a node neither version can run: the page
  describes a node the release lists.

What the release has is read from its sources with git, no build is needed: the node registry (with its preview
list), the node templates, and the two capability tables that block a node after it is registered. A node
"can run" when the palette lets it be added to a graph, the rule behind the Status line of the pages. What today's
Engine can do is read from the pages themselves, which generate_node_reference.py keeps equal to the code.
A category page says NEXT when every node in it does. The index is not checked.

--list also prints the nodes that rightly say NEXT and why; --fix writes the right mark into the pages (the page
generator keeps it). Exit code 1 when a mark is wrong and was not fixed, or a page names no node of the registry.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NODES = REPO / "docs" / "reference" / "nodes"
REGISTRY = "cyxwiz-engine/src/core/node_metadata_registry.cpp"
CAPABILITIES = "cyxwiz-engine/src/core/pipeline_runtime_capabilities.cpp"
TEMPLATES = "cyxwiz-engine/resources/node_templates"

ENTRY = re.compile(r'\{\s*NodeType::(\w+),\s*NodeCategory::\w+,\s*"([^"]+)"')
TABLE_ENTRY = re.compile(r'\{\s*NodeType::(\w+),\s*"([^"]+)",\s*ICON_')  # nodes registered from a local table
STATUS = re.compile(r'NodeImplementationStatus::(\w+)(?:,\s*\d+,\s*"([^"]*)")?')


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True,
                          encoding="utf-8").stdout


def code_of(text):
    """Source text without its comment lines: the registry keeps retired nodes commented out."""
    return re.sub(r"^\s*//.*$", "", text, flags=re.M)


def table(source, function):
    """The body of one capability table."""
    start = re.search(r"^" + function + r"\(\) \{", source, flags=re.M)
    if not start:
        raise SystemExit("{} not found: the capability tables changed, update this script".format(function))
    return source[start.end():source.index("\n}", start.end())]


def blocked_types(source):
    """Enum names a capability table turns into "Blocked" nodes after registration."""
    blocked = set(re.findall(r"\{\s*gui::NodeType::(\w+)",
                             table(source, "GetPipelineUnsupportedSequentialModelLayerCapabilities")))
    rows = re.split(r'\n\s*\{(?=")', table(source, "GetPipelineFailClosedRuntimeCapabilities"))[1:]
    for row in rows:
        row = re.sub(r'"(?:[^"\\]|\\.)*"', '""', row)
        types = re.findall(r"gui::NodeType::(\w+)", row)
        if types and not re.search(r",\s*false\b", row):
            blocked.add(types[-1])  # the metadata type when the row names one, else the node type
    return blocked


def nodes_at(ref):
    """{enum name or template name: (display name, can run)} of the node registry at a git revision."""
    registry = code_of(git("show", "{}:{}".format(ref, REGISTRY)))
    blocked = blocked_types(code_of(git("show", "{}:{}".format(ref, CAPABILITIES))))
    start = registry.index("previews = {")
    end = registry.index("};", start)
    nodes = {}
    found = sorted([*ENTRY.finditer(registry), *TABLE_ENTRY.finditer(registry)], key=lambda m: m.start())
    for i, m in enumerate(found):
        if start < m.start() < end:
            continue
        stop = found[i + 1].start() if i + 1 < len(found) else len(registry)
        status = STATUS.search(registry, m.end(), stop)
        word, badge = status.groups() if status else ("Implemented", None)
        runs = word != "Template" and badge != "Blocked" and m.group(1) not in blocked
        nodes[m.group(1)] = (m.group(2), runs)
    for m in ENTRY.finditer(registry, start, end):
        nodes.setdefault(m.group(1), (m.group(2), False))
    for path in git("ls-tree", "--name-only", ref, TEMPLATES + "/").split():
        for template in json.loads(git("show", "{}:{}".format(ref, path)))["templates"]:
            nodes["template " + template["name"]] = (template["name"], False)
    return nodes


def version(text):
    return tuple(int(n) for n in text.split("."))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag", help="git tag of the released version")
    parser.add_argument("released", help="its version, for example 1.0.7")
    parser.add_argument("next", help="the version being prepared, for example 1.0.8")
    parser.add_argument("--list", action="store_true", help="also print the nodes that are new, and why")
    parser.add_argument("--fix", action="store_true", help="write the right mark into the pages")
    args = parser.parse_args()

    then, now = nodes_at(args.tag), nodes_at("HEAD")
    # A page is named by the node's display name; the enum name finds the same node when its name changed.
    types_now = {}
    for key, (name, _) in now.items():
        types_now.setdefault(name, []).append(key)

    checked, wrong, unknown, new, enabled = 0, [], [], [], []
    categories = {}

    def check(path, text, right, why):
        page = path.relative_to(NODES).as_posix()
        since = re.search(r"^since: (.*)$", text, flags=re.M).group(1)
        if since == right or (right == args.released and version(since) <= version(right)):
            return
        wrong.append(page)
        print("{}: since {} should be {} ({})".format(page, since, right, why))
        if args.fix:
            fixed = re.sub(r"^since: .*$", "since: " + right, text, count=1, flags=re.M)
            path.write_text(fixed, encoding="utf-8", newline="\n")

    for path in sorted(NODES.glob("*/*.md")):
        if path.parent.name in ("_notes", "categories"):
            continue
        text = path.read_text(encoding="utf-8")
        page = path.relative_to(NODES).as_posix()
        name = re.search(r'^title: "?(.*?) node"?$', text, flags=re.M).group(1)
        runs_now = re.search(r"^\| Status \| (.*?) \|$", text, flags=re.M).group(1) != "Can't run yet"
        keys = types_now.get(name, [])
        if not keys:
            unknown.append(page)
            continue
        checked += 1
        before = [then[key] for key in keys if key in then]
        if not before:
            right, why = args.next, "not in {}".format(args.released)
            new.append(name)
        elif runs_now and not any(runs for _, runs in before):
            right, why = args.next, "listed in {} but could not run".format(args.released)
            enabled.append(name)
        else:
            right, why = args.released, "in {}".format(args.released)
        check(path, text, right, why)
        categories.setdefault(path.parent.name, set()).add(right)
    for category, marks in sorted(categories.items()):
        path = NODES / "categories" / (category + ".md")
        if marks == {args.next}:
            check(path, path.read_text(encoding="utf-8"), args.next, "every node in it is new")
        else:
            check(path, path.read_text(encoding="utf-8"), args.released, "has nodes of {}".format(args.released))
    for page in unknown:
        print("{}: no node of that name in the registry, not checked".format(page))
    if args.list:
        print("\nNot in {}: {}".format(args.released, ", ".join(new)))
        print("\nListed in {} but could not run: {}".format(args.released, ", ".join(enabled)))
    print("{} node pages and their categories checked: {} wrong{}, {} nodes new, {} could not run in {}".format(
        checked, len(wrong), " (fixed)" if wrong and args.fix else "", len(new), len(enabled), args.released))
    return 1 if unknown or (wrong and not args.fix) else 0


if __name__ == "__main__":
    sys.exit(main())
