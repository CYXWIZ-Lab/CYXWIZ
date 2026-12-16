"""nodes.bundle (TOFIX125 P3 step 3.5): Softsign and Snake from
example_nodes.py are written as one bundle; the manifest matches the
decorators, records the gradient check, and hashes the code. Run like
test_python_modules.py.
"""
import gc
import hashlib
import json
import os
import shutil
import sys
import tempfile
import weakref

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pycyxwiz_test_env import Checks, import_pycyxwiz  # noqa: E402

cyx = import_pycyxwiz()
check = Checks()

from pycyxwiz import nodes  # noqa: E402
from example_nodes import Snake, Softsign, SoftsignWrong  # noqa: E402

work = tempfile.mkdtemp(prefix="cyxnode_test_")
try:
    path = nodes.bundle(Softsign, Snake, SoftsignWrong, folder=work, name="example-acts")
    check(os.path.normpath(path) == os.path.join(work, "example-acts.cyxnode"),
          "the bundle is <folder>/<name>.cyxnode")
    check(sorted(os.listdir(path)) == ["node.json", "node.py"], "it holds node.json and node.py")

    source = os.path.join(HERE, "example_nodes.py")
    with open(source, "rb") as a, open(os.path.join(path, "node.py"), "rb") as b:
        code = a.read()
        check(code == b.read(), "node.py is the author's file, unchanged")
    with open(os.path.join(path, "node.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)

    check(manifest["bundle_format"] == 1 and manifest["id"] == "com.example.acts", "bundle format and id")
    check(manifest["content_hash"] == "sha256:" + hashlib.sha256(code).hexdigest(),
          "content_hash is the SHA-256 of node.py")
    check(manifest["requires"]["pycyxwiz"] == ">=" + cyx.get_version(), "requires this pycyxwiz or newer")
    by_name = {entry["name"]: entry for entry in manifest["nodes"]}
    check(sorted(by_name) == ["Snake", "Softsign", "SoftsignWrong"], "one entry per node")

    snake = by_name["Snake"]
    check(snake["entry"] == "node.py:Snake" and snake["tier"] == "module", "Snake: entry and tier")
    check(snake["parameters"] == nodes.describe(Snake)["parameters"], "Snake: settings as describe() gives them")
    check(snake["shape_rule"] == "same_as_input" and snake["role"] == "activation", "Snake: shape rule, role")
    check(snake["verification"]["status"] == "passed"
          and snake["verification"]["max_relative_error"] < snake["verification"]["tolerance"],
          "Snake: gradient check passed and recorded (%.1e)" % snake["verification"]["max_relative_error"])
    check(by_name["Softsign"]["tier"] == "activation"
          and by_name["Softsign"]["verification"]["status"] == "passed", "Softsign: tier 1, passed")
    wrong = by_name["SoftsignWrong"]["verification"]
    check(wrong["status"] == "failed" and wrong["where"] == "input",
          "a wrong gradient is recorded as failed, the bundle is still written")

    again = nodes.bundle(Snake, folder=work, name="example-acts", check_gradients=False)
    with open(os.path.join(again, "node.json"), encoding="utf-8") as handle:
        rewritten = json.load(handle)
    check([e["name"] for e in rewritten["nodes"]] == ["Snake"]
          and rewritten["nodes"][0]["verification"]["status"] == "not_checked",
          "bundling again replaces the manifest; a skipped check is recorded as not_checked")

    for args, kwargs, text in (((), {}, "needs at least one node class"),
                               ((Snake,), {"name": "Bad Name"}, "must be lower case"),
                               ((cyx.Module,), {}, "is not a node")):
        try:
            nodes.bundle(*args, folder=work, **kwargs)
            check(False, "refused: " + text)
        except (ValueError, TypeError) as error:
            check(text in str(error), "refused: %s" % error)

    @nodes.node(id="com.example.other", name="Other", version="1.0.0")
    class Other(cyx.Module):
        def forward(self, x):
            return x

        def backward(self, grad_output):
            return grad_output

    try:
        nodes.bundle(Snake, Other, folder=work)
        check(False, "nodes with different ids are refused")
    except ValueError as error:
        check("share one id" in str(error), "nodes with different ids are refused")

    # The Engine's "Create node from script" helpers (step 4.5).
    def authoring_modules():
        return {name for name in sys.modules if name.startswith("cyxwiz_script_")}

    previous_modules = authoring_modules()
    script = os.path.join(HERE, "example_nodes.py")
    found = json.loads(nodes._engine_inspect(script))
    check([n["name"] for n in found] == ["Softsign", "Snake", "SoftsignWrong"],
          "inspect lists the nodes the script defines: %s" % [n["name"] for n in found])
    check(found[1]["parameters"][0]["name"] == "initial_a", "inspect gives describe() of each")
    check(authoring_modules() == previous_modules, "inspect releases its temporary script module")
    checked = {r["name"]: r for r in json.loads(nodes._engine_check(script))}
    check(checked["Snake"]["status"] == "passed" and checked["SoftsignWrong"]["status"] == "failed"
          and checked["SoftsignWrong"]["where"] == "input",
          "check: passed and failed with where")
    check(authoring_modules() == previous_modules, "gradient checks release their temporary script module")
    made = nodes._engine_bundle(script, work, "from-script")
    check(os.path.isfile(os.path.join(made, "node.json")) and os.path.isfile(os.path.join(made, "node.py")),
          "bundle writes the script's nodes: %s" % made)
    with open(os.path.join(made, "node.py"), "rb") as handle:
        check(handle.read() == code, "source discovery remains available until bundling finishes")
    check(authoring_modules() == previous_modules, "bundling releases its temporary script module")
    empty_script = os.path.join(work, "plain.py")
    with open(empty_script, "w") as handle:
        handle.write("x = 1\n")
    check(json.loads(nodes._engine_inspect(empty_script)) == [], "a script without nodes gives none")
    try:
        nodes._engine_bundle(empty_script, work, "nothing")
        check(False, "bundling a script without nodes is refused")
    except ValueError as error:
        check("no node in" in str(error), "bundling a script without nodes is refused")
    check(authoring_modules() == previous_modules, "empty-script failures release their temporary module")

    # TOFIX254 B16: repeated authoring must not retain module-global buffers.
    payload_script = os.path.join(work, "payload.py")
    with open(payload_script, "wb") as handle:
        handle.write(code + b"\nclass _Payload: pass\n_payload = _Payload()\n"
                     b"_payload.data = bytearray(1024 * 1024)\n")
    references = []
    original_describe = nodes.describe

    def track_describe(cls):
        module = sys.modules[cls.__module__]
        references.extend((weakref.ref(module), weakref.ref(module._payload)))
        return original_describe(cls)

    nodes.describe = track_describe
    try:
        for _ in range(8):
            json.loads(nodes._engine_inspect(payload_script))
    finally:
        nodes.describe = original_describe
    gc.collect()
    check(authoring_modules() == previous_modules and all(ref() is None for ref in references),
          "repeated inspection releases modules and their one-MiB global buffers after collection")

    def failing_describe(cls):
        raise RuntimeError("description failed")

    nodes.describe = failing_describe
    try:
        try:
            nodes._engine_inspect(payload_script)
            check(False, "inspection failure is reported")
        except RuntimeError as error:
            check(str(error) == "description failed", "inspection failure is reported")
    finally:
        nodes.describe = original_describe
    check(authoring_modules() == previous_modules, "inspection failure releases its temporary module")

    broken_script = os.path.join(work, "broken.py")
    with open(broken_script, "w") as handle:
        handle.write("raise RuntimeError('import failed')\n")
    previous_bytecode = sys.dont_write_bytecode
    try:
        nodes._engine_inspect(broken_script)
        check(False, "import failure is reported")
    except RuntimeError as error:
        check(str(error) == "import failed", "import failure is reported")
    check(authoring_modules() == previous_modules and sys.dont_write_bytecode == previous_bytecode,
          "import failure releases its module and restores the bytecode setting")
    try:
        nodes._engine_bundle(script, work, "Bad Name")
        check(False, "bundle failure is reported")
    except ValueError as error:
        check("must be lower case" in str(error), "bundle failure is reported")
    check(authoring_modules() == previous_modules, "bundle failure releases its temporary module")

    runtime_name = "cyxwiz_test_bundle_runtime"
    with open(os.path.join(made, "node.json"), encoding="utf-8") as handle:
        approved = json.load(handle)["content_hash"]
    runtime_module = nodes._engine_load(made, runtime_name, approved)
    try:
        nodes._engine_inspect(script)
        check(nodes._engine_load(made, runtime_name, approved) is runtime_module
              and sys.modules[runtime_name] is runtime_module,
              "authoring cleanup preserves cached runtime modules")
    finally:
        nodes._engine_modules.pop(runtime_name, None)
        sys.modules.pop(runtime_name, None)
finally:
    shutil.rmtree(work, ignore_errors=True)

check.finish("test_python_bundle")
