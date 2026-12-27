# SPDX-License-Identifier: Apache-2.0
"""pycyxwiz.rl's plugin host, _cyxwiz_envs: it loads, and says what does not fit.

The module built with this Engine imports beside pycyxwiz and offers the
Engine's own environment; a plugin made for a newer plugin API is refused with
the module and the API it has; a module that is missing, made for another
Python or broken each say so. Needs no numpy or gymnasium. Run with the Python pycyxwiz was built for:

    python test_python_rl_host.py <folder holding pycyxwiz> <folder holding _cyxwiz_envs>

Exit code 0 when every check passes.
"""
import json
import os
import subprocess
import sys
import sysconfig
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pycyxwiz_test_env import Checks, import_pycyxwiz  # noqa: E402

cyx = import_pycyxwiz()
check = Checks()
host_folder = os.path.abspath(sys.argv[2])
sys.path.append(host_folder)
rl = cyx.rl


def refusal(call):
    try:
        call()
    except (ImportError, RuntimeError) as error:
        return str(error)
    return ""


# ---- The module of this build
keys = [e["key"] for e in rl.environments()]
check("cyxwiz.builtin:CartPole-v1" in keys, "the Engine's own CartPole is offered: %s" % keys)
import _cyxwiz_envs  # noqa: E402
check(os.path.dirname(os.path.abspath(_cyxwiz_envs.__file__)).lower() == host_folder.lower(),
      "the module of the asked folder loads: " + _cyxwiz_envs.__file__)

# ---- A plugin made for a newer plugin API
api = _cyxwiz_envs.plugin_api
major, minor = api.split(".")[:2]
with tempfile.TemporaryDirectory() as folder:
    newer = "%s.%d.0" % (major, int(minor) + 1)
    with open(os.path.join(folder, "plugin.json"), "w", encoding="utf-8") as f:
        json.dump({"id": "test.newer", "name": "Newer", "version": "1.0.0", "api_version": newer,
                   "platforms": {p: {"library": "none"} for p in ("windows", "linux", "macos")}}, f)
    said = refusal(lambda: rl.load_plugin(folder))
    check(newer in said and "plugin API " + api in said and _cyxwiz_envs.__file__ in said,
          "a newer plugin's refusal names both versions and the module: " + said)

# ---- A module that cannot be imported, each in a process of its own (an extension module loads once)
CHILD = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("rl", sys.argv[1])
rl = importlib.util.module_from_spec(spec); spec.loader.exec_module(rl)
sys.path[:] = [p for p in sys.path if "site-packages" not in p] + sys.argv[2:]
try:
    rl.environments()
except ImportError as error:
    print(error)
"""
source = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pycyxwiz_rl.py")
this_python = "Python %d.%d" % sys.version_info[:2]


def child(folder):
    return subprocess.run([sys.executable, "-I", "-c", CHILD, source, folder], capture_output=True, text=True).stdout


with tempfile.TemporaryDirectory() as folder:
    said = child(folder)
    check("needs the _cyxwiz_envs module" in said, "a missing module: " + said)
    other = os.path.join(folder, "_cyxwiz_envs.cp39-other.pyd")
    open(other, "wb").close()
    said = child(folder)
    check(other in said and this_python in said, "a module for another Python: " + said)
with tempfile.TemporaryDirectory() as folder:
    broken = os.path.join(folder, "_cyxwiz_envs" + sysconfig.get_config_var("EXT_SUFFIX"))
    with open(broken, "wb") as f:
        f.write(b"not a library")
    said = child(folder)
    check(broken in said and "did not load" in said, "a module that does not load: " + said)

sys.exit(check.finish("pycyxwiz.rl's plugin host loads and says what does not fit"))
