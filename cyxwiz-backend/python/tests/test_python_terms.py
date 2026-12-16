"""Reward terms of a reinforcement-learning task (pycyxwiz.nodes.reward_term).

A term is a class with value(self, step): what may be declared, what the check
finds, what node.json says about it, and the calls the Engine makes: a step
over plain float buffers, the answer written back, a step that is over.
Run with the Python that pycyxwiz was built for:

    python test_python_terms.py <folder holding pycyxwiz> [<folder of its DLLs>]

Exit code 0 when every check passes.
"""
import array
import hashlib
import itertools
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pycyxwiz_test_env import Checks, import_pycyxwiz  # noqa: E402

cyx = import_pycyxwiz()
from pycyxwiz import nodes  # noqa: E402
check = Checks()

TERMS_ID = "com.example.terms"


@nodes.reward_term(id=TERMS_ID, name="Upright", version="1.0.0",
                   description="1 at the target height, less the further the body is from it")
class Upright:
    body = nodes.Quantity(size=3, description="Position of the body whose height counts")
    target = nodes.Param(float, default=1.25, min=0.0, description="Target height (m)")

    def value(self, step):
        height = step[self.body].slice(1, 2, 3)
        return 1.0 - (height - self.target).abs()


@nodes.reward_term(TERMS_ID, "Effort", "1.1.0", display_name="Small actions")
class Effort:
    """The mean of the squared action"""

    def value(self, step):
        return (step.action * step.action).mean(1)


def values(t):
    return [t.reshape([t.num_elements()]).at(i) for i in range(t.num_elements())]


def near(got, wanted, tolerance=1e-5):
    return len(got) == len(wanted) and all(abs(a - b) <= tolerance for a, b in zip(got, wanted))


def raised(kind, call):
    try:
        call()
    except kind as error:
        return str(error)
    return ""


@nodes.observation_term(id=TERMS_ID, name="Height", version="1.0.0", size=2, description="Height and how fast it changes")
class Height:
    place = nodes.Quantity(size=3)
    speed = nodes.Quantity(size=3)

    def observe(self, step):
        return cyx.Tensor.cat([step[self.place].slice(1, 2, 3), step[self.speed].slice(1, 2, 3)], 1)


def observes(observe, size, **settings):
    """A fresh observation term class with this observe method."""
    cls = type("Trial", (), dict(settings, observe=observe))
    return nodes.observation_term(TERMS_ID, "Trial", "1.0.0", size)(cls)


def observed():
    info = nodes.describe(Height)
    check(nodes.is_term(Height) and info["tier"] == "term" and info["role"] == "observation" and info["size"] == 2
          and "category" not in info and "inputs" not in info, "an observation term says how many numbers it gives")
    check("size" not in nodes.describe(Upright), "a reward term has no size to say")
    check("observe(self, step)" in raised(TypeError, lambda: nodes.observation_term(TERMS_ID, "X", "1.0.0", 1)(
        type("X", (), {"value": lambda self, step: None}))), "a class without observe is refused")
    for wrong in (0, 1.5, True):
        check("size must be a whole number" in raised(ValueError, lambda: observes(lambda self, step: None, wrong)),
              "a size of %r is refused" % (wrong,))
    check(nodes.check_term(Height).passed, "the check passes a good one: %s" % nodes.check_term(Height))
    check(nodes.check_term(observes(lambda self, step: step.terminated, 1)).passed, "[copies] will do for one number")
    wide = nodes.check_term(observes(lambda self, step: step[self.body], 2, body=nodes.Quantity(size=3)))
    check(wide.problem == "observe gave a Tensor of shape [3, 3]; it must give 2 numbers per copy: [3, 2]",
          "three numbers where two were said fail: %s" % wide.problem)
    infinite = nodes.check_term(observes(lambda self, step: 1.0 / (step[self.body] * 0.0), 3, body=nodes.Quantity(size=3)))
    check(infinite.problem == "observe gave inf for copy 0", "a number that is not finite fails: %s" % infinite.problem)
    weighted = observes(lambda self, step: step.terminated, 1, weight=nodes.Param(float, 1.0))
    check(nodes.check_term(weighted).passed, "an observation has no weight of its own, so one may be a setting")


@nodes.ending_term(id=TERMS_ID, name="Fallen", version="1.0.0", description="Ends a copy that lies low or went too far")
class Fallen:
    place = nodes.Quantity(size=3)
    lowest = nodes.Param(float, default=0.7, min=0.0)

    def ended(self, step):
        place = step[self.place]
        return (place.slice(1, 2, 3) < self.lowest) | (place.slice(1, 0, 1) > 5.0)


def ends(ended, **settings):
    """A fresh ending term class with this ended method."""
    cls = type("Trial", (), dict(settings, ended=ended))
    return nodes.ending_term(TERMS_ID, "Trial", "1.0.0")(cls)


def ended():
    info = nodes.describe(Fallen)
    check(nodes.is_term(Fallen) and info["tier"] == "term" and info["role"] == "ending" and "size" not in info,
          "an ending is a term of its own kind")
    check("ended(self, step)" in raised(TypeError, lambda: nodes.ending_term(TERMS_ID, "X", "1.0.0")(
        type("X", (), {"value": lambda self, step: None}))), "a class without ended is refused")
    place = cyx.Tensor.zeros([3, 3])
    place.set(0, 2, 1.0)                 # stands
    place.set(1, 2, 0.5)                 # lies
    place.set(2, 2, 1.0)
    place.set(2, 0, 6.0)                 # stands, too far
    over = nodes.create(Fallen, {"place": "p"}).ended(nodes.Step(3, quantities={"p": place}))
    check([float(over.at(c, 0)) for c in range(3)] == [0.0, 1.0, 1.0], "a comparison says which copies end")
    check(nodes.check_term(Fallen).passed, "the check passes a good one: %s" % nodes.check_term(Fallen))
    check(nodes.check_term(ends(lambda self, step: step.terminated)).passed, "0 and 1 as numbers will do")
    half = nodes.check_term(ends(lambda self, step: step.terminated + 0.5))
    check(half.problem.startswith("ended gave ") and "it must give 1 for a copy it ends" in half.problem,
          "a number that is neither 0 nor 1 fails: %s" % half.problem)
    wide = nodes.check_term(ends(lambda self, step: step[self.body] < 1.0, body=nodes.Quantity(size=3)))
    check("ended gave a Tensor of shape [3, 3]" in wide.problem, "three answers per copy fail: %s" % wide.problem)
    late = ends(lambda self, step: step.terminated, weight=nodes.Param(float, 1.0))
    check(nodes.check_term(late).passed, "an ending has no weight of its own, so one may be a setting")


def term_of(value, **settings):
    """A fresh term class with this value method and these settings."""
    cls = type("Trial", (), dict(settings, value=value))
    return nodes.reward_term(TERMS_ID, "Trial", "1.0.0")(cls)


def declared():
    check(nodes.is_term(Upright) and nodes.is_node(Upright) and not nodes.is_loss(Upright), "a term is marked as one")
    info = nodes.describe(Upright)
    check(info["tier"] == "term" and info["role"] == "reward" and info["display_name"] == "Upright",
          "it is a reward term")
    check("inputs" not in info and "outputs" not in info and "category" not in info and "shape_rule" not in info,
          "it has no pins, no menu and no shape rule")
    check(info["parameters"] == [
        {"name": "body", "type": "quantity", "default": "", "validation": "",
         "description": "Position of the body whose height counts", "choices": [], "size": 3},
        {"name": "target", "type": "float", "default": "1.25", "validation": "0.0-",
         "description": "Target height (m)", "choices": []}], "its settings are described: %s" % info["parameters"])
    check(nodes.describe(Effort)["description"] == "The mean of the squared action", "the docstring describes it")
    check("value(self, step)" in raised(TypeError, lambda: nodes.reward_term(TERMS_ID, "X", "1.0.0")(type("X", (), {}))),
          "a class without value is refused")
    check("plain class" in raised(TypeError, lambda: nodes.reward_term(TERMS_ID, "X", "1.0.0")(
        type("X", (cyx.Module,), {"value": lambda self, step: None}))), "a Module is refused")
    check("every reward's own" in raised(TypeError, lambda: term_of(lambda self, step: None, weight=nodes.Param(float, 1.0))),
          "a setting named weight is refused")
    check(raised(ValueError, lambda: nodes.reward_term(TERMS_ID, "up right", "1.0.0")(Effort)) != "",
          "a name that is not an identifier is refused")
    check("whole number" in raised(ValueError, lambda: nodes.Quantity(size=0)), "a Quantity of size 0 is refused")
    check("Quantity is a setting of a task term" in raised(TypeError, lambda: nodes.node(TERMS_ID, "Bad", "1.0.0")(
        type("Bad", (cyx.Module,), {"body": nodes.Quantity(), "forward": lambda self, x: x,
                                    "backward": lambda self, g: g}))), "a layer cannot have a Quantity")
    check("no gradient" in raised(TypeError, lambda: nodes.gradcheck(Upright)), "a term has no gradient check")
    check("numbers per copy" in raised(TypeError, lambda: nodes.output_shape(Upright, [4])),
          "a term has no output shape")


def answered():
    body = cyx.Tensor([2, 3], cyx.DataType.Float32)
    for copy, height in enumerate((1.25, 0.75)):
        body.set(copy, 2, height)
    term = nodes.create(Upright, {"body": "body/torso.position", "target": "1.0"})
    check(term.target == 1.0 and term.body == "body/torso.position", "text settings are converted")
    step = nodes.Step(2, 0.01, quantities={"body/torso.position": body})
    check(near(values(term.value(step)), [0.75, 0.75]), "the term answers from the quantity it was given")
    check("must be at least 0" in raised(ValueError, lambda: nodes.create(Upright, {"target": "-1"})),
          "a setting outside its range is refused")
    check("no quantity 'joint/knee'" in raised(LookupError, lambda: step["joint/knee"]),
          "a quantity the step does not have is named")
    check("not picked" in raised(LookupError, lambda: step[""]), "a quantity that is not picked is said")
    check("no action" in raised(LookupError, lambda: step.action), "a buffer the step does not have is named")


def checked():
    check(nodes.check_term(Upright).passed, "the check passes a good term")
    check(nodes.check_term(Effort).passed, "the check gives a term an action")
    flat = nodes.check_term(term_of(lambda self, step: step.observation))
    check(flat.passed, "[copies, 1] is one number per copy")
    wide = nodes.check_term(term_of(lambda self, step: step[self.body], body=nodes.Quantity(size=3)))
    check(not wide.passed and "shape [3, 3]" in wide.problem, "three numbers per copy fail: %s" % wide.problem)
    plain = nodes.check_term(term_of(lambda self, step: 1.0))
    check("gave float" in plain.problem, "a plain number fails: %s" % plain.problem)
    nothing = nodes.check_term(term_of(lambda self, step: None))
    check("gave NoneType" in nothing.problem, "no answer fails: %s" % nothing.problem)
    infinite = nodes.check_term(term_of(lambda self, step: 1.0 / (step.observation * 0.0)))
    check("inf for copy 0" in infinite.problem, "a number that is not finite fails: %s" % infinite.problem)
    counter = itertools.count()
    memory = nodes.check_term(term_of(lambda self, step: step.observation + float(next(counter))))
    check("two answers" in memory.problem, "a term that remembers fails: %s" % memory.problem)
    stuck = nodes.check_term(term_of(lambda self, step: step["robot.positions"]))
    check(not stuck.passed and not stuck.problem and "robot.positions" in stuck.error,
          "a term that cannot run on the made-up step is not checked: %s" % stuck.error)
    check("not a node" in raised(TypeError, lambda: nodes.check_term(cyx.Module)), "only a term can be tried")


def bundled():
    folder = tempfile.mkdtemp(prefix="cyxwiz_terms_")
    try:
        made = nodes.bundle(Upright, Effort, folder=folder, name="terms")
        with open(os.path.join(made, "node.json"), encoding="utf-8") as file:
            manifest = json.load(file)
        check(manifest["bundle_format"] == 1 and manifest["id"] == TERMS_ID, "the bundle format stays 1")
        upright, effort = manifest["nodes"]
        check(upright["entry"] == "node.py:Upright" and upright["tier"] == "term" and upright["role"] == "reward",
              "the entry says a reward term")
        check("inputs" not in upright and "shape_rule" not in upright and "target" not in upright,
              "the entry has no pins")
        check(upright["parameters"][0]["type"] == "quantity" and upright["parameters"][0]["size"] == 3,
              "the entry keeps the quantity's size")
        check(effort["display_name"] == "Small actions" and effort["version"] == "1.1.0", "each has its own words")
        check(all(e["verification"]["status"] == "passed" and e["verification"]["checked_on"] for e in (upright, effort)),
              "the check's result is recorded: %s" % upright["verification"])
        skipped = nodes.bundle(Upright, folder=folder, name="skipped", check_gradients=False)
        with open(os.path.join(skipped, "node.json"), encoding="utf-8") as file:
            check(json.load(file)["nodes"][0]["verification"]["status"] == "not_checked", "the check can be skipped")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


TERMS_FILE = '''
from pycyxwiz import nodes


@nodes.reward_term("com.example.engine", "Near", "1.0.0")
class Near:
    """Less the further the cart is from the middle"""
    place = nodes.Quantity(size=1)

    def value(self, step):
        self.kept = step
        return step.seconds - step[self.place].abs()


@nodes.reward_term("com.example.engine", "Ends", "1.0.0")
class Ends:
    """-1 for a copy that fell; its type is the comparison's"""

    def value(self, step):
        return step.terminated > 0.5


@nodes.reward_term("com.example.engine", "Wide", "1.0.0")
class Wide:
    """Two numbers per copy: wrong"""

    def value(self, step):
        return step.action
'''


def floats(numbers):
    return memoryview(array.array("f", numbers))


def called_by_the_engine():
    folder = tempfile.mkdtemp(prefix="cyxwiz_terms_")
    private = "cyxwiz_node_com_example_engine_0123456789abcdef"
    try:
        with open(os.path.join(folder, "node.py"), "w", encoding="utf-8") as file:
            file.write(TERMS_FILE)
        with open(os.path.join(folder, "node.py"), "rb") as file:
            approved = "sha256:" + hashlib.sha256(file.read()).hexdigest()
        report = {r["name"]: r for r in json.loads(nodes._engine_check(os.path.join(folder, "node.py")))}
        check([report[name]["status"] for name in ("Near", "Ends", "Wide")] == ["passed"] * 3,
              "the Engine's check runs the terms: %s" % report)
        check("changed since it was approved" in raised(ImportError, lambda: nodes._engine_create_term(
            folder, private, "sha256:" + "0" * 64, "Near", {"place": "cart.position"})) and private not in sys.modules,
              "code that is not the approved code does not run")
        check("not picked" in raised(ValueError, lambda: nodes._engine_create_term(folder, private, approved, "Near", {})),
              "a run needs the quantity picked")
        near_term = nodes._engine_create_term(folder, private, approved, "Near", {"place": "cart.position"})
        ends_term = nodes._engine_create_term(folder, private, approved, "Ends", {})
        wide_term = nodes._engine_create_term(folder, private, approved, "Wide", {})

        numbers = array.array("f", [0.5, -0.25, 2.0])
        step = nodes._engine_step(3, 0.5, {"cart.position": (memoryview(numbers), 1)}, (floats(range(6)), 2),
                                  (floats(range(12)), 4), floats([0, 1, 0]), floats([0, 0, 1]))
        out = array.array("f", [9.0] * 3)
        nodes._engine_answer(near_term, step, memoryview(out))
        check(near(list(out), [0.0, 0.25, -1.5]), "the answer is written into the Engine's buffer: %s" % list(out))
        nodes._engine_answer(ends_term, step, memoryview(out))
        check(near(list(out), [0.0, 1.0, 0.0]), "an answer of another number type is converted: %s" % list(out))
        check(list(step.observation.shape()) == [3, 4] and list(step.action.shape()) == [3, 2]
              and near(values(step.observation), list(range(12))) and near(values(step.truncated), [0, 0, 1]),
              "observation, action and the ends are rows of copies")
        check("[3] or [3, 1]" in raised(ValueError, lambda: nodes._engine_answer(wide_term, step, memoryview(out))),
              "two numbers per copy are refused")
        numbers[0] = 100.0
        check(near(values(step["cart.position"]), [0.5, -0.25, 2.0]), "a Tensor is the step's own copy")
        nodes._engine_end_step(step)
        check("the step is over" in raised(RuntimeError, lambda: near_term.kept.observation),
              "a step that was kept says it is over")
        try:
            nodes._engine_answer(near_term, nodes._engine_step(3, 0.5, {}, (floats([0] * 3), 1), (floats([0] * 3), 1),
                                                               floats([0] * 3), floats([0] * 3)), memoryview(out))
            said = ""
        except LookupError as error:
            said = nodes._engine_failure(error)
        check(said.startswith("node.py line ") and ": this step has no quantity 'cart.position'\n" in said
              and "Traceback" in said and "in value" in said, "a failure names its line: %s" % said.splitlines()[:1])
        check("as many floats" in raised(ValueError, lambda: cyx._tensor_from_floats(floats([1, 2]), [3])),
              "a buffer of another length is refused")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


declared()
answered()
checked()
observed()
ended()
bundled()
called_by_the_engine()
check.finish("test_python_terms")
