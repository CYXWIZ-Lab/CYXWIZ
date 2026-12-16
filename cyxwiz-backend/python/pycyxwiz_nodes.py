"""pycyxwiz.nodes: describe Python code as a CyxWiz node or a task term.

Two ways to write a node (Part C4):

- Tier 1, @nodes.activation: write f(x) and its derivative df(x); the module,
  its forward and backward are generated. Output shape = input shape.
- Tier 2, @nodes.node on a pycyxwiz.Module subclass: write forward and
  backward yourself, optionally build(input_shape) and output_shape.
- A loss, @nodes.loss on a pycyxwiz.Loss subclass: forward(predictions,
  targets) gives one value, backward gives dLoss/dpredictions (P7).

A part of a reinforcement-learning task is a term:

- @nodes.reward_term on a class with value(self, step): one number per copy of
  the environment, from the quantities and buffers of one step (Step).
- @nodes.observation_term on a class with observe(self, step): `size` numbers
  per copy, which the policy observes after the environment's own.
- @nodes.ending_term on a class with ended(self, step): which copies' episodes
  end in the step.

Settings are declared with nodes.Param as class attributes, and what a term
measures with nodes.Quantity. A graph stores settings as text; create()
converts and checks them.

This file is compiled into pycyxwiz and installed as the submodule
pycyxwiz.nodes when pycyxwiz is imported.
"""

import re as _re
from contextlib import contextmanager as _contextmanager

try:
    _cyx  # set by pycyxwiz when it installs this file as pycyxwiz.nodes
except NameError:
    import pycyxwiz as _cyx

__all__ = ["Param", "Quantity", "Step", "activation", "node", "loss", "reward_term", "observation_term", "ending_term",
           "create", "output_shape", "describe", "gradcheck", "check_term", "bundle", "is_node", "is_loss", "is_term"]

BUNDLE_FORMAT = 1

_ID_PATTERN = _re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_VERSION_PATTERN = _re.compile(r"^\d+\.\d+\.\d+$")
_ROLES = ("activation", "layer")
_TARGETS = ("categorical", "continuous")
_TYPES = {float: "float", int: "int", bool: "bool", str: "string"}

# The settings of the node create() is making, per thread, so a node's
# __init__ can read them before they are stored on the instance.
import threading as _threading
_creating = _threading.local()


class Param:
    """A node setting: Param(float, default=1.0, min=0.01, description="...").

    type is float, int, bool or str. Without a default the setting starts at
    0, 0, False, "" or the first of its choices; the default itself must meet
    min, max and choices. Read the value in the module as self.<name>.
    """

    def __init__(self, type=float, default=None, min=None, max=None, choices=None, description=""):
        if type not in _TYPES:
            raise TypeError("Param type must be float, int, bool or str")
        self.type = type
        self.min = min
        self.max = max
        self.choices = list(choices) if choices is not None else None
        self.description = description
        self.name = None
        if default is None:
            default = {float: 0.0, int: 0, bool: False, str: ""}[type] if choices is None else self.choices[0]
        self.default = self.convert(default, check=False)
        self.check(self.default, "the default of this Param")

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, instance, owner):
        if instance is None:
            return self
        settings = instance.__dict__.get("_cyxwiz_settings")
        if settings is None:
            settings = getattr(_creating, "settings", None) or {}
        return settings.get(self.name, self.default)

    def __set__(self, instance, value):
        raise AttributeError("setting '%s' is read-only inside the node; set it in the graph" % self.name)

    def convert(self, value, check=True):
        """A graph value (text, or already typed) as this Param's type."""
        label = self.name or "value"
        if self.type is bool:
            if isinstance(value, str):
                if value.strip().lower() in ("true", "1", "yes"):
                    result = True
                elif value.strip().lower() in ("false", "0", "no", ""):
                    result = False
                else:
                    raise ValueError("%s must be true or false, not '%s'" % (label, value))
            else:
                result = bool(value)
        elif self.type is str:
            result = str(value)
        else:
            try:
                result = self.type(value)
            except (TypeError, ValueError):
                raise ValueError("%s must be a%s number, not '%s'"
                                 % (label, "" if self.type is float else "n integer", value)) from None
        if check:
            self.check(result, label)
        return result

    def check(self, value, label):
        """Raise ValueError (naming it as label) when value breaks min, max or choices."""
        if self.min is not None and value < self.min:
            raise ValueError("%s must be at least %s" % (label, self.min))
        if self.max is not None and value > self.max:
            raise ValueError("%s must be at most %s" % (label, self.max))
        if self.choices is not None and value not in self.choices:
            raise ValueError("%s must be one of %s" % (label, ", ".join(map(str, self.choices))))

    def validation(self):
        """The rule as ParameterDefinition writes it: "0.01-", "0-1", "a|b"."""
        if self.choices is not None:
            return "|".join(map(str, self.choices))
        if self.min is None and self.max is None:
            return ""
        return "%s-%s" % ("" if self.min is None else self.min, "" if self.max is None else self.max)

    def describe(self):
        """The setting's entry in node.json: name, type, default, validation, description, choices."""
        return {"name": self.name, "type": _TYPES[self.type], "default": _text(self.default),
                "validation": self.validation(), "description": self.description,
                "choices": [_text(c) for c in self.choices] if self.choices is not None else []}


class Quantity(Param):
    """A term's setting that names something the environment measures.

    Quantity(size=3, description="Position of the body whose height counts").
    The quantity is picked where the term is used, because the names belong to
    the environment ("body/torso.position"); step[self.<name>] then gives its
    numbers. size: how many numbers per copy the term needs (None: any).
    """

    def __init__(self, size=None, default=None, description=""):
        if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 1):
            raise ValueError("the size of a Quantity must be a whole number from 1, or None for any")
        self.size = size
        super().__init__(str, default=default, description=description)

    def describe(self):
        """The setting's entry in node.json: a Param's, with the type "quantity" and the size (0: any)."""
        entry = super().describe()
        entry["type"] = "quantity"
        entry["size"] = self.size or 0
        return entry


class Step:
    """What a term reads: one step of every copy of the environment.

    step["body/torso.position"] is a quantity as a Tensor [copies, its size],
    in the quantity's own unit. action and observation are [copies, size];
    terminated and truncated are [copies], 1 for a copy whose episode ended in
    this step. copies is the number of copies, seconds one step's length.
    For a copy whose episode ended, every value is the one it ended on.

    The Engine makes the steps of a run. Make one yourself to try a term:
    Step(2, quantities={"cart.position": tensor}).
    """

    def __init__(self, copies, seconds=0.0, quantities=None, action=None, observation=None, terminated=None,
                 truncated=None):
        self.copies = copies
        self.seconds = seconds
        self._quantities = dict(quantities or {})
        self._buffers = {"action": action, "observation": observation, "terminated": terminated,
                         "truncated": truncated}
        self._over = False

    def _read(self, held, key, what):
        if self._over:
            raise RuntimeError("the step is over: a term must not keep it for later")
        value = held.get(key)
        if value is None:
            raise LookupError("this step has no %s" % what)
        if callable(value):  # the Engine's: made into a Tensor when a term first reads it
            value = held[key] = value()
        return value

    def __getitem__(self, name):
        if not name:
            raise LookupError("the quantity is not picked yet")
        return self._read(self._quantities, name, "quantity '%s'" % name)

    @property
    def action(self):
        """The actions the copies took, [copies, action size] (a discrete action: its index)."""
        return self._read(self._buffers, "action", "action")

    @property
    def observation(self):
        """What the environment observed after the step, [copies, observation size]."""
        return self._read(self._buffers, "observation", "observation")

    @property
    def terminated(self):
        """[copies]: 1 for a copy whose episode an ending ended in this step."""
        return self._read(self._buffers, "terminated", "terminated flags")

    @property
    def truncated(self):
        """[copies]: 1 for a copy whose episode was cut in this step (its step limit)."""
        return self._read(self._buffers, "truncated", "truncated flags")


def _text(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _params(cls):
    found = {}
    for klass in reversed(cls.__mro__):
        for name, value in vars(klass).items():
            if isinstance(value, Param):
                found[name] = value
    return found


def _check_identity(id, name, version, role, roles=_ROLES):
    if not isinstance(id, str) or not _ID_PATTERN.match(id):
        raise ValueError("id '%s' must be lower case: a-z, 0-9, '.', '-', '_' (for example com.you.my-nodes)" % id)
    if not isinstance(name, str) or not _re.match(r"^[A-Za-z][A-Za-z0-9_]*$", name):
        raise ValueError("name '%s' must start with a letter and use letters, digits and '_'" % name)
    if not isinstance(version, str) or not _VERSION_PATTERN.match(version):
        raise ValueError("version '%s' must look like 1.0.0" % version)
    if role not in roles:
        raise ValueError("role must be one of %s" % ", ".join(roles))


def _attach(cls, tier, id, name, version, category, role, description, display_name, roles=_ROLES):
    _check_identity(id, name, version, role, roles)
    if tier != "term" and any(isinstance(param, Quantity) for param in _params(cls).values()):
        raise TypeError("a Quantity is a setting of a task term; %s is not one" % cls.__name__)
    cls.__cyxwiz_node__ = {
        "id": id,
        "name": name,
        "version": version,
        "tier": tier,
        "display_name": display_name or name,
        "category": category,
        "role": role,
        "description": description or (cls.__doc__ or "").strip().split("\n")[0],
    }
    return cls


def activation(id, name, version, category="Activation", description="", display_name=None):
    """Tier 1: a class with f(self, x) and df(self, x) becomes a module.

    forward returns f(x); backward returns grad_output * df(x).
    """
    def wrap(spec):
        for method in ("f", "df"):
            if not callable(getattr(spec, method, None)):
                raise TypeError("@nodes.activation needs %s(self, x) on %s" % (method, spec.__name__))

        def forward(self, x):
            self._cyxwiz_x = x
            return self.f(x)

        def backward(self, grad_output):
            return grad_output * self.df(self._cyxwiz_x)

        namespace = {k: v for k, v in vars(spec).items() if k not in ("__dict__", "__weakref__")}
        namespace.update({"forward": forward, "backward": backward})
        cls = type(spec.__name__, (_cyx.Module,), namespace)
        cls.__qualname__ = spec.__qualname__
        return _attach(cls, "activation", id, name, version, category, "activation", description, display_name)
    return wrap


def node(id, name, version, category="Custom", role="layer", description="", display_name=None):
    """Tier 2: a pycyxwiz.Module subclass with forward and backward."""
    def wrap(cls):
        if not (isinstance(cls, type) and issubclass(cls, _cyx.Module)):
            raise TypeError("@nodes.node goes on a subclass of pycyxwiz.Module")
        for method in ("forward", "backward"):
            if method not in {k for klass in cls.__mro__ if klass is not _cyx.Module for k in vars(klass)}:
                raise TypeError("@nodes.node needs %s on %s" % (method, cls.__name__))
        return _attach(cls, "module", id, name, version, category, role, description, display_name)
    return wrap


def loss(id, name, version, target="categorical", category="Loss", description="", display_name=None):
    """A loss node: a pycyxwiz.Loss subclass with forward and backward.

    forward(self, predictions, targets) returns one value; backward(self,
    predictions, targets) returns dLoss/dpredictions with the predictions'
    shape, the mean scaling included (as the built-in losses).
    target: "categorical" (targets are one-hot rows as wide as the model's
    output; accuracy by argmax) or "continuous" (target values; regression
    metrics).
    """
    def wrap(cls):
        if not (isinstance(cls, type) and issubclass(cls, _cyx.Loss)):
            raise TypeError("@nodes.loss goes on a subclass of pycyxwiz.Loss")
        for method in ("forward", "backward"):
            if method not in {k for klass in cls.__mro__ if klass is not _cyx.Loss for k in vars(klass)}:
                raise TypeError("@nodes.loss needs %s(self, predictions, targets) on %s" % (method, cls.__name__))
        if target not in _TARGETS:
            raise ValueError("target must be one of %s" % ", ".join(_TARGETS))
        _attach(cls, "loss", id, name, version, category, "loss", description, display_name, roles=("loss",))
        cls.__cyxwiz_node__["target"] = target
        return cls
    return wrap


def reward_term(id, name, version, description="", display_name=None):
    """A reward term of a reinforcement-learning task: a class with value(self, step).

    value returns one number per copy, a Tensor [copies] or [copies, 1]. The
    run adds weight x value to each copy's reward. The answer may depend only
    on the step and the term's settings: no random numbers and no memory of
    earlier steps, so the same seed gives the same run.
    """
    def wrap(cls):
        if not isinstance(cls, type) or issubclass(cls, (_cyx.Module, _cyx.Loss)):
            raise TypeError("@nodes.reward_term goes on a plain class, not on a Module or a Loss")
        if not callable(getattr(cls, "value", None)):
            raise TypeError("@nodes.reward_term needs value(self, step) on %s" % cls.__name__)
        if "weight" in _params(cls):
            raise TypeError("'weight' is every reward's own setting; give this one of %s another name" % cls.__name__)
        return _attach(cls, "term", id, name, version, "", "reward", description, display_name, roles=("reward",))
    return wrap


def observation_term(id, name, version, size, description="", display_name=None):
    """An observation term of a reinforcement-learning task: a class with observe(self, step).

    observe returns `size` numbers per copy, a Tensor [copies, size] (or
    [copies] when size is 1). They follow the environment's own observation.
    At the start of an episode it is asked with no action yet: step.action is
    zeros and neither flag is set. The answer may depend only on the step and
    the term's settings, as a reward term's.
    """
    def wrap(cls):
        if not isinstance(cls, type) or issubclass(cls, (_cyx.Module, _cyx.Loss)):
            raise TypeError("@nodes.observation_term goes on a plain class, not on a Module or a Loss")
        if not callable(getattr(cls, "observe", None)):
            raise TypeError("@nodes.observation_term needs observe(self, step) on %s" % cls.__name__)
        if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= 1 << 20:
            raise ValueError("size must be a whole number from 1 to 1048576: the numbers observe gives per copy")
        _attach(cls, "term", id, name, version, "", "observation", description, display_name, roles=("observation",))
        cls.__cyxwiz_node__["size"] = size
        return cls
    return wrap


def ending_term(id, name, version, description="", display_name=None):
    """An ending term of a reinforcement-learning task: a class with ended(self, step).

    ended returns one number per copy, a Tensor [copies] or [copies, 1]: 1
    ends the copy's episode there, 0 lets it go on. A comparison gives such
    numbers (height < 0.7), and & and | join two. The episode counts as
    failed, not as cut at the step limit: no reward follows it. The answer
    may depend only on the step and the term's settings, as a reward term's.
    """
    def wrap(cls):
        if not isinstance(cls, type) or issubclass(cls, (_cyx.Module, _cyx.Loss)):
            raise TypeError("@nodes.ending_term goes on a plain class, not on a Module or a Loss")
        if not callable(getattr(cls, "ended", None)):
            raise TypeError("@nodes.ending_term needs ended(self, step) on %s" % cls.__name__)
        return _attach(cls, "term", id, name, version, "", "ending", description, display_name, roles=("ending",))
    return wrap


def is_node(cls):
    """True for a class marked with a decorator of this module (a node, a loss or a term)."""
    return isinstance(getattr(cls, "__cyxwiz_node__", None), dict)


def is_loss(cls):
    """True for a class marked with @nodes.loss."""
    return is_node(cls) and cls.__cyxwiz_node__["role"] == "loss"


def is_term(cls):
    """True for a class marked with @nodes.reward_term, @nodes.observation_term or @nodes.ending_term."""
    return is_node(cls) and cls.__cyxwiz_node__["tier"] == "term"


def _require_node(cls):
    if not is_node(cls):
        raise TypeError("%r is not a node; decorate it with @nodes.node, @nodes.activation, @nodes.loss, "
                        "@nodes.reward_term, @nodes.observation_term or @nodes.ending_term" % (cls,))


def _same_as_input(cls):
    for klass in cls.__mro__:
        if klass is _cyx.Module:
            return True
        if "output_shape" in vars(klass):
            return False
    return True


def create(cls, settings=None, input_shape=None):
    """A ready module, loss or term: settings converted and checked, build() called.

    settings: {name: value}; text values as a graph stores them are converted.
    input_shape: one sample's shape (no batch), as the Engine passes it; a
    loss and a term take none.
    """
    _require_node(cls)
    params = _params(cls)
    settings = dict(settings or {})
    unknown = sorted(set(settings) - set(params))
    if unknown:
        raise ValueError("%s has no setting %s" % (cls.__cyxwiz_node__["name"], ", ".join(unknown)))
    values = {name: param.convert(settings[name]) if name in settings else param.default
              for name, param in params.items()}
    # cls() rather than __new__ + __init__: pycyxwiz's own check then refuses
    # an __init__ that does not call super().__init__() with a clear error;
    # without it, the half-made module crashes the process when it is used.
    previous = getattr(_creating, "settings", None)
    _creating.settings = values
    try:
        module = cls()
    finally:
        _creating.settings = previous
    module.__dict__["_cyxwiz_settings"] = values
    if input_shape is not None and callable(getattr(module, "build", None)):
        module.build(list(input_shape))
    return module


def output_shape(cls, settings=None, input_shape=()):
    """The output shape for one sample's input shape (no batch)."""
    _require_node(cls)
    if is_loss(cls):
        raise TypeError("%s is a loss: it gives one value, not an output per sample" % cls.__cyxwiz_node__["name"])
    if is_term(cls):
        raise TypeError("%s is a task term: it gives numbers per copy of an environment" % cls.__cyxwiz_node__["name"])
    if _same_as_input(cls):
        return list(input_shape)
    return list(create(cls, settings).output_shape(list(input_shape)))


def describe(cls):
    """The node's manifest entry (the fields node.json uses)."""
    _require_node(cls)
    info = dict(cls.__cyxwiz_node__)
    if is_loss(cls):
        # The built-in losses' pins.
        info["inputs"] = [{"name": "Predictions", "type": "Tensor"}, {"name": "Targets", "type": "Labels"}]
        info["outputs"] = [{"name": "Loss", "type": "Loss"}]
    elif is_term(cls):
        del info["category"]  # a term is picked in its task node, not from a menu
    else:
        info["shape_rule"] = "same_as_input" if _same_as_input(cls) else "python"
        info["inputs"] = [{"name": "Input", "type": "Tensor"}]
        info["outputs"] = [{"name": "Output", "type": "Tensor"}]
    info["parameters"] = [p.describe() for p in _params(cls).values()]
    return info


def gradcheck(cls, settings=None, **options):
    """pycyxwiz.gradcheck (gradcheck_loss for a loss) on fresh modules made with these settings."""
    _require_node(cls)
    if is_term(cls):
        raise TypeError("%s is a task term: it has no gradient; use check_term" % cls.__cyxwiz_node__["name"])
    if is_loss(cls):
        targets = "one_hot" if cls.__cyxwiz_node__["target"] == "categorical" else "values"
        return _cyx.gradcheck_loss(lambda: create(cls, settings), targets=targets, **options)
    return _cyx.gradcheck(lambda shape: create(cls, settings, list(shape)[1:]), **options)


class TermCheck:
    """Result of check_term: passed, what is wrong with the answer (problem), or why it was not checked (error)."""

    def __init__(self, problem="", error=""):
        self.passed = not problem and not error
        self.problem = problem
        self.error = error

    def __repr__(self):
        return "TermCheck(passed=%s, problem=%r, error=%r)" % (self.passed, self.problem, self.error)


class _WrongAnswer(ValueError):
    """A term ran and gave something else than its kind must give."""


def _method(term):
    """The method a term answers with."""
    return {"reward": "value", "observation": "observe", "ending": "ended"}[term.__cyxwiz_node__["role"]]


def _answer(term, step):
    """What the term answers for the step, when it is what its kind must give; else raises with what is wrong."""
    method = _method(term)
    size = term.__cyxwiz_node__.get("size", 1)
    answer = getattr(term, method)(step)
    wanted = "one number per copy" if size == 1 else "%d numbers per copy" % size
    if not isinstance(answer, _cyx.Tensor):
        raise _WrongAnswer("%s gave %s; it must give a pycyxwiz.Tensor with %s" % (method, type(answer).__name__, wanted))
    shape = list(answer.shape())
    if shape != [step.copies, size] and not (size == 1 and shape == [step.copies]):
        right = "[%d] or [%d, 1]" % (step.copies, step.copies) if size == 1 else "[%d, %d]" % (step.copies, size)
        raise _WrongAnswer("%s gave a Tensor of shape %s; it must give %s: %s" % (method, shape, wanted, right))
    return answer


def _numbers(tensor):
    flat = tensor.reshape([tensor.num_elements()])
    return [float(flat.at(i)) for i in range(tensor.num_elements())]


def _made_up_step(quantities, copies, action_size, observation_size):
    """A Step of plain numbers, another in every place, for trying a term without an environment."""
    def rows(size, start):
        tensor = _cyx.Tensor([copies, size], _cyx.DataType.Float32)
        for copy in range(copies):
            for k in range(size):
                tensor.set(copy, k, start + 0.1 * copy + 0.01 * k)
        return tensor
    flags = _cyx.Tensor.zeros([copies])
    return Step(copies, 0.02, {name: rows(size, 0.5) for name, size in quantities.items()},
                rows(action_size, 0.1), rows(observation_size, 0.3), flags, flags)


def check_term(cls, settings=None, copies=3, action_size=1, observation_size=1):
    """Tries a term on a made-up step: finite numbers in the right shape (an ending's: 0 or 1), the same when asked twice.

    A Quantity that is not picked gets made-up numbers of its size (1 when it
    takes any). Give the sizes of your environment when the term reads its
    action or observation. A term that cannot run on the made-up step is not
    failed: the error says why.
    """
    _require_node(cls)
    if not is_term(cls):
        raise TypeError("%s is not a task term; use gradcheck" % cls.__cyxwiz_node__["name"])
    settings = dict(settings or {})
    made_up = {}
    for name, param in _params(cls).items():
        if isinstance(param, Quantity):
            settings[name] = settings.get(name) or param.default or name
            made_up[settings[name]] = max(param.size or 1, made_up.get(settings[name], 1))
    try:
        term = create(cls, settings)
        step = _made_up_step(made_up, copies, action_size, observation_size)
        first, second = _numbers(_answer(term, step)), _numbers(_answer(term, step))
    except _WrongAnswer as error:
        return TermCheck(problem=str(error))
    except Exception as error:
        return TermCheck(error=str(error).splitlines()[0] if str(error) else type(error).__name__)
    method = _method(term)
    for at, number in enumerate(first):
        if number != number or number in (float("inf"), float("-inf")):
            return TermCheck(problem="%s gave %s for copy %d" % (method, number, at // (len(first) // copies)))
        if method == "ended" and number not in (0.0, 1.0):
            return TermCheck(problem="ended gave %g for copy %d; it must give 1 for a copy it ends and 0 for one that "
                                     "goes on, as a comparison does" % (number, at))
    if first != second:
        return TermCheck(problem=method + " gave two answers for the same step: a term must not use random numbers "
                                 "or remember earlier steps")
    return TermCheck()


def _verify(cls):
    """The check that fits the class, as node.json records it (without its date)."""
    try:
        if is_term(cls):
            result = check_term(cls)
            if result.error:
                return {"status": "not_checked", "error": result.error}
            return {"status": "passed" if result.passed else "failed", "where": result.problem}
        result = gradcheck(cls)
        if result.error:
            return {"status": "not_checked", "error": result.error.splitlines()[0]}
        return {"status": "passed" if result.passed else "failed", "tolerance": result.tolerance,
                "max_relative_error": result.max_relative_error, "where": result.worst}
    except Exception as error:  # the defaults may be refused; record why
        return {"status": "not_checked", "error": str(error).splitlines()[0] if str(error) else type(error).__name__}


# --- used by the Engine (TOFIX125 P4): a bundle's code, imported privately --

_engine_modules = {}


def _engine_load(folder, private_name, content_hash):
    """Imports <folder>/node.py as the module `private_name` (once).

    Only the code with `content_hash` (what the user approved) runs: the file
    is read once, and those bytes are checked and then run.
    The name includes the bundle's hash, so an edited bundle loads fresh and
    two bundles never collide. The folder is not added to sys.path: a
    bundle must not shadow real packages. No __pycache__ is written into
    the bundle folder (it belongs to the user, or to the repository).
    """
    import hashlib
    import importlib.util
    import os
    import sys

    module = _engine_modules.get(private_name)
    if module is not None:
        return module
    path = os.path.join(folder, "node.py")
    with open(path, "rb") as handle:
        code = handle.read()
    if "sha256:" + hashlib.sha256(code).hexdigest() != content_hash:
        raise ImportError("the code in node.py changed since it was approved")
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(private_name, path))
    sys.modules[private_name] = module
    try:
        exec(compile(code, path, "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        del sys.modules[private_name]
        raise
    _engine_modules[private_name] = module
    return module


def _engine_class(folder, private_name, content_hash, entry_class):
    cls = getattr(_engine_load(folder, private_name, content_hash), entry_class, None)
    if cls is None:
        raise LookupError("node.py has no class %s" % entry_class)
    _require_node(cls)
    return cls


def _engine_create(folder, private_name, content_hash, entry_class, settings, input_shape):
    """(module, its C++ address) for the Engine's model builder."""
    module = create(_engine_class(folder, private_name, content_hash, entry_class), settings, input_shape)
    return module, _cyx._module_address(module)


def _engine_create_loss(folder, private_name, content_hash, entry_class, settings):
    """(loss, its C++ address) for the Engine's model builder."""
    cls = _engine_class(folder, private_name, content_hash, entry_class)
    if not is_loss(cls):
        raise TypeError("%s is not a loss node" % entry_class)
    loss = create(cls, settings)
    return loss, _cyx._loss_address(loss)


# A task term (TOFIX258)
def _engine_create_term(folder, private_name, content_hash, entry_class, settings):
    """The term object for a run; its quantities must be picked."""
    cls = _engine_class(folder, private_name, content_hash, entry_class)
    if not is_term(cls):
        raise TypeError("%s is not a task term" % entry_class)
    term = create(cls, settings)
    for name, param in _params(cls).items():
        if isinstance(param, Quantity) and not getattr(term, name):
            raise ValueError("the quantity '%s' is not picked yet" % name)
    return term


def _engine_step(copies, seconds, quantities, action, observation, terminated, truncated):
    """A Step over the Engine's float buffers; each becomes a Tensor when a term first reads it."""
    def later(values, shape):
        return lambda: _cyx._tensor_from_floats(values, shape)
    return Step(copies, seconds, {name: later(values, [copies, size]) for name, (values, size) in quantities.items()},
                later(action[0], [copies, action[1]]), later(observation[0], [copies, observation[1]]),
                later(terminated, [copies]), later(truncated, [copies]))


def _engine_answer(term, step, out):
    """The term's answer for the step, checked, written into the Engine's float buffer."""
    _cyx._tensor_to_floats(_answer(term, step), out)


def _engine_failure(error):
    """What went wrong in a term's code: the line of node.py, the error's words, then the traceback."""
    import os
    import traceback
    lines = [frame.lineno for frame in traceback.extract_tb(error.__traceback__)
             if os.path.basename(frame.filename) == "node.py"]
    words = (str(error).splitlines() or [""])[0] or type(error).__name__
    where = "node.py line %d: " % lines[-1] if lines else "node.py: "
    return where + words + "\n" + "".join(traceback.format_exception(type(error), error, error.__traceback__))


def _engine_end_step(step):
    """The step's buffers are about to change: a term that kept the step is told so."""
    step._over = True


def _engine_output_shape(folder, private_name, content_hash, entry_class, settings, input_shape):
    return output_shape(_engine_class(folder, private_name, content_hash, entry_class), settings, input_shape)


# --- used by the Engine's "Create node from script" (TOFIX125 P4 step 4.5) --

_script_imports = [0]


@_contextmanager
def _engine_script_nodes(path):
    """Temporarily imports the node classes defined in the script at `path`.

    Each call imports the file under a new private name, so an edited script
    is read again. Classes imported into the script from elsewhere are left
    out: a bundle holds the classes its own file defines. Keep the module
    registered while callers inspect classes or find their source, then
    release it and its globals when the authoring operation finishes.
    """
    import importlib.util
    import sys

    _script_imports[0] += 1
    name = "cyxwiz_script_%d" % _script_imports[0]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot read %s" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec.loader.exec_module(module)
        finally:
            sys.dont_write_bytecode = previous
        yield [value for value in vars(module).values()
               if isinstance(value, type) and is_node(value) and value.__module__ == name]
    finally:
        if sys.modules.get(name) is module:
            del sys.modules[name]


def _engine_inspect(path):
    """JSON: describe() of every node class the script defines."""
    import json
    with _engine_script_nodes(path) as classes:
        return json.dumps([describe(cls) for cls in classes])


def _engine_check(path):
    """JSON: the check of every node (its gradients) and term (its answer), with its default settings."""
    import json
    results = []
    with _engine_script_nodes(path) as classes:
        for cls in classes:
            entry = {"name": cls.__cyxwiz_node__["name"], "status": "not_checked", "max_relative_error": 0.0,
                     "where": "", "error": ""}
            entry.update(_verify(cls))
            results.append(entry)
    return json.dumps(results)


def _engine_bundle(path, folder, name):
    """Bundles every node the script defines into <folder>/<name>.cyxnode."""
    with _engine_script_nodes(path) as classes:
        if not classes:
            raise ValueError("no node in %s" % path)
        return bundle(*classes, folder=folder, name=name)


def _source_file(cls):
    import inspect
    module = __import__("sys").modules.get(cls.__module__)
    path = getattr(module, "__file__", None)
    if not path:
        try:
            path = inspect.getsourcefile(cls)
        except TypeError:
            path = None
    if not path or not __import__("os").path.isfile(path):
        raise ValueError("%s is not defined in a .py file; save it in a file and import it to bundle it"
                         % cls.__name__)
    # The module's file is not always where the class came from: code run
    # with exec() under __main__ reports the main script's file. Copying
    # that file would bundle other code, so the class must be defined in it.
    import re
    with open(path, encoding="utf-8", errors="replace") as f:
        defined = re.search(r"^class\s+%s\b" % re.escape(cls.__name__), f.read(), re.M)
    if not defined:
        raise ValueError("%s is not defined in %s; save it in a .py file and import it to bundle it"
                         % (cls.__name__, path))
    return __import__("os").path.abspath(path)


def bundle(*classes, folder="nodes", name=None, check_gradients=True):
    """Write the nodes and terms into <folder>/<name>.cyxnode/: node.json and node.py.

    Every class must be a node or a term, share one id and live in one .py
    file; that file is copied as node.py. The check runs with default settings
    (the gradients of a node, the answer of a term) and its result is
    recorded; a failure is recorded, not refused (Part C5).
    check_gradients=False skips it. Returns the bundle folder.
    """
    import datetime
    import hashlib
    import json
    import os

    if not classes:
        raise ValueError("bundle() needs at least one node class")
    for cls in classes:
        _require_node(cls)
    ids = sorted({cls.__cyxwiz_node__["id"] for cls in classes})
    if len(ids) != 1:
        raise ValueError("the nodes of one bundle share one id; found %s" % ", ".join(ids))
    names = [cls.__cyxwiz_node__["name"] for cls in classes]
    if len(set(names)) != len(names):
        raise ValueError("two nodes are named %s" % sorted(n for n in names if names.count(n) > 1)[0])
    sources = sorted({_source_file(cls) for cls in classes})
    if len(sources) != 1:
        raise ValueError("the nodes of one bundle live in one .py file; found %s" % ", ".join(sources))
    with open(sources[0], "rb") as handle:
        code = handle.read()

    bundle_name = name or names[0].lower()
    if not _re.match(r"^[a-z0-9][a-z0-9_-]*$", bundle_name):
        raise ValueError("bundle name '%s' must be lower case: a-z, 0-9, '-', '_'" % bundle_name)
    path = os.path.join(folder, bundle_name + ".cyxnode")
    today = datetime.date.today().isoformat()

    entries = []
    for cls in classes:
        info = describe(cls)
        entry = {key: info[key] for key in ("name", "version")}
        entry["entry"] = "node.py:" + cls.__name__
        for key in ("tier", "display_name", "category", "role", "size", "description", "shape_rule", "target",
                    "inputs", "outputs", "parameters"):
            if key in info:
                entry[key] = info[key]
        entry["verification"] = {"checked_on": today}
        entry["verification"].update(_verify(cls) if check_gradients
                                     else {"status": "not_checked", "error": "the check was skipped"})
        entries.append(entry)

    manifest = {
        "bundle_format": BUNDLE_FORMAT,
        "id": ids[0],
        "nodes": entries,
        "requires": {"pycyxwiz": ">=" + _cyx.get_version(), "python_packages": []},
        "content_hash": "sha256:" + hashlib.sha256(code).hexdigest(),
    }
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "node.py"), "wb") as handle:
        handle.write(code)
    with open(os.path.join(path, "node.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return path
