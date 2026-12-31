"""ArrayFire state carried from one training step to the next is evaluated where it is updated.

ArrayFire builds a lazy expression for every operation and runs it only when
something needs the values. A running statistic, an optimizer moment or a sum
kept across steps that is assigned a new expression over its old value, and not
evaluated, becomes one expression over every step so far: each use recomputes
the whole history (validation passes slow down epoch after epoch) and the
generated kernel grows until a GPU refuses it (NVIDIA OpenCL: "Kernel parameter
size larger than 4352 bytes").

Three rules:

1. Every update of the carried state listed in CARRIED (running statistics,
   optimizer state, training accumulators, health sums) sits in a block that
   evaluates (af::eval(x), x.eval(), EvalArrays(...) or EvalArrayList(...)).
   Each entry must still match: a rename or a move fails the check until the
   list follows it. Health norms must be evaluated individually inside the
   weight loop: combining independent norms can exceed OpenCL's kernel
   parameter limit even when the expressions cover only one step.
2. Anywhere in the Engine, backend, server node or plugin source, a data member
   (name_) assigned an ArrayFire expression over its own old value
   (x_ = f(x_), x_ += ...) sits in a block that evaluates. A member re-viewed
   as itself (moddims, flat, transpose, reorder: a layout change) is no update.
3. No af::eval takes two or more arrays: with a const array, a temporary or
   more than six arrays ArrayFire takes them by value and evaluates copies,
   leaving the arrays themselves lazy. EvalArrays (cyxwiz-backend
   src/algorithms/arrayfire_eval.h) evaluates them in place.

The rules see blocks, not data flow: an eval of another array in the same block
passes. test_carried_state_long_run is the runtime guard.

    python check_carried_state_eval.py [<repository root>]
"""
import pathlib
import re
import sys

from check_random_sources import FOLDERS, SUFFIXES, strip_comments

EVAL = re.compile(r'\baf::eval\s*\(|\.eval\s*\(\s*\)|\bEvalArray(?:s|List)\s*\(')
AF_EVAL_CALL = re.compile(r'\baf::eval\s*\(')

# (file, update pattern, what is carried, optional array evaluated by itself)
CARRIED = [
    ('cyxwiz-backend/src/algorithms/sequential/normalization_modules.cpp',
     r'\brunning_(mean|var)_\s*=\s*Tensor::FromSemanticArray\b', 'BatchNorm running statistics'),
    ('cyxwiz-backend/src/algorithms/layers/batch_norm.cpp',
     r'\brunning_(mean|var)_\s*=\s*Tensor::FromSemanticArray\b', 'BatchNorm2D running statistics'),
    ('cyxwiz-backend/src/algorithms/optimizers/adam_family.cpp',
     r'\b(first|second)\.SetFromSemanticArray\b', 'Adam / AdamW moments'),
    ('cyxwiz-backend/src/algorithms/optimizers/adam_family.cpp',
     r'\b(m_|v_)\[name\]\.SetFromSemanticArray\b', 'NAdam moments'),
    ('cyxwiz-backend/src/algorithms/optimizers/adaptive_optimizers.cpp',
     r'\b(v_|buffer_|cache_|acc_grad_|acc_delta_)\[name\]\.SetFromSemanticArray\b',
     'RMSprop / AdaGrad / Adadelta state'),
    ('cyxwiz-backend/src/algorithms/optimizers/lamb.cpp',
     r'\b(m_|v_)\[name\]\.SetFromSemanticArray\b', 'LAMB moments'),
    ('cyxwiz-backend/src/algorithms/optimizers/dense.cpp',
     r'\b(state\.(first|second)|parameter)\.SetFromSemanticArray\b', 'dense optimizer state and weights'),
    ('cyxwiz-backend/src/algorithms/optimizers/sgd.cpp',
     r'\bvelocity->second\.SetFromSemanticArray\b', 'SGD momentum'),
    ('cyxwiz-backend/src/algorithms/optimizers',
     r'\bparam\.SetFromSemanticArray\b', 'parameters stepped by an optimizer'),
    ('cyxwiz-engine/src/core/training_executor.cpp',
     r'\breturn\s+tensor_math_utils::FromElementwiseArray\(\s*result\s*,',
     'accumulated gradients', 'result'),
    # Loss and accuracy now live in MetricAccumulator. Check each update
    # separately so a rename cannot hide behind a different matching counter.
    ('cyxwiz-engine/src/core/metric_accumulator.cpp',
     r'\bsums_\s*=\s*next\b', 'loss, weight and error sums', 'next'),
    ('cyxwiz-engine/src/core/metric_accumulator.cpp',
     r'\bcounts_\s*=\s*next\b', 'classification counts', 'next'),
    ('cyxwiz-engine/src/core/metric_accumulator.cpp',
     r'\bregression_count_\s*=\s*next\b', 'masked regression count', 'next'),
    # All three ways of updating stats.value converge at the sample count.
    ('cyxwiz-engine/src/core/training_health.cpp',
     r'\+\+\s*stats\.samples\b', 'per-weight gradient norms', 'stats.value'),
    ('cyxwiz-engine/src/core/training_health.cpp',
     r'\bkept\s*=', 'ReLU maxima of the training health report'),
]

# A member re-viewed as itself (a layout change) is no arithmetic over steps.
VIEW_ONLY = {'moddims', 'flat', 'transpose', 'reorder'}
MEMBER_UPDATE = re.compile(r'(?<![\w.>])(?:this->)?([A-Za-z]\w*_)\s*(?:\[[^\]]*\]\s*)?(\+=|-=|\*=|/=|=(?!=))')


def enclosing_block(code, at):
    """The text of the innermost { } block around position `at`."""
    depth, start = 0, 0
    for i in range(at - 1, -1, -1):
        if code[i] == '}':
            depth += 1
        elif code[i] == '{':
            if depth == 0:
                start = i
                break
            depth -= 1
    depth, end = 0, len(code)
    for i in range(at, len(code)):
        if code[i] == '{':
            depth += 1
        elif code[i] == '}':
            if depth == 0:
                end = i
                break
            depth -= 1
    return code[start:end]


def takes_several(code, open_paren):
    """Whether the call whose "(" is at `open_paren` has a top-level comma."""
    depth = 0
    for i in range(open_paren, len(code)):
        c = code[i]
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
            if depth == 0:
                return False
        elif c == ',' and depth == 1:
            return True
    return False


def statement(code, at):
    end = code.find(';', at)
    return code[at:len(code) if end < 0 else end]


def line_of(code, at):
    return code.count('\n', 0, at) + 1


def sources(root, folder):
    base = root / folder
    if base.is_file():
        return [base]
    if not base.is_dir():
        return []
    return [p for p in sorted(base.rglob('*')) if p.suffix in SUFFIXES and p.is_file()]


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2])
    problems = []
    cache = {}

    def code_of(path):
        if path not in cache:
            cache[path] = strip_comments(path.read_text(encoding='utf-8', errors='replace'))
        return cache[path]

    for where, pattern, what, *required in CARRIED:
        evaluation = re.compile(r'\b' + re.escape(required[0]) + r'\.eval\s*\(\s*\)') if required else EVAL
        found = 0
        for path in sources(root, where):
            code = code_of(path)
            for match in re.finditer(pattern, code):
                found += 1
                if not evaluation.search(enclosing_block(code, match.start())):
                    expected = f'{required[0]}.eval()' if required else 'an eval'
                    problems.append(f'{path.relative_to(root).as_posix()}:{line_of(code, match.start())}: '
                                    f'{what} updated without {expected} in the same block')
        if found == 0:
            problems.append(f'{where}: no update of the {what} matches {pattern!r} '
                            '(moved or renamed? update CARRIED in this check)')

    for folder in FOLDERS:
        for path in sources(root, folder):
            # Rules 2 and 3 need ArrayFire calls; most files have none, and
            # stripping comments is the slow part (2000+ files).
            if path not in cache and 'af::' not in path.read_text(encoding='utf-8', errors='replace'):
                continue
            code = code_of(path)
            if 'af::' not in code:
                continue
            # The helper itself calls the in-place form af::eval(count, arrays).
            helper = path.name == 'arrayfire_eval.h'
            for match in AF_EVAL_CALL.finditer(code if not helper else ''):
                if takes_several(code, match.end() - 1):
                    problems.append(f'{path.relative_to(root).as_posix()}:{line_of(code, match.start())}: '
                                    'af::eval with several arrays may evaluate copies: use EvalArrays')
            for match in MEMBER_UPDATE.finditer(code):
                name, op = match.group(1), match.group(2)
                rhs = statement(code, match.end())
                calls = set(re.findall(r'\baf::(\w+)\s*\(', rhs))
                if 'af::' not in rhs or (calls and calls <= VIEW_ONLY and op == '='):
                    continue
                if op == '=' and not re.search(r'(?<![\w.>])(?:this->)?' + re.escape(name) + r'\b', rhs):
                    continue
                if not EVAL.search(enclosing_block(code, match.start())):
                    problems.append(f'{path.relative_to(root).as_posix()}:{line_of(code, match.start())}: '
                                    f'{name} is assigned an ArrayFire expression over its old value '
                                    'without an eval in the same block')

    if problems:
        print('Carried ArrayFire state left as a lazy expression:')
        print('\n'.join(problems))
        return 1
    print('carried state: every update is evaluated')
    return 0


if __name__ == '__main__':
    sys.exit(main())
