"""Every test obeys the one test device switch.

CYXWIZ_TEST_ARRAYFIRE_BACKEND (cpu | cuda | opencl | oneapi | default, unset:
cpu) is read in one place per language: cyxwiz-engine/tests/support/
test_device_switch.cpp, which cmake/CyxWizTestDeviceSwitch.cmake adds to every
test, benchmark and tool executable that links ArrayFire, and
cyxwiz-backend/python/tests/pycyxwiz_test_env.py for the Python tests. The
rules that keep it so:

1. Every CMakeLists.txt that adds a test (add_test) or a test, benchmark or
   tool executable (test_*, bench_*, benchmark_*, tool_*) calls
   cyxwiz_test_device_switch_for_tests(): without it that folder's tests
   would compute on ArrayFire's default device (a GPU where there is one).
   A CMake module (cmake/*.cmake) is checked through the CMakeLists that
   includes it.
2. A test's command is a test executable (test_*, bench_*, benchmark_*,
   tool_* or one of CYXWIZ_SCRATCH_TEST_TOOLS), a program that ships
   (CYXWIZ_SHIPPED_EXECUTABLES: it keeps the user's real setup) or a
   variable (an interpreter, cmake): any other executable would run without
   the switch.
3. Only the switch reads CYXWIZ_TEST_ARRAYFIRE_BACKEND (a test asks
   ProcessTestDevice / TestDeviceAllows, or pycyxwiz_test_env); scripts may
   set it for the processes they start.
4. Only the switch names the variables that hide a GPU stack
   (CUDA_VISIBLE_DEVICES, AF_OPENCL_DEVICE_TYPE, ONEAPI_DEVICE_SELECTOR) or
   say the GPU lock is held, and the C++ switch, the Python switch and the
   ctest rules (cmake/CyxWizTestDeviceSwitchRules.cmake.in, which hide the
   same stacks for every test's processes, a shipped program's included)
   hide the same stacks the same way for each value. One other place names
   the first two: a server node, which hides the cards a job does not train
   on in the environment of that job's own program, and its tests.

What it cannot see: a test that selects a GPU backend itself. That is caught
at run time: with the switch at cpu the GPU stacks are hidden, so asking for
one fails instead of running on it.

    python check_test_device_switch.py [<repository root>]
"""
import ast
import os
import pathlib
import re
import sys

SWITCH_CPP = 'cyxwiz-engine/tests/support/test_device_switch.cpp'
SWITCH_PY = 'cyxwiz-backend/python/tests/pycyxwiz_test_env.py'
SWITCH_CTEST = 'cmake/CyxWizTestDeviceSwitchRules.cmake.in'
THIS_CHECK = 'scripts/checks/check_test_device_switch.py'
SCRATCH_MODULE = 'cmake/CyxWizTestScratchUserFolders.cmake'
SKIPPED_FOLDERS = ('build', 'external', 'vcpkg', 'python-embed', 'node_modules', '.git', '__pycache__')
SOURCE_FOLDERS = ['cyxwiz-engine', 'cyxwiz-backend', 'cyxwiz-server-node', 'tests', 'plugins', 'scripts',
                  'examples', 'redist']
CPP_SUFFIXES = {'.cpp', '.h', '.hpp', '.cc', '.cxx', '.inl'}
VARIABLE = 'CYXWIZ_TEST_ARRAYFIRE_BACKEND'
SWITCH_ONLY = ['CUDA_VISIBLE_DEVICES', 'AF_OPENCL_DEVICE_TYPE', 'ONEAPI_DEVICE_SELECTOR', 'CYXWIZ_TEST_GPU_LOCK_HELD']
# A server node sets these for a job's program, and its tests read them back.
NODE_JOB_VARIABLES = ('CUDA_VISIBLE_DEVICES', 'AF_OPENCL_DEVICE_TYPE')
NODE_JOB_FILES = ('cyxwiz-server-node/src/job_program.cpp', 'cyxwiz-server-node/tests/misbehaving_node_job.cpp',
                  'cyxwiz-server-node/tests/test_job_execution_service.cpp')
TEST_EXECUTABLE = re.compile(r'^(test|bench|benchmark|tool)_')
CPP_READ = re.compile(r'getenv\s*\(\s*"' + VARIABLE + '"')
# os.environ.get("X"), os.environ["X"] (not an assignment), os.getenv("X")
PY_READ = re.compile(r'(environ\.get\s*\(|environ\s*\[|getenv\s*\()\s*[\'"]' + VARIABLE + r'[\'"](?!\s*\]\s*=[^=])')
CPP_COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)
PY_COMMENT = re.compile(r'(?m)^\s*#[^\n]*')


def blank(match):
    """The matched text as spaces, line breaks kept (line numbers stay right)."""
    return re.sub(r'[^\n]', ' ', match.group(0))


def line_of(text, offset):
    return text.count('\n', 0, offset) + 1


def source_tree(base, root):
    """Prune dependencies, build outputs and archived test fixtures before traversal."""
    for parent, dirs, files in os.walk(base):
        folder = pathlib.Path(parent)
        dirs[:] = [name for name in dirs if not name.startswith(SKIPPED_FOLDERS)
                   and folder / name != root / 'internal' / 'repository-private']
        yield folder, files


def cmake_code(path):
    """CMake source without comments (a # inside a quoted argument is kept)."""
    lines = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        out, quoted = [], False
        for c in line:
            if c == '"':
                quoted = not quoted
            if c == '#' and not quoted:
                break
            out.append(c)
        lines.append(''.join(out))
    return '\n'.join(lines)


def cmake_list(code, name):
    match = re.search(r'set\(\s*' + name + r'\s+(.*?)\s+CACHE\b', code, re.S)
    return set(match.group(1).split()) if match else set()


def sources(root, suffixes):
    for folder in SOURCE_FOLDERS:
        base = root / folder
        if not base.is_dir():
            continue
        for folder_path, files in source_tree(base, root):
            for name in files:
                if not name.startswith(SKIPPED_FOLDERS) and pathlib.Path(name).suffix in suffixes:
                    yield folder_path / name


def cpp_hidden_stacks(text):
    """{switch value: sorted (variable, value) pairs} of test_device_switch.cpp."""
    stacks = {name: (variable, value) for name, variable, value in
              re.findall(r'constexpr HiddenStack (kHide\w+)\{"(\w+)", "([^"]*)"', text)}
    body = text[text.index('HiddenStacksFor('):]
    body = body[:body.index('\n}\n')]
    table = {'default': re.search(r'if \(request\.is_default\) return \{([^}]*)\};', body).group(1)}
    for case, names in re.findall(r'case DeviceType::(\w+):(?:\s*default:)?\s*return \{([^}]*)\};', body):
        table[case.lower()] = names
    return {key: tuple(sorted(stacks[n.strip()] for n in names.split(',') if n.strip()))
            for key, names in table.items()}


def python_hidden_stacks(text):
    """{switch value: sorted (variable, value) pairs} of pycyxwiz_test_env.py."""
    constants, table = {}, None
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id.startswith('HIDE_'):
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            elif node.targets[0].id == 'HIDDEN_STACKS':
                table = node.value
    return {ast.literal_eval(key): tuple(sorted(constants[element.id] for element in value.elts))
            for key, value in zip(table.keys, table.values)}


def ctest_hidden_stacks(text):
    """{switch value: sorted (variable, value) pairs} of the ctest rules template."""
    stacks = {name: (variable, value) for name, variable, value in
              re.findall(r'^set\(_cyxwiz_hide_(\w+) "(\w+)=set:([^"]*)"\)', text, re.M)}
    if not stacks:
        raise ValueError('no _cyxwiz_hide_* entries')
    return {key: tuple(sorted(stacks[n] for n in names.split()))
            for key, names in re.findall(r'^set\(_cyxwiz_hidden_(\w+)((?: \w+)*)\)', text, re.M)}


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2])
    problems = []
    scratch = cmake_code(root / SCRATCH_MODULE)
    test_tools = cmake_list(scratch, 'CYXWIZ_SCRATCH_TEST_TOOLS')
    shipped = cmake_list(scratch, 'CYXWIZ_SHIPPED_EXECUTABLES')
    if not test_tools or not shipped:
        problems.append(f'{SCRATCH_MODULE}: CYXWIZ_SCRATCH_TEST_TOOLS or CYXWIZ_SHIPPED_EXECUTABLES not found '
                        '(renamed? update this check)')

    # Rules 1 and 2
    for path in sorted(folder / 'CMakeLists.txt' for folder, files in source_tree(root, root)
                       if 'CMakeLists.txt' in files):
        code = cmake_code(path)
        rel = path.relative_to(root).as_posix()
        tests = re.findall(r'\badd_test\s*\(\s*NAME\s+\S+\s+COMMAND\s+([^\s)]+)', code)
        executables = re.findall(r'\badd_executable\s*\(\s*([\w.-]+)', code)
        test_executables = [e for e in executables if TEST_EXECUTABLE.match(e) or e in test_tools]
        if (tests or test_executables) and not re.search(r'\bcyxwiz_test_device_switch_for_tests\s*\(\s*\)', code):
            problems.append(f'{rel}: adds tests or test executables but does not call '
                            'cyxwiz_test_device_switch_for_tests(): they would ignore the test device switch')
        for command in tests:
            word = command.strip('"')
            if word.startswith('$') or TEST_EXECUTABLE.match(word) or word in test_tools or word in shipped:
                continue
            problems.append(f'{rel}: a test runs {word}, which is no test executable: it would run without the '
                            'test device switch (name it test_*, or list it in CYXWIZ_SCRATCH_TEST_TOOLS)')

    # Rules 3 and 4
    for path in sources(root, CPP_SUFFIXES | {'.py'}):
        rel = path.relative_to(root).as_posix()
        if rel in (SWITCH_CPP, SWITCH_PY, THIS_CHECK):
            continue
        text = path.read_text(encoding='utf-8', errors='replace')
        if VARIABLE not in text and not any(variable in text for variable in SWITCH_ONLY):
            continue
        cpp = path.suffix in CPP_SUFFIXES
        code = (CPP_COMMENT if cpp else PY_COMMENT).sub(blank, text)
        for match in (CPP_READ if cpp else PY_READ).finditer(code):
            asks = ('ProcessTestDevice or TestDeviceAllows (test_device_switch.h)' if cpp
                    else 'pycyxwiz_test_env (test_device_switch, import_pycyxwiz)')
            problems.append(f'{rel}:{line_of(code, match.start())}: reads {VARIABLE} itself; ask {asks}')
        for variable in SWITCH_ONLY:
            if rel in NODE_JOB_FILES and variable in NODE_JOB_VARIABLES:
                continue
            for match in re.finditer(r'\b' + variable + r'\b', code):
                problems.append(f'{rel}:{line_of(code, match.start())}: names {variable}, which only the test '
                                'device switch sets (it hides the GPU stacks the switch does not name)')

    # Rule 4: the two switches hide the same stacks
    try:
        cpp_stacks = python_stacks = ctest_stacks = None
        cpp_stacks = cpp_hidden_stacks((root / SWITCH_CPP).read_text(encoding='utf-8'))
        python_stacks = python_hidden_stacks((root / SWITCH_PY).read_text(encoding='utf-8'))
        ctest_stacks = ctest_hidden_stacks((root / SWITCH_CTEST).read_text(encoding='utf-8'))
    except (ValueError, KeyError, AttributeError, SyntaxError, TypeError) as error:
        problems.append(f'the hidden-stack tables of {SWITCH_CPP}, {SWITCH_PY} and {SWITCH_CTEST} could not be '
                        f'read ({error!r}): update this check with them')
    if cpp_stacks is not None and python_stacks is not None and ctest_stacks is not None:
        if cpp_stacks != python_stacks:
            problems.append(f'{SWITCH_CPP} and {SWITCH_PY} hide different GPU stacks: '
                            f'{cpp_stacks} != {python_stacks}')
        if cpp_stacks != ctest_stacks:
            problems.append(f'{SWITCH_CPP} and {SWITCH_CTEST} hide different GPU stacks: '
                            f'{cpp_stacks} != {ctest_stacks}')
        if set(cpp_stacks) != {'cpu', 'cuda', 'opencl', 'oneapi', 'default'}:
            problems.append(f'{SWITCH_CPP}: the hidden stacks name {sorted(cpp_stacks)}, not every switch value')

    if problems:
        print('Tests that would not obey the test device switch:')
        print('\n'.join(problems))
        return 1
    print('test device switch: every test folder obeys it, one reader per language, all hide the same stacks')
    return 0


if __name__ == '__main__':
    sys.exit(main())
