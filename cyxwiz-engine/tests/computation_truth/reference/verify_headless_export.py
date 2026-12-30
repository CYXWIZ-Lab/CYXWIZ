"""Run the Engine's source-only export path without initializing ArrayFire.

Pass --runtime <build>/bin/Release and any required --dll-dir arguments.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--dll-dir", type=Path, action="append", default=[])
    args = parser.parse_args()
    binary = args.runtime.resolve() / ("cyxwiz-engine.exe" if os.name == "nt" else "cyxwiz-engine")
    root = Path(__file__).resolve().parents[4]
    graph = root / "examples/cyxgraph/mnist_mlp.cyxgraph"
    dirs = [str(p.resolve()) for p in (args.runtime, *args.dll_dir)]
    env = dict(os.environ, AF_TRACE="unified", PATH=os.pathsep.join([*dirs, os.environ["PATH"]]))
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        output = work / "model.py"

        def export(framework, path, expected):
            output.write_bytes(b"# preserve on failure")
            result = subprocess.run([str(binary), "--export-code", framework, str(path), str(output)],
                                    env=env, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    timeout=90, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            log = result.stdout.decode(errors="replace")
            assert result.returncode == expected, log[-1500:]
            assert "[unified]" not in log and "Backend initialization:" not in log, log[-1500:]
            script = output.read_bytes()
            if expected:
                assert script == b"# preserve on failure"
            else:
                assert len(script) > 100
                compile(script, str(output), "exec")
            print(framework, path.name, result.returncode, len(script), "bytes")

        for target in ("pytorch", "tensorflow", "keras", "pycyxwiz"):
            export(target, graph, 0)
        export("tensorflow", root / "examples/cyxgraph/text/test_05_sentiment_transformer_mini.cyxgraph", 1)
        export("unknown", graph, 2)
        export("pycyxwiz", work / "missing.cyxgraph", 2)
    print("PASS")


if __name__ == "__main__":
    main()
