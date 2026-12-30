"""Asks a model that the server node on this computer serves about every row of
examples/datasets/metric_blobs.csv, and counts how often it names the right class.

    python ask_model.py ["Small classifier"] [http://localhost:8082/v1/predict]

The name is the one that `cyxwiz-node models` shows. Standard library only.
"""
import csv
import json
import pathlib
import sys
import urllib.error
import urllib.request

model = sys.argv[1] if len(sys.argv) > 1 else "Small classifier"
address = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8082/v1/predict"

table = pathlib.Path(__file__).resolve().parents[1] / "datasets" / "metric_blobs.csv"
with open(table, newline="") as file:
    rows = [[float(value) for value in row] for row in list(csv.reader(file))[1:]]
inputs = [row[:-1] for row in rows]
classes = [int(row[-1]) for row in rows]

request = urllib.request.Request(address, json.dumps({"model": model, "input": inputs}).encode(),
                                 {"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(request) as reply:
        answer = json.load(reply)
except urllib.error.HTTPError as problem:
    sys.exit(json.load(problem)["error"]["message"])
except urllib.error.URLError as problem:
    sys.exit(f"No server node answers at {address}: {problem.reason}")

# One score for each class and row, all in one list
width = answer["shape"][1]
scores = [answer["output"][start:start + width] for start in range(0, len(answer["output"]), width)]
right = sum(row.index(max(row)) == wanted for row, wanted in zip(scores, classes))
print(f"{answer['model']}: {right} of {len(classes)} rows right, in {answer['latency_ms']:.1f} ms")
