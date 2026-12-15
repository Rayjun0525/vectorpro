"""Learn ls's per-directory listing contracts from observed examples.

For each listing mode (default, -a, -A, each with newline or --zero output) the
expected bytes of every example are *observed* by running the installed GNU
`ls` with LC_ALL=C on the example directory materialised in a temporary folder.
No expected output is written by hand and no call order is supplied: the
learner searches the allowed operations (distractors included) and must pass
validation examples it did not train on. The base program already holds
arithmetic learned earlier (`results/initial_model`), from which the search
picks a decrement by behaviour probes.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from vectorpro.runtime import VectorRuntime

ROOT = Path(__file__).resolve().parents[2]
BASE_PROGRAM = ROOT / "results/initial_model/program.json"
# The library holds cursor access (list.at/list.next) and in-place text.append
# instead of index access (list.get) and copying text.concat, so every walk the
# learner can find reads each list byte once. The walk itself is still searched.
ALLOWED = ["directory.list", "directory.entries", "buffer.length", "list.length", "list.at", "list.next",
           "list.append", "text.append", "text.byte", "text.starts_with", "text.ends_with", "buffer.new", "file.read"]
MODES = {  # contract name -> GNU ls flags observed for the evidence
    "ls_default": [], "ls_all": ["-a"], "ls_almost_all": ["-A"],
    "ls_default_zero": ["--zero"], "ls_all_zero": ["-a", "--zero"], "ls_almost_all_zero": ["-A", "--zero"],
}
# Example directories: (folder, files, subdirectories). Names exercise hidden
# entries, bytes sorting before ".", spaces, UTF-8 and suffix/prefix confusers.
TRAINING = [("a", ["b.txt", ".h", "-x"], ["sub"]), ("b", ["z", "#y", "y."], [".config"])]
VALIDATION = [("c", [], []), ("d", ["새 파일", ".a.b", "a b", "Z"], ["e.d"]),
              ("f", [".only"], []), ("g", ["!", "..x", "x.."], [".d"])]


def observe(flags, folder, files, dirs):
    """Materialise one example and return the GNU ls output bytes for it."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / folder
        target.mkdir()
        for d in dirs:
            (target / d).mkdir()
        for f in files:
            (target / f).write_bytes(b"x")
        run = subprocess.run(["ls", *flags, folder], cwd=tmp, capture_output=True, check=True,
                             env=dict(os.environ, LC_ALL="C"))
        return run.stdout


def case(flags, folder, files, dirs):
    state = {f"{folder}/{f}": b"x".hex() for f in files} | {"outside.txt": b"keep".hex()}
    directories = [folder] + [f"{folder}/{d}" for d in dirs]
    return {"inputs": [folder], "before": state, "after": state, "output": observe(flags, folder, files, dirs).hex(),
            "before_directories": directories, "after_directories": directories}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="program file to create (.pt)")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite an existing program file")
    runtime = VectorRuntime.load(BASE_PROGRAM)
    log = {"base_program": str(BASE_PROGRAM.relative_to(ROOT)), "allowed_operations": ALLOWED,
           "ls_version": subprocess.run(["ls", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
           "contracts": {}}
    for name, flags in MODES.items():
        lesson = {"input_types": ["path"], "output_type": "buffer", "list_folds": True, "max_steps": 12,
                  "candidate_budget": 20000, "time_budget_seconds": 60, "execution_budget": 10_000_000,
                  "training": [case(flags, *c) for c in TRAINING],
                  "validation": [case(flags, *c) for c in VALIDATION]}
        draft = {"version": 1, "name": name, "description": f"list one directory like `ls {' '.join(flags)}`".replace("  ", " "),
                 "parameters": [{"name": "folder", "type": "path", "role": "folder"}],
                 "output": {"type": "buffer", "width": "W"}, "allowed_operations": ALLOWED}
        start = time.monotonic()
        result = runtime.teach_contract(draft, state_lesson=lesson)
        seconds = round(time.monotonic() - start, 2)
        if result["status"] != "registered":
            raise SystemExit(json.dumps({"contract": name, "seconds": seconds, "result": result}, ensure_ascii=False, indent=1)[:4000])
        cap = runtime.registry.get(name)
        log["contracts"][name] = {"flags": flags, "id": result["contract"]["id"], "seconds": seconds,
                                  "history": cap.history, "program": runtime.registry.explain(name).splitlines()}
        print(f"{name}: learned in {seconds}s, {cap.history[0]['candidates']} candidates, {cap.history[0]['control']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runtime.save(args.output)
    args.output.with_suffix(".learning.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
