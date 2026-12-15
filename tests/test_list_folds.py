from pathlib import Path

import pytest
import torch

from vectorpro.host import HostContext, MemoryHostContext
from vectorpro.machine import Instr, VectorProgram, assemble, disassemble
from vectorpro.runtime import VectorRuntime

SOURCE = Path(__file__).resolve().parents[1] / "results/initial_model/program.json"
ALLOWED = ["directory.list", "directory.entries", "list.length", "list.get", "list.append",
           "text.concat", "text.byte", "text.starts_with", "text.ends_with", "buffer.new", "file.read"]


def call(host, name, *values):
    args = tuple(host.put(v) if isinstance(v, bytes) else v for v in values)
    return host.invoke(name, args, 16)


def test_new_text_and_entries_operations_match_on_both_hosts(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "-x").write_bytes(b"")
    (tmp_path / "d" / ".h").write_bytes(b"")
    memory = MemoryHostContext({"d/-x": b"", "d/.h": b""})
    for host in (HostContext(tmp_path), memory):
        assert bytes(host.buffers[call(host, "text.byte", 10)]) == b"\n"
        assert call(host, "text.starts_with", ".hidden".encode(), b".") == 1
        assert call(host, "text.starts_with", "a.".encode(), b".") == 0
        # Byte order puts "-x" (0x2d) before the "." and ".." links.
        assert bytes(host.buffers[call(host, "directory.entries", b"d")]) == b"-x\0.\0..\0.h\0"
    with pytest.raises(ValueError):
        call(memory, "text.byte", 200)  # one ASCII byte only: always valid UTF-8


def test_immediate_literals_round_trip_and_leave_old_programs_unchanged():
    keys = {"sub": torch.ones(4)}
    program = assemble([Instr("sub", ("x0", "ten"), "out")], ["x0"], {"x0": "zero", "ten": 10, "out": "zero"},
                       "out", keys.__getitem__)
    data = program.to_data()
    assert VectorProgram.from_data(data).literals.tolist() == program.literals.tolist()
    plain = assemble([Instr("sub", ("x0", "one"), "out")], ["x0"], {"x0": "zero", "one": "one", "out": "zero"},
                     "out", keys.__getitem__)
    assert "literals" not in plain.to_data()  # same data, and so the same contract IDs, as before


def listing(folder, names, dirs=(), separator=b"\n", hide=True):
    shown = sorted(n for n in [*names, *dirs] if not (hide and n.startswith(".")))
    state = {f"{folder}/{n}": b"x".hex() for n in names} | {"keep": b"keep".hex()}
    directories = [folder] + [f"{folder}/{d}" for d in dirs]
    return {"inputs": [folder], "before": state, "after": state,
            "output": b"".join(n.encode() + separator for n in shown).hex(),
            "before_directories": directories, "after_directories": directories}


def lesson(**overrides):
    data = {"input_types": ["path"], "output_type": "buffer", "list_folds": True, "max_steps": 12,
            "candidate_budget": 20000, "time_budget_seconds": 60, "execution_budget": 100000,
            "training": [listing("a", ["b.txt", ".h", "-x"], ["sub"]), listing("b", ["z", "#y", "y."], [".c"])],
            "validation": [listing("c", []), listing("d", ["새 파일", ".a.b", "a b"], ["e.d"])]}
    return data | overrides


def draft(name):
    return {"version": 1, "name": name, "description": name,
            "parameters": [{"name": "folder", "type": "path", "role": "folder"}],
            "output": {"type": "buffer", "width": "W"}, "allowed_operations": ALLOWED}


def test_learn_hidden_filter_and_separator_then_run_natively_after_reload(tmp_path):
    runtime = VectorRuntime.load(SOURCE, host=HostContext(tmp_path))
    result = runtime.teach_contract(draft("visible_lines"), state_lesson=lesson())
    assert result["status"] == "registered", result
    assert runtime.registry.get("visible_lines").provenance["control"] == "list-fold-selection"
    assert not list(tmp_path.iterdir()) and not runtime.host.events  # learning never touched the native root
    program = tmp_path / "program.pt"
    runtime.save(program)
    native = tmp_path / "native"
    native.mkdir()
    names = [".git", "Makefile", "-flag", "한글", "a b", "z"] + [f"n{i:03d}" for i in range(40)]
    for name in names:
        (native / name).write_bytes(b"")
    loaded = VectorRuntime.load(program, host=HostContext(tmp_path))
    output = loaded.call_contract(result["contract"]["id"], {"folder": "native"}, 32)["outputs"][0]["hex"]
    assert bytes.fromhex(output) == b"".join(n.encode() + b"\n" for n in sorted(n for n in names if n[0] != "."))


def test_unsatisfiable_fold_is_not_registered(tmp_path):
    runtime = VectorRuntime.load(SOURCE, host=HostContext(tmp_path))
    before = [c["id"] for c in runtime.contracts()]
    bad = lesson(training=[listing("a", ["b", "c"]), {**listing("b", ["x"]), "output": b"no".hex()}],
                 candidate_budget=500)
    result = runtime.teach_contract(draft("impossible"), state_lesson=bad)
    assert result["status"] != "registered" and [c["id"] for c in runtime.contracts()] == before
