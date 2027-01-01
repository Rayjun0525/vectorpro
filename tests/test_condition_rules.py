"""AND/OR/NOT guards: -1/0/1 storage, execution, inference from examples and file compatibility."""
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from vectorpro.host import ARITIES, HOST_TYPES, READ_ONLY, MemoryHostContext
from vectorpro.learning import LearningPlan, OutputWidth
from vectorpro.learning.conditions import find_rules
from vectorpro.learning.registry import Capability, program_provenance
from vectorpro.learning.stateful import StateExample, StateLesson, evaluate, learn_stateful
from vectorpro.machine import HALT, Instr, assemble, disassemble
from vectorpro.machine.program import VectorProgram
from vectorpro.runtime import VectorRuntime

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments/condition_rules"))
from run import TASKS, learn  # noqa: E402

RULE = ((("a", True), ("b", False)), (("c", True),))  # (a and not b) or c


def chooser(runtime, rules=RULE):
    """Returns 1 when the rule holds, else 0, through one branch-only step."""
    program = assemble((Instr(rules=rules, otherwise=HALT), Instr("path.exists", ("a",), "unused", label="x")), ("a", "b", "c"),
                       dict.fromkeys(("a", "b", "c", "unused"), "zero"), "a", runtime.registry.key_of)
    return program


def add(runtime, name, program, arity):
    provenance = program_provenance(program, "test", input_types=["value"] * arity, output_type="value")
    plan = LearningPlan(name, name, arity, OutputWidth.SAME)
    runtime.registry.add(Capability(plan, runtime.registry.build(plan, provenance), provenance))


def steps_taken(runtime, name, row):
    context = MemoryHostContext({})
    context.put(b"a")
    with context.activate():
        try:
            runtime.registry.get(name).run([row], 8)
        except KeyError:
            return True  # the guarded call was reached with an invalid handle
    return bool(context.events)


def test_rule_tensor_uses_minus_one_zero_one_and_matches_logic():
    runtime = VectorRuntime()
    runtime.provide_host_operations(ARITIES)
    program = chooser(runtime)
    assert program.rules[0].tolist() == [[1, -1, 0, 0], [0, 0, 1, 0]]
    assert not program.rules[1].any()
    add(runtime, "choose", program, 3)
    for row in product((0, 1, 2, 200), repeat=3):
        a, b, c = map(bool, row)
        assert steps_taken(runtime, "choose", row) == ((a and not b) or c), row
    assert "(r0 != 0 and r1 == 0) or (r2 != 0)" in "\n".join(disassemble(program, runtime.registry))


def test_rules_reject_other_values_shapes_and_double_conditions():
    runtime = VectorRuntime()
    runtime.provide_host_operations(ARITIES)
    data = chooser(runtime).to_data()
    for change in ("half", "two", "shape", "both"):
        bad = json.loads(json.dumps(data))
        if change == "half":
            bad["rules"][0][0][0] = .5
        elif change == "two":
            bad["rules"][0][0][0] = 2
        elif change == "shape":
            bad["rules"] = bad["rules"][:1]
        else:
            bad["cond"][0] = [1, 0, 0, 0, 0]
        with pytest.raises(ValueError):
            VectorProgram.from_data(bad)
    with pytest.raises(ValueError, match="distinct"):
        chooser(runtime, ((("a", True), ("a", False)),))


@pytest.mark.parametrize("suffix", [".pt", ".json"])
def test_only_files_with_rules_use_version_two(tmp_path, suffix):
    from vectorpro.tensor_codec import decode_tree
    path = tmp_path / ("p" + suffix)
    read = lambda: json.loads(path.read_text()) if suffix == ".json" else decode_tree(torch.load(path))
    runtime = VectorRuntime()
    runtime.provide_host_operations(ARITIES)
    runtime.save(path)
    assert read()["version"] == 1
    add(runtime, "choose", chooser(runtime), 3)
    runtime.save(path)
    assert read()["version"] == 2
    assert VectorRuntime.load(path).contracts() == runtime.contracts()
    if suffix == ".json":
        path.write_text(json.dumps(read() | {"version": 1}))
        with pytest.raises(ValueError, match="version"):
            VectorRuntime.load(path)


def test_programs_without_rules_keep_their_saved_form():
    runtime = VectorRuntime.load(Path(__file__).parents[1] / "results/agent_cost_final/program.pt")
    data = runtime.registry.get("make_copy").provenance["program"]
    assert "rules" not in data and VectorProgram.from_data(data).to_data().keys() == data.keys()


def test_find_rules_is_consistent_for_every_two_input_function():
    rows = list(product((0, 1), repeat=2))
    atoms = [(sum(row[i] << c for c, row in enumerate(rows)), 0) for i in range(2)]
    for table in range(1, 15):
        found = list(find_rules(atoms, table, 15 & ~table, 0))
        assert found, table
        for rule in found:
            holds = [any(all(bool(row[i]) == wanted for i, wanted in clause) for clause in rule) for row in rows]
            assert sum(h << c for c, h in enumerate(holds)) == table
    # XOR needs NOT and two rows; AND needs one row.
    assert [len(c) for c in next(find_rules(atoms, 0b0110, 0b1001, 0))] == [2, 2]
    assert next(find_rules(atoms, 0b1000, 0b0111, 0)) == (((0, True), (1, True)),)


def test_read_only_operations_change_no_state():
    assert READ_ONLY <= set(HOST_TYPES)
    assert not READ_ONLY & {"file.write", "file.remove", "file.move", "directory.create", "directory.remove",
                            "buffer.set", "process.run", "process.pipeline", "network.http"}


@pytest.mark.parametrize("task", ["move if source present and target absent", "copy if flag and target absent", "remove if exactly one flag"])
def test_conditions_learned_from_states_generalize(task):
    r = learn((task, 5, 60))
    assert r["learned"] and r["unseen_passed"] == r["unseen"], r


def test_contradicting_examples_teach_no_condition():
    runtime = VectorRuntime()
    runtime.provide_host_operations(("file.remove", "path.exists"))
    case = lambda name, gone: StateExample((name, 1), {name: b"x"}, {} if gone else {name: b"x"})
    lesson = StateLesson(("path", "value"), [case("a", True), case("b", False)], [case("c", True), case("d", False)],
                         max_steps=3, control_flow=True, time_budget_seconds=20)
    assert learn_stateful(runtime.registry, "no", lesson).capability is None


def test_learned_rule_runs_natively_after_reload_in_both_executors(tmp_path):
    binary = Path(__file__).parents[1] / "runtime/target/release/vectorpro-run"
    runtime = VectorRuntime()
    runtime.provide_host_operations(("file.move", "path.exists"))
    def case(a, b, source, target):
        before = {"keep": b"k"} | ({a: b"A" + a.encode()} if source else {}) | ({b: b"B"} if target else {})
        after = dict(before)
        if source and not target:
            after[b] = after.pop(a)
        return StateExample((a, b), before, after)
    table = list(product((False, True), repeat=2))
    lesson = StateLesson(("path", "path"), [case(f"a{i}", f"b{i}", *t) for i, t in enumerate(table)],
                         [case(f"c{i}", f"d{i}", *t) for i, t in enumerate(table)], max_steps=3, control_flow=True)
    outcome = runtime.teach("safe_move", state_lesson=lesson)
    assert outcome.status == "learned"
    history = runtime.registry.get("safe_move").history[-1]
    assert history["control"] == "rule" and history["condition"] == [["path.exists(x0)", "not path.exists(x1)"]]
    assert "AND/OR/NOT" in runtime.contract("safe_move")["description"]
    runtime.save(tmp_path / "p.pt")
    contract = VectorRuntime.load(tmp_path / "p.pt").contract("safe_move")["id"]
    for side in ("python", "rust"):
        if side == "rust" and not binary.exists():
            pytest.skip("build runtime/ with cargo first")
        command = [binary] if side == "rust" else [sys.executable, "-m", "vectorpro"]
        for source, target in table:
            root = tmp_path / f"{side}{source}{target}"
            root.mkdir()
            expected = case("from", "to", source, target)
            for name, content in expected.before.items():
                (root / name).write_bytes(content)
            request = tmp_path / "r.json"
            request.write_text(json.dumps({"action": "call_contract", "contract_id": contract, "arguments": {"x0": "from", "x1": "to"}, "width": 16}))
            subprocess.run([*command, "--program", tmp_path / "p.pt", "--host-root", root, "--request", request], check=True, capture_output=True)
            assert {p.name: p.read_bytes() for p in root.iterdir()} == expected.after
