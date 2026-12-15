"""Bounded search for list folds into a byte-buffer result.

Like ``list_loops`` this supplies iteration *structure* only, in two walks:

* index walk: a reverse walk over a list with a searched decrement (found by
  behaviour probes). Reverse order lets a prepending combine rebuild forward
  order, so no list reversal primitive is assumed.
* cursor walk: a forward walk that keeps a byte offset in a register; a searched
  reader takes the item at the offset, a searched advancer moves the offset on,
  and a searched comparison of the offset with a searched list measure decides
  whether to go on (found by behaviour probes). No item is reached by counting
  from the start of the list.

Both walks add an optional item predicate, an optional element expression and
an accumulator update. Which source, reader, advancer, measure, comparison,
predicate, constants, expression and combining operation to use are searched
over the typed operation library and checked against the examples; no task
procedure is written here. At each complexity level cursor walks are tried
before index walks; this order is a fixed grammar prior, not a measured cost.

Constants are mined from the evidence, not supplied per task (cf. constant
extraction in programming-by-example):

* separator candidates: bytes present in expected outputs but in no entry name
  under the input paths;
* predicate candidates: first/last bytes of entry names that the expected
  output never contains.

They become immediate literals turned into one-byte buffers by any searched
value -> buffer operation. The candidate order is simplest first.
"""
from itertools import product

from vectorpro.machine import Instr


def _names(case, path):
    prefix = path + "/"
    names = set()
    for item in (*case.before, *case.before_directories):
        if item.startswith(prefix):
            names.add(item[len(prefix):].split("/")[0])
    return names


def mine_constants(lesson, limit=8):
    """Separator and predicate byte constants from training evidence (bounded)."""
    separators, predicates = {}, {}
    for case in lesson.training:
        if case.output is None:
            continue
        output = bytes.fromhex(case.output) if isinstance(case.output, str) else b""
        names = set()
        for value, kind in zip(case.inputs, lesson.input_types):
            if kind == "path":
                names |= _names(case, value)
        name_bytes = {b for n in names for b in n.encode("utf-8")} | {ord(".")}  # "." and ".." links
        for b in output:
            if b not in name_bytes and b < 128:
                separators[b] = separators.get(b, 0) + 1
        tokens = set(output.replace(b"\n", b"\0").split(b"\0"))
        for name in names | {".", ".."}:
            raw = name.encode("utf-8")
            if raw and raw not in tokens:  # an entry the expected output leaves out
                for b in (raw[0], raw[-1]):
                    if b < 128:
                        predicates[b] = predicates.get(b, 0) + 1
    order = lambda counts: [b for b, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))][:limit]
    return order(separators), order(predicates)


def list_fold_candidates(operations, input_types, max_steps, step_valid, separators, predicate_bytes,
                         cancelled=lambda: False, continue_valid=lambda op, order: False):
    signature = dict(operations)
    hosts = set(signature)
    index_walk = {"list.length", "list.get"} <= hosts
    if "buffer.new" not in hosts or max_steps < 6:
        return
    paths = [f"x{i}" for i, kind in enumerate(input_types) if kind == "path"]
    sources = [(op, x) for op, (args, result) in operations if args == ("path",) and result == "buffer" for x in paths]
    sources += [(None, f"x{i}") for i, kind in enumerate(input_types) if kind == "buffer"]
    numeric = [(op, args) for op, (args, result) in operations if result == "value" and args
               and all(t == "value" for t in args) and op not in ("list.length", "buffer.length")]
    joins = [op for op, (args, result) in operations if args == ("buffer", "buffer") and result == "buffer"]
    tests = [op for op, (args, result) in operations if args == ("buffer", "buffer") and result == "value"]
    makers = [op for op, (args, result) in operations if args == ("value",) and result == "buffer" and op != "buffer.new"]
    makers.append("buffer.new")  # also a value -> buffer operation; tried last

    def constant(byte):
        return [(maker, byte) for maker in makers]

    predicate_options = [None] + [(op, order, constant_, polarity)
                                  for byte in predicate_bytes for constant_ in constant(byte)
                                  for op in tests for order in ("item-first", "constant-first")
                                  for polarity in (False, True)]
    expression_options = [None] + [(op, order, constant_) for byte in separators for constant_ in constant(byte)
                                   for op in joins for order in ("item-first", "constant-first")]
    combine_options = [(op, order) for op in joins for order in ("element-first", "accumulator-first")]

    def complexity(p, e):
        return (p is not None) + (e is not None)

    pairs = sorted(product(predicate_options, expression_options), key=lambda pe: complexity(*pe))
    readers = [op for op, (args, result) in operations if args == ("buffer", "value") and result == "buffer"]
    advancers = [op for op, (args, result) in operations if args == ("buffer", "value") and result == "value"]
    measures = [op for op, (args, result) in operations if args == ("buffer",) and result == "value"]
    comparisons = [(op, order) for op, (args, result) in operations if args == ("value", "value") and result == "value"
                   for order in ("measure-first", "offset-first")]
    # Every comparison that passes the probe behaves the same on the probes, so
    # only the first is kept (observational equivalence), as for duplicates elsewhere.
    cursors = next(([c] for c in comparisons if continue_valid(*c)), []) if readers and advancers and measures else []
    for level in range(3):
        for source_op, source in sources:
            for reader, advancer, measure, (compare, order) in product(readers, advancers, measures, cursors):
                for predicate, expression in pairs:
                    if complexity(predicate, expression) != level:
                        continue
                    for combine in combine_options:
                        if cancelled():
                            return
                        walk = ("cursor", reader, advancer, measure, compare, order)
                        candidate = _program(len(input_types), source_op, source, walk, None, predicate, expression, combine)
                        if sum(i.op is not None for i in candidate[0]) <= max_steps:
                            yield candidate
            if not index_walk:
                continue
            for step, step_signature in numeric:
                for step_args in product(("index", "one"), repeat=len(step_signature)):
                    if "index" not in step_args or not step_valid(step, step_args):
                        continue
                    for predicate, expression in pairs:
                        if complexity(predicate, expression) != level:
                            continue
                        for combine in combine_options:
                            if cancelled():
                                return
                            candidate = _program(len(input_types), source_op, source, step, step_args, predicate, expression, combine)
                            if sum(i.op is not None for i in candidate[0]) <= max_steps:
                                yield candidate


def _program(n_inputs, source_op, source, step, step_args, predicate, expression, combine):
    """``step`` is a decrement for the index walk, or a ("cursor", ...) walk tuple."""
    cursor = isinstance(step, tuple)
    registers = {name: "zero" for name in (*(f"x{i}" for i in range(n_inputs)), "items", "index", "item", "acc",
                                           "element", "test", "kp", "ke", "zero", "offset", "size", "more")}
    registers["one"] = "one"
    setup = []
    if predicate is not None:
        maker, byte = predicate[2]
        registers["lp"] = byte
        setup.append(Instr(maker, ("lp",), "kp"))
    if expression is not None:
        maker, byte = expression[2]
        registers["le"] = byte
        setup.append(Instr(maker, ("le",), "ke"))
    if source_op is not None:
        setup.append(Instr(source_op, (source,), "items"))
    items = "items" if source_op is not None else source
    if cursor:
        _, reader, advancer, measure, compare, order = step
        more = Instr(compare, ("size", "offset") if order == "measure-first" else ("offset", "size"), "more")
        setup += [Instr("buffer.new", ("zero",), "acc"), Instr(measure, (items,), "size"), more,
                  Instr(test="more", then="body", otherwise="done")]
        body = [Instr(reader, (items, "offset"), "item", label="body"), Instr(advancer, (items, "offset"), "offset")]
        tail = [Instr(more.op, more.args, more.dest, label="latch"), Instr(test="more", then="body", otherwise="done"),
                Instr(label="done")]
    else:
        setup += [Instr("buffer.new", ("zero",), "acc"), Instr("list.length", (items,), "index"),
                  Instr(test="index", then="body", otherwise="done")]
        body = [Instr(step, step_args, "index", label="body"), Instr("list.get", (items, "index"), "item")]
        tail = [Instr(test="index", then="body", otherwise="done", label="latch"), Instr(label="done")]
    action = []
    if predicate is not None:
        op, order, _, polarity = predicate
        args = ("item", "kp") if order == "item-first" else ("kp", "item")
        body += [Instr(op, args, "test"),
                 Instr(test="test", then="action" if polarity else "latch", otherwise="latch" if polarity else "action")]
    element = "item"
    if expression is not None:
        op, order, _ = expression
        action.append(Instr(op, ("item", "ke") if order == "item-first" else ("ke", "item"), "element"))
        element = "element"
    op, order = combine
    action.append(Instr(op, (element, "acc") if order == "element-first" else ("acc", element), "acc"))
    action[0] = Instr(action[0].op, action[0].args, action[0].dest, label="action")
    instructions = tuple(setup + body + action + tail)
    used = {a for i in instructions for a in (*i.args, i.dest, i.test) if a}
    registers = {name: value for name, value in registers.items()
                 if name in used or name.startswith("x")}
    shape = ("list-cursor-fold" if cursor else "list-fold") + ("-selection" if predicate is not None else "")
    return instructions, registers, "acc", shape
