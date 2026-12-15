"""Export a saved vector program (.pt/.json) to the flat VPB binary read by the Rust runtime.

VPB holds exactly what execution needs (capability address vectors, program
tensors, learned unit tables, host-operation names) and the contract table. It
adds no logic: the Rust runtime executes this data with the same rules as
``vectorpro.machine.kernel`` and ``vectorpro.schemas``.

Layout (little-endian), version 2:
  b"VPB1", u32 version=2, u32 key_dim, u32 n_caps
  per capability: u8 kind (0 host, 1 program, 2 unit), str name, f32[key_dim] key,
    host:    str operation
    program: u32 S, u32 R, u32 A, u32 headroom, u32 budget (0 = default),
             f32 keys[S*key_dim], reads[S*3*R], writes[S*(R+1)], cond[S*(R+1)],
             next_true[S*(S+1)], next_false[S*(S+1)], inputs[A*R],
             init[R*4], output[R], calls[S],
             u32 L (immediate literal bits, 0 = none), f32 literals[R*L]
    unit:    u8 schema (0 map, 1 scan), u32 arity, u32 n_inputs, u32 n_state, u32 n_outputs,
             u8 initial_state[n_state], u8 direction (0 lsb_first, 1 msb_first), u8 emit_final_state,
             u8 table[2^(n_inputs+n_state) * (n_outputs+n_state)]
  u32 n_contracts; per contract: str id, str name, u32 capability index,
    u8 n_params, u8 param_type[n] (0 value, 1 path, 2 buffer), u8 output_type
  str = u16 byte length + UTF-8 bytes
"""
import argparse
import hashlib
from pathlib import Path
import struct

from vectorpro.runtime import VectorRuntime

TYPES = {"value": 0, "path": 1, "buffer": 2}


def text(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<H", len(raw)) + raw


def floats(tensor) -> bytes:
    values = tensor.reshape(-1).tolist()
    return struct.pack(f"<{len(values)}f", *values)


def export(runtime: VectorRuntime) -> bytes:
    caps = list(runtime.registry)
    index = {cap.name: i for i, cap in enumerate(caps)}
    out = bytearray(b"VPB1" + struct.pack("<III", 2, runtime.registry.key_dim, len(caps)))
    for cap in caps:
        kind = cap.provenance.get("kind")
        if kind not in ("host", "program", "unit"):
            raise ValueError(f"capability {cap.name!r} of kind {kind!r} is not exportable yet")
        out += struct.pack("<B", ("host", "program", "unit").index(kind)) + text(cap.name) + floats(cap.key)
        if kind == "host":
            out += text(cap.provenance["operation"])
            continue
        if kind == "unit":
            spec, (n_in, n_state, n_out) = cap.provenance["schema"], cap.provenance["signature"]
            table = cap.provenance["table"]
            if len(table) != 1 << (n_in + n_state) or any(len(row) != n_out + n_state for row in table):
                raise ValueError(f"unit {cap.name!r} has an inconsistent table")
            scan = spec["kind"] == "scan"
            initial = spec.get("initial_state", []) if scan else []
            out += struct.pack("<BIIII", int(scan), spec["arity"], n_in, n_state, n_out)
            out += bytes(initial) + struct.pack("<BB", int(scan and spec["direction"] == "msb_first"),
                                                int(scan and spec["emit_final_state"]))
            out += bytes(int(bit) for row in table for bit in row)
            continue
        program = cap.executable.program
        s, r, a = program.n_steps, program.n_registers, program.arity
        budget = cap.provenance.get("execution_budget") or 0
        out += struct.pack("<IIIII", s, r, a, program.extra_bits, budget)
        for name in ("keys", "reads", "writes", "cond", "next_true", "next_false", "inputs", "init", "output", "calls"):
            out += floats(getattr(program, name))
        literals = program.literals
        out += struct.pack("<I", 0 if literals is None else literals.shape[1])
        if literals is not None:
            out += floats(literals)
    contracts = runtime.contracts()
    out += struct.pack("<I", len(contracts))
    for contract in contracts:
        params = [TYPES[p["type"]] for p in contract["parameters"]]
        out += text(contract["id"]) + text(contract["name"]) + struct.pack("<I", index[contract["name"]])
        out += struct.pack(f"<B{len(params)}BB", len(params), *params, TYPES[contract["output"]["type"]])
    return bytes(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = export(VectorRuntime.load(args.program))
    args.output.write_bytes(data)
    print(f"{args.output}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
