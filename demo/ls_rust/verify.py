"""Differential test: GNU `ls` (LC_ALL=C, output to a pipe) vs Rust `myls`.

For every argument vector the test compares stdout bytes, stderr text and the
exit code. `myls` is run through a symlink named `ls` so that program names in
messages match. The fixture tree is new (none of it was a learning example).
The Python runtime is also run on the same listings to confirm both runtimes
execute the same learned tensors identically, and one tensor is tampered with
to show the executable follows the tensors. Results go to a new directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import struct
import subprocess
import tempfile
import time

from vectorpro.host import HostContext
from vectorpro.runtime import VectorRuntime

HERE = Path(__file__).resolve().parent
MYLS = HERE / "runtime/target/release/myls"
VPRUN = HERE / "runtime/target/release/vprun"
ENV = dict(os.environ, LC_ALL="C")

# Behaviour the front end deliberately does not reproduce (documented, reported
# separately, never counted as passes).
KNOWN_DIFFERENCES = {
    "help": ["--help"],
    "version": ["--version"],
    "unsupported_gnu_option": ["-l"],
    "ambiguous_with_unsupported": ["--a"],
    "unsupported_gnu_option_then_invalid": ["-a", "-q9"],
}


def build_tree(base: Path):
    def files(folder, names):
        for name in names:
            (folder / name).write_bytes(b"x")

    for d in ("d1", "d2", "empty", "hidden_only", "unicode", "spaces", "order", "many", "dotdir", "a b", "it's"):
        (base / d).mkdir()
    files(base / "d1", ["b", ".h", "-x"])
    files(base / "d2", ["z"])
    files(base / "hidden_only", [".a", ".b"])
    files(base / "unicode", ["새 파일.txt", "日本語", "émoji-😀", "Zeta", "alpha"])
    files(base / "spaces", ["a b", " lead", "trail ", "line\nbreak", "tab\tname", "colon:name"])
    files(base / "order", ["B", "a", "_x", "1", "~", "Ä", "z", "!", "#", "-", ",", "..x"])
    files(base / "many", [f"file{i:04d}" for i in range(1000)])
    files(base / "dotdir", [".git", ".gitignore", "README"])
    (base / "dotdir" / ".cache").mkdir()
    files(base / "a b", ["x"])
    files(base, ["f1", "f2", "-dash"])
    os.symlink("d1", base / "link_d")
    os.symlink("missing-target", base / "dangling")
    os.symlink("f1", base / "link_f")


ARGVS = [
    [], ["-a"], ["-A"], ["-1"], ["--zero"], ["-a", "--zero"], ["-A", "--zero"], ["-1a"], ["-aA"], ["-Aa"],
    ["--all"], ["--almost-all"], ["--all", "--almost-all"], ["--almost-all", "--all"], ["--zer"], ["--alm"],
    ["d1"], ["d1", "-a"], ["-A", "d1"], ["empty"], ["hidden_only"], ["-a", "hidden_only"], ["unicode"],
    ["spaces"], ["--zero", "spaces"], ["order"], ["-a", "order"], ["many"], ["dotdir"], ["-A", "dotdir"],
    ["d2", "f2", "missingx", "d1", "f1", "empty"], ["d1", "d2"], ["f1", "d2"], ["--zero", "d2", "f1"],
    ["d1", "missing"], ["f1"], ["./f1"], ["f1", "./f1", "dangling", "link_d"], ["link_d"], ["link_f"],
    ["a b", "it's"], ["--", "-dash"], ["--", "-dash", "d2"], ["-"], [""], ["/usr/bin"], ["-a", "/usr/bin", "d1"],
    ["no such"], ["it's missing"], ["tab\tx"], ["é"], ["a'b\"c"], ["it's $x"], ["\tstart"],
    ["--bogus"], ["-y"], ["--al"], ["--all=x"], ["-a", "-9"], ["-1Ay"], ["--zero=1"],
]


def run(command, cwd):
    # Both programs are invoked with argv[0] == "ls", as from a shell PATH lookup.
    executable, *rest = command
    argv0 = "ls" if Path(executable).name == "ls" else executable
    result = subprocess.run([argv0, *rest], executable=executable, cwd=cwd, capture_output=True, env=ENV)
    return {"exit": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def python_listing(program: Path, contract: str, directory: Path) -> bytes:
    runtime = VectorRuntime.load(program, host=HostContext(directory.parent))
    cid = next(c["id"] for c in runtime.contracts() if c["name"] == contract)
    return bytes.fromhex(runtime.call_contract(cid, {"folder": directory.name}, 32)["outputs"][0]["hex"])


def tampered(vpb: bytes, program: Path) -> bytes:
    """Replace the directory.list address vector inside ls_default's program with file.read's."""
    runtime = VectorRuntime.load(program)
    pack = lambda name: struct.pack(f"<{runtime.registry.key_dim}f", *runtime.registry.get(name).key.tolist())
    listing, read = pack("directory.list"), pack("file.read")
    start = vpb.index(b"ls_default")  # first program named ls_default in the capability table
    at = vpb.index(listing, start)
    return vpb[:at] + read + vpb[at + len(listing):]


def timed(command, cwd, repeats):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        subprocess.run(command, cwd=cwd, capture_output=True, env=ENV)
        samples.append((time.perf_counter() - start) * 1000)
    samples.sort()
    return {"median_ms": round(statistics.median(samples), 3), "p95_ms": round(samples[int(0.95 * (len(samples) - 1))], 3),
            "runs": repeats}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite existing results; choose a new --output")
    program, vpb_path = HERE / "ls.pt", HERE / "ls.vpb"
    report = {"platform": platform.platform(),
              "ls_version": subprocess.run(["ls", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
              "program_pt_sha256": hashlib.sha256(program.read_bytes()).hexdigest(),
              "program_vpb_sha256": hashlib.sha256(vpb_path.read_bytes()).hexdigest(),
              "myls_sha256": hashlib.sha256(MYLS.read_bytes()).hexdigest(),
              "sizes_bytes": {"myls": MYLS.stat().st_size, "ls.vpb": vpb_path.stat().st_size,
                              "ls.pt": program.stat().st_size, "system_ls": Path(shutil.which("ls")).stat().st_size},
              "identical": [], "different": [], "known_differences": {}}
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "tree"
        base.mkdir()
        build_tree(base)
        bindir = Path(tmp) / "bin"
        bindir.mkdir()
        os.symlink(MYLS, bindir / "ls")
        ours = str(bindir / "ls")
        gnu = shutil.which("ls")
        for argv in ARGVS:
            expected, actual = run([gnu, *argv], base), run([ours, *argv], base)
            entry = {"argv": argv, "exit": expected["exit"], "stdout_bytes": len(expected["stdout"])}
            if expected == actual:
                report["identical"].append(entry)
            else:
                report["different"].append({**entry, "gnu": {k: v.hex() if isinstance(v, bytes) else v for k, v in expected.items()},
                                            "myls": {k: v.hex() if isinstance(v, bytes) else v for k, v in actual.items()}})
        for label, argv in KNOWN_DIFFERENCES.items():
            expected, actual = run([gnu, *argv], base), run([ours, *argv], base)
            report["known_differences"][label] = {
                "argv": argv, "same": expected == actual,
                "gnu": {"exit": expected["exit"], "stdout_head": expected["stdout"][:160].decode(errors="replace"),
                        "stderr": expected["stderr"].decode(errors="replace")},
                "myls": {"exit": actual["exit"], "stdout_head": actual["stdout"][:160].decode(errors="replace"),
                         "stderr": actual["stderr"].decode(errors="replace")}}

        # The Python runtime executes the same learned contracts with identical results.
        modes = {"ls_default": [], "ls_all": ["-a"], "ls_almost_all": ["-A"], "ls_default_zero": ["--zero"],
                 "ls_all_zero": ["-a", "--zero"], "ls_almost_all_zero": ["-A", "--zero"]}
        cross = []
        for contract, flags in modes.items():
            for folder in ("d1", "order", "spaces", "unicode", "dotdir", "empty"):
                directory = base / folder
                expected = run([gnu, *flags, str(directory)], base)["stdout"]
                cross.append({"contract": contract, "folder": folder,
                              "python_eq_gnu": python_listing(program, contract, directory) == expected})
        report["python_runtime_cross_check"] = {"cases": len(cross), "passed": sum(c["python_eq_gnu"] for c in cross),
                                                "failures": [c for c in cross if not c["python_eq_gnu"]]}

        bad = Path(tmp) / "tampered.vpb"
        bad.write_bytes(tampered(vpb_path.read_bytes(), program))
        honest = run([str(VPRUN), str(vpb_path), str(base), "ls_default", "d1"], base)
        broken = run([str(VPRUN), str(bad), str(base), "ls_default", "d1"], base)
        report["tamper_check"] = {"description": "in ls_default, directory.list's address vector replaced by file.read's",
                                  "original_eq_gnu": honest["stdout"] == run([gnu, "d1"], base)["stdout"],
                                  "tampered_exit": broken["exit"], "tampered_stderr": broken["stderr"].decode(errors="replace").strip(),
                                  "passed": honest["stdout"] == run([gnu, "d1"], base)["stdout"] and broken["exit"] != 0}

        report["timing"] = {}
        for label, folder in (("1000_entries", "many"), ("usr_bin", "/usr/bin")):
            report["timing"][label] = {"gnu_ls": timed([gnu, folder], base, args.repeats),
                                       "myls": timed([ours, folder], base, args.repeats)}
    report["summary"] = {"argument_vectors": len(ARGVS), "identical": len(report["identical"]),
                         "different": len(report["different"])}
    report["passed"] = (not report["different"] and report["tamper_check"]["passed"]
                        and not report["python_runtime_cross_check"]["failures"])
    args.output.mkdir(parents=True)
    (args.output / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("passed", "summary", "sizes_bytes", "timing", "tamper_check",
                                             "python_runtime_cross_check")}, ensure_ascii=False, indent=1))
    for diff in report["different"]:
        print("DIFF", diff["argv"])
        for side in ("gnu", "myls"):
            d = diff[side]
            print("  ", side, d["exit"], bytes.fromhex(d["stdout"])[:200], bytes.fromhex(d["stderr"])[:300])


if __name__ == "__main__":
    main()
