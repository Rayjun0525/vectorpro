"""OS-independent byte/handle interface; native I/O lives at this boundary.

These primitives are provided execution machinery, not learned capabilities.
Contexts are transient and are never persisted in vector program files.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
import json

import torch

from vectorpro.bits import BitCodec
from vectorpro.execution import BitExecutable

_CURRENT: ContextVar[HostContext | None] = ContextVar("vectorpro_host", default=None)
ARITIES = {"buffer.new": 1, "buffer.length": 1, "buffer.get": 2,
           "buffer.set": 3, "file.read": 1, "file.write": 2}
BASE_OPERATIONS = tuple(ARITIES)
ARITIES.update({"path.exists": 1, "file.remove": 1, "file.move": 2,
                "directory.create": 1, "directory.remove": 1, "directory.list": 1})
HOST_TYPES = {"buffer.new": (("value",), "buffer"),
              "buffer.length": (("buffer",), "value"),
              "buffer.get": (("buffer", "value"), "value"),
              "buffer.set": (("buffer", "value", "value"), "value"),
              "file.read": (("path",), "buffer"),
              "file.write": (("path", "buffer"), "value"),
              "path.exists": (("path",), "value"),
              "file.remove": (("path",), "value"),
              "file.move": (("path", "path"), "value"),
              "directory.create": (("path",), "value"),
              "directory.remove": (("path",), "value"),
              "directory.list": (("path",), "buffer")}
HOST_TYPES.update({"list.length": (("buffer",), "value"),
                   "process.run": (("buffer", "buffer"), "buffer"),
                   "process.pipeline": (("buffer", "buffer"), "buffer"),
                   "network.http": (("buffer",), "buffer"),
                   "network.body": (("buffer",), "buffer"),
                   "network.require_body": (("buffer",), "buffer"),
                   "network.status": (("buffer",), "value"),
                   "network.ok": (("buffer",), "value"),
                   "system.info": (("buffer",), "buffer"),
                   "process.stdout": (("buffer",), "buffer"),
                   "process.stderr": (("buffer",), "buffer"),
                   "process.code": (("buffer",), "value"),
                   "record.pack": (("buffer", "value"), "buffer"),
                   "record.buffer": (("buffer",), "buffer"),
                   "record.value": (("buffer",), "value"),
                   "text.ends_with": (("buffer", "buffer"), "value"),
                   "text.starts_with": (("buffer", "buffer"), "value"),
                   "text.byte": (("value",), "buffer"),
                   "directory.entries": (("path",), "buffer"),
                   "list.get": (("buffer", "value"), "buffer"),
                   "list.at": (("buffer", "value"), "buffer"),
                   "list.next": (("buffer", "value"), "value"),
                   "text.append": (("buffer", "buffer"), "buffer"),
                   "list.append": (("buffer", "buffer"), "buffer"),
                   "path.join": (("path", "buffer"), "path"),
                   "text.concat": (("buffer", "buffer"), "buffer"),
                   "json.get": (("buffer", "buffer"), "buffer"),
                   "json.text": (("buffer",), "buffer")})
ARITIES.update({name: len(signature[0]) for name, signature in HOST_TYPES.items()})


@dataclass
class HostContext:
    root: Path
    max_buffer_bytes: int = 16 * 1024 * 1024
    buffers: dict[int, bytearray] = field(default_factory=dict, init=False)
    events: list[dict] = field(default_factory=list, init=False)
    _next_handle: int = field(default=1, init=False)

    def __post_init__(self):
        self.root = Path(self.root).resolve()
        if self.max_buffer_bytes <= 0:
            raise ValueError("max_buffer_bytes must be positive")

    def put(self, data: bytes | bytearray) -> int:
        if len(data) > self.max_buffer_bytes:
            raise ValueError("buffer exceeds configured byte limit")
        handle = self._next_handle
        self._next_handle += 1
        self.buffers[handle] = bytearray(data)
        return handle

    def _path(self, handle: int) -> Path:
        try:
            relative = Path(MemoryHostContext.normalize(bytes(self.buffers[handle]).decode("utf-8")))
        except ValueError as error:
            raise ValueError("file path escapes the host root or is not a portable relative path") from error
        if relative.is_absolute():
            raise ValueError("file paths must be relative to the host root")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("file path escapes the host root")
        return path

    def invoke(self, operation: str, args: tuple[int, ...], width: int) -> int:
        if (operation in HOST_TYPES and HOST_TYPES[operation][1] in ("buffer", "path")
                and self._next_handle >= 1 << width):
            raise ValueError("register width cannot represent another buffer handle")
        if operation == "buffer.new":
            if args[0] > self.max_buffer_bytes:
                raise ValueError("buffer exceeds configured byte limit")
            result = self.put(bytearray(args[0]))
        elif operation == "buffer.length":
            result = len(self.buffers[args[0]])
        elif operation == "buffer.get":
            result = self.buffers[args[0]][args[1]]
        elif operation == "buffer.set":
            self.buffers[args[0]][args[1]] = args[2]
            result = args[2]
        elif operation == "file.read":
            path = self._path(args[0])
            data = self._read_file(path)
            result = self.put(data)
        elif operation == "file.write":
            path = self._path(args[0])
            data = self.buffers[args[1]]
            if len(data) >= 1 << width:
                raise ValueError("register width cannot represent the write count")
            result = self._write_file(path, data)
        elif operation == "path.exists":
            result = int(self._exists(self._path(args[0])))
        elif operation == "file.remove":
            result = self._remove_file(self._path(args[0]))
        elif operation == "file.move":
            result = self._move_file(self._path(args[0]), self._path(args[1]))
        elif operation == "directory.create":
            result = self._create_directory(self._path(args[0]))
        elif operation == "directory.remove":
            result = self._remove_directory(self._path(args[0]))
        elif operation == "directory.list":
            data = self._list_directory(self._path(args[0]))
            result = self.put(data)
        elif operation == "directory.entries":
            # The POSIX readdir view: the "." and ".." links are entries too.
            # Same byte order as directory.list; no hiding or formatting.
            listing = self._list_directory(self._path(args[0]))
            names = sorted([b".", b".."] + (listing[:-1].split(b"\0") if listing else []))
            data = b"".join(name + b"\0" for name in names)
            if len(data) > self.max_buffer_bytes:
                raise ValueError("directory listing exceeds configured byte limit")
            result = self.put(data)
        elif operation == "text.byte":
            if not 0 <= args[0] < 128:
                raise ValueError("text.byte makes one ASCII byte (0..127), a valid UTF-8 text")
            result = self.put(bytes([args[0]]))
        elif operation in ("list.at", "list.next"):
            # Cursor access: args[1] is the byte offset where an item starts.
            # Cost is the item's length, not its position in the list.
            data, offset = self.buffers[args[0]], args[1]
            if data and data[-1] != 0:
                raise ValueError("lists require NUL-terminated items")
            if offset >= len(data) or (offset and data[offset - 1] != 0):
                raise ValueError("list offset is not the start of an item")
            end = data.index(0, offset)
            result = self.put(data[offset:end]) if operation == "list.at" else end + 1
        elif operation in ("list.length", "list.get", "list.append"):
            data = bytes(self.buffers[args[0]])
            if data and not data.endswith(b"\0"):
                raise ValueError("lists require NUL-terminated items")
            items = data[:-1].split(b"\0") if data else []
            if operation == "list.length":
                result = len(items)
            elif operation == "list.get":
                result = self.put(items[args[1]])
            else:
                value = bytes(self.buffers[args[1]])
                if b"\0" in value:
                    raise ValueError("list items cannot contain NUL")
                result = self.put(data + value + b"\0")
        elif operation == "path.join":
            parent = MemoryHostContext.normalize(bytes(self.buffers[args[0]]).decode("utf-8"))
            child = MemoryHostContext.normalize(bytes(self.buffers[args[1]]).decode("utf-8"))
            result = self.put(MemoryHostContext.normalize(parent + "/" + child).encode("utf-8"))
        elif operation in ("process.run", "process.pipeline"):
            method = self._run_process if operation == "process.run" else self._run_pipeline
            result = self.put(method(bytes(self.buffers[args[0]]), bytes(self.buffers[args[1]])))
        elif operation == "network.http":
            result = self.put(self._http(bytes(self.buffers[args[0]])))
        elif operation in ("network.body", "network.require_body", "network.status", "network.ok"):
            from vectorpro.network_host import decode
            response = decode(bytes(self.buffers[args[0]]))
            success = 200 <= response["status"] < 300
            if operation == "network.require_body" and not success:
                raise OSError(f"HTTP status {response['status']}")
            result = response["status"] if operation == "network.status" else int(success) if operation == "network.ok" else self.put(bytes.fromhex(response["body"]))
        elif operation == "system.info":
            result = self.put(self._system_info(bytes(self.buffers[args[0]])))
        elif operation in ("process.stdout", "process.stderr", "process.code"):
            from vectorpro.process_host import decode
            value = decode(bytes(self.buffers[args[0]]))
            field = operation.split(".")[1]
            # Negative POSIX signal exits are represented as 128 + signal.
            result = (value["code"] if value["code"] >= 0 else 128 - value["code"]) if field == "code" else self.put(bytes.fromhex(value[field]))
        elif operation in ("record.pack", "record.buffer", "record.value"):
            if operation == "record.pack":
                if not 0 <= args[1] < 1 << 64:
                    raise ValueError("record value must fit uint64")
                data = bytes(self.buffers[args[0]])
                result = self.put(b"VPR1" + len(data).to_bytes(8, "little") + args[1].to_bytes(8, "little") + data)
            else:
                data = bytes(self.buffers[args[0]])
                if len(data) < 20 or data[:4] != b"VPR1" or int.from_bytes(data[4:12], "little") != len(data) - 20:
                    raise ValueError("invalid record encoding")
                value = int.from_bytes(data[12:20], "little")
                if operation == "record.value" and value >= 1 << width:
                    raise ValueError("record value does not fit register width")
                result = self.put(data[20:]) if operation == "record.buffer" else value
        elif operation == "text.concat":
            left, right = (bytes(self.buffers[h]).decode("utf-8") for h in args)
            result = self.put((left + right).encode("utf-8"))
        elif operation == "text.append":
            # Extends the first text in place and returns the same handle, so a
            # growing result is never copied. Both sides must be UTF-8 text.
            if args[0] == args[1]:
                raise ValueError("text.append needs two different buffers")
            for h in args:
                bytes(self.buffers[h]).decode("utf-8")
            if len(self.buffers[args[0]]) + len(self.buffers[args[1]]) > self.max_buffer_bytes:
                raise ValueError("buffer exceeds configured byte limit")
            self.buffers[args[0]].extend(self.buffers[args[1]])
            result = args[0]
        elif operation in ("text.ends_with", "text.starts_with"):
            text, part = (bytes(self.buffers[h]).decode("utf-8") for h in args)
            result = int(text.endswith(part) if operation == "text.ends_with" else text.startswith(part))
        elif operation in ("json.get", "json.text"):
            def reject_constant(value):
                raise ValueError("JSON must be finite")
            def distinct(pairs):
                value = {}
                for key, item in pairs:
                    if key in value:
                        raise ValueError("duplicate JSON fields")
                    value[key] = item
                return value
            value = json.loads(bytes(self.buffers[args[0]]).decode("utf-8"),
                               parse_constant=reject_constant, object_pairs_hook=distinct)
            if operation == "json.get":
                key = bytes(self.buffers[args[1]]).decode("utf-8")
                if isinstance(value, dict):
                    value = value[key]
                elif isinstance(value, list) and key.isascii() and key.isdecimal():
                    value = value[int(key)]
                else:
                    raise ValueError("JSON get requires an object field or nonnegative list index")
                result = self.put(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8"))
            else:
                if not isinstance(value, str):
                    raise ValueError("JSON text requires a string")
                result = self.put(value.encode("utf-8"))
        else:
            raise ValueError(f"unknown host operation {operation!r}")
        if not 0 <= result < 1 << width:
            raise ValueError("register width cannot represent the host result")
        self.events.append({"operation": operation, "arguments": list(args), "result": result})
        return result

    def _read_file(self, path: Path) -> bytes:
        with path.open("rb") as stream:
            return stream.read(self.max_buffer_bytes + 1)

    def _run_process(self, request, stdin):
        from vectorpro.process_host import run
        return run(self, request, stdin)

    def _run_pipeline(self, request, stdin):
        from vectorpro.process_host import pipeline
        return pipeline(self, request, stdin)

    def _http(self, request):
        from vectorpro.network_host import run
        return run(self, request)

    def _system_info(self, query):
        from vectorpro.system_host import run
        return run(self, query)

    def _write_file(self, path: Path, data: bytearray) -> int:
        return path.write_bytes(data)

    def _exists(self, path: Path) -> bool:
        return path.exists()

    def _remove_file(self, path: Path) -> int:
        if path.is_dir():
            raise IsADirectoryError(str(path))
        path.unlink()
        return 1

    def _move_file(self, source: Path, destination: Path) -> int:
        if source.is_dir() or destination.is_dir():
            raise IsADirectoryError(str(source))
        source.replace(destination)
        return 1

    def _create_directory(self, path: Path) -> int:
        path.mkdir()
        return 1

    def _remove_directory(self, path: Path) -> int:
        path.rmdir()
        return 1

    def _list_directory(self, path: Path) -> bytes:
        # Deterministic portable names; no shell, metadata formatting or task recipe.
        result = bytearray()
        for name in sorted(p.name for p in path.iterdir()):
            result.extend(name.encode("utf-8") + b"\0")
            if len(result) > self.max_buffer_bytes:
                raise ValueError("directory listing exceeds configured byte limit")
        return bytes(result)

    @contextmanager
    def activate(self):
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)


class MemoryHostContext(HostContext):
    """Fresh isolated state; process calls replay exact recorded evidence only."""
    def _run_process(self, request, stdin):
        from vectorpro.process_host import specification, encode
        specification(request, None)
        return self._recorded_process("process.run", request, stdin, encode)

    def _run_pipeline(self, request, stdin):
        from vectorpro.process_host import pipeline_specification, encode
        pipeline_specification(request, None)
        return self._recorded_process("process.pipeline", request, stdin, encode)

    def _recorded_process(self, operation, request, stdin, encode):
        index = getattr(self, "process_index", 0)
        fixtures = getattr(self, "processes", ())
        if index >= len(fixtures):
            raise ValueError("process execution requires recorded evidence in memory")
        fixture = fixtures[index]
        if fixture.get("operation", "process.run") != operation or bytes.fromhex(fixture["request"]) != request or bytes.fromhex(fixture["stdin"]) != stdin:
            raise ValueError("process call does not match recorded evidence")
        self.process_index = index + 1
        self._apply_observed_state(fixture)
        return encode(bytes.fromhex(fixture["stdout"]), bytes.fromhex(fixture["stderr"]), fixture["code"])

    def _apply_observed_state(self, fixture):
        if "after" in fixture:
            before = {self.normalize(p): bytes.fromhex(data) for p, data in fixture["before"].items()}
            if self.files != before or self.directories != self.directory_state(before, fixture["before_directories"]):
                raise ValueError("process filesystem does not match recorded before state")
            files = {self.normalize(p): bytes.fromhex(data) for p, data in fixture["after"].items()}
            directories = self.directory_state(files, fixture["after_directories"])
            self.files, self.directories = files, directories

    def _observe(self, operation, request):
        index = getattr(self, "observation_index", 0)
        fixtures = getattr(self, "observations", ())
        if index >= len(fixtures):
            raise ValueError("external operation requires recorded observation")
        fixture = fixtures[index]
        if fixture["operation"] != operation or bytes.fromhex(fixture["request"]) != request:
            raise ValueError("external operation does not match observation")
        self.observation_index = index + 1
        self._apply_observed_state(fixture)
        return bytes.fromhex(fixture["response"])

    def _http(self, request):
        from vectorpro.network_host import specification, decode
        specification(request)
        response = self._observe("network.http", request)
        decode(response)
        return response

    def _system_info(self, query):
        from vectorpro.system_host import validate
        validate(query)
        return self._observe("system.info", query)

    def __init__(self, files: dict[str, bytes], max_buffer_bytes: int = 16 * 1024 * 1024,
                 directories=None):
        super().__init__(Path("/"), max_buffer_bytes)
        self.files = {self.normalize(name): bytes(data) for name, data in files.items()}
        self.directories = self.directory_state(self.files, directories)

    @classmethod
    def directory_state(cls, files, directories=None):
        if directories is not None and (not isinstance(directories, (list, tuple, set))
                or any(not isinstance(p, str) for p in directories)):
            raise ValueError("directory snapshots must be collections of paths")
        result = {cls.normalize(p) for p in (directories or ())}
        for name in [*files, *result]:
            result.update(str(p) for p in PurePosixPath(name).parents if str(p) != ".")
        if set(files) & result:
            raise ValueError("a snapshot path cannot be both file and directory")
        return result

    @staticmethod
    def normalize(name: str) -> str:
        path = PurePosixPath(name)
        if not name or "\0" in name or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
            raise ValueError("virtual paths must be portable relative paths")
        if str(path) == ".":
            raise ValueError("virtual path must name a file")
        return str(path)

    def _path(self, handle: int) -> str:
        return self.normalize(bytes(self.buffers[handle]).decode("utf-8"))

    def _read_file(self, path: str) -> bytes:
        if path in self.directories:
            raise IsADirectoryError(path)
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    def _write_file(self, path: str, data: bytearray) -> int:
        self._require_parent(path)
        if path in self.directories:
            raise IsADirectoryError(path)
        self.files[path] = bytes(data)
        return len(data)

    def _require_parent(self, path):
        parent = str(PurePosixPath(path).parent)
        if parent != "." and parent not in self.directories:
            raise FileNotFoundError(parent)

    def _exists(self, path):
        return path in self.files or path in self.directories

    def _remove_file(self, path):
        if path in self.directories:
            raise IsADirectoryError(path)
        if path not in self.files:
            raise FileNotFoundError(path)
        del self.files[path]
        return 1

    def _move_file(self, source, destination):
        if source in self.directories or destination in self.directories:
            raise IsADirectoryError(source)
        if source not in self.files:
            raise FileNotFoundError(source)
        self._require_parent(destination)
        data = self.files.pop(source)
        self.files[destination] = data
        return 1

    def _create_directory(self, path):
        self._require_parent(path)
        if self._exists(path):
            raise FileExistsError(path)
        self.directories.add(path)
        return 1

    def _remove_directory(self, path):
        if path not in self.directories:
            if path in self.files:
                raise NotADirectoryError(path)
            raise FileNotFoundError(path)
        if any(p.startswith(path + "/") for p in [*self.files, *self.directories]):
            raise OSError("directory is not empty")
        self.directories.remove(path)
        return 1

    def _list_directory(self, path):
        if path not in self.directories:
            if path in self.files:
                raise NotADirectoryError(path)
            raise FileNotFoundError(path)
        names = sorted(PurePosixPath(p).name for p in [*self.files, *self.directories]
                       if str(PurePosixPath(p).parent) == path)
        data = b"".join(n.encode("utf-8") + b"\0" for n in names)
        if len(data) > self.max_buffer_bytes:
            raise ValueError("directory listing exceeds configured byte limit")
        return data


class HostExecutable(BitExecutable):
    def __init__(self, operation: str):
        if operation not in ARITIES:
            raise ValueError(f"unknown host operation {operation!r}")
        self.operation = operation
        self.arity = ARITIES[operation]

    @property
    def effects(self) -> bool:
        return True

    def output_width(self, width: int) -> int:
        return width

    def execute(self, operands: torch.Tensor, quantizer) -> torch.Tensor:
        context = _CURRENT.get()
        if context is None:
            raise RuntimeError("host operations require an active HostContext")
        if len(operands) != 1:
            raise ValueError("effectful calls require a single execution lane")
        args = tuple(BitCodec.decode(operands[0]))
        width = operands.shape[-1]
        return BitCodec.encode([context.invoke(self.operation, args, width)], width)

    def compiled(self):
        return self
