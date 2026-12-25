"""Resolve roles against the existing restore manifest. No remote loading."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import threading


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def fingerprint(value) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


def local(base: Path, path: Path) -> Path:
    if path.drive.startswith("\\\\") or base.drive.startswith("\\\\"):
        raise ValueError("Network paths are not local inputs")
    base = base.resolve()
    target = (base / path).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Outside local directory: {path}")
    return target


@contextmanager
def local_gpu_job(root):
    """Keep long inference jobs on this installation from overlapping."""
    flag=root/'Logs'/'local-gpu.lock'
    flag.parent.mkdir(parents=True,exist_ok=True)
    with flag.open('a+b') as handle:
        handle.seek(0)
        try:
            import msvcrt
            def lock():msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            def unlock():msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        except ImportError:
            import fcntl
            def lock():fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            def unlock():fcntl.flock(handle,fcntl.LOCK_UN)
        try:
            lock()
        except OSError as exc:
            raise ValueError('Уже выполняется другая локальная задача на видеокарте.') from exc
        try:
            yield
        finally:
            handle.seek(0)
            unlock()


@dataclass(frozen=True)
class Weight:
    path: Path
    sha256: str
    device: str


@dataclass(frozen=True)
class Model:
    name: str
    backend: str
    weights: tuple[Weight, ...]

    def version(self):
        return dict(name=self.name, backend=self.backend,
                    order=[w.path.name for w in self.weights],
                    files={w.path.name: dict(sha256=w.sha256, device=w.device) for w in self.weights})

    def verify(self):
        for weight in self.weights:
            if digest(weight.path) != weight.sha256:
                raise ValueError(f"Model hash mismatch: {weight.path.name}")


class Registry:
    def __init__(self, root: Path):
        cfg = json.loads((root / "Config/platform.json").read_text("utf-8-sig"))
        rows = json.loads((root / "artifacts.json").read_text("utf-8-sig"))
        if (set(cfg) != {"schema", "local_only", "schedule", "roles", "models"}
                or type(cfg["schema"]) is not int or cfg["schema"] != 1
                or cfg["local_only"] is not True or cfg["schedule"] != "serial"):
            raise ValueError("Unsupported platform policy")
        self.config_hash = fingerprint(cfg)
        hashes = {}
        for row in rows:
            if row["kind"] != "model":
                continue
            name, sha = row["name"], row["sha256"].lower()
            if (not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name)
                    or name.lower() in hashes or not re.fullmatch("[0-9a-f]{64}", sha)):
                raise ValueError(f"Invalid model entry: {name}")
            hashes[name.lower()] = sha
        self.models = {}
        for name, spec in cfg["models"].items():
            backend = spec["backend"]
            if (set(spec) != {"backend", "files"} or backend not in ("onnx", "sd.cpp", "llama.cpp")
                    or not isinstance(spec["files"], dict) or not spec["files"]):
                raise ValueError(f"Invalid model: {name}")
            weights = []
            for file, device in spec["files"].items():
                if file.lower() not in hashes or device not in (
                        ("cpu", "dml") if backend == "onnx" else ("cuda",)):
                    raise ValueError(f"Invalid model binding: {file}")
                weights.append(Weight(local(root / "models", Path(file)), hashes[file.lower()], device))
            self.models[name] = Model(name, backend, tuple(weights))
        self.roles = cfg["roles"]
        if not isinstance(self.roles, dict) or not self.roles or not set(self.roles.values()) <= self.models.keys():
            raise ValueError("Unresolved model role")

    def resolve(self, role: str) -> Model:
        return self.models[self.roles[role]]


def onnx_session(weight):
    import onnxruntime as ort
    options = ort.SessionOptions()
    providers = ["CPUExecutionProvider"]
    if weight.device == "dml":
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML unavailable")
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers.insert(0, "DmlExecutionProvider")
    session = ort.InferenceSession(str(weight.path), options, providers=providers)
    if session.get_providers()[0] != providers[0]:
        raise RuntimeError("Unexpected ONNX provider")
    return session


# A lease belongs to one stage. No cache of live sessions across stages.
_slot = threading.Lock()
_owner = threading.local()


class Runtime:
    def __init__(self, registry: Registry):
        self.registry = registry

    @contextmanager
    def stage(self, role: str):
        if getattr(_owner, "busy", False):
            raise RuntimeError("Finish the current model stage before starting another")
        model = self.registry.resolve(role)
        with _slot:
            _owner.busy = True
            sessions = []
            try:
                model.verify()
                if model.backend == "onnx":
                    for weight in model.weights:
                        sessions.append(onnx_session(weight))
                # CLI adapters use verified paths and wait for their own child process.
                yield model, sessions
            finally:
                sessions.clear()
                _owner.busy = False
