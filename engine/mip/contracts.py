"""A small synchronous port for local producers. Knowledge is a shared service."""
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from .knowledge import Knowledge
from .runtime import Runtime, fingerprint


class Module(StrEnum):
    UNDERSTANDING = "understanding"
    CHARACTERS = "characters"
    COLORIZATION = "colorization"
    FEEDBACK = "feedback"
    DATASET = "dataset"
    TRAINING = "training"
    STYLE = "style"
    GENERATION = "generation"


@dataclass(frozen=True)
class Context:
    work: str
    knowledge: Knowledge
    runtime: Runtime


@dataclass(frozen=True)
class Request:
    entity: str
    inputs: dict[str, str]  # content hashes or versioned keys
    parameters: dict
    seed: int | None


@dataclass(frozen=True)
class Output:
    kind: str
    value: dict
    models: tuple[dict, ...] = ()
    adapters: tuple[dict, ...] = ()


class Stage(Protocol):
    module: Module
    version: str

    def run(self, context: Context, request: Request) -> Output: ...


def execute(stage: Stage, context: Context, request: Request) -> int:
    """Persist successful output and its recipe atomically as one revision."""
    if not stage.version or not request.inputs:
        raise ValueError("A stage needs a version and input provenance")
    result = stage.run(context, request)
    for model in result.models:
        if not model.get("name") or not (model.get("files") or model.get("version")):
            raise ValueError("A model needs a name and a version or pinned files")
    for adapter in result.adapters:
        if not adapter.get("name") or not adapter.get("version"):
            raise ValueError("An adapter needs a name and a version")
    provenance = dict(
        source=stage.module.value, implementation=stage.version, inputs=request.inputs,
        seed=request.seed, parameters=request.parameters, models=result.models,
        adapters=result.adapters, config=context.runtime.registry.config_hash,
        result_hash=fingerprint(result.value),
    )
    return context.knowledge.append(context.work, result.kind, request.entity,
                                    result.value, provenance)
