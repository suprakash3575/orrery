"""Immutable replay settings shared by evaluation results and their reports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Self

from .env_client import OBSERVATION_DIMENSIONS
from .protocol import ObservationDimensions


class EvaluationResultError(ValueError):
    """The runner returned invalid evidence, so no pass/fail score can be recorded."""


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationResultError(f"metadata {name!r} must be a nonempty string")


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationSettings:
    """How Python chose moves. Substitute runners may report only the policy and device."""

    policy: str
    device: str
    # Number of games the model can process together, including any padding rows.
    effective_batch_size: int | None = None
    torch_version: str | None = None
    float32_matmul_precision: str | None = None
    deterministic_algorithms: bool | None = None
    deterministic_warn_only: bool | None = None
    # None means this PyTorch build has no switch for the attention fast path.
    mha_fastpath: bool | None = None
    cpu_threads: int | None = None
    device_name: str | None = None
    cuda_version: str | None = None
    cublas_workspace: str | None = None

    def __post_init__(self) -> None:
        _require_text("policy", self.policy)
        _require_text("device", self.device)
        for name in ("effective_batch_size", "cpu_threads"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise EvaluationResultError(f"{name} must be a positive integer")
        for name in ("deterministic_algorithms", "deterministic_warn_only", "mha_fastpath"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise EvaluationResultError(f"{name} must be a boolean")
        for name in (
            "torch_version",
            "float32_matmul_precision",
            "device_name",
            "cuda_version",
            "cublas_workspace",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)

    def to_dict(self) -> dict[str, object]:
        """Keep device-specific report fields and explicitly recorded unavailable settings."""

        data = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                data[field.name] = value

        # The real runner records the Torch version and includes unavailable
        # switches as JSON null. Short reports may omit these keys entirely.
        if self.torch_version is not None:
            data["mha_fastpath"] = self.mha_fastpath
            if self.device == "cuda":
                data["cuda_version"] = self.cuda_version
                data["cublas_workspace"] = self.cublas_workspace
        return data


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationMetadata:
    """Go's game settings and Python's evaluation settings for one batch of matches."""

    v: str  # Protocol version, named "v" in Go's response and saved reports.
    engine: str
    schema: str
    generator: str
    opponent: str
    schedule: str
    # The first seed is included and the second is the first unused seed.
    seed_range: tuple[int, int]
    dimensions: ObservationDimensions
    evaluation: EvaluationSettings
    # Go's next scheduled game at creation. Some substitute runners omit it.
    cursor: int | None = None

    def __post_init__(self) -> None:
        for name in ("v", "schema", "generator", "opponent", "schedule"):
            _require_text(name, getattr(self, name))
        if not isinstance(self.engine, str) or not self.engine.strip():
            raise EvaluationResultError("metadata is missing the engine version")
        if (
            not isinstance(self.seed_range, tuple)
            or len(self.seed_range) != 2
            or any(type(seed) is not int for seed in self.seed_range)
            or self.seed_range[0] >= self.seed_range[1]
        ):
            raise EvaluationResultError("metadata 'seed_range' must contain two increasing integer bounds")
        if self.cursor is not None and (type(self.cursor) is not int or self.cursor < 0):
            raise EvaluationResultError("metadata 'cursor' must be a non-negative integer")
        if not isinstance(self.dimensions, ObservationDimensions) or any(
            type(getattr(self.dimensions, name)) is not int or getattr(self.dimensions, name) != size
            for name, size in OBSERVATION_DIMENSIONS.items()
        ):
            raise EvaluationResultError(
                f"metadata dimensions are {self.dimensions!r}, want {OBSERVATION_DIMENSIONS!r}"
            )
        if not isinstance(self.evaluation, EvaluationSettings):
            raise EvaluationResultError("metadata requires evaluation settings")

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, object], *, evaluation: EvaluationSettings | None = None
    ) -> Self:
        """Convert the mutable containers once, before any games can be scored."""

        raw = dict(data)
        if evaluation is not None:
            raw["evaluation"] = evaluation
        seeds = raw.get("seed_range")
        if isinstance(seeds, list) and len(seeds) == 2:
            raw["seed_range"] = tuple(seeds)
        if "engine" not in raw:
            raise EvaluationResultError("metadata is missing the engine version")
        if "dimensions" not in raw:
            raise EvaluationResultError("metadata dimensions are None")
        for name in ("v", "schema", "generator", "opponent", "schedule", "seed_range", "evaluation"):
            if name not in raw:
                raise EvaluationResultError(f"metadata {name!r} is missing")
        try:
            if isinstance(raw["dimensions"], Mapping):
                raw["dimensions"] = ObservationDimensions(**raw["dimensions"])
            if isinstance(raw["evaluation"], Mapping):
                raw["evaluation"] = EvaluationSettings(**raw["evaluation"])
            return cls(**raw)
        except TypeError as error:
            raise EvaluationResultError(f"invalid evaluation metadata: {error}") from error

    def require_matches(self, expected: Mapping[str, object], *, context: str) -> None:
        """Check the requested Go settings before playing and again before scoring."""

        for name, wanted in expected.items():
            # Callers may supply Go's JSON shapes for the bounds and dimensions.
            actual = getattr(self, name, None)
            if name == "seed_range" and isinstance(wanted, list):
                wanted = tuple(wanted)
            elif name == "dimensions" and isinstance(wanted, Mapping):
                actual = asdict(self.dimensions)
            if actual != wanted:
                raise EvaluationResultError(f"{context} metadata {name!r} is {actual!r}, want {wanted!r}")

    def to_dict(self) -> dict[str, object]:
        """Create fresh JSON containers only when writing a report."""

        data = {
            "v": self.v,
            "engine": self.engine,
            "schema": self.schema,
            "generator": self.generator,
            "opponent": self.opponent,
            "schedule": self.schedule,
            "seed_range": list(self.seed_range),
            "dimensions": asdict(self.dimensions),
            "evaluation": self.evaluation.to_dict(),
        }
        if self.cursor is not None:
            data["cursor"] = self.cursor
        return data
