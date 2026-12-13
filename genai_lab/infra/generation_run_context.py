"""제품 생성 요청마다 결과 파일을 별도 폴더로 분리한다."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4


class GenerationRunContextError(ValueError):
    """실행 폴더나 결과 파일 규칙이 안전하지 않거나 서로 맞지 않는 오류다."""


def _project_path(value: object, project_root: Path) -> Path:
    """설정에 적힌 경로를 실제 경로로 바꾼다.

    입력: value — 경로 값, project_root — 프로젝트 폴더.
    반환: Path — 절대 경로면 그대로, 아니면 프로젝트 폴더 기준.
    """
    path = Path(str(value))
    return path if path.is_absolute() else project_root / path


def _is_relative_to(path: Path, root: Path) -> bool:
    """경로가 어떤 폴더 안에 있는지 본다.

    입력: path — 경로, root — 폴더.
    반환: bool.
    """
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _validate_path_isolation(
    run_root: Path,
    training_roots: tuple[Path, ...],
) -> None:
    """실행 폴더가 학습 자료 폴더와 겹치지 않는지 확인한다.

    입력: run_root — 실행 폴더, training_roots — 학습 자료 폴더들.
    반환: 없음. 같거나 한쪽이 다른 쪽 안에 있으면 GenerationRunContextError.
    """
    resolved_run = run_root.resolve()
    for training_root in training_roots:
        resolved_training = training_root.resolve()
        if (
            resolved_run == resolved_training
            or _is_relative_to(resolved_run, resolved_training)
            or _is_relative_to(resolved_training, resolved_run)
        ):
            raise GenerationRunContextError(
                "생성 결과 경로와 학습 자료 경로가 겹칩니다: "
                f"run_root={resolved_run}, training_root={resolved_training}"
            )


def sha256_file(path: Path) -> str:
    """파일의 SHA-256을 구한다(큰 파일도 조금씩 읽는다).

    입력: path — 파일 경로.
    반환: str — 16진수 64자.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


@dataclass
class GenerationRunContext:
    """한 요청의 경로와 추가만 가능한 진단 기록을 관리한다."""

    run_id: str
    refinement_mode: str | None
    run_directory: Path
    inputs_directory: Path
    base_directory: Path
    masks_directory: Path
    refinement_directory: Path
    diagnostics_directory: Path
    manifest_path: Path
    record: dict[str, Any] = field(default_factory=dict)

    VERSION = "generation_run_context_v1"

    @classmethod
    def create(
        cls,
        config: Mapping[str, Any],
        project_root: Path,
        *,
        refinement_mode: str | None,
    ) -> "GenerationRunContext":
        """이번 실행의 폴더들과 기록 파일을 만든다.

        입력: config — 설정, project_root — 프로젝트 폴더, refinement_mode — 이번 실행에 고정할 다듬기 방식(없어도 됨).
        반환: GenerationRunContext. 설정이 잘못됐거나 폴더가 학습 자료와 겹치면 GenerationRunContextError.
        """
        section = config.get("generation_run_context", {})
        if section is None:
            section = {}

        if not isinstance(section, Mapping):
            raise GenerationRunContextError(
                "generation_run_context는 항목 묶음이어야 합니다."
            )

        output_root = _project_path(
            section.get("root", "outputs/generation-runs"), project_root
        )
        raw_training = section.get(
            "training_roots", ("training-data", "datasets")
        )
        if not isinstance(raw_training, (tuple, list)) or not all(
            isinstance(value, str) and value.strip() for value in raw_training
        ):
            raise GenerationRunContextError(
                "generation_run_context.training_roots는 경로 문자열 목록이어야 합니다."
            )

        training_roots = tuple(
            _project_path(value, project_root) for value in raw_training
        )
        _validate_path_isolation(output_root, training_roots)
        output_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}-{uuid4().hex[:8]}"
        run_directory = output_root / run_id
        directories = {
            "inputs": run_directory / "inputs",
            "base": run_directory / "base",
            "masks": run_directory / "masks",
            "refinement": run_directory / "refinement",
            "diagnostics": run_directory / "diagnostics",
        }
        for directory in directories.values():
            directory.mkdir(parents=True, exist_ok=False)

        context = cls(
            run_id=run_id,
            refinement_mode=refinement_mode,
            run_directory=run_directory,
            inputs_directory=directories["inputs"],
            base_directory=directories["base"],
            masks_directory=directories["masks"],
            refinement_directory=directories["refinement"],
            diagnostics_directory=directories["diagnostics"],
            manifest_path=run_directory / "run-context.json",
            record={
                "version": cls.VERSION,
                "run_id": run_id,
                "status": "created",
                "refinement_mode": refinement_mode,
                "created_at": datetime.now().astimezone().isoformat(),
                "run_directory": str(run_directory),
                "training_roots": [str(path) for path in training_roots],
                "artifacts": {},
                "events": [],
            },
        )
        context.write()
        return context

    def directory_for_mode(self, mode: str) -> Path:
        """다듬기 방식에 해당하는 결과 폴더를 준다(없으면 만든다).

        입력: mode — 다듬기 방식.
        반환: Path. 실행을 시작할 때 고정한 방식과 다르면 GenerationRunContextError.
        """
        if mode != self.refinement_mode:
            raise GenerationRunContextError(
                "요청에 봉인된 정밀화 모드와 실행 모드가 다릅니다: "
                f"sealed={self.refinement_mode}, requested={mode}"
            )

        directory = self.refinement_directory / mode
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def record_artifact(
        self,
        name: str,
        path: Path,
        *,
        digest: bool = False,
    ) -> None:
        """만들어진 파일 하나를 실행 기록에 적는다.

        입력: name — 기록 이름, path — 파일 경로, digest — True면 SHA-256도 적는다.
        반환: 없음.
        """
        artifact = {"path": str(Path(path))}
        if digest and Path(path).is_file():
            artifact["sha256"] = sha256_file(Path(path))

        self.record.setdefault("artifacts", {})[name] = artifact
        self.write()

    def event(self, stage: str, status: str, **details: Any) -> None:
        """단계의 일(이름·상태)을 실행 기록에 더하고 곧바로 저장한다.

        입력: stage — 단계 이름, status — 상태, details — 덧붙일 값들.
        반환: 없음.
        """
        entry = {"stage": stage, "status": status, **details}
        self.record.setdefault("events", []).append(entry)
        self.write()

    def finish(self, status: str, **details: Any) -> None:
        """실행의 마지막 상태와 끝난 시각을 적고 저장한다.

        입력: status — 마지막 상태, details — 덧붙일 값들.
        반환: 없음.
        """
        self.record["status"] = status
        self.record["finished_at"] = datetime.now().astimezone().isoformat()
        self.record.update(details)
        self.write()

    def write(self) -> None:
        """실행 기록을 파일로 안전하게 저장한다(임시 파일에 쓴 뒤 바꿔치기).

        입력: 없음.
        반환: 없음.
        """
        temporary = self.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.manifest_path)
