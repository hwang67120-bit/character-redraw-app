"""공개 업로드용 두 모델만 새 폴더로 복사한다. 네트워크·GPU·업로드 기능 없음."""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from genai_lab.app.model_download_manifest import public_marker, safe_relative
from genai_lab.infra.model_home import LAYOUT
from genai_lab.infra.flux_model_format import require_mode


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def copy_checked(home, output, relative, expected):
    """원본과 복사본의 크기·SHA를 각각 검증한다. 원본은 쓰지 않는다."""
    safe_relative(relative)
    source, target = home / relative, output / relative
    if not source.resolve().is_relative_to(home.resolve()):
        raise ValueError("모델 원본 경로가 폴더 밖을 가리킵니다.")
    if source.stat().st_size != expected["size"] or sha256(source) != expected["sha256"]:
        raise ValueError("설치본 확인값 불일치: " + relative)

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if target.stat().st_size != expected["size"] or sha256(target) != expected["sha256"]:
        raise ValueError("복사본 확인값 불일치: " + relative)


def prepare(home, output):
    """새 폴더만 허용한다. 실패 시 부분 복사본은 보존하고 성공 목록을 만들지 않는다."""
    home, output = Path(home).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("대상 폴더가 이미 있습니다. 덮어쓰지 않습니다.")
    if output.is_relative_to(ROOT.resolve()) or output.is_relative_to(home) or home.is_relative_to(output):
        raise ValueError("업로드 폴더는 저장소·설치본 밖의 별도 폴더여야 합니다.")

    spec = json.loads((ROOT / "configs/flux_nf4_model_files.json").read_text(encoding="utf-8"))
    sources = json.loads((ROOT / "configs/model_download_sources.json").read_text(encoding="utf-8"))
    required = spec["total_bytes"] + spec["style_lora"]["size"] + 256 * 1024**2
    if shutil.disk_usage(output.parent).free < required:
        raise ValueError("업로드 준비용 공간이 부족합니다.")

    output.mkdir()
    for name, expected in spec["files"].items():
        copy_checked(home, output, LAYOUT["flux_model_nf4"] + "/" + name, expected)

    copy_checked(home, output, LAYOUT["flux_style_lora"], spec["style_lora"])
    marker = output / LAYOUT["flux_model_nf4"] / "prequantized.json"
    marker.write_bytes(public_marker(spec, sources))
    require_mode(output / LAYOUT["flux_model_nf4"], "prequantized")
    return finalize_public_folder(output)


def finalize_public_folder(output):
    """검증된 복사본에만 공개 문서를 완성한다. 기존 파일이 다르면 보존하고 중단한다."""
    output = Path(output)
    spec = json.loads((ROOT / "configs/flux_nf4_model_files.json").read_text(encoding="utf-8"))
    sources = json.loads((ROOT / "configs/model_download_sources.json").read_text(encoding="utf-8"))
    expected = {LAYOUT["flux_model_nf4"] + "/" + name: row for name, row in spec["files"].items()}
    expected[LAYOUT["flux_style_lora"]] = spec["style_lora"]
    marker_path = LAYOUT["flux_model_nf4"] + "/prequantized.json"
    marker = public_marker(spec, sources)
    expected[marker_path] = dict(size=len(marker), sha256=hashlib.sha256(marker).hexdigest())
    for relative, row in expected.items():
        path = output / relative
        if path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
            raise ValueError("복사본 확인값 불일치: " + relative)

    allowed = set(expected) | {"LICENSE", "README.md", "NOTICE", "SHA256SUMS"}
    if any(p.relative_to(output).as_posix() not in allowed for p in output.rglob("*") if p.is_file()):
        raise ValueError("준비 목록 밖의 파일이 있습니다.")

    documents = {"LICENSE": (output / LAYOUT["flux_model_nf4"] / "LICENSE.md").read_bytes()}
    for name in ("README.md", "NOTICE"):
        text = (ROOT / "packaging/model_release" / name).read_text(encoding="utf-8-sig")
        validate_public_text(text)
        documents[name] = text.encode("utf-8")

    for name, content in documents.items():
        path = output / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError("기존 공개 문서가 다릅니다. 보존합니다: " + name)

    for name, content in documents.items():
        path = output / name
        if not path.exists():
            path.write_bytes(content)

    require_mode(output / LAYOUT["flux_model_nf4"], "prequantized")
    rows = [{"path": p.relative_to(output).as_posix(), "size": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(output.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    sums = "".join(r["sha256"] + "  " + r["path"] + "\n" for r in rows).encode("utf-8")
    sums_path = output / "SHA256SUMS"
    if sums_path.exists() and sums_path.read_bytes() != sums:
        raise ValueError("기존 SHA 목록이 다릅니다. 보존합니다.")
    if not sums_path.exists():
        sums_path.write_bytes(sums)

    return {"ok": True, "checked_files": len(rows), "total_bytes": sum(r["size"] for r in rows),
            "files": rows, "gpu_used": False, "uploaded": False}


def validate_public_text(text):
    """HTTPS 링크와 PC 드라이브 경로를 구분한다."""
    if re.search(r"\b[A-Za-z]:[\\/]|/home/|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", text):
        raise ValueError("공개 설명에 로컬 경로 또는 메일 형식이 있습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_home")
    parser.add_argument("output")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    try:
        result = prepare(args.model_home, args.output)
    except Exception as error:
        result = {"ok": False, "error": str(error), "gpu_used": False, "uploaded": False}

    Path(args.report).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
