"""배포 묶음에 들어갈 것의 라이선스 원자료를 뽑는다(배포 단계 1번, 읽기만 한다).

아무것도 설치·삭제·이동하지 않는다. importlib.metadata와 파일 읽기, `git ls-files`만 쓴다.
분류(A/B/C/D)는 "조건문에 이렇게 적혀 있다"까지이고 법률 판단이 아니다. 애매하면 D나 C로 둔다.

    python scripts/license_inventory.py --model-home <설치본 모델 폴더> --main-venv <주 실행 환경>
        --pose-venv <관절 실행 환경> --baseline <기준 빌드 폴더> --out <json>

기록에 들어가는 경로는 각 묶음의 기준 폴더에서 본 상대 경로다(개인 경로를 남기지 않는다).
"""

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import date
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = {"A": 0, "B": 1, "D": 2, "C": 3}  # 엄한 순서: C(막힐 수 있음)가 가장 엄하다
CHECKED = "2026-11-11"

# ---------------------------------------------------------------- 분류

C_RULES = (
    (r"\bagpl|affero", "AGPL: 네트워크 사용 포함 소스 공개 의무"),
    (r"(?<!l)(?<!lesser )\bgpl|gnu general public|(?<!lesser )general public license", "GPL: 함께 배포하면 소스 공개 의무"),
    (r"non[- ]?commercial|\bby-nc\b|\bcc[- ]by[- ]nc|research[- ]only|research purposes only", "비상업·연구 전용"),
    (r"no redistribution|not be redistributed|may not redistribute", "재배포 금지"),
)
B_RULES = (
    (r"\blgpl|lesser general public|library general public", "LGPL: 교체 가능한 별도 파일로 두고 고지·소스 위치 안내"),
    (r"\bmpl|mozilla public", "MPL-2.0: 고친 파일의 소스 공개, 고지"),
    (r"openrail|open rail|responsible ai", "OpenRAIL: 사용 제한 조항을 받는 사람에게 전달"),
    (r"nvidia", "NVIDIA 재배포 조건(허용 파일·고지)"),
    (r"\bepl\b|eclipse public", "EPL: 고친 파일의 소스 공개, 고지"),
    (r"\bcddl\b", "CDDL: 고친 파일의 소스 공개, 고지"),
    (r"cc[- ]by[- ]sa|\bby-sa\b", "CC BY-SA: 저작자 표시·같은 조건"),
)
D_RULES = (
    (r"proprietary|other/proprietary|commercial license|all rights reserved", "독점·기타 조건: 원문 확인 필요"),
    (r"^dual license$|^custom$|^other$|^see license|^licenseref-", "조건 이름이 아님: 원문 확인 필요"),
)
A_RULES = (
    r"apache", r"\bmit\b|mit license|mit-cmu|expat", r"\bbsd\b|bsd-[0-9]|bsd license|0bsd", r"\bpsf|python software foundation|python-2",
    r"\bisc\b", r"zlib|libpng", r"unlicense", r"\bcc0\b|public domain", r"\bhpnd\b|historical permission",
    r"bsl-1\.0|boost software", r"\bwtfpl\b", r"\bupl\b", r"cnri", r"ncsa", r"\bx11\b", r"\bcc[- ]by(-4\.0)?$|\bcc[- ]by[- ]4",
)
# License 칸에 원문을 통째로 넣은 패키지를 위한 본문 표시(첫 부분만 본다)
TEXT_HINTS = (
    (r"gnu affero general public license", "AGPL"),
    (r"gnu lesser general public license|gnu library general public license", "LGPL"),
    (r"gnu general public license", "GPL"),
    (r"mozilla public license", "MPL-2.0"),
    (r"apache license", "Apache-2.0"),
    (r"permission is hereby granted, free of charge", "MIT"),
    (r"redistribution and use in source and binary forms", "BSD"),
    (r"python software foundation license", "PSF-2.0"),
)
OR_SPLIT = re.compile(r"\s+or\s+|\s+/\s+", re.I)          # 고를 수 있는 조건(SPDX OR)
AND_SPLIT = re.compile(r"\s+and\s+|\s*[;|]\s*", re.I)        # 함께 지켜야 하는 조건
EMPTY = {"", "unknown", "none", "n/a", "null", "license", "licence", "see license", "see license file"}


def _text_hint(text):
    low = text[:4000].lower()
    for pattern, name in TEXT_HINTS:
        if re.search(pattern, low):
            return name

    return None


def classify_one(token):
    """조건 이름 하나 → (분류, 이유)."""
    token = (token or "").strip().strip(".").strip()
    low = token.lower()
    if low in EMPTY:
        return "D", "라이선스 표시가 비어 있음"
    if "exception" in low and ("gcc" in low or "classpath" in low or "llvm" in low or "runtime" in low):
        return "B", f"{token}: 예외 조항이 붙은 조건 — 예외 범위 확인"
    if re.search(B_RULES[0][0], low):
        return "B", B_RULES[0][1]

    for pattern, reason in C_RULES:
        if re.search(pattern, low):
            return "C", reason

    for pattern, reason in B_RULES:
        if re.search(pattern, low):
            return "B", reason

    for pattern, reason in D_RULES:
        if re.search(pattern, low):
            return "D", reason

    for pattern in A_RULES:
        if re.search(pattern, low):
            return "A", "고지문만 넣으면 됨"

    return "D", f"알 수 없는 조건 이름: {token[:60]}"


def classify(text):
    """라이선스 문자열 → (분류, 이유들). 여러 조건이 섞이면 가장 엄한 쪽. 긴 원문이면 본문 표시로 본다."""
    text = (text or "").strip()
    if not text or text.lower() in EMPTY:
        return "D", ["라이선스 표시가 비어 있음"]

    if len(text) > 200 or "\n" in text:
        hint = _text_hint(text)
        if hint is None:
            return "D", ["License 칸에 원문이 들어 있으나 종류를 알아보지 못함"]

        grade, reason = classify_one(hint)
        return grade, [f"원문에서 {hint}로 봄: {reason}"]

    text = text.replace("(", " ").replace(")", " ")
    choices = []
    for alternative in (a for a in OR_SPLIT.split(text) if a.strip()):
        results = [classify_one(p) for p in AND_SPLIT.split(alternative) if p.strip()] or [("D", "라이선스 표시가 비어 있음")]
        worst = max(results, key=lambda r: ORDER[r[0]])[0]
        reasons = sorted({r[1] for r in results if r[0] == worst})
        if len({r[0] for r in results}) > 1:
            reasons.append("여러 조건이 섞여 가장 엄한 쪽으로 둠")

        choices.append((worst, reasons))

    if not choices:
        return "D", ["라이선스 표시가 비어 있음"]
    if len(choices) == 1:
        return choices[0]

    grade, reasons = min(choices, key=lambda c: ORDER[c[0]])
    if any(ORDER[c[0]] > ORDER[grade] for c in choices):
        reasons = reasons + ["고를 수 있는 조건(OR) 가운데 가장 느슨한 쪽으로 둠 — 그 조건을 고른다는 전제"]

    return grade, reasons


def strictest(*grades):
    return max(grades, key=lambda g: ORDER[g])


# ---------------------------------------------------------------- 파이썬 패키지

def read_license(meta):
    """메타데이터 → (값, 근거 필드). 순서: License-Expression → License → Classifier. 비었거나 UNKNOWN이면 다음으로."""
    expression = (meta.get("License-Expression") or "").strip()
    if expression and expression.lower() not in EMPTY:
        return expression, "License-Expression"

    value = (meta.get("License") or "").strip()
    if value and value.lower() not in EMPTY:
        return value, "License"

    classifiers = [c.split("::")[-1].strip() for c in (meta.get_all("Classifier") or []) if c.startswith("License ::")]
    classifiers = [c for c in classifiers if c and c.lower() != "osi approved"]
    if classifiers:
        return " AND ".join(dict.fromkeys(classifiers)), "Classifier"

    return "", "없음"


LICENSE_FILE = re.compile(r"(^|/)(licen[cs]e|copying|notice|copyright|third[_-]?party)[^/]*$", re.I)


def license_files(dist):
    names = []
    for item in dist.files or ():
        text = str(item).replace("\\", "/")
        if LICENSE_FILE.search(text) and (".dist-info/" in text or ".egg-info/" in text):
            names.append(text)

    return sorted(names)


def file_grade(dist, files):
    """배포에 든 라이선스 파일 본문으로 본 분류(알아보지 못하면 None)와 본 종류들."""
    kinds = set()
    for name in files[:12]:
        try:
            text = dist.locate_file(name).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        low = text.lower()
        for pattern, kind in TEXT_HINTS:
            if re.search(pattern, low):
                kinds.add(kind)

    if not kinds:
        return None, []

    grade, _ = classify(" AND ".join(sorted(kinds)))
    return grade, sorted(kinds)


def package_record(dist):
    meta = dist.metadata
    value, field = read_license(meta)
    grade, reasons = classify(value)
    files = license_files(dist)
    fgrade, kinds = file_grade(dist, files)
    notes = list(reasons)
    if grade == "A" and not files:
        grade, notes = "D", notes + ["메타데이터는 허용 조건이나 배포 안에 라이선스 파일이 없음(고지문 근거 없음)"]

    custom = [f for f in files if re.search(r"licenseref-|commercial|proprietary", f.rsplit("/", 1)[-1], re.I)]
    if custom:
        grade = strictest(grade, "D")
        notes.append("배포 안의 라이선스 파일이 고유 조건(" + ", ".join(f.rsplit("/", 1)[-1] for f in custom)
                     + ")뿐이거나 섞여 있음 — 메타데이터의 조건 원문이 배포에 없음, 원문 확인 필요")

    if fgrade is not None and ORDER[fgrade] > ORDER[grade]:
        notes.append(f"라이선스 파일 본문에 더 엄한 조건의 이름이 보임({', '.join(kinds)}) — 메타데이터와 파일이 다름, "
                     "함께 든 다른 프로그램의 조건인지 원문 확인 필요")
        grade = strictest(grade, "D")

    return {
        "name": meta.get("Name") or "",
        "version": meta.get("Version") or "",
        "license": value if len(value) <= 200 else value[:200] + "…(원문)",
        "field": field,
        "license_files": files,
        "file_kinds": kinds,
        "grade": grade,
        "notes": notes,
        "author": (meta.get("Author") or meta.get("Author-email") or meta.get("Maintainer") or "")[:120],
        "home": (meta.get("Home-page") or next((u.split(",", 1)[-1].strip() for u in meta.get_all("Project-URL") or []), ""))[:200],
    }


def site_packages(env):
    env = Path(env)
    for candidate in (env / "Lib" / "site-packages", env / "lib" / "site-packages"):
        if candidate.is_dir():
            return candidate

    found = sorted(env.glob("lib/python3*/site-packages"))
    if found:
        return found[0]

    raise FileNotFoundError(f"site-packages를 찾지 못함: {env.name}")


def packages(env):
    path = site_packages(env)
    seen, rows = set(), []
    for dist in metadata.distributions(path=[str(path)]):
        record = package_record(dist)
        key = record["name"].lower().replace("_", "-")
        if key and key not in seen:
            seen.add(key)
            rows.append(record)

    return sorted(rows, key=lambda r: r["name"].lower())


# ---------------------------------------------------------------- 패키지 안에 든 다른 프로그램

BUNDLED = (
    ("NVIDIA CUDA·cuDNN", re.compile(r"^(cudnn|cublas|cudart|cufft|curand|cusparse|cusolver|nvrtc|nvjitlink|nvtoolsext|cupti|caffe2_nvrtc|nvfatbin|cufile)", re.I)),
    ("FFmpeg(opencv 영상 입출력)", re.compile(r"opencv_videoio_ffmpeg|^av(codec|format|util|filter|device)|^sw(scale|resample)", re.I)),
    ("Qt", re.compile(r"^qt6|^qt5|^pyside6|^shiboken6", re.I)),
    ("ONNX Runtime", re.compile(r"^onnxruntime", re.I)),
    ("bitsandbytes CUDA", re.compile(r"^libbitsandbytes", re.I)),
    ("Intel OpenMP·MKL", re.compile(r"^(libiomp|mkl_|libimalloc|tbb)", re.I)),
    ("LLVM OpenMP", re.compile(r"^libomp", re.I)),
)
NOTICE_FILE = re.compile(r"^(licen[cs]e|copying|notice|third[_-]?party|thirdpartynotices|copyright)", re.I)


def bundled(env, limit=40):
    """site-packages 안의 DLL을 계열별로, 패키지 폴더 안(dist-info 밖)의 고지 파일을 폴더별로 모은다."""
    root = site_packages(env)
    families, notices = {}, {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        top = rel_dir.parts[0] if rel_dir.parts else ""
        if top.endswith((".dist-info", ".egg-info")) or top == "__pycache__":
            dirnames[:] = []
            continue

        for name in filenames:
            low = name.lower()
            if low.endswith((".dll", ".so", ".pyd")):
                for family, pattern in BUNDLED:
                    if pattern.search(name):
                        entry = families.setdefault(family, {"count": 0, "bytes": 0, "folders": set(), "examples": []})
                        entry["count"] += 1
                        entry["bytes"] += (Path(dirpath) / name).stat().st_size
                        entry["folders"].add(str(rel_dir).replace("\\", "/"))
                        if len(entry["examples"]) < 8:
                            entry["examples"].append(name)

                        break
            elif top and NOTICE_FILE.match(name):
                bucket = notices.setdefault(top, [])
                if len(bucket) < limit:
                    bucket.append(str(rel_dir / name).replace("\\", "/"))

    for entry in families.values():
        entry["folders"] = sorted(entry["folders"])

    return {"dll_families": families, "notice_files": {k: sorted(v) for k, v in sorted(notices.items())}}


# ---------------------------------------------------------------- 모델

# 원본 저장소·라이선스는 2026-11-11 허깅페이스 공개 API(로그인 없음)로 확인했다. 원문 위치는 각 저장소의 README(모델 카드).
MODELS = (
    {"name": "FLUX.2-klein-4B", "path": "flux/FLUX.2-klein-4B", "repo": "black-forest-labs/FLUX.2-klein-4B", "revision": "e7b7dc27",
     "card_license": "apache-2.0", "online": None},
    {"name": "FLUX.2-klein-4B 4비트 저장본(직접 변환)", "path": "flux/FLUX.2-klein-4B-nf4", "repo": "black-forest-labs/FLUX.2-klein-4B (변환)",
     "revision": "e7b7dc27", "card_license": "apache-2.0", "online": None, "note": "바꾼 판 — Apache-2.0 4조: 바꿨다는 사실을 고지"},
    {"name": "WD ViT 태거 v3", "path": "hf/models--SmilingWolf--wd-vit-tagger-v3", "repo": "SmilingWolf/wd-vit-tagger-v3",
     "card_license": "apache-2.0", "online": "https://huggingface.co/api/models/SmilingWolf/wd-vit-tagger-v3"},
    {"name": "anime-seg (isnetis)", "path": "hf/models--skytnt--anime-seg", "repo": "skytnt/anime-seg",
     "card_license": "apache-2.0", "online": "https://huggingface.co/api/models/skytnt/anime-seg"},
    {"name": "l2d_sam (see-through 부위 분할 체크포인트)", "path": "hf/models--24yearsold--l2d_sam_iter2", "repo": "24yearsold/l2d_sam_iter2",
     "card_license": "apache-2.0", "online": "https://huggingface.co/api/models/24yearsold/l2d_sam_iter2"},
    {"name": "DWPose 관절(dw-ll_ucoco_384) + YOLOX-L 사람 검출", "path": "dwpose/checkpoints", "repo": "yzd-v/DWPose(추정 — 폴더에 출처 기록 없음)",
     "card_license": "apache-2.0", "online": "https://huggingface.co/api/models/yzd-v/DWPose",
     "doubt": "설치본 폴더에 받은 곳 기록이 없음. 같은 이름의 파일이 yzd-v/DWPose에 있음(이름만 대조, SHA 미대조)"},
    {"name": "머리 검출 (deepghs anime_head_detection)", "path": "head-detection/hub/models--deepghs--anime_head_detection", "repo": "deepghs/anime_head_detection",
     "card_license": "mit", "online": "https://huggingface.co/api/models/deepghs/anime_head_detection",
     "doubt": "카드에는 MIT뿐이고 원문 파일이 없음. 모델 이름(YOLO v9~v11, RT-DETR)으로 보아 학습 도구의 조건이 따로 붙을 수 있음(추측, 카드에 학습 도구 표시 없음)"},
    {"name": "손 검출 (deepghs anime_hand_detection)", "path": "head-detection/hub/models--deepghs--anime_hand_detection", "repo": "deepghs/anime_hand_detection",
     "card_license": "openrail", "online": "https://huggingface.co/api/models/deepghs/anime_hand_detection",
     "doubt": "카드에 'openrail' 표시만 있고 저장소 README에 조건 원문이 없음 — 어느 OpenRAIL 판(사용 제한 조항 목록)인지 알 수 없음"},
)
LINEAGE = (
    {"name": "FLUX.2-klein-base-4B (LoRA 학습 바탕)", "repo": "black-forest-labs/FLUX.2-klein-base-4B", "revision": "a3b4f484",
     "card_license": "apache-2.0", "online": "https://huggingface.co/api/models/black-forest-labs/FLUX.2-klein-base-4B"},
    {"name": "Qwen-Image-2512 (LoRA 학습 자료를 그린 모델)", "repo": "Qwen/Qwen-Image-2512", "revision": "25468b98",
     "card_license": "apache-2.0", "online": "https://huggingface.co/api/models/Qwen/Qwen-Image-2512"},
)


def folder_size(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for name in filenames:
            try:
                total += (Path(dirpath) / name).stat().st_size
            except OSError:
                pass

    return total


def card_license(readme):
    """모델 카드 머리말의 license: 값."""
    try:
        text = Path(readme).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    match = re.match(r"---\s*\n(.*?)\n---", text, re.S)
    if not match:
        return None

    found = re.search(r"^license:\s*(\S+)", match.group(1), re.M)
    return found.group(1) if found else None


def model_record(home, spec):
    folder = Path(home) / spec["path"]
    record = {k: v for k, v in spec.items()}
    record.setdefault("revision", "기록 없음")
    record["present"] = folder.is_dir()
    record["bytes"] = folder_size(folder) if folder.is_dir() else 0
    snapshots = folder / "snapshots"
    if snapshots.is_dir():
        record["revision"] = ",".join(sorted(p.name for p in snapshots.iterdir() if p.is_dir()))

    local_files = sorted(str(p.relative_to(home)).replace("\\", "/") for p in folder.rglob("*")
                         if p.is_file() and LICENSE_FILE.search(p.name) and ".cache" not in p.parts) if folder.is_dir() else []
    record["local_license_files"] = local_files
    readme = folder / "README.md"
    local_card = card_license(readme) if readme.is_file() else None
    record["local_card_license"] = local_card
    grade, reasons = classify(spec["card_license"])
    evidence = []
    if local_files:
        evidence.append("모델 폴더 안 라이선스 파일")
    if local_card:
        evidence.append("모델 폴더 안 모델 카드")
    if spec.get("online"):
        evidence.append(f"원본 저장소 모델 카드(온라인 {CHECKED})")
    if local_card and local_card.lower() != spec["card_license"].lower():
        grade, reasons = "D", reasons + ["모델 폴더의 카드와 온라인 카드가 다름"]
    if spec.get("doubt"):
        grade = strictest(grade, "D")
        reasons = reasons + [spec["doubt"]]
    if not local_files and grade == "A":
        reasons = reasons + ["저장소에 원문 파일이 없음 — 고지문은 표준 원문을 넣어야 함"]

    record.update(grade=grade, notes=reasons, evidence=evidence)
    return record


def lora_record(home):
    folder = Path(home) / "flux/style-lora-gnlbq4-s65-c1000"
    out = {"path": "flux/style-lora-gnlbq4-s65-c1000", "present": folder.is_dir()}
    for name in ("lora-record.json", "training-data-provenance.json"):
        try:
            out[name] = json.loads((folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            out[name] = {"error": str(error)}

    provenance = out.get("training-data-provenance.json", {})
    out["summary"] = {
        "training_data_source": provenance.get("source"),
        "picks": len(provenance.get("picks") or []),
        "records": len(provenance.get("records") or []),
        "base_for_training": out.get("lora-record.json", {}).get("base_for_training"),
        "applied_to": out.get("lora-record.json", {}).get("applied_to"),
    }
    out["lineage"] = [dict(item, grade=classify(item["card_license"])[0]) for item in LINEAGE]
    return out


# ---------------------------------------------------------------- 저장소: 남의 코드, 그림·글꼴

IMAGE = re.compile(r"\.(png|jpe?g|webp|gif|ico|svg|bmp|tiff?|ttf|otf|woff2?|icns)$", re.I)
CODE = re.compile(r"\.(py|pyx|c|cc|cpp|h|hpp|cu|js|ts|ps1|cmd|bat|sh)$", re.I)
FOREIGN = re.compile(
    r"copyright|spdx-license-identifier|licensed under|all rights reserved|permission is hereby granted", re.I
)


def tracked(repo):
    out = subprocess.run(["git", "-C", str(repo), "ls-files", "-z"], capture_output=True, check=True)
    return [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]


def tracked_images(files):
    """git이 추적하는 그림·글꼴 파일만(작업 폴더에 있어도 추적하지 않으면 넣지 않는다)."""
    return sorted(p for p in files if IMAGE.search(p))


def foreign_code(repo, files, head_lines=40):
    hits = []
    for rel in files:
        if not CODE.search(rel):
            continue

        try:
            with open(Path(repo) / rel, encoding="utf-8", errors="replace") as handle:
                head = "".join(next(handle, "") for _ in range(head_lines))
        except OSError:
            continue

        match = FOREIGN.search(head)
        if match:
            line = next(l.strip() for l in head.splitlines() if FOREIGN.search(l))
            hits.append({"file": rel, "line": line[:160]})

    return hits


def tree_licenses(root):
    """복사해 넣은 코드 폴더 안의 라이선스 파일과 저작권 표시가 든 파일."""
    root = Path(root)
    files = [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts]
    licenses = sorted(str(p.relative_to(root)).replace("\\", "/") for p in files if LICENSE_FILE.search(p.name))
    marked = []
    for path in files:
        if not CODE.search(path.name):
            continue

        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                head = "".join(next(handle, "") for _ in range(40))
        except OSError:
            continue

        if FOREIGN.search(head):
            line = next(l.strip() for l in head.splitlines() if FOREIGN.search(l))
            marked.append({"file": str(path.relative_to(root)).replace("\\", "/"), "line": line[:160]})

    first = {}
    for rel in licenses:
        try:
            text = (root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        hint = _text_hint(text)
        first[rel] = hint or "알아보지 못함"

    return {"files": len(files), "license_files": first, "marked_files": marked}


# ---------------------------------------------------------------- 기준 빌드와의 차이

def compare(current, baseline):
    now = {r["name"].lower(): r for r in current}
    then = {r["name"].lower(): r for r in baseline}
    return {
        "only_current": sorted(now[k]["name"] + " " + now[k]["version"] for k in now.keys() - then.keys()),
        "only_baseline": sorted(then[k]["name"] + " " + then[k]["version"] for k in then.keys() - now.keys()),
        "version_differs": sorted(f"{now[k]['name']} {then[k]['version']} → {now[k]['version']}"
                                  for k in now.keys() & then.keys() if now[k]["version"] != then[k]["version"]),
        "grade_differs": sorted(f"{now[k]['name']} {then[k]['grade']} → {now[k]['grade']}"
                                for k in now.keys() & then.keys() if now[k]["grade"] != then[k]["grade"]),
    }


# ---------------------------------------------------------------- 실행

def count(rows):
    out = {g: 0 for g in "ABCD"}
    for row in rows:
        out[row["grade"]] += 1

    return out


def build(args):
    report = {"checked": CHECKED, "made": date.today().isoformat(), "python": sys.version.split()[0],
              "note": "분류는 조건문 표시 기준이며 법률 판단이 아니다. 경로는 각 묶음 기준 폴더에서 본 상대 경로."}
    home = Path(args.model_home)
    report["models"] = [model_record(home, spec) for spec in MODELS]
    report["lora"] = lora_record(home)
    report["copied_code"] = {"tools/see-through": tree_licenses(home / "tools/see-through")}
    report["main_packages"] = packages(args.main_venv)
    report["pose_packages"] = packages(args.pose_venv)
    report["bundled"] = {"main": bundled(args.main_venv), "pose": bundled(args.pose_venv)}
    files = tracked(ROOT)
    report["repo_foreign_code"] = foreign_code(ROOT, files)
    report["tracked_images"] = tracked_images(files)
    if args.baseline:
        base = Path(args.baseline)
        try:
            report["baseline"] = {
                "main": compare(report["main_packages"], packages(base / "runtime-main")),
                "pose": compare(report["pose_packages"], packages(base / "runtime-pose")),
                "python_license_file": (base / "runtime-main" / "LICENSE.txt").is_file(),
            }
        except FileNotFoundError as error:
            report["baseline"] = {"skipped": str(error)}
    else:
        report["baseline"] = {"skipped": "기준 빌드 폴더를 주지 않음"}

    report["counts"] = {"models": count(report["models"]), "main_packages": count(report["main_packages"]),
                        "pose_packages": count(report["pose_packages"])}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-home", required=True)
    parser.add_argument("--main-venv", required=True)
    parser.add_argument("--pose-venv", required=True)
    parser.add_argument("--baseline")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    report = build(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=sorted), encoding="utf-8")
    print(json.dumps(report["counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
