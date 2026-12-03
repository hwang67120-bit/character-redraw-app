"""개발 PC에만 있는 경로(공개 묶음에 넣지 않는 지역 설정 파일).

경로를 정하는 순서(배포 단계 6번):
  1. 모델 폴더(GENAI_MODEL_HOME)와 설치 폴더(GENAI_APP_HOME) — model_home.py, app_home.py가 맡는다(바뀌지 않음).
  2. 개발용 지역 설정 파일 하나 — 저장소 최상위 `local.dev.json`(git이 추적하지 않는다) 또는 GENAI_LOCAL_DEV가 가리키는 파일.
  3. 둘 다 없으면 경로를 지어내지 않는다. 없는 자리(`모델 폴더 미설정/…`)를 돌려주어 기존 검사가 '모델 폴더가 정해지지 않았다'는 안내로 멈추게 한다.

지역 설정 파일 모양(예시: `local.dev.example.json`):
  {"genai_cache": "X:/your-cache-folder", "proportion_sketch_root": "X:/…"}
설정 파일(configs/*.yaml, *.json)의 문자열은 `${genai_cache}/huggingface`처럼 쓰고, 읽을 때 expand()로 펼친다.
개발 PC에서는 펼친 결과가 예전에 박혀 있던 경로 문자열과 글자까지 같다(슬래시 그대로 이어 붙인다).
"""
import json
import os
import re
from pathlib import Path

ENV = "GENAI_LOCAL_DEV"
ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "local.dev.json"
UNSET = "모델 폴더 미설정"
KEYS = {"genai_cache", "proportion_sketch_root"}
TOKEN = re.compile(r"\$\{([a-z_]+)\}")


def settings_file():
    value = os.environ.get(ENV, "").strip()
    return Path(value) if value else FILE


def settings():
    """지역 설정(없으면 빈 묶음). 모르는 항목이나 상대 경로가 있으면 알기 쉬운 오류."""
    path = settings_file()
    if not path.is_file():
        return {}

    try:
        values = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise ValueError(f"개발용 지역 설정 파일이 JSON이 아닙니다: {path} ({error})")

    if not isinstance(values, dict):
        raise ValueError(f"개발용 지역 설정 파일은 항목 묶음이어야 합니다: {path}")

    unknown = set(values) - KEYS
    if unknown:
        raise ValueError(f"개발용 지역 설정 파일에 모르는 항목이 있습니다: {', '.join(sorted(unknown))}")

    for key, value in values.items():
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"개발용 지역 설정 '{key}'는 절대 경로 글자여야 합니다: {value!r}")

    return values


def dev_str(key, *parts):
    """지역 설정의 경로 + 하위 경로(슬래시로 잇는다). 설정이 없으면 없는 자리 `모델 폴더 미설정/<key>/…`."""
    if key not in KEYS:
        raise KeyError(key)

    base = settings().get(key)
    head = base.rstrip("/\\") if base else f"{UNSET}/{key}"
    return "/".join([head, *[p.strip("/\\") for p in parts if p]])


def dev_path(key, *parts):
    return Path(dev_str(key, *parts))


def configured(key):
    """지역 설정에 그 항목이 있는가(시험·안내용)."""
    return key in settings()


def expand(value):
    """설정 값 안의 `${key}`를 지역 설정 경로로 펼친다(묶음·목록은 안쪽까지). 다른 값은 그대로."""
    if isinstance(value, str):
        if "${" not in value:
            return value

        return TOKEN.sub(lambda m: dev_str(m.group(1)), value)

    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]

    return value
