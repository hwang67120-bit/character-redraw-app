"""중성 체형 경로 일관성 검사(2026-11-23, 사용자 '배포 준비 — 학습한 중성 모델까지 결과 일관되게 나오는지 확인도').

배포 결정(11/11): 다른 PC에 설치해도 같은 결과가 나와야 하고, 고정 입력·seed로 그려 기준과 비교하는 '설치 확인 기능'으로 잰다.
중성 LoRA(2차 1600)는 아직 앱에 연결하지 않았으므로(몸 보존·체형 조절은 안전 설계 승인 뒤) 앱과 따로 도는 검사로 만든다.

사례(고정): 지원 범위(docs/SUPPORT_RANGE.md)에 든 것만 — 헐렁한 상의 직접 생성·옷 갈아입히기. 그림체만 1장은 기준선.
    style-hoodie-6003     그림체만, 오버핏 후드 직접 생성
    lora-hoodie-6003      + 2차 1600, 같은 문장·seed
    lora-knit-6000        + 2차 1600, 헐렁한 니트 직접 생성
    style-original-6001   그림체만, 오리지널 평상복(갈아입히기 입력)
    lora-redress-6001     + 2차 1600, 위 원본을 후드로 갈아입히기(dress_prompt, seed 42)
판정: 같은 PC·같은 설치 → 픽셀 동일(identical)이어야 한다(D-223·11/12 배포6과 같은 기준).
      다른 그래픽카드 → 픽셀 동일은 보장 못 함(11/11) → 평균 차이·바뀐 픽셀 비율이 작으면 similar,
      그리고 체형 태그(small_breasts·medium_breasts)가 기준과 크게 다르지 않아야 한다(체형이 바뀌면 different).
"""
import hashlib
from pathlib import Path

import numpy as np

LORA_NAME = "v2s1600"
LORA_SHA = "33ff23b77a177253971b3a88cac000402b991f2d3121db8aa1327c673db71176"   # 중성 LoRA 2차 1600단계
REDRESS_SEED = 42
CASES = (
    dict(name="style-hoodie-6003", kind="direct", seed=6003, outfit="hoodie", lora=False),
    dict(name="lora-hoodie-6003", kind="direct", seed=6003, outfit="hoodie", lora=True),
    dict(name="lora-knit-6000", kind="direct", seed=6000, outfit="knit", lora=True),
    dict(name="style-original-6001", kind="original", seed=6001, outfit=None, lora=False),
    dict(name="lora-redress-6001", kind="redress", seed=6001, outfit="hoodie", lora=True, source="style-original-6001"),
)
BODY_TAGS = ("flat_chest", "small_breasts", "medium_breasts", "abs")
# 다른 그래픽카드 허용치(잠정, PC방 확인 때 실제 값으로 다시 본다)
SIMILAR_MEAN_ABS = 4.0      # 0~255 평균 절대 차이
SIMILAR_CHANGED = 0.08      # 16단계 넘게 바뀐 픽셀 비율
CHANGED_LEVEL = 16
BODY_TAG_DELTA = 0.15       # small_breasts·medium_breasts 차이 상한


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_images(reference, current):
    """두 그림(PIL)의 픽셀 비교. 크기가 다르면 다른 그림."""
    a = np.asarray(reference.convert("RGB"), np.int16)
    b = np.asarray(current.convert("RGB"), np.int16)
    if a.shape != b.shape:
        return dict(identical=False, same_size=False)

    diff = np.abs(a - b)
    return dict(identical=bool(not diff.any()), same_size=True, mean_abs=round(float(diff.mean()), 3),
                max_abs=int(diff.max()), changed_fraction=round(float((diff.max(-1) > CHANGED_LEVEL).mean()), 5))


def verdict(pixels, reference_tags=None, current_tags=None):
    """identical / similar / different 와 이유."""
    if not pixels.get("same_size"):
        return "different", "크기가 다름"
    if pixels["identical"]:
        return "identical", "픽셀 동일"

    reasons = []
    if pixels["mean_abs"] > SIMILAR_MEAN_ABS:
        reasons.append(f"평균 차이 {pixels['mean_abs']} > {SIMILAR_MEAN_ABS}")
    if pixels["changed_fraction"] > SIMILAR_CHANGED:
        reasons.append(f"바뀐 픽셀 {pixels['changed_fraction']:.3f} > {SIMILAR_CHANGED}")

    if reference_tags and current_tags:
        for tag in ("small_breasts", "medium_breasts"):
            delta = abs(float(current_tags.get(tag, 0)) - float(reference_tags.get(tag, 0)))
            if delta > BODY_TAG_DELTA:
                reasons.append(f"{tag} 차이 {delta:.2f} > {BODY_TAG_DELTA}")

    if reasons:
        return "different", "; ".join(reasons)

    return "similar", "허용치 안(다른 그래픽카드면 정상)"


def overall(results):
    """사례별 판정 묶음 → 전체 판정(가장 나쁜 것)."""
    order = {"identical": 0, "similar": 1, "different": 2, "missing": 3}
    worst = max((r["verdict"] for r in results.values()), key=lambda v: order[v], default="missing")
    return worst
