"""남성·중성·여성 체형 '제안' 분류기(2026-11-19, 학습 전 — 자료가 모이면 실행).

용도: 사용자가 원본 체형을 고르는 칸(11/14 체형 확인)을 미리 채우는 '제안'만 한다. 최종 결정은 사용자(D-198: 태그만으로 성별을 정하지 않음).
일러스트 캐릭터 전용. 실사 사진·어려 보이는 그림·노출 그림은 자료 사전 검사(body_class_dataset)에서 빠진 것만 쓴다.

특징: 앱 태그 분석기(wd-vit-tagger-v3, CPU)의 일반 태그 점수 전체(약 1만 개)를 그대로 특징으로 쓴다. 새 모델을 내려받지 않는다.
학습: 다항 로지스틱 회귀(class_weight=balanced). 같은 그림·축소판 묶음은 같은 쪽(학습/검증)에만 들어가게 나눠 정확도를 부풀리지 않는다.
앱 쪽 예측은 저장한 가중치로 numpy만 써서 계산한다(scikit-learn은 학습할 때만 필요).

자료 기준(사용자·Claude 11/19): 중성 약 500장 중심 + 경계용 반대 예(가는 남성·평평한 가슴의 여성) 각 150~250장.
한 분류라도 MIN_PER_CLASS 미만이면 학습하지 않는다.
"""
import json
from pathlib import Path

import numpy as np

CLASSES = ("남성", "중성", "여성")
MIN_PER_CLASS = 30
UNSURE_BELOW = 0.6              # 가장 높은 확률이 이보다 낮으면 '모름'으로 제안하지 않는다
FOLDS = 5


def score_vector(raw_general_scores):
    """태그 분석기 결과(raw_general_scores: (이름, 점수) 튜플, 라벨 순서)를 (이름 목록, 벡터)로."""
    names = [name for name, _ in raw_general_scores]
    return names, np.asarray([score for _, score in raw_general_scores], dtype=np.float32)


def duplicate_groups(hashes, threshold=6):
    """평균 해시(불리언 배열) 목록 → 같은 그림·축소판끼리 같은 묶음 번호."""
    groups = list(range(len(hashes)))

    def find(i):
        while groups[i] != i:
            groups[i] = groups[groups[i]]
            i = groups[i]

        return i

    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if int(np.count_nonzero(hashes[i] != hashes[j])) <= threshold:
                groups[find(j)] = find(i)

    return [find(i) for i in range(len(hashes))]


def train(features, labels, groups, tag_names):
    """학습과 묶음 단위 교차 검증. 반환: (모델 dict, 보고 dict). 자료가 부족하면 ValueError."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    X, y, groups = np.asarray(features, np.float32), np.asarray(labels), np.asarray(groups)
    counts = {c: int((y == c).sum()) for c in CLASSES}
    short = [c for c, n in counts.items() if n < MIN_PER_CLASS]
    if short:
        raise ValueError(f"자료 부족: {', '.join(short)} — 분류마다 {MIN_PER_CLASS}장 이상 필요 ({counts})")

    def model():
        return LogisticRegression(class_weight="balanced", C=1.0, max_iter=3000)

    folds = min(FOLDS, len(set(groups)), min(counts.values()))
    predicted = np.empty(len(y), dtype=object)
    for train_idx, test_idx in StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0).split(X, y, groups):
        fitted = model().fit(X[train_idx], y[train_idx])
        predicted[test_idx] = fitted.predict(X[test_idx])

    matrix = confusion_matrix(y, predicted, labels=list(CLASSES)).tolist()
    recall = {c: round(matrix[i][i] / max(1, sum(matrix[i])), 3) for i, c in enumerate(CLASSES)}
    final = model().fit(X, y)
    order = [list(final.classes_).index(c) for c in CLASSES]
    weights = dict(classes=list(CLASSES), tags=list(tag_names), coef=final.coef_[order].tolist(),
                   intercept=final.intercept_[order].tolist())
    report = dict(counts=counts, folds=folds, confusion=matrix, recall=recall,
                  accuracy=round(float((predicted == y).mean()), 3), groups=int(len(set(groups))),
                  note="교차 검증은 같은 그림 묶음을 나눠 계산. 캐릭터 단위 분리는 파일명에 캐릭터 정보가 없어 못 함.")
    return weights, report


def predict(weights, raw_general_scores):
    """저장한 가중치로 확률을 계산한다(numpy만). 반환: dict(suggestion 또는 None, probabilities)."""
    names, vector = score_vector(raw_general_scores)
    if names != weights["tags"]:
        raise ValueError("태그 분석기 라벨이 학습 때와 다릅니다.")

    logits = np.asarray(weights["coef"]) @ vector + np.asarray(weights["intercept"])
    logits = logits - logits.max()
    probabilities = np.exp(logits) / np.exp(logits).sum()
    best = int(np.argmax(probabilities))
    return dict(suggestion=weights["classes"][best] if probabilities[best] >= UNSURE_BELOW else None,
                probabilities={c: round(float(p), 3) for c, p in zip(weights["classes"], probabilities)},
                user_confirmation_required=True)


def build_and_train(root, output, tagger=None):
    """사전 검사를 통과한 그림만 모아 학습한다. output에 model.json·report.json을 쓴다."""
    from PIL import Image
    from genai_lab.experiments.body_class_dataset import average_hash, judge, list_images
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if tagger is None:
        from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings, WdTagSession
        tagger = WdTagSession(ClothingDesignAnalysisSettings(local_files_only=True))

    features, labels, hashes, used, skipped, tag_names = [], [], [], [], 0, None
    for folder, path in list_images(root):
        try:
            with Image.open(path) as opened:
                image = opened.convert("RGB")

            raw = tagger.analyze(image).raw_general_scores
        except Exception:
            skipped += 1
            continue

        scores = dict(raw)
        state, _, _ = judge(scores, image.size, folder)
        if state != "usable":
            skipped += 1
            continue

        names, vector = score_vector(raw)
        tag_names = tag_names or names
        features.append(vector)
        labels.append(folder)
        hashes.append(average_hash(image))
        used.append(str(path))

    groups = duplicate_groups(hashes)
    weights, report = train(features, labels, groups, tag_names or [])
    report.update(used=len(used), skipped=skipped)
    (output / "model.json").write_text(json.dumps(weights), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys
    from datetime import datetime
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/body-class-model") / datetime.now().strftime("train-%Y%m%d-%H%M%S")
    print(json.dumps(build_and_train(root, out), ensure_ascii=False, indent=2))
