from types import SimpleNamespace

import numpy as np

from genai_lab.core import ear_shape as es
from genai_lab.app.workers import style_redraw_worker as worker

CX, CY, R = 512, 600, 170          # 머리통(원)


def head(left="pointed", right="round", strand=False):
    """윤곽: 둥근 머리통 + 왼쪽·오른쪽 위에 귀(뾰족 = 세모, 둥긂 = 원, None = 없음). 얼굴·눈은 머리통 안."""
    import cv2
    fg = np.zeros((1024, 1024), np.uint8)
    cv2.circle(fg, (CX, CY), R, 1, -1)
    for side, kind in ((-1, left), (1, right)):
        bx, by = CX + side * 105, CY - 130                      # 귀 밑동 가운데
        if kind == "pointed":
            cv2.fillConvexPoly(
                fg, np.array([[bx - 55, by + 30], [bx + 55, by + 30], [bx + side * 25, by - 150]], np.int32), 1
            )
        elif kind == "round":
            cv2.circle(fg, (bx, by - 20), 60, 1, -1)

    if strand:
        cv2.rectangle(fg, (CX - R - 14, CY - 120), (CX - R + 6, CY + 160), 1, -1)      # 귀 옆에서 턱까지 내려오는 옆머리

    face = np.zeros_like(fg)
    cv2.ellipse(face, (CX, CY + 40), (95, 110), 0, 0, 360, 1, -1)
    eyes = np.zeros_like(fg)
    cv2.circle(eyes, (CX - 45, CY + 20), 14, 1, -1)
    cv2.circle(eyes, (CX + 45, CY + 20), 14, 1, -1)
    return fg.astype(bool), face.astype(bool), eyes.astype(bool)


def metrics(found, side):
    return es.ear_metrics(found["ears"][side], found["dome"], found["s"], found["cx"], found["centre"])


def record(left, right):
    """find_ears 결과 → measure가 내는 기록 모양(잘림 없음)."""
    found = es.find_ears(*head(left, right))
    return dict(state=found["state"], ears={side: dict(metrics(found, side), cut=False) for side in found["ears"]})


def test_finds_one_ear_on_each_side_and_tells_pointed_from_round():
    found = es.find_ears(*head())
    assert found["state"] == "measured" and sorted(found["ears"]) == ["오른쪽", "왼쪽"]
    pointed, rounded = metrics(found, "왼쪽"), metrics(found, "오른쪽")
    assert pointed["tip"] == "pointed" and pointed["tip_ratio"] < es.POINTED
    assert rounded["tip_ratio"] > pointed["tip_ratio"] + 0.15                    # 둥근 귀는 끝이 넓음
    assert pointed["height"] > rounded["height"] * 1.3                           # 세모 귀가 더 높음
    assert pointed["aspect"] > rounded["aspect"] + 0.3
    assert pointed["tilt_outward"] > 0 and rounded["tilt_outward"] > 0           # 둘 다 머리 바깥쪽으로


def test_side_hair_hanging_down_is_not_part_of_the_ear():
    plain = metrics(es.find_ears(*head()), "왼쪽")
    with_hair = metrics(es.find_ears(*head(strand=True)), "왼쪽")
    assert abs(with_hair["height"] - plain["height"]) < 0.08 and abs(with_hair["width"] - plain["width"]) < 0.12


def test_reports_no_upright_ears_and_missing_face():
    fg, face, eyes = head(left=None, right=None)
    assert es.find_ears(fg, face, eyes)["state"] == "no_upright_ears"
    assert es.find_ears(fg, np.zeros_like(face), eyes)["state"] == "face_not_found"


def test_widen_grows_the_box_upward_and_keeps_it_square():
    box = es.widen([100, 200, 300, 400])
    assert box[2] - box[0] == box[3] - box[1] and box[1] < 200 - 0.4 * 200 + 1 and box[3] >= 400
    assert (box[0] + box[2]) // 2 == 200


def test_compare_flags_round_ears_that_became_tall_pointed_ears_and_the_reverse():
    round_ears, pointed_ears = record("round", "round"), record("pointed", "pointed")
    verdict = es.compare(round_ears, pointed_ears)
    assert verdict["state"] == "changed" and verdict["reason"] == "taller_and_more_pointed" and verdict["message"]
    assert verdict["height_ratio"] >= es.TALLER and verdict["tip_change"] <= -es.TIP_CHANGE
    assert es.compare(pointed_ears, round_ears)["reason"] == "shorter_and_rounder"
    same = es.compare(pointed_ears, pointed_ears)
    assert same["state"] == "kept" and same["reason"] == "similar" and same["message"] == ""


def test_compare_handles_missing_cut_and_appearing_ears():
    none, pointed = record(None, None), record("pointed", "pointed")
    assert es.compare(none, none)["reason"] == "no_upright_ears_in_both"
    assert es.compare(none, pointed) == dict(state="changed", reason="upright_ears_appeared", message=es.MESSAGE)
    assert es.compare(pointed, none)["reason"] == "upright_ears_gone"
    assert es.compare(none, record("pointed", None))["state"] == "unmeasured"          # 한쪽만 잡힌 것은 '생김'으로 읽지 않음
    assert es.compare(dict(state="face_not_found", ears={}), pointed)["state"] == "unmeasured"
    cut = dict(state="measured", ears={side: dict(e, cut=True) for side, e in pointed["ears"].items()})
    assert es.compare(pointed, cut) == dict(state="unmeasured", reason="ears_cut", message="")


def test_measure_marks_ears_that_touch_the_picture_edge_as_cut():
    fg, face, eyes = head("pointed", "pointed")
    rgb = np.full((900, 900, 3), 200, np.uint8)
    outline_of, parts_of = (lambda crop: fg), (lambda crop: dict(face=face, eyes=eyes))
    inside, _, _ = es.measure(rgb, [300, 400, 600, 700], outline_of, parts_of)
    assert inside["state"] == "measured" and not any(e["cut"] for e in inside["ears"].values())
    top, _, _ = es.measure(
        rgb, [300, -60, 600, 240], outline_of, parts_of
    )  # 넓힌 상자가 그림 위로 나감 → 귀 끝이 그림 밖
    assert all(e["cut"] for e in top["ears"].values())


def test_combined_check_adds_shape_alarms_and_drops_score_only_alarms():
    changed = dict(state="changed", reason="taller_and_more_pointed", message=es.MESSAGE)
    similar = dict(state="kept", reason="similar", message="")
    missed = worker.combine_ear_checks(dict(state="kept", gained=[], lost=[], message=""), dict(changed))
    assert missed["state"] == "changed" and missed["raised_by"] == "shape" and missed["message"]       # 태그 검사가 놓친 것을 모양이 잡음
    false_alarm = worker.combine_ear_checks(
        dict(state="changed", gained=[], lost=["cat_ears"], message="x"), dict(similar)
    )
    assert false_alarm["state"] == "kept" and false_alarm["overruled"] and false_alarm["message"] == ""  # 점수만 약해진 경고는 모양이 같으면 내림
    new_kind = worker.combine_ear_checks(
        dict(state="changed", gained=["fox_ears"], lost=[], message="x"), dict(similar)
    )
    assert new_kind["state"] == "changed"                                                              # 새 종류가 강하게 나온 경고는 그대로
    for shape in (
        dict(state="unmeasured", reason="ears_cut", message=""),
        dict(state="kept", reason="no_upright_ears_in_both", message=""),
        dict(state="error", error="x")
    ):
        kept = worker.combine_ear_checks(
            dict(state="changed", gained=[], lost=["sheep_ears"], message="x"), dict(shape)
        )
        assert kept["state"] == "changed" and kept["shape"] == shape                                   # 모양을 못 쟀으면 태그 판정을 바꾸지 않음


def test_worker_measures_the_original_once_and_never_raises(tmp_path, monkeypatch):
    from PIL import Image
    fg, face, eyes = head("pointed", "pointed")
    calls = []
    monkeypatch.setattr(worker, "person_mask", lambda rgb, req: calls.append("outline") or fg)
    monkeypatch.setattr(worker, "figure_parts_of", lambda rgb, req: dict(face=face, eyes=eyes))
    Image.fromarray(np.full((900, 900, 3), 200, np.uint8)).save(tmp_path / "character.png")
    run = SimpleNamespace(directory=tmp_path, req={}, prepared=dict(head_close_up=dict(box=[300, 400, 600, 700])))
    rgb = np.full((900, 900, 3), 180, np.uint8)
    first = worker.candidate_ear_shape(run, rgb, [300, 400, 600, 700])
    second = worker.candidate_ear_shape(run, rgb, [300, 400, 600, 700])
    assert first["state"] == "kept" and first["reason"] == "similar" and second["state"] == "kept"
    assert (tmp_path / "ear-shape-original.json").is_file() and calls.count("outline") == 3            # 원본 1번 + 후보 2번
    broken = SimpleNamespace(
        directory=tmp_path / "missing", req={}, prepared=dict(head_close_up=dict(box=[0, 0, 10, 10]))
    )
    assert worker.candidate_ear_shape(broken, rgb, [300, 400, 600, 700])["state"] == "error"


def test_shape_words_only_for_round_ears_that_are_fully_measured():
    assert es.shape_words(record("round", "round")) in ("rounded", "small rounded")
    assert es.shape_words(record("pointed", "pointed")) == ""                    # 뾰족한 귀는 지금 문장으로도 유지됨 — 낱말을 더하지 않음
    assert es.shape_words(record(None, None)) == "" and es.shape_words(record("round", None)) == ""
    low = dict(state="measured", ears={s: dict(tip_ratio=0.5, height=0.3, cut=False) for s in ("왼쪽", "오른쪽")})
    tall = dict(state="measured", ears={s: dict(tip_ratio=0.5, height=0.5, cut=False) for s in ("왼쪽", "오른쪽")})
    assert es.shape_words(low) == "small rounded" and es.shape_words(tall) == "rounded"
    cut = dict(state="measured", ears={s: dict(tip_ratio=0.5, height=0.3, cut=True) for s in ("왼쪽", "오른쪽")})
    assert es.shape_words(cut) == ""                                             # 잘린 귀로는 낱말을 만들지 않음


def test_prompt_carries_the_shape_words_but_floppy_ears_keep_their_own_word():
    from genai_lab.core.style_redraw_prompt import compact_parts
    assert compact_parts(["ears", "tail"], {}) == "Keep original animal ears, tail (shape/count/colour/position). No wings."
    assert compact_parts(["ears", "tail"], {"ears_shape": "small rounded"}) == "Keep original small rounded animal ears, tail (shape/count/colour/position). No wings."
    assert "rounded cat ears" in compact_parts(["ears"], {"ears": "cat_ears", "ears_shape": "rounded"})
    floppy = compact_parts(["ears"], {"ears": "dog_ears", "ears_floppy": True, "ears_shape": "rounded"})
    assert "floppy dog ears" in floppy and "rounded" not in floppy


def test_prepare_measures_only_animal_ear_characters_and_the_candidate_check_reuses_it(tmp_path, monkeypatch):
    fg, face, eyes = head("round", "round")
    calls = []
    monkeypatch.setattr(worker, "person_mask", lambda rgb, req: calls.append("outline") or fg)
    monkeypatch.setattr(worker, "figure_parts_of", lambda rgb, req: dict(face=face, eyes=eyes))
    rgb = np.full((900, 900, 3), 200, np.uint8)
    assert worker.original_ear_shape(rgb, [300, 400, 600, 700], {}, ("tail",)) == dict(state="not_measured") and not calls
    assert worker.original_ear_shape(rgb, None, {}, ("ears",)) == dict(state="not_measured")
    prepared = worker.original_ear_shape(rgb, [300, 400, 600, 700], {}, ("ears",))
    assert prepared["state"] == "measured" and prepared["words"] in ("rounded", "small rounded") and calls == ["outline"]
    run = SimpleNamespace(
        directory=tmp_path, req={}, prepared=dict(ear_shape=prepared, head_close_up=dict(box=[300, 400, 600, 700]))
    )
    assert worker.ear_shape_original(run) is prepared and calls == ["outline"]                   # 준비 단계 기록을 다시 재지 않고 씀
    monkeypatch.setattr(worker, "person_mask", lambda rgb, req: (_ for _ in ()).throw(RuntimeError("boom")))
    assert worker.original_ear_shape(rgb, [300, 400, 600, 700], {}, ("ears",))["state"] == "error"   # 실패해도 준비는 계속


def test_compare_flags_much_taller_ears_even_when_the_tip_is_as_round():
    def ears(height, tip):
        return dict(
            state="measured",
            ears={side: dict(height=height, aspect=height / 0.6, tip_ratio=tip, cut=False) for side in ("왼쪽", "오른쪽")}
        )

    assert es.compare(ears(0.31, 0.49), ears(0.45, 0.46))["reason"] == "much_taller"        # 문장 시험 B seed 44: 1.44배·끝 폭 −0.03
    assert es.compare(ears(0.45, 0.46), ears(0.31, 0.49))["reason"] == "much_shorter"
    assert es.compare(ears(0.31, 0.25), ears(0.39, 0.38))["state"] == "kept"                # 캣보이: 1.26배·끝 폭 +0.13
    assert es.compare(ears(0.31, 0.49), ears(0.37, 0.43))["state"] == "kept"                # 문장 시험 B seed 43: 1.19배·−0.06


def test_tight_head_box_wraps_head_and_ears_and_maps_to_the_reference_picture():
    found = es.find_ears(*head("round", "round"))
    wide = [100, 50, 612, 562]                                   # 측정에 쓴 넓힌 상자(한 변 512 → 확대 1024의 절반 축척)
    box = es.tight_head_box(found, wide)
    assert box[2] - box[0] == box[3] - box[1]                    # 정사각형
    side = box[2] - box[0]
    assert 180 < side < 260                                      # 머리통(지름 340/2 = 170) + 귀 + 여백 — 넓힌 상자(512)보다 훨씬 작음
    assert box[1] < 50 + (CY - R) / 2 and box[3] > 50 + (CY + R) / 2 - 2          # 귀 끝부터 머리통 아래까지 들어옴
    assert es.canvas_box_to_reference([247, 22, 541, 317], [150, 0, 618, 1024], (688, 1504)) == [143, 32, 575, 466]


def test_head_reference_is_read_only_when_the_prepared_record_asks_for_it(tmp_path):
    from PIL import Image
    Image.new("RGB", (64, 96), "white").save(tmp_path / "character.png")
    reference, references = worker.load_references(tmp_path, {}, dict(with_garment=False))
    assert len(references) == 1                                                                  # 앱 기본: 캐릭터 한 장
    Image.new("RGB", (48, 48), "blue").save(tmp_path / "head-reference.png")
    reference, references = worker.load_references(
        tmp_path, {}, dict(with_garment=False, head_reference=dict(file="head-reference.png"))
    )
    assert [im.size for im in references] == [(64, 96), (48, 48)]                                # 머리 확대는 맨 뒤
    import json
    roles = json.loads((tmp_path / "generation-reference-roles.json").read_text(encoding="utf-8"))["roles"]
    assert [(r["image"], r["role"]) for r in roles] == [(1, "character"), (2, "head_close_up")]
    with __import__("pytest").raises(FileNotFoundError):
        worker.load_references(tmp_path, {}, dict(with_garment=False, head_reference=dict(file="missing.png")))


def ear(height, tip, up=1.5, out=1.0, cut=False):
    return dict(height=height, aspect=height / 0.6, tip_ratio=tip, root_up=up, root_out=out, cut=cut)


def pair(left, right, state="measured"):
    return dict(state=state, ears={k: v for k, v in (("왼쪽", left), ("오른쪽", right)) if v is not None})


def test_each_ear_is_compared_with_the_same_side_so_opposite_changes_do_not_cancel():
    # 코덱스 지적(12/02): 평균끼리 비교하면 왼쪽이 길어지고 오른쪽이 짧아진 것이 상쇄됨
    original = pair(ear(0.40, 0.40), ear(0.40, 0.40))
    lopsided = pair(ear(0.60, 0.30), ear(0.27, 0.50))             # 평균 높이 0.435(1.09배)·끝 폭 평균 그대로
    verdict = es.compare(original, lopsided)
    assert verdict["state"] == "changed" and verdict["sides"]["왼쪽"]["reason"] == "taller_and_more_pointed" and verdict["sides"]["오른쪽"]["reason"] == "shorter_and_rounder"
    one_side = es.compare(original, pair(ear(0.40, 0.40), ear(0.60, 0.30)))
    assert one_side["state"] == "changed" and one_side["sides"]["왼쪽"]["state"] == "kept"      # 한쪽만 바뀌어도 바뀜


def test_one_measurable_ear_is_not_enough_to_say_kept():
    # G43 seed 45·47·49: 왼쪽 귀가 그림 밖으로 잘렸는데 오른쪽 귀 하나로 '유지'가 나왔음
    original = pair(ear(0.44, 0.25), ear(0.48, 0.21))
    cut = es.compare(original, pair(ear(0.50, 0.36, cut=True), ear(0.54, 0.22)))
    assert cut["state"] == "unmeasured" and cut["reason"] == "one_side_unmeasured" and cut["sides"]["왼쪽"] == dict(state="unmeasured", reason="cut")
    missing = es.compare(original, pair(None, ear(0.50, 0.22)))
    assert missing["state"] == "unmeasured" and missing["sides"]["왼쪽"]["reason"] == "missing_in_result"
    still_changed = es.compare(original, pair(None, ear(0.80, 0.10)))
    assert still_changed["state"] == "changed"                    # 잴 수 있는 한쪽이 바뀌었으면 바뀜
    shape = dict(cut)
    record = worker.combine_ear_checks(dict(state="changed", gained=[], lost=["cat_ears"], message="x"), shape)
    assert record["state"] == "changed"                           # 판정 불가로는 태그 검사의 경고를 내리지 않음


def test_ears_that_moved_far_on_the_head_are_flagged_but_small_shifts_are_not():
    original = pair(ear(0.40, 0.40, up=1.5, out=1.0), ear(0.40, 0.40, up=1.5, out=1.0))
    same_shape_moved = pair(ear(0.40, 0.40, up=0.9, out=1.0), ear(0.40, 0.40, up=1.0, out=1.0))
    verdict = es.compare(original, same_shape_moved)
    assert verdict["state"] == "changed" and verdict["reason"] == "ears_moved" and verdict["root_up_change"] == -0.55
    small = es.compare(original, pair(ear(0.40, 0.40, up=1.2, out=0.9), ear(0.40, 0.40, up=1.25, out=1.15)))
    assert small["state"] == "kept" and small["root_up_change"] == -0.28          # 그림체·고개 방향 차이로 생기는 정도는 유지
    turned = es.compare(original, pair(ear(0.40, 0.40, up=1.5, out=0.5), ear(0.40, 0.40, up=1.5, out=1.5)))
    assert turned["state"] == "kept" and turned["root_out_change"] == 0.0         # 고개가 돌아 좌우가 반대로 움직인 것은 평균에서 상쇄


def test_root_position_is_measured_in_head_coordinates():
    found = es.find_ears(*head("pointed", "pointed"))
    assert found["eye_frame"] is not None
    left = es.ear_metrics(
        found["ears"]["왼쪽"], found["dome"], found["s"], found["cx"], found["centre"], found["eye_frame"]
    )
    right = es.ear_metrics(
        found["ears"]["오른쪽"], found["dome"], found["s"], found["cx"], found["centre"], found["eye_frame"]
    )
    assert left["root_up"] > 1.0 and abs(left["root_up"] - right["root_up"]) < 0.15 and abs(left["root_out"] - right["root_out"]) < 0.15     # 좌우 대칭인 머리
    assert "root_up" not in es.ear_metrics(
        found["ears"]["왼쪽"], found["dome"], found["s"], found["cx"], found["centre"]
    )  # 눈 기준을 못 잡으면 재지 않음
