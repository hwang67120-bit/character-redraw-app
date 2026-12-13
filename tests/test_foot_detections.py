from genai_lab.core.style_redraw_anatomy import split_foot_detections


def pose(
    wrists=((337, 691), (664, 700)),
    knees=((443, 966), (595, 964)),
    ankles=((464, 1232), (641, 1241)),
    feet=True,
    people=1,
    low=()
):
    """서 있는 사람 한 명의 관절 기록(1024×1360 그림 좌표). low = 점수를 낮출 관절 번호."""
    points = [[0.0, 0.0] for _ in range(24)]
    scores = [0.9] * 24
    points[4], points[7] = list(wrists[0]), list(wrists[1])
    points[9], points[12] = list(knees[0]), list(knees[1])
    points[10], points[13] = list(ankles[0]), list(ankles[1])
    for i, p in zip(range(18, 24), ((635, 1325), (679, 1319), (641, 1260), (379, 1300), (371, 1283), (491, 1253))):
        points[i] = list(p)
        if not feet:
            scores[i] = 0.1

    for i in low:
        scores[i] = 0.1

    return dict(points=[points] * people, scores=[scores] * people, state="observed")


HANDS = [([616, 700, 689, 821], None, 0.79), ([304, 695, 365, 817], None, 0.78)]
FOOT = ([609, 1224, 691, 1353], None, 0.69)               # K1 + 반바지 옷: 화면 맨 아래 오른발에 잡힌 '손'


def test_a_hand_box_on_a_bare_foot_is_not_counted_as_a_hand():
    hands, feet = split_foot_detections(HANDS + [FOOT], pose())
    assert hands == HANDS and feet == [FOOT]
    hands, feet = split_foot_detections(HANDS + [FOOT], pose(feet=False))        # 발 점이 약해도 발목으로 판단
    assert feet == [FOOT]


def test_boxes_stay_hands_when_the_evidence_is_incomplete():
    boxes = HANDS + [FOOT]
    assert split_foot_detections(boxes, pose(people=2)) == (boxes, [])            # 사람이 둘이면 누구의 발인지 알 수 없음
    assert split_foot_detections(boxes, pose(low=(9,))) == (boxes, [])            # 무릎이 안 보임
    assert split_foot_detections(boxes, pose(low=(4,))) == (boxes, [])            # 손목이 안 보임 — 그 손이 발 근처에 있을 수도 있음
    assert split_foot_detections(boxes, None) == (boxes, []) and split_foot_detections(boxes, {}) == (boxes, [])
    assert split_foot_detections(None, pose()) == ([], [])


def test_a_hand_touching_the_foot_or_a_box_above_the_knees_stays_a_hand():
    touching = pose(wrists=((337, 691), (650, 1250)))                             # 한 손이 발을 만지는 자세
    assert split_foot_detections(HANDS[:1] + [FOOT], touching)[1] == []
    thigh = ([430, 880, 500, 960], None, 0.7)                                     # 허벅지 옆의 손(무릎보다 위)
    assert split_foot_detections(HANDS + [thigh], pose())[1] == []
    far = ([60, 1230, 130, 1340], None, 0.6)                                      # 발 높이지만 발에서 먼 자리(배경 오검출)는 발로 보지 않음
    assert split_foot_detections(HANDS + [far], pose())[1] == []
