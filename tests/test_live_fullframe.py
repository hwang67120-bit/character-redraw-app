"""원본 구도 유지: 전체 영역, 종횡비, 카메라 및 가장자리 회귀 시험."""
import json
import numpy as np
import pytest
from PIL import Image
from genai_lab.app.live_illustration.prepare import full_frame_layout, to_canvas


@pytest.mark.parametrize("size", [(1024, 1360), (1360, 1024), (512, 512), (700, 400), (400, 2000)])
def test_layout_preserves_whole_image_and_aspect(size):
    plan = full_frame_layout(size)
    assert plan["crop"] == [0, 0, *size]
    assert plan["camera_motion"] is False
    for key in ("canvas_size", "output_size"):
        w, h = plan[key]
        assert abs(h - w * size[1] / size[0]) <= 6  # 짝수 출력 반올림 한계

    assert max(plan["canvas_size"]) <= 960
    points = np.array([[0, 0], [size[0], size[1]]])
    mapped = to_canvas(points, (0, 0, *size), plan["canvas_size"][0])
    assert np.allclose(mapped[0], [0, 0])
    assert mapped[1, 0] == plan["canvas_size"][0]


@pytest.mark.parametrize("size", [(64, 96), (96, 64)])
@pytest.mark.parametrize("moving", [False, True])
def test_render_keeps_edges_feet_and_ignores_stale_closed_image(tmp_path, monkeypatch, size, moving):
    from genai_lab.app.live_illustration import render as module, constants as C
    w, h = size
    yy, xx = np.mgrid[:h, :w]
    rgb = np.stack([xx * 2, yy * 2, np.full_like(xx, 100)], axis=-1).astype(np.uint8)
    rgb[:3] = [230, 20, 10]
    rgb[-3:] = [10, 230, 20]  # 발끝 대신 아래 가장자리 표식
    Image.fromarray(rgb).save(tmp_path / "crop.png")
    Image.new("RGB", size, "magenta").save(tmp_path / "closed.png")
    (tmp_path / "request.json").write_text("{}", encoding="utf-8")
    plan = full_frame_layout(size)
    plan.update(face_width=20, face_cx=w / 2, output_scale=1)
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    np.save(tmp_path / "alpha.npy", np.ones((h, w), np.float32))
    weights = {key: np.full((h, w), float(moving), np.float32)
               for key in ("hair", "head", "breath", "cloth", "bangs", "ear")}
    np.savez(tmp_path / "weights.npz", **weights, ear_pivots=np.empty((0, 2)), neck=[w / 2, h / 3])
    monkeypatch.setattr(C, "FPS", 4)
    monkeypatch.setattr(C, "BASE_SECONDS", 1.0)
    monkeypatch.setattr(C, "CLOSED_EYES", False)
    monkeypatch.setattr(module, "encode", lambda *args: None)
    result = module.render(tmp_path, seconds=1)
    assert result["size"] == list(size) and result["closed_eyes"] is False
    assert result["camera_motion"] is False
    frames = sorted(tmp_path.glob("frames/*.png"))
    assert len(frames) == 4
    for path in frames:
        frame = np.asarray(Image.open(path))
        assert np.array_equal(frame[0], rgb[0]) and np.array_equal(frame[-1], rgb[-1])
        assert np.array_equal(frame[:, 0], rgb[:, 0]) and np.array_equal(frame[:, -1], rgb[:, -1])
        if not moving:
            assert np.array_equal(frame, rgb)
