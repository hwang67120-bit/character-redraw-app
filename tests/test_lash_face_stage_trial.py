import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_face_stage_trial as ft  # noqa: E402


def test_face_sentence_points_to_original_image_2():
    s = ft.face_sentence()
    assert "Image 1" not in s and s.count("image 2") == 2
    assert "darkest shade of the lash colour of the character in image 2" in s
    assert s.replace("from image 2.", "from Image 1.").replace(
        "the darkest shade of the lash colour of the character in image 2", "the darkest shade of the original lash colour") == ft.LASH_SENTENCE


def test_patched_prompt_reaches_face_stage_imports(monkeypatch):
    import genai_lab.core.face_detail as fd
    monkeypatch.setattr(fd, "PROMPT", ft.face_prompt())
    from genai_lab.core.face_detail import PROMPT as seen          # style_redraw_worker.detail_faces가 부를 때와 같은 방식
    assert seen.endswith(ft.face_sentence())
    src = Path(fd.__file__).read_text(encoding="utf-8")
    assert '{PROMPT}' in src                                    # detail_face가 모듈 전역 PROMPT를 그때그때 읽음
