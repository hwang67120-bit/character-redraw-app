"""관절 추출 도우미 — easy_dwpose가 있는 별도 파이썬(pose_python)에서 실행한다. 저장소의 다른 모듈을 가져오지 않는다.

사용: <pose_python> -I androgynous_pose_helper.py <checkpoints 폴더> <작업 목록 json>
작업 목록: [{"image": 그림 경로, "out": npz 경로}, ...]. npz에는 찾은 모든 사람의 points(N,18,2)·scores(N,18)를 저장한다
(OpenPose 순서). 이미 있는 npz는 건너뛴다.
"""
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


def main(checkpoints, jobs_path):
    import numpy as np
    from PIL import Image, ImageOps
    from easy_dwpose.body_estimation import Wholebody
    det = Wholebody(
        os.path.join(checkpoints, "yolox_l.onnx"), os.path.join(checkpoints, "dw-ll_ucoco_384.onnx"), device="cpu"
    )
    with open(jobs_path, encoding="utf-8") as f:
        jobs = json.load(f)

    for job in jobs:
        if os.path.exists(job["out"]):
            continue

        image = ImageOps.exif_transpose(Image.open(job["image"])).convert("RGB")
        points, scores = det(np.asarray(image).copy())
        points, scores = np.asarray(points, np.float32), np.asarray(scores, np.float32)
        if points.ndim != 3 or points.shape[0] == 0:
            points, scores = np.zeros((0, 18, 2), np.float32), np.zeros((0, 18), np.float32)

        np.savez(job["out"], points=points[:, :18], scores=scores[:, :18], size=np.array(image.size))
        print("pose", job["image"], points.shape[0], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
