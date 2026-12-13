"""흐름 계층: 요청 한 건을 입력 확인부터 검토 대기까지 잇는 파이프라인과 작업 프로세스.

- 이 폴더: 생성 흐름(*_pipeline, studio_* 수명 관리, Qwen 요청, 모델 준비 흐름)
- workers/: 별도 프로세스로 띄우는 작업 스크립트(GPU·CPU 분리, `-m` 또는 파일 경로로 실행)
- live_illustration/: 저장한 그림을 움직이는 그림으로 만드는 독립 흐름

화면(ui)을 가져오지 않는다. core·infra만 가져온다(tests/test_layers.py).
"""
