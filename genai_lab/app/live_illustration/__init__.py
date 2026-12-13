"""살아 있는 일러스트(부가 기능): 저장한 그림 한 장 → 5초(또는 5초 단위) 반복 영상.

이미지 생성 흐름과 따로 실행한다. 설계: docs/LIVE_ILLUSTRATION_DESIGN.md
단계(작업 프로세스로 하나씩, worker.py):
  prepare (CPU)  관절·전경·부위 분할 → 상반신 자르기, 움직임 가중치(머리카락·앞머리·고개·숨·옷자락·장신구)
  eyes    (GPU)  감은 눈 그림을 FLUX로 그리고 자동 검사(덜 감김·윙크·눈물·손·웃는 눈) → 통과 2장 중 볼이 깨끗한 쪽
  paste   (CPU)  감은 눈을 눈 주변에만 붙임(정렬·다중 대역 합성·눈꺼풀 톤 맞춤)
  render  (CPU)  프레임 → live.mp4, live.gif
진입점: pipeline.run_live_illustration
"""
