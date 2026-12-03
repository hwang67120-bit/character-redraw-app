# 고지 (초안) — 함께 쓰는 모델·라이브러리·실행 환경

> 이 문서는 초안이며 법률 자문이 아닙니다. 근거는 개발 저장소의 법적 점검표(2026-11-11 조사, 11/12 결정 반영)입니다.
> '원문 확인 필요'로 표시한 항목은 조건 원문을 아직 확인하지 못한 것입니다. 추측으로 채우지 않았습니다.

## 1. 이 프로젝트의 코드

MIT — `LICENSE`, Copyright (c) 2026 hwang67120-bit. 아래의 모델·라이브러리·실행 환경은 각자의 조건을 따릅니다.

## 2. 모델 (실행 묶음에 넣지 않습니다 — 사용자가 따로 준비합니다)

| 구성 요소 | 원본 저장소(리비전) | 저작권자(근거에 적힌 이름) | 조건 | 비고 |
|---|---|---|---|---|
| FLUX.2-klein-4B, 4비트 저장본(바꾼 판) | black-forest-labs/FLUX.2-klein-4B (e7b7dc27) | Black Forest Labs | Apache-2.0 | 4비트로 줄여 저장한 판입니다(Apache-2.0 4조: 바꿨음을 알림) |
| 그림체 LoRA(+1000) | 직접 학습 | hwang67120-bit | Apache-2.0 | 학습 바탕 FLUX.2-klein-base-4B(Apache-2.0), 학습 자료는 Qwen-Image-2512(Apache-2.0)로 직접 그린 오리지널 성인 캐릭터 23장 |
| WD ViT 태거 v3 | SmilingWolf/wd-vit-tagger-v3 (7f6b584d) | SmilingWolf | Apache-2.0 | |
| anime-seg | skytnt/anime-seg (493cb608) | skytnt | Apache-2.0 | |
| l2d_sam, see-through 코드 | 24yearsold/l2d_sam_iter2 (0b060831) | 24yearsold(see-through 저자) | Apache-2.0 | see-through 안의 다른 사람 코드(Meta SAM·DINOv2, Depth Anything V2, Marigold, LayerDiffuse)는 원문 확인 필요 |
| DWPose 관절, YOLOX-L | yzd-v/DWPose(추정) | yzd-v, Megvii | Apache-2.0(모델 카드) | 받은 곳 기록 없음 — 원문 확인 필요 |
| 머리 검출 | deepghs/anime_head_detection (06604fee) | deepghs | MIT(모델 카드) | **재배포하지 않고 원본에서 받음.** 원문 파일 없음·학습 도구 조건 미확인 — 원문 확인 필요 |
| 손 검출 | deepghs/anime_hand_detection (dba2c5be) | deepghs | OpenRAIL(모델 카드) | **재배포하지 않고 원본에서 받음.** 사용 제한 조항을 따릅니다. 어느 판의 OpenRAIL인지 원문 확인 필요 |

그림체 LoRA의 배포 조건은 2026-11-13 Apache-2.0으로 확정했습니다. Copyright (c) 2026 hwang67120-bit. 모델 저장소의 LICENSE·NOTICE 및 원본 고지를 함께 보존해야 합니다. 이 허락은 배포자가 허락할 수 있는 권리 범위에 적용되며, 학습 자료나 결과물에 포함될 수 있는 제3자 권리를 대신 허락하지 않습니다. 추가 학습 23장의 출처 기록은 확인했지만, 초기 500단계 학습 전체의 권리 검증 완료를 뜻하지는 않습니다.

## 3. 실행 환경 안에 든 다른 프로그램

| 구성 요소 | 저작권자 | 조건 | 비고 |
|---|---|---|---|
| CPython 3.12.10(내장형) | Python Software Foundation | PSF-2.0 | python.org 공식 내장형 배포판 그대로 |
| NVIDIA CUDA·cuDNN(torch 안) | NVIDIA Corporation | NVIDIA 재배포 조건 | 원문 확인 필요 |
| Qt 6 / PySide6 | The Qt Company | LGPL-3.0(선택 시) | DLL을 따로 둔 채 배포(바꿔 끼울 수 있음). 패키지 안에 LGPL 원문이 없어 원문 확인 필요 |
| FFmpeg(opencv·Qt 안) | FFmpeg 개발자들 | LGPL-2.1 이상 | opencv 고지 파일 기준 |
| ONNX Runtime | Microsoft Corporation | MIT | ThirdPartyNotices 포함 |
| Intel OpenMP(torch 안) | Intel | Intel 재배포 조건 | 원문 확인 필요 |

## 4. 파이썬 패키지 (실행 환경 두 벌: 주 87개, 관절 43개 — 같은 이름은 한 줄)

'고지' = 허용 조건으로 고지만 넣으면 되는 것, '조건 있음' = MPL·LGPL 등 조건을 지켜야 하는 것, '원문 확인 필요' = 라이선스 파일이 없거나 다른 조건이 섞인 것.
저작권자 칸은 패키지 메타데이터의 작성자 칸입니다.

| 이름 | 판 | 저작권자·작성자 | 조건 표시 | 상태 |
|---|---|---|---|---|
| accelerate | 1.15.0 | The Hugging Face team | Apache | 고지 |
| antlr4-python3-runtime | 4.9.3 | Eric Vergnaud, Terence Parr, Sam Harwell | BSD | 원문 확인 필요 |
| anyio | 4.15.1 | Alex Grönholm | MIT | 고지 |
| bitmath | 2.1.1 | Tim Case | MIT License | 고지 |
| bitsandbytes | 0.50.2 | Tim Dettmers | MIT | 고지 |
| bracex | 3.0.1 | Isaac Muse | MIT | 고지 |
| certifi | 2026.7.22 | Kenneth Reitz | MPL-2.0 | 조건 있음 |
| charset-normalizer | 3.5.2 | Ahmed R. TAHRI | MIT | 고지 |
| cloudpickle | 3.1.2 | The cloudpickle developer team | BSD-3-Clause | 고지 |
| colorama | 0.4.6 | Jonathan Hartley | BSD License | 고지 |
| coloredlogs | 15.0.1 | Peter Odding | MIT | 고지 |
| contourpy | 1.3.2 | Ian Thomas | BSD 3-Clause License | 고지 |
| cycler | 0.12.1 | Thomas A Caswell | Copyright (c) 2015, matplotlib project | 고지 |
| deprecation | 2.1.0 | Brian Curtin | Apache 2 | 고지 |
| dghs-imgutils | 0.19.0 | narugo1992, 7eu7d7 | MIT | 고지 |
| diffusers | 0.38.0 | The Hugging Face team (past and future) with the help of all | Apache 2.0 License | 고지 |
| easy_dwpose | 1.0.2 | (메타데이터에 없음) |  | 원문 확인 필요 |
| einops | 0.8.2 | Alex Rogozhnikov | MIT | 고지 |
| exceptiongroup | 1.3.1 | Alex Grönholm | MIT License | 고지 |
| filelock | 3.32.3, 4.1.0 | (메타데이터에 없음) | MIT | 고지 |
| flatbuffers | 25.12.19 | Derek Bailey | Apache 2.0 | 원문 확인 필요 |
| fonttools | 4.65.0 | Just van Rossum | MIT | 고지 |
| fsspec | 2026.7.0, 2026.9.0 | (메타데이터에 없음) | BSD-3-Clause | 고지 |
| gguf | 0.19.0 | GGML | MIT License | 고지 |
| h11 | 0.16.0 | Nathaniel J. Smith | MIT | 고지 |
| hbutils | 0.14.2 | HansBug | Apache License, Version 2.0 | 고지 |
| hfutils | 0.13.0 | narugo1992 | Apache License, Version 2.0 | 고지 |
| httpcore | 1.0.9 | Tom Christie | BSD-3-Clause | 고지 |
| httpx | 0.28.1 | Tom Christie | BSD-3-Clause | 고지 |
| huggingface_hub | 0.24.7, 0.36.2 | Hugging Face, Inc. | Apache | 고지 |
| humanfriendly | 10.0 | Peter Odding | MIT | 고지 |
| idna | 3.20 | Kim Davies | BSD-3-Clause | 고지 |
| ImageIO | 2.38.0 | ImageIO contributors | BSD-2-Clause | 고지 |
| importlib_metadata | 9.0.1 | Jason R. Coombs | Apache-2.0 | 고지 |
| Jinja2 | 3.1.6 | (메타데이터에 없음) | BSD License | 고지 |
| joblib | 1.6.0 | Gael Varoquaux | BSD-3-Clause | 고지 |
| kiwisolver | 1.5.1 | The Nucleic Development Team | ========================= | 고지 |
| loguru | 0.7.3 | Delgan | MIT License | 원문 확인 필요 |
| MarkupSafe | 3.0.3, 3.0.4 | (메타데이터에 없음) | BSD-3-Clause | 고지 |
| matplotlib | 3.10.9 | John D. Hunter, Michael Droettboom | License agreement for matplotlib versions 1.3.0 and later | 원문 확인 필요 |
| mpmath | 1.3.0 | Fredrik Johansson | BSD | 고지 |
| natsort | 8.4.0 | Seth M. Morton | MIT | 고지 |
| networkx | 3.4.2 | Aric Hagberg | BSD License | 고지 |
| numpy | 1.26.4, 2.2.6 | Travis E. Oliphant et al. | Copyright (c) 2005-2023, NumPy Developers. / Copyright (c) 2005-2024, NumPy Developers. | 원문 확인 필요 |
| nvidia-ml-py | 13.615.71 | NVIDIA Corporation | BSD | 원문 확인 필요 |
| omegaconf | 2.3.0 | Omry Yadan | BSD License | 고지 |
| onnxruntime | 1.23.2 | Microsoft Corporation | MIT License | 원문 확인 필요 |
| opencv-contrib-python | 5.0.0.93 | OpenCV Team | Apache 2.0 | 원문 확인 필요 |
| opencv-python | 4.11.0.86, 5.0.0.93 | OpenCV Team | Apache 2.0 | 원문 확인 필요 |
| packaging | 26.3 | Donald Stufft | Apache-2.0 OR BSD-2-Clause | 고지 |
| pandas | 2.3.3 | The Pandas Development Team | BSD 3-Clause License | 고지 |
| peft | 0.21.2 | The HuggingFace team | Apache | 고지 |
| pillow | 12.3.0 | Jeffrey 'Alex' Clark | MIT-CMU | 원문 확인 필요 |
| polars-runtime-32 | 2.0.0 | Ritchie Vink | MIT License | 고지 |
| protobuf | 7.36.2 | (메타데이터에 없음) | 3-Clause BSD License | 고지 |
| psutil | 7.2.2 | Giampaolo Rodola | BSD-3-Clause | 고지 |
| pyparsing | 3.3.3 | Paul McGuire | MIT | 고지 |
| pyreadline3 | 3.5.6 | Bassem Girgis, Jorgen Stenarson, Gary Bishop, J | BSD | 고지 |
| pyrfc6266 | 1.0.2 | Anders Jensen | MIT | 고지 |
| PySide6 | 6.12.0 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | 원문 확인 필요 |
| PySide6_Addons | 6.12.0 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | 원문 확인 필요 |
| PySide6_Essentials | 6.12.0 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | 원문 확인 필요 |
| PySide6_Pdf | 6.12.0.140 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | 원문 확인 필요 |
| PySide6_WebEngine | 6.12.0.140 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | 원문 확인 필요 |
| python-dateutil | 2.9.0.post0 | Gustavo Niemeyer | Dual License | 원문 확인 필요 |
| pytimeparse | 1.1.8 | Will Roberts | License :: OSI Approved :: MIT License | 원문 확인 필요 |
| pytz | 2025.2 | Stuart Bishop | MIT | 고지 |
| PyYAML | 6.0.3 | Kirill Simonov | MIT | 고지 |
| random-user-agent | 1.0.1 | Luqman-Ud-Din Muhammad | MIT | 원문 확인 필요 |
| regex | 2026.9.29 | Matthew Barnett | Apache-2.0 AND CNRI-Python | 고지 |
| requests | 2.34.2 | Kenneth Reitz | Apache-2.0 | 고지 |
| safetensors | 0.9.0rc1 | Nicolas Patry, Luc Georges, Daniël De Kok | Apache Software License | 고지 |
| scikit-learn | 1.7.2 | (메타데이터에 없음) | BSD-3-Clause | 고지 |
| scipy | 1.15.3 | (메타데이터에 없음) | Copyright (c) 2001-2002 Enthought, Inc. 2003-2024, SciPy Dev | 원문 확인 필요 |
| setuptools | 63.2.0, 84.0.0 | Python Packaging Authority | MIT / MIT License | 원문 확인 필요 |
| shiboken6 | 6.12.0 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | 원문 확인 필요 |
| six | 1.17.0 | Benjamin Peterson | MIT | 고지 |
| spandrel | 0.4.2 | chaiNNer team | MIT | 원문 확인 필요 |
| sympy | 1.14.0 | SymPy development team | BSD | 고지 |
| threadpoolctl | 3.7.0 | Thomas Moreau | BSD-3-Clause | 고지 |
| tokenizers | 0.22.2 | Nicolas Patry, Anthony Moi | Apache Software License | 원문 확인 필요 |
| tomli | 2.5.0 | Taneli Hukkinen | MIT | 고지 |
| torch | 2.14.1, 2.9.1+cu128 | PyTorch Team | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clau / BSD-3-Clause | 원문 확인 필요 |
| torchvision | 0.24.1+cu128 | PyTorch Core Team | BSD | 고지 |
| tqdm | 4.70.1 | (메타데이터에 없음) | MPL-2.0 AND MIT | 조건 있음 |
| transformers | 4.57.6 | The Hugging Face team (past and future) with the help of all | Apache 2.0 License | 고지 |
| truststore | 0.10.4 | Seth Michael Larson, David Glick | MIT | 고지 |
| typing_extensions | 4.16.0 | Guido van Rossum, Jukka Lehtosalo, Łukasz Langa, Michael Lee | PSF-2.0 | 원문 확인 필요 |
| tzdata | 2025.2 | Python Software Foundation | Apache-2.0 | 고지 |
| urllib3 | 2.8.0 | Andrey Petrov | MIT | 고지 |
| URLObject | 3.0.0 | Zachary Voase | Public Domain | 원문 확인 필요 |
| wcmatch | 11.0.1 | Isaac Muse | MIT | 고지 |
| win32_setctime | 1.2.0 | Delgan | MIT license | 고지 |
| zipp | 4.1.1 | Jason R. Coombs | MIT | 고지 |
