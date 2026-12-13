# GenAI Lab

캐릭터 한 장을 넣고 옷이나 장면을 바꿔 그리는 Windows 앱입니다. 캐릭터 그림과 선택한 의상 그림을 PC에서 분석하고, FLUX와 직접 학습한 그림체 LoRA로 후보를 만듭니다. 기본 후보는 세 장입니다. 사용자가 원본과 비교해 한 장을 고르면 저장할 수 있습니다.

![시연 영상 미리보기](docs/media/demo-preview.gif)

캐릭터와 의상을 고르고, 후보 세 장을 만들고, 원본 크기로 확인한 뒤 저장하는 흐름입니다. 위 그림은 빠르게 돌린 미리보기입니다. 전체 시연 영상(2분 6초, 5.9MB)은 [여기서 내려받아](https://github.com/hwang67120-bit/character-redraw-app/raw/main/docs/media/demo.mp4) 볼 수 있습니다.

## 의상 적용 결과

| 원본 캐릭터 | 참고 의상 | 앱에서 저장한 결과 |
|:---:|:---:|:---:|
| ![보라색 맨투맨과 청반바지를 입은 금발 단발 캐릭터](docs/media/apron-character.jpg) | ![파란 셔츠와 허리끈 앞치마를 착용한 의상 참고 그림](docs/media/apron-outfit.jpg) | ![같은 쪽에 머리핀을 꽂고 파란 셔츠와 앞치마를 입은 캐릭터](docs/media/apron-result.jpg) |

결과를 보면 참고 의상의 걷어 올린 셔츠 소매, 앞치마의 허리 매듭과 앞주머니가 보입니다. 자세와 배경이 달라져도 원본의 짧은 단발과 화면 오른쪽 머리핀은 알아볼 수 있습니다. 원본에서 연한 초록색이던 눈은 결과에서 노란빛이 더 강해졌습니다.

원본 캐릭터는 이 시연을 위해 AI로 생성했습니다. [의상 참고 그림 출처 · frema, CC0](https://frema.itlibra.com/asset/character-merchant)

## 의상 참고 없이 캐릭터 다시 그리기

| 원본 일러스트 | 앱에서 저장한 결과 |
|:---:|:---:|
| ![흰 배경에 보라색 짧은 머리와 올리브색 반팔을 단순한 선과 색면으로 그린 원본](docs/media/portrait-input.jpg) | ![빛이 비치는 승강장에서 같은 색 반팔을 입고 팔짱을 낀 캐릭터](docs/media/portrait-redrawn.jpg) |

이번에는 의상 그림을 넣지 않았습니다. 원본의 짧은 보라색 머리와 올리브색 반팔은 결과에서도 알아볼 수 있습니다. 머리에는 빛을 받는 가닥이 생겼고, 단색이던 티셔츠에는 팔짱을 낀 자세에 맞춰 주름과 그림자가 잡혔습니다. 표정도 입을 다문 모습에서 이를 보이며 웃는 모습으로 바뀌었습니다.

[원본 일러스트 · stevenburrow, OpenGameArt, CC0](https://opengameart.org/content/anime-girl-and-boy-portraits)

## 캐릭터 생성 흐름

```mermaid
flowchart TD
    C["원본 캐릭터"] --> P["캐릭터 특징 분석 · 생성 문장과 참조 그림 준비"]
    O["참고 의상 (선택)"] -.-> P
    P --> G["FLUX와 그림체 LoRA로 후보 생성 (기본 3장)"]
    G --> Q["후보별 인체 검사 · 조건에 따라 얼굴과 색 보정"]
    Q --> A{"검토 가능한 후보가 있는가?"}
    A -->|있음| R["사용자가 원본과 후보의 인상·의상을 비교"]
    A -->|없음| X["검토가 필요한 이유를 표시하고 중단"]
    R --> S["사용자가 선택한 한 장을 저장"]
```

## 문제를 수치로 확인하고 고친 로직

이 앱에서 가장 중요한 것은 옷과 장면을 바꿔도 같은 캐릭터로 보이는 것입니다. 그래서 같은 캐릭터인지 판단하는 기준을 먼저 적고, 동일성 문제를 인체 → 머리 → 머리카락 → 인상 순서로, 이어서 메모리와 배포를 적었습니다. 각 줄은 발생한 문제를 어떤 수치로 확인했는지, 어떤 로직으로 고쳤는지, 고친 뒤 수치가 어떻게 됐는지를 보여 줍니다.

수치는 두 가지 측정을 씁니다. 태그 점수(0~1)는 그림 태거(WD v3)가 그 특징이 있다고 보는 정도입니다. CCIP 거리는 캐릭터 구분 모델이 잰 두 그림의 거리로, 낮을수록 같은 캐릭터이며 0.178 아래를 같은 캐릭터 기준으로 씁니다.

| 구분 | 발생한 문제 | 구현한 로직 | 결과 | 로직 |
|---|---|---|---|---|
| 종합 · 같은 캐릭터 판단 기준 | 그림체·옷이 바뀌어도 같은 캐릭터인지 판단할 기준이 없었음 | 원본 태그에서 바뀌면 안 되는 특징(머리색·머리 길이·눈 색·피부·머리 장식·흉터 같은 고유 표시·동물 귀/꼬리/날개)을 고정 특징표로 뽑습니다. 후보마다 유지·바뀜·사라짐·판단 불가로 비교해 화면에 "고정 특징 5/5 유지 · 사라짐: 꼬리"처럼 표시합니다. 그림체·옷·자세·배경은 비교하지 않습니다. | 처음 보는 사람 캐릭터 5명 사용자 판정 **85~90점**(기준 85점 이상, 50점 미만 없음). CCIP는 다른 캐릭터 28쌍을 모두 **0.244 이상**으로 가르고, 사용자가 80~90%로 판정한 결과는 **22/24**가 기준 안 | [`anchors`](genai_lab/core/identity_anchors.py#L54-L70) · [`compare`](genai_lab/core/identity_anchors.py#L90-L123) · [`summary_ko`](genai_lab/core/identity_anchors.py#L126-L140) · [테스트](tests/test_identity_anchors.py) |
| 인체 · 원본 특징 자동 고치기 | 후보가 원본의 특징(귀걸이·눈 색 등)을 잃음. 사람이 고른 고정 목록만으로는 놓치는 특징이 있었음 | 원본 태그 전체에서 후보 과반이 잃은 것(원본 0.5 이상 → 결과 0.35 미만)을 찾습니다. 태그 8,106개를 몸·입은 것·장면으로 나눈 표로 장면 태그는 빼고, 남은 것만 "빠진 특징" 문장으로 붙여 같은 seed로 다시 그립니다. seed마다 덜 잃은 쪽을 고르고, 다른 항목이 나빠진 보정은 쓰지 않습니다. 두 번째 바퀴는 이미 돌아온 특징까지 다시 잃어 한 바퀴로 고정했습니다. | 배포 전 실제 화면 점검 **8건** 모두 저장까지 정상, 그중 **6건**에서 잃은 특징을 다시 그림. 잃은 특징이 없는 그림은 다시 그리지 않아 회귀 없음 | [`lost_tags`](genai_lab/core/identity_autofix.py#L25-L34) · [`to_fix`](genai_lab/core/identity_autofix.py#L37-L53) · [`choose_correction`](genai_lab/core/style_redraw_quality.py#L96-L106) · [`autofix_missing_features`](genai_lab/app/workers/style_redraw_worker.py#L788-L825) · [태그 분류표](configs/tag_kinds_wd_v3.json) · [테스트](tests/test_identity_autofix.py) |
| 인체 · 꼬리·귀·날개 | 고양이 꼬리 캐릭터의 꼬리가 장면 3개 모두에서 사라짐 | 확인된 부위만 생성 문장에 적는 부위 규칙을 FLUX 문장에 옮기고, 결과마다 사라진 부위를 표시합니다. 처음 쓴 부위 분할 검사는 원본에서도 꼬리를 0픽셀로 잡아 9장 중 8장을 거짓으로 "없음" 처리해서 태그 검사로 바꿨습니다. | 9장 모두 꼬리 유지(태그 **0.91~0.98**) | [`guessed_body_parts`](genai_lab/core/character_features.py#L67-L87) · [`body_parts_sentence`](genai_lab/core/outfit_edit.py#L506-L525) · [`missing_body_parts`](genai_lab/core/style_redraw_flux.py#L257-L262) · [테스트](tests/test_style_redraw_flux.py) |
| 인체 · 성별·체형 | 중성 캐릭터에 근육·복근이 생김. 자동으로 추정한 성별("Adult man")이 생성 문장에 들어가고 있었음 | 생성 문장의 성별은 사람이 확정한 값만 씁니다. 미지정이면 "Adult."만 넣고, 자동 추정값은 기록만 합니다. | 후보 3장 복근 태그 **0.74→0.36, 0.42→0.04, 0.75→0.15** | [`prepare_flux`](genai_lab/app/workers/style_redraw_worker.py#L415-L538) · [`guessed_gender`](genai_lab/core/character_features.py#L56-L64) · [테스트](tests/test_gender_prompt_d198.py) |
| 인체 · 구도 | 허리 위만 보이는 원본에서 모델이 다리를 지어내 약 **5.5등신**이 됨 | 원본 태그로 보이는 범위를 판정해(발·신발 → 전신, 허리 아래 → 허벅지 위, 그 밖 → 상반신) 그 범위만 그리게 했습니다. | 상반신 원본은 허벅지 위까지만 그리고 없는 다리를 지어내지 않음 | [`framing`](genai_lab/core/style_redraw_flux.py#L90-L97) · [테스트](tests/test_style_redraw_flux.py) |
| 인체 · 손·팔 | 자동 장면의 동작에 따라 손이 어긋남: 어깨 너머 돌아보기 **0/6**, 걷기 **2/6**, 두 손으로 책·찻잔 들기는 캐릭터에 따라 **0/3** | 동작 17개를 동작별 사람 판정으로 따져, 물건을 쥐는 동작은 모두 무작위에서 뺐습니다. 손이 자주 어긋난 가리키기는 남기되 후보 확인 알림을 띄웁니다. 후보마다 손 개수를 원본과 비교해 어긋나면 표시합니다. | 무작위 동작 **17개 → 3개** | [`RANDOM_ACTION_NUMBERS`](genai_lab/core/scene_composer.py#L65) · [`composed_scene_caution`](genai_lab/core/scene_composer.py#L99-L105) · [`count_hands`](genai_lab/app/workers/style_redraw_worker.py#L260-L262) · [`inspect_anatomy`](genai_lab/app/workers/style_redraw_worker.py#L334-L380) · [테스트](tests/test_scene_composer.py) |
| 머리 · 참조 해상도 | 원본을 768×1024 캔버스에 줄여 넣어, 큰 원본은 화소의 약 **22%**만 모델에 전달됨(936×2048 → 468×1024) | 캔버스가 원본을 줄였을 때만 원본 비율 그대로 1MP 이하 참조 그림을 따로 만들어 모델에 넣습니다. 관절·마스크·검사는 캔버스 그대로 씁니다. | 머리 CCIP 거리 **0.110→0.099**, **0.196→0.143**(같은 캐릭터 기준 0.178 아래로) | [`reference_picture`](genai_lab/app/style_redraw_pipeline.py#L167-L177) · [`load_references`](genai_lab/app/workers/style_redraw_worker.py#L709-L735) · [테스트](tests/test_style_redraw_pipeline.py) |
| 머리 · 머리 특징 측정 | 태거가 전신 그림을 줄여 보아 땋은 머리·흉터를 놓침: `braid` **0.02**, `scar` **0.19** | 관절로 머리 상자(얼굴 크기의 2.6배)를 잘라 다시 태그하고, 머리 모양·장식·얼굴 표시를 생성 문장에 붙입니다. 결과 검사도 같은 규칙으로 잽니다. | `braid` **0.66**, `scar` **0.76**. 흉터·얼굴 표시 **3/3** 재현 | [`head_box`](genai_lab/core/head_close_up.py#L25-L37) · [`close_up`](genai_lab/core/head_close_up.py#L56-L62) · [`gained_words`](genai_lab/core/head_close_up.py#L72-L84) · [테스트](tests/test_head_close_up.py) |
| 머리 · 귀 모양 | 그림체 LoRA가 늘어진 개 귀를 선 늑대·여우 귀로 바꿈(`dog_ears` 0.85 → 0.18). 유지 **1/3** | 태거의 `floppy_ears`는 늘어진 귀에도 0.02 미만이라 쓸 수 없어서, `dog_ears` 같은 종류에는 "늘어진" 낱말을 붙입니다. | 유지 **3/3** | [`FLOPPY_EAR_KINDS`](genai_lab/core/identity_anchors.py#L37) · [`body_part_kinds`](genai_lab/core/identity_anchors.py#L73-L87) · [테스트](tests/test_ear_shape.py) |
| 머리 · 귀 검사 | 기존 귀 검사는 원본 종류가 0.5 이상일 때만 돌아서, 레서판다(`raccoon` 0.369)에 고양이 귀가 그려져도 통과(`cat` 0 → **0.70~0.85**) | 후보마다 머리를 잘라 귀 종류를 다시 잽니다. 원본에 없던 종류가 0.5 이상(원본 0.2 미만)이거나 원본 종류가 0.35 아래로 떨어지면 "귀 확인 필요"를 표시합니다. | 레서판다의 고양이 귀를 "바뀜"으로 표시, 귀가 유지된 2명은 통과 | [`ear_check`](genai_lab/core/head_close_up.py#L101-L107) · [`ear_kinds`](genai_lab/core/head_close_up.py#L95-L98) · [`candidate_ear_check`](genai_lab/app/workers/style_redraw_worker.py#L1014-L1032) · [테스트](tests/test_head_close_up.py) |
| 머리 · 머리 장식 | 별 머리 장식(`star_hair_ornament` 0.24)이 금색의 다른 장식으로 그려짐 | 장식 종류 태그(전신 0.2 이상 또는 머리 확대 0.5 이상)를 머리 문장에 종류 낱말로 붙입니다. | 별 모양 **6/6** | [`ornament_kinds`](genai_lab/core/head_close_up.py#L87-L92) · [테스트](tests/test_head_close_up.py) |
| 머리카락 · 땋은 머리 | 관자놀이를 따라 짧게 땋아 귀 옆에서 끝나는 머리가 **1/3**만 재현됨. `braid` 낱말은 어깨까지 늘어진 긴 땋은 머리를 부름 | 머리 확대 `braid`가 0.5 이상일 때만 머리 주변 창 태그 지도로 좌우와 끝점을 잽니다. 한쪽이고 턱 위에서 끝나면 "짧게, 귀 높이에서 끝남" 문장을 붙입니다. | **3/3** 같은 쪽·귀 옆, 머리색 유지 | [`measure_braid`](genai_lab/core/braid_shape.py#L124-L148) · [`locate`](genai_lab/core/braid_shape.py#L96-L111) · [`braid_sentence`](genai_lab/core/braid_shape.py#L114-L121) · [테스트](tests/test_braid_shape.py) |
| 머리카락 · 역광 머리색 | 역광 장면에서 검은 머리가 회색이 됨. 생성 직후 그림은 검었는데 색 맞춤이 밝은 원본 평균 쪽으로 밝기를 **+13** 올림 | 장면이 있으면 밝기는 조명 몫으로 보고 밝게 올리지 않습니다(어둡게 되돌리기만). 명암 폭은 그대로 두고 색조만 원본에 맞춥니다. | 검은 머리 유지 | [`colour_match`](genai_lab/core/style_redraw_flux.py#L212-L251)(`scene_lighting`) · [`match_candidate_colours`](genai_lab/app/workers/style_redraw_worker.py#L225-L231) · [테스트](tests/test_style_redraw_flux.py) |
| 인상 · 눈 색 | 원본 홍채는 연회색(채도 C1~2)인데 자동 태그 `blue_eyes`가 문장에 들어가 결과가 파랑(C21~27) | 원본 눈 마스크로 홍채 색을 재서, 태그와 다른 계열(무채색인데 유채색 태그, 또는 색상각 60° 넘게 다름)일 때만 측정 색 이름으로 바꿉니다. | **3/3** 회색(C3~4). CCIP는 파란 눈을 원본에 더 가깝게 봐서 눈 색 판정에는 쓰지 않음 | [`measure_iris`](genai_lab/core/iris_colour.py#L85-L107) · [`tag_disagrees`](genai_lab/core/iris_colour.py#L120-L136) · [`iris_rewrite`](genai_lab/core/iris_colour.py#L139-L144) · [테스트](tests/test_iris_colour.py) |
| 인상 · 얼굴 다듬기 | 전신 구도에서 얼굴이 작아 눈이 뭉개짐. 머리를 잘라 편집 모델로 새로 그리면 구도가 바뀌어 **6/6**이 12px 넘게 어긋남 | 원래 얼굴의 잠재값에서 출발해 뒤쪽 2단계만 다시 그리는 img2img(세기 0.5)로 바꾸고, 위상상관으로 위치를 맞춰 타원으로 붙입니다. | **6/6** 붙음(어긋남 0.2px 이하) | [`partial_sigmas`](genai_lab/core/flux_img2img.py#L10-L14) · [`redraw`](genai_lab/core/flux_img2img.py#L17-L40) · [`paste`](genai_lab/core/face_detail.py#L169-L197) · [`detail_faces`](genai_lab/app/workers/style_redraw_worker.py#L899-L963) · [테스트](tests/test_face_detail.py) |
| 인상 · 다듬기 안전장치 | 얼굴 다듬기 뒤 보라색 눈이 파랑으로 바뀜 | 처리 전에는 있던 원본 특징이 처리 뒤 사라지면 그 후보의 다듬기를 되돌립니다. | 보라 눈을 잃은 1장은 자동으로 되돌리고 2장만 다듬음, 고정 특징 **3/3** 유지 | [`newly_lost`](genai_lab/core/identity_autofix.py#L110-L114) · [`detail_faces`](genai_lab/app/workers/style_redraw_worker.py#L899-L963) · [테스트](tests/test_identity_autofix.py) |
| 인상 · 표정 | 무표정 장면에서 입이 흐린 점이나 짧은 선으로만 그려짐. "또렷한 입" 문장은 효과 없음 | 자동 장면의 표정을 미소 계열만 남겼습니다. | 미소 문장에서만 **5/5** 입 모양이 또렷 | [`EXPRESSIONS`](genai_lab/core/scene_composer.py#L114-L118) · [`compose_scene`](genai_lab/core/scene_composer.py#L147-L162) · [테스트](tests/test_scene_composer.py) |
| 메모리 | 생성 뒤 자동 머리 작업으로 넘어가기 전에 GPU 사용 **9,568,256바이트**가 남아 작업이 멈춤. 모델·캐시를 정리해도 남은 양이 cuBLAS 작업 공간 8,519,680 + cuBLASLt 1,048,576바이트와 같았음(`empty_cache`로 반환되지 않음) | 계산 완료 대기 → cuBLAS 작업 공간 해제 → 캐시 반환 순서로 정리합니다. 그 뒤에도 실제 모델 메모리가 남으면 다음 생성을 막습니다. | 사용·예약 **0바이트**(GPU 2회 확인) | [`release_cuda_cache`](genai_lab/infra/generation_cleanup.py#L37-L59) · [`release_pipeline`](genai_lab/infra/generation_cleanup.py#L26-L34) · [`detach_error_frames`](genai_lab/infra/generation_cleanup.py#L62-L75) · [테스트](tests/test_generation_cleanup.py) |
| 배포 | 다른 PC·GPU에서도 같은 결과인지 잴 방법이 필요함. 클라우드 A100에서는 그림이 같아 보였지만(평균 픽셀 차 **2.2~3.0/255**) SHA는 6/6 다름 | 설치 확인: 고정 사례를 정식 생성 경로로 다시 그려, SHA가 같으면 "같음", 미리보기 평균 차 4.0/255 이하·바뀐 화소 8% 이하면 "허용 범위", 그 밖은 "다름"으로 판정합니다. 시작 메뉴에서 실행합니다. | 개발 환경(Python 3.10)과 설치본(3.12)의 세 후보 SHA **같음**. 다른 PC에서 설치 파일로 설치·모델 받기·생성 확인 | [`difference`](genai_lab/app/install_check.py#L86-L93) · [`verdict`](genai_lab/app/install_check.py#L96-L107) · [`run_check`](genai_lab/app/install_check.py#L179-L223) · [테스트](tests/test_install_check.py) |

## 실행과 검증 환경

Windows 10/11 64비트용입니다. 개발 환경을 준비했다면 저장소 루트에서 `python gui_main.py`로 실행합니다. 모델 가중치와 실행 환경은 별도로 준비합니다. [모델 배포 안내](packaging/model_release/README.md)

RTX 4060 8GB에서 이미지 생성과 설치 확인을 마쳤습니다(12월 3일). 10월 31일에는 클라우드 A100 80GB에서 같은 입력 6건을 다시 생성해 비교했습니다. 결과는 위 표의 배포 줄에 적었습니다. 이때 경계값 근처의 자동 검사(손 개수, 머리 길이 태그)가 한 건씩 뒤집혀, 자동 검사 결과는 참고 표시로만 두고 사용자가 보고 고르게 했습니다.

RTX 2060 계열도 배포판의 VRAM 기준(8GB 이상)을 충족하는 구성에서는 동작할 것으로 예상합니다. 해당 계열은 실기 시험 전이며, 실제로 생성 가능한 최저 GPU 모델은 아직 확인하지 않았습니다.

후보 생성부터 사용자 검토까지의 흐름은 [생성 파이프라인](genai_lab/app/style_redraw_pipeline.py)과 [회귀 테스트](tests/test_style_redraw_pipeline.py)에서 확인할 수 있습니다.

## 지원하지 않는 것

- **자세를 정확히 지정하기**: 자세는 장면 문장으로만 요청할 수 있습니다. 골격이나 참조 그림으로 자세를 지정하는 기능은 없습니다. 장면 칸을 비우면 장소·동작·빛을 자동으로 정합니다.
- **원본에 없는 몸 그리기**: 원본에 보이지 않는 몸은 지어내지 않습니다. 상반신만 있는 그림은 상반신으로 그립니다.
- **손가락 모양 자동 확인**: 손 개수는 검사하지만 손가락 모양은 자동 검사로 확인하지 않습니다. 결과 화면에 그 사실을 표시하고 사용자가 직접 보고 고르게 했습니다.
- **여러 명이 나온 그림**: 캐릭터가 한 명 보이는 그림만 받습니다.
- **미성년 캐릭터**: 성인 캐릭터만 만들 수 있고, 생성 전에 확인을 받습니다.
- **GTX 10 시리즈**: 앱이 쓰는 PyTorch CUDA 12.8 빌드가 이 세대(Pascal)를 포함하지 않습니다. 이 세대에서는 시험하지 않았습니다.

## 디렉터리 구성

```text
character-redraw-app/
├─ gui_main.py                      Windows 작업실 실행
├─ genai_lab/                       앱 코드(위 계층이 아래 계층만 가져온다: ui → app → core → infra)
│  ├─ ui/                           화면(PySide6). 예: studio_product.py 사용자 화면, studio_ui.py 작업실 화면
│  ├─ app/                          요청 한 건의 흐름. 예: style_redraw_pipeline.py 입력 준비부터 검토할 후보까지,
│  │  │                             install_check.py 기준 이미지 기록과 재현 확인
│  │  ├─ workers/                   별도 프로세스로 띄우는 작업. 예: style_redraw_worker.py 준비·생성 실행
│  │  └─ live_illustration/         저장한 그림을 움직이는 그림으로 만드는 흐름
│  ├─ core/                         분석·측정·마스크·프롬프트 조립·검사 규칙
│  ├─ infra/                        경로·모델 폴더·하위 프로세스 환경·실행 기록
│  └─ experiments/                  앱에 연결하지 않은 시험 도구
├─ configs/
│  └─ install_check/                설치 확인용 기준 정보와 seed별 이미지
├─ scripts/                         개발·검증 도구
├─ tests/                           앱 동작과 실패 처리를 확인하는 자동 테스트
├─ packaging/                       배포 환경의 의존성과 설치 자료
│  └─ installer/                    Windows 설치 프로그램 구성
└─ docs/                            자유 생성 경로의 설계 기록, README용 그림·영상(media/)
```

옷을 바꾸는 요청 한 건을 따라가려면 [생성 흐름을 연결하는 코드](genai_lab/app/style_redraw_pipeline.py)의 `run_style_redraw`부터 보면 됩니다. 얼굴 다듬기의 적용 조건은 [얼굴 다듬기 테스트](tests/test_face_detail.py)에서 확인할 수 있습니다. 계층 방향(아래 계층이 위 계층을 가져오지 않음)은 [계층 검사](tests/test_layers.py)가 지킵니다.

## 라이선스와 사용 조건

코드는 MIT 라이선스입니다. [LICENSE](LICENSE)

함께 쓰는 모델·라이브러리의 조건은 [고지 문서(초안)](NOTICE.md)에, 앱과 결과물의 사용 조건은 [사용 조건(초안)](TERMS.md)에 정리했습니다.
