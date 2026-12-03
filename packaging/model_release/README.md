---
license: apache-2.0
language:
- ko
base_model:
- black-forest-labs/FLUX.2-klein-4B
- black-forest-labs/FLUX.2-klein-base-4B
---
# GenAI Lab 기본 생성 모델과 그림체

이 모델 묶음은 Hugging Face의 mahwa1/genai-lab-models에서 제공합니다. 2026-11-13 그림체 LoRA의 배포 조건을 Apache-2.0으로 확정했습니다. 실행 환경이나 다른 제공자의 보조 모델은 포함하지 않습니다.

## 포함 파일

- `flux/FLUX.2-klein-4B-nf4/`: FLUX.2-klein-4B의 NF4 저장본. 본체 파일 17개와 공개용 `prequantized.json` 표시 파일.
- `flux/style-lora-gnlbq4-s65-c1000/pytorch_lora_weights.safetensors`: 앱의 기본 그림체 LoRA(S65 추가 1,000단계).
- `SHA256SUMS`: 각 파일의 SHA-256. 목록 자신은 포함하지 않습니다.

## 원본과 변환

추론 모델은 [FLUX.2-klein-4B 고정 리비전](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)에서 가져왔습니다. 원본 저작권자는 Black Forest Labs이며 Apache-2.0 조건과 고지를 유지합니다.

원본의 transformer와 text_encoder를 bitsandbytes NF4 4비트, 이중 양자화, bfloat16 계산 설정으로 변환했습니다. 프로젝트의 `scripts/flux_prequantize.py convert` 방식으로 저장했으며 VAE·토크나이저·스케줄러는 함께 복사했습니다. 사용 도구는 torch 2.9.1+cu128, diffusers 0.38.0, transformers 4.57.6, bitsandbytes 0.50.2입니다. 공개 표시 파일은 로컬 경로와 캐시 기록을 제외하고 검사에 필요한 파일 크기·SHA 및 변환 정보를 담습니다. 원본과 동일한 배포 파일은 아니며 양자화된 파생본입니다.

## 그림체 학습 기록

학습 바탕은 [FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d), 적용 대상은 위의 FLUX.2-klein-4B입니다.

설치본의 학습 기록 두 파일(lora-record.json, training-data-provenance.json)에 따르면 추가 학습 자료는 직접 구성한 문장으로 [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512/tree/25468b98e3276ca6700de15c6628e51b7de54a26)가 생성하고 사용자가 선택한 오리지널 성인 캐릭터 그림 23장입니다. 이 준비본에는 자료 그림과 개인 기록을 포함하지 않습니다. 이 설명은 기록에 근거하며 외부 권리 검증을 대신하지 않습니다.

기존 500단계 LoRA에서 시작해 1,000단계를 추가 학습했습니다. 초기 500단계 파일 SHA-256은 `2403f169d5629b580070012a5c9b8bafba8bc8aaaef8c912dff749eed336a523`입니다. 이번에 확인한 23장 기록은 추가 학습 자료를 설명하며 초기 학습 전체의 독립적인 검증 기록은 아닙니다. 학습 도구는 diffusers v0.38.0의 train_dreambooth_lora_flux2_klein.py에 초기 가중치 읽기를 적용한 방식, 해상도 1024×1360, rank 32, 학습률 0.0001입니다.

사용 트리거는 `gnlbq4 style illustration.`, 앱 기본 강도는 1.0입니다. LoRA SHA-256은 `bc2d6036c2b93645826139268b2fcec714eb66f57d9714a18bcacc680ddce4c6`입니다.

## 이용과 한계

그림체 LoRA는 Apache-2.0으로 배포합니다. Copyright (c) 2026 hwang67120-bit. FLUX NF4 저장본은 원본 Apache-2.0 조건을 유지합니다. 이용·수정·재배포 및 상업적 사용이 가능하며 LICENSE·NOTICE·원본 고지와 변경 사항 표시를 보존해야 합니다. 이 허락은 배포자가 허락할 수 있는 권리 범위에 적용되며, 학습 자료나 결과물의 제3자 권리를 대신 허락하지 않습니다. 각 바탕 모델의 원본 고지와 이용 조건도 확인해야 합니다. 본체와 LoRA를 같이 사용하는 구성이며 LoRA 단독으로 그림을 생성하지 않습니다. 손가락·물건 잡기·구도·색의 오류가 남을 수 있고 결과의 품질을 보장하지 않습니다. 보조 모델은 앱의 별도 고정 출처 목록에서 원본 제공자에게 받습니다. 실행 환경도 공식 색인과 고정 확인값으로 별도 준비합니다.
