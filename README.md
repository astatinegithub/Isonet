# Isonet

**입체화학 정보 반영 방식에 따른 D-MPNN 기반 ADMET 예측 성능 비교**

## 도입(Introduction)

Isonet compares how stereochemical features and local attention affect D-MPNN predictions of plasma protein binding and human liver microsomal clearance.

분자의 입체화학 정보를 D-MPNN의 입력에 포함하거나, 메시지 전달 후 특정 원자의 표현을 갱신하는 데 활용했다. 두 방식의 효과를 혈장 단백질 결합률(PPBR)과 사람 간 미크로좀 내재 청소율(HLM CLint) 예측에서 비교했다.

| 예측 과제 | 최저 RMSE ↓ | 최저 MAE ↓ |
| --- | ---: | ---: |
| PPBR | **12.962** (F) | **9.078** (F) |
| HLM CLint | **0.4389** (C) | **0.3445** (D) |

각 값은 학습 시드 3개의 평균이며, 네 최저값 모두 사전학습한 모델에서 나왔다. PPBR에서는 CIP 중심에만 Stereo Attention을 적용한 F가 두 지표에서 가장 우수했다. HLM CLint에서는 인코더에 E/Z만 입력한 C와 CIP·E/Z를 함께 입력한 D가 각각 최저 RMSE와 최저 MAE를 기록했다.

[실험 설정](#experiments) · [전체 결과](#results) · [데이터 준비](#datasets) · [설치 및 실행](#start)

## 연구 가설(Research Hypothesis)

> **H1.** 인코더에 원자의 CIP 표지나 이중 결합의 E/Z 정보를 제공하면 입체화학 정보를 생략했을 때보다 예측 오차가 감소할 것이다.

> **H2.** 인코더 입력이 같을 때, Stereo Attention으로 입체 중심 주변의 이웃 정보를 반영하면 예측 오차가 감소할 것이다.

## 모델 구조(Model Architecture)

**SMILES → 분자 그래프 → D-MPNN → Stereo Attention(선택) → Mean Pooling → MLP → 예측값**

1. **D-MPNN**은 방향성을 부여한 결합을 따라 메시지를 전달한다. 직전에 거친 결합을 따라 바로 되돌아오는 메시지는 제외하고, 최종 결합 표현과 원자 특징을 결합해 원자별 벡터를 만든다.
2. **Stereo Attention**은 지정된 중심 원자와 직접 결합한 이웃만 고려한다. 각 이웃의 정보를 가중합하고 게이트로 반영량을 조절해 중심 원자의 벡터를 갱신한다. 나머지 원자의 벡터는 그대로 유지한다.
3. **Mean Pooling**은 분자 내 모든 원자의 벡터를 평균해 분자 벡터 하나를 만든다. 과제별로 학습한 MLP가 이 벡터에서 하나의 연속값을 예측한다.

<a id="experiments"></a>

## 진행 실험(Experiments)

CIP 중심은 R/S 또는 r/s 표지가 있는 원자이며, E/Z 양 끝 원자는 E/Z가 지정된 이중 결합을 이루는 두 원자다.

| 모델 | 인코더의 입체화학 입력 | Stereo Attention으로 갱신하는 원자 | 이웃별 가중치 |
| :---: | --- | --- | --- |
| A | 없음 | 없음 | — |
| B | CIP | 없음 | — |
| C | E/Z | 없음 | — |
| D | CIP·E/Z | 없음 | — |
| E | 없음 | CIP 중심과 E/Z 양 끝 원자 | 학습 |
| F | CIP·E/Z | CIP 중심 | 학습 |
| G | CIP·E/Z | CIP 중심과 E/Z 양 끝 원자 | 학습 |
| H | CIP·E/Z | CIP 중심과 E/Z 양 끝 원자 | 균등 |

E는 인코더 이후에 입체화학 정보를 처음 활용한다. H는 이웃이 k개일 때 각 가중치를 1/k로 고정하며, 출력 변환과 게이트는 학습한다.

| 실험 코드 | 비교 모델 | 확인할 효과 |
| --- | --- | --- |
| [features](isonet/finalv1/features/features.py) | A · B · C · D | 인코더에 제공하는 CIP와 E/Z의 개별 효과 및 결합 효과 |
| [routes](isonet/finalv1/routes/routes.py) | A · D · E · G | 입체화학 정보를 인코더와 Stereo Attention 중 어느 단계에 제공하는지에 따른 차이 |
| [ez_scope](isonet/finalv1/ez_scope/ez_scope.py) | D · F · G | CIP 중심을 갱신하는 효과와 E/Z 양 끝 원자까지 갱신하는 효과 |
| [weights](isonet/finalv1/weights/weights.py) | G · H | 이웃별 가중치를 학습하는 효과 |

[공통 실행 코드](isonet/finalv1/run_experiment.py)에서 모델별로 무작위 초기화(Scratch)와 사전학습(Pretrained)을 비교한다. 사전학습 조건에서는 PubChem 분자의 원자 또는 결합 특징을 가리고 복원하도록 학습한 인코더를 불러온다. 이후 두 조건 모두 인코더를 포함한 전체 모델을 학습한다.

<a id="results"></a>

## 연구 결과(Results)

모델 8종 × 초기화 조건 2종 × 예측 과제 2종 × 학습 시드 3개로 총 96회의 평가 결과를 비교했다.

- **D → F** · CIP 중심에 Stereo Attention을 적용하면 사전학습한 PPBR 모델의 RMSE가 13.142에서 12.962로, 무작위 초기화한 HLM CLint 모델의 RMSE가 0.4798에서 0.4412로 감소했다. 나머지 두 조건에서는 RMSE가 증가했다.
- **F → G** · E/Z 양 끝 원자까지 갱신하자 네 조건 중 세 조건에서 RMSE와 MAE가 모두 증가했다.
- **G → H** · 이웃에 균등한 가중치를 부여하자 두 과제 모두 사전학습 조건에서는 평균 오차가 감소했고, 무작위 초기화 조건에서는 증가했다.

아래 표는 테스트 세트에서 측정한 **평균 ± 표본 표준편차**다. 각 열에서 평균 오차가 가장 낮은 값을 굵게 표시했다. 데이터 분할은 고정했으므로 표준편차는 학습 시드에 따른 변동을 나타낸다.

<details>
<summary>PPBR · 백분율 포인트(%p)</summary>

| 모델 | Scratch RMSE ↓ | Scratch MAE ↓ | Pretrained RMSE ↓ | Pretrained MAE ↓ |
| :---: | ---: | ---: | ---: | ---: |
| A | 14.468 ± 0.141 | 10.404 ± 0.035 | 13.366 ± 0.083 | 9.269 ± 0.127 |
| B | 14.459 ± 0.085 | 10.410 ± 0.173 | 13.033 ± 0.124 | 9.260 ± 0.168 |
| C | 14.381 ± 0.026 | 10.260 ± 0.066 | 13.280 ± 0.453 | 9.294 ± 0.389 |
| D | 14.472 ± 0.122 | 10.301 ± 0.550 | 13.142 ± 0.351 | 9.266 ± 0.196 |
| E | **14.008 ± 0.183** | 10.216 ± 0.296 | 13.654 ± 0.298 | 9.264 ± 0.187 |
| F | 14.504 ± 0.221 | 10.282 ± 0.188 | **12.962 ± 0.291** | **9.078 ± 0.212** |
| G | 14.366 ± 0.188 | **10.162 ± 0.202** | 13.906 ± 0.180 | 9.522 ± 0.277 |
| H | 14.429 ± 0.173 | 10.171 ± 0.152 | 13.300 ± 0.220 | 9.144 ± 0.183 |

</details>

<details>
<summary>HLM CLint · log₁₀(1 + y) 척도</summary>

| 모델 | Scratch RMSE ↓ | Scratch MAE ↓ | Pretrained RMSE ↓ | Pretrained MAE ↓ |
| :---: | ---: | ---: | ---: | ---: |
| A | 0.4745 ± 0.0300 | 0.3748 ± 0.0256 | 0.5179 ± 0.0767 | 0.4080 ± 0.0553 |
| B | 0.4445 ± 0.0222 | 0.3501 ± 0.0200 | 0.5132 ± 0.0103 | 0.4028 ± 0.0055 |
| C | 0.4491 ± 0.0284 | 0.3556 ± 0.0236 | **0.4389 ± 0.0107** | 0.3468 ± 0.0070 |
| D | 0.4798 ± 0.0141 | 0.3781 ± 0.0131 | 0.4411 ± 0.0381 | **0.3445 ± 0.0287** |
| E | 0.4552 ± 0.0263 | 0.3576 ± 0.0230 | 0.4879 ± 0.0492 | 0.3870 ± 0.0391 |
| F | **0.4412 ± 0.0218** | **0.3451 ± 0.0145** | 0.4754 ± 0.0271 | 0.3757 ± 0.0216 |
| G | 0.4651 ± 0.0352 | 0.3637 ± 0.0233 | 0.4835 ± 0.0364 | 0.3792 ± 0.0305 |
| H | 0.4800 ± 0.0486 | 0.3806 ± 0.0397 | 0.4772 ± 0.0235 | 0.3750 ± 0.0187 |

</details>

## 후속 실험 계획(Future Work)

- F와 동일하게 CIP 중심만 갱신하면서 가중치를 균등하게 고정해, 이웃별 가중치 학습이 성능에 기여하는지 확인한다.
- 연결 구조가 같은 입체이성질체 쌍을 별도로 평가해, 모델이 두 분자의 실측값 차이를 얼마나 잘 예측하는지 확인한다.
- 데이터 분할을 바꾸어 반복 평가하고 모델 간 성능 순위가 유지되는지 검토한다.

<a id="datasets"></a>

## 데이터(Datasets)

| 데이터 출처 | 용도 | 원본 → 사용 분자 수 | 분할 |
| --- | --- | ---: | --- |
| [PubChem](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/CURRENT-Full/SDF/) | 인코더 사전학습 | 유효 그래프 최대 200,000개 | 학습·검증 8:2 |
| [TDC · PPBR_AZ](https://tdcommons.ai/single_pred_tasks/adme/) | PPBR 예측 | 1,614 → 1,614 | 학습·검증·테스트 약 7:2:1, 테스트 163개 |
| [OpenADMET–ExpansionRx](https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data) | HLM CLint 예측 | 7,608 → 4,541 | 공식 테스트 세트 유지, 전처리 후 테스트 782개, 나머지 학습·검증 8:2 |

PPBR은 원래 백분율 척도로 평가했다. HLM CLint는 실측값 *y* (mL/min/kg)를 log₁₀(1 + y)로 변환해 학습과 평가에 사용했다.

## 연구 환경 및 라이브러리(Environment)

논문 실험에는 Ubuntu, NVIDIA GeForce RTX 5070 Ti, CUDA 13.2, PyTorch 2.14.1+cu132를 사용했다. RDKit으로 분자 그래프를 만들고 PyTorch Geometric으로 그래프 배치를 구성했다.

| 항목 | 설정 |
| --- | --- |
| 원자 / 결합 특징 차원 | 72 / 14 |
| D-MPNN 은닉 차원 / 메시지 전달 깊이 | 128 / 5 |
| Stereo Attention 차원 / Dropout | 32 / 0.2 |
| 분자 표현 / MLP 은닉 차원 | Mean Pooling / 64 |
| MLP 활성화 함수 / Dropout | ReLU / 0.3 |
| 최적화 알고리즘 / 학습률 / Weight decay | AdamW / 0.001 / 0.01 |
| 배치 크기 / Epoch | 64 / 100 |
| 사전학습 손실 / 회귀 손실 | 교차 엔트로피 / MSE |
| 데이터 분할 시드 / 사전학습 시드 | 25 / 25 |
| 회귀 모델 학습 시드 | 20, 25, 42 |
| 회귀 모델 선택 기준 | 검증 MSE가 가장 낮은 체크포인트 |

<a id="start"></a>

## 설치 및 실행(Getting Started)

### 1. 저장소 복제 및 가상 환경 생성

```bash
git clone https://github.com/astatinegithub/Isonet.git
cd Isonet
python -m venv .venv
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. 패키지 설치

> [requirements.txt](requirements.txt)의 PyTorch 버전과 논문 실험 환경이 다르다. 논문 환경을 재현하려면 설치 전에 PyTorch 및 관련 패키지의 버전을 위 환경에 맞춘다.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

### 3. 데이터 준비

위 데이터 출처에서 원본 파일을 내려받고 [config.py](isonet/config.py)의 `ROOT`와 `DATAPATHS`가 로컬 파일 위치를 가리키도록 설정한다. 모든 명령은 저장소 최상위 디렉터리에서 실행한다.

| 입력 파일 | 확인할 내용 |
| --- | --- |
| `PPBR_AZ.csv` | `SMILES`, `Y` 열 |
| `ExpansionRx_train.csv`, `ExpansionRx_test.csv` | `SMILES`, `HLM CLint` 열과 공식 학습·테스트 구분 |
| `part_001.sdf` | PubChem SDF를 분할한 파일. 아래 사전학습 경로에 배치 |

### 4. 인코더 사전학습

기존 체크포인트가 있으면 아래 출력 경로에 배치하고 5단계로 이동한다. 직접 학습할 경우 [사전학습 스크립트](isonet/experiment/ex03/main_03.py)의 입력 경로를 먼저 확인한다.

```text
isonet/dataset/raw/smiles/Compound_000000001_000500000_parts/part_001.sdf
```

```bash
python -m isonet.experiment.ex03.main_03
```

**검증 손실이 가장 낮은 체크포인트**

```text
isonet/experiment/ex03/output/pretrain_for_share_small_128_model_with_25seed/checkpoint1_1/ssl_checkpoint_val_best.pt
```

원본 SDF를 변경했다면 기존 전처리 캐시가 재사용되지 않도록 [전처리 코드](isonet/data/preprocess.py)와 `isonet/dataset/processed_data/`의 캐시 경로를 확인한다.

### 5. 최종 비교 실험

아래 명령은 실험별로 독립적으로 실행할 수 있다. 기본 설정에는 사전학습 조건이 포함되므로 실행 전에 4단계의 체크포인트를 준비한다. 실험 간에 일부 모델이 중복되므로 필요한 비교를 골라 실행한다.

```bash
# 인코더 입력 특징 비교
python -m isonet.finalv1.features.features

# 입체화학 정보 제공 단계 비교
python -m isonet.finalv1.routes.routes

# Stereo Attention을 적용할 원자 범위 비교
python -m isonet.finalv1.ez_scope.ez_scope

# 학습 가중치와 균등 가중치 비교
python -m isonet.finalv1.weights.weights
```

각 실험의 체크포인트와 평가 결과는 해당 실험 폴더의 `output/` 아래에서 확인할 수 있다. 결과를 비교할 때는 동일한 과제와 초기화 조건에서 세 학습 시드의 테스트 RMSE와 MAE를 각각 평균한다.

## 라이선스(License)

[MIT License](LICENSE)
