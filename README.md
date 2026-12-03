# AutoQuant: 강화학습 기반 하드웨어 인지 혼합 정밀도 양자화 탐색

CLIP / SigLIP / SigLIP2 같은 듀얼 인코더 VLM의 **텐서별 양자화 정밀도**를 강화학습(REINFORCE)으로 탐색하는 프로젝트입니다.
에이전트는 각 Transformer 블록의 6개 가중치 텐서(Q, K, V, O, FFN1, FFN2)에 정밀도를 하나씩 배정하고,
환경은 PTQ 정확도, 실측 기반 지연시간 LUT, BitOps로 보상을 계산합니다.

- 강화학습 프로젝트 보고서: [`report/AutoQuant_RL_Report_v3.pptx`](report/AutoQuant_RL_Report_v3.pptx) (GitHub에서 바로 보기: [`PDF`](report/AutoQuant_RL_Report_v3.pdf))
- 학습된 정책(모델 24종 × 백엔드 2종): [`outputs/policies/`](outputs/policies) ([아래 표](#학습된-모델-정책-다운로드) 참고)
- 실험 로그·결과 원본: [`results/`](results)

## 1. 문제 정의

### 왜 이 문제인가

아래 수치는 모두 이 저장소의 기존 측정값입니다([`results/summary/`](results/summary)).

- **균등 양자화는 고를 수 있는 지점이 둘뿐입니다.** 전 텐서 8비트(Uniform-W8)는 ImageNet-1k ΔTop-1 중앙값이 GPU -0.12%p, CPU -0.00%p로 안전하지만 BitOps 비가 0.25에 고정됩니다. 전 텐서 4비트(Uniform-W4)는 BitOps 비 0.125이지만 CPU에서 -22.8%p(최악 -59.0%p)입니다. 그 사이 지점을 얻으려면 4비트를 일부 텐서에만 줘야 합니다.
- **낮춰도 되는 정도가 모델과 백엔드마다 다릅니다.** 같은 Uniform-W4의 손실이 모델에 따라 CPU -2.9 ~ -59.0%p, GPU -0.05 ~ -3.56%p입니다. 한 가지 규칙을 24개 모델에 그대로 쓸 수 없습니다.
- **비트 수는 실제 속도를 말해주지 않습니다.** 연산자 단위 실측 LUT에서 FP32 대비 지연의 중앙값은 GPU FP16 1.00배, FP8 5.87배, FP4 4.20배이고 CPU W8 1.00배, W4 0.98배입니다([`lut_precision_ratio.csv`](results/summary/lut_precision_ratio.csv)). BitOps만 줄이면 실제로는 더 느린 모델을 고를 수 있어서, 보상의 지연 항을 대상 하드웨어 실측 LUT로 계산합니다.
- **탐색 공간이 크고 gradient가 없습니다.** 결정 수는 모델별 144~402개, 선택지는 3개입니다(3^144 ≈ 5×10^68 이상). 정밀도 선택은 이산이고 지연은 표 조회입니다. 그래서 텐서를 하나씩 결정하는 MDP로 정식화하고 보상만으로 학습하는 정책 경사를 씁니다.
- **타워가 둘이고 병목 타워가 백엔드마다 다릅니다.** FP32 실측 지연 중 텍스트 타워 비중은 GPU 평균 0.41, CPU 평균 0.24입니다. 두 타워를 한 에피소드에서 함께 결정합니다.

### MDP 정의

| 항목 | 정의 |
|---|---|
| 목표 | FP32 대비 정확도 손실을 최소로 하면서 지연시간·연산량(BitOps)을 줄이는 텐서별 정밀도 정책 찾기 |
| 에피소드 | 모델의 모든 탐색 대상 텐서를 한 번씩 결정 (CLIP ViT-B/16: 비전 12 + 텍스트 12 블록 × 6 = 144 스텝) |
| State | 결정할 텐서의 특징 11차원: 위치 비율, GEMM 크기 log(M), log(K), log(N), 연산자 ID, 직전 정확도·지연시간, 지연 가중치, 가중치 크기, 직전 행동(w, a) — [`ppo_env.py`](ppo_env.py) `_build_observation` |
| Action | 해당 텐서의 가중치 정밀도. GPU: {FP4, FP8, FP16}(+A16 고정), CPU: {FP32, W8, W4}(+A32 고정). ViT-B/16 CPU 기준 탐색 공간 3^144 |
| Reward | 에피소드 종료 시 1회, 아래 식 (2) — [`ppo_env.py`](ppo_env.py) `_evaluate_policy` |
| 정확도 신호 | COCO Karpathy train 윈도우에서 FP32 임베딩과 양자화 임베딩의 코사인 유사도 `(cos+1)/2` (이미지·텍스트 타워 평균) |
| 지연시간 신호 | 연산자·형상·정밀도별 실측 LUT의 합 (GPU: CUDA event 타이밍, CPU: OpenVINO) — [`latency_predictor.py`](latency_predictor.py) |

**알고리즘** ([`train_search.py`](train_search.py)): 텐서마다 독립적인 범주형 분포의 logit을 두고, Gumbel-max로 정책을 샘플링한 뒤
EMA 기준선을 뺀 REINFORCE로 갱신합니다 (아래 식 8~10, Adam lr 3e-4, grad clip 1.0, EMA β 0.9).
탐색이 끝나면 학습된 분포에서 후보 K=8개를 뽑아 검증 split에서 같은 보상으로 재평가해 최종 정책을 고릅니다(Top-K re-ranking).
초기 버전의 PPO + Lagrangian 방식은 이 REINFORCE 방식으로 교체했습니다(자세한 내용은 [`docs/methods.md`](docs/methods.md)).

### 흐름도

전체 파이프라인:

```mermaid
flowchart LR
    A["① 사전 준비<br/>모델·데이터, 지연 LUT 측정"] --> B["② 탐색 (REINFORCE)<br/>train 윈도우 102회"]
    B --> C["③ 정책 선택 (Top-K)<br/>후보 8개, val 재평가"]
    C --> D["④ 최종 평가<br/>ImageNet-1k, 실측 지연"]
    D --> E["⑤ 집계·분석<br/>중앙값, 95% 신뢰구간, 그림"]
```

탐색 루프 ([`train_search.py`](train_search.py)):

```mermaid
flowchart TD
    S(["시작: logit θ = 0"]) --> W["① 다음 train 윈도우 설정 (4,096 샘플)<br/>FP32 모델로 기준 정확도 계산"]
    W --> P["② 정책 샘플링: 텐서마다 정밀도 선택 (식 6, 7)"]
    P --> Q["③ PTQ 적용, 임베딩 충실도 계산 (식 3)"]
    Q --> R["④ LUT 지연 합과 BitOps로 보상 계산 (식 2, 4, 5)"]
    R --> U["⑤ advantage, 기준선 갱신, Adam 갱신 (식 8, 9, 10)"]
    U --> D{"남은 윈도우가 있는가?"}
    D -- 예 --> W
    D -- 아니오 --> T["⑥ Top-K: 후보 8개 샘플링, val 5,000장에서 재평가 (식 11)"]
    T --> E(["종료: 최고 보상 정책을 layer_bits.json으로 저장"])
```

### 수식

보고서와 같은 번호입니다. LaTeX 소스는 [`report/equations/equations.tex`](report/equations/equations.tex)에 있습니다.
$\pi = (a_1, \dots, a_T)$는 한 에피소드에서 정해진 정책, $a_t$는 텐서 $t$의 가중치 정밀도입니다.

목표와 보상:

```math
\max_{\theta}\; J(\theta)=\mathbb{E}_{\pi\sim\pi_\theta}\big[\,r(\pi)\,\big] \qquad (1)
```

```math
r(\pi)=-\,\alpha\,\max\big(0,\;\mathrm{acc}_{\mathrm{FP32}}-\mathrm{acc}(\pi)\big)-\beta\,\frac{L_{\mathrm{LUT}}(\pi)}{L_{\mathrm{LUT}}(\mathrm{FP32})}-\gamma\left(\frac{\mathrm{BitOps}(\pi)}{\mathrm{BitOps}(\mathrm{FP32})}-1\right) \qquad (2)
```

```math
\mathrm{acc}(\pi)=\frac{1}{N}\sum_{i=1}^{N}\frac{1+\cos\big(z_i^{\mathrm{FP32}},\,z_i^{\pi}\big)}{2} \qquad (3)
```

```math
L_{\mathrm{LUT}}(\pi)=\sum_{t=1}^{T}\ell_{\mathrm{LUT}}\big(\mathrm{op}_t,\ \mathrm{shape}_t,\ a_t\big) \qquad (4)
```

```math
\mathrm{BitOps}(\pi)=\sum_{t=1}^{T}\mathrm{FLOPs}_t\cdot b(a_t)\cdot b_{\mathrm{act}},\qquad \mathrm{FLOPs}_t=2\,M_tK_tN_t \qquad (5)
```

$z_i$는 윈도우의 이미지·텍스트 임베딩($N$개), $\ell_{\mathrm{LUT}}$는 연산자·형상·정밀도별 실측 지연 표의 조회값, $b(a_t)$는 가중치 비트 수, $b_{\mathrm{act}}$는 활성값 비트 수(백엔드별 고정)입니다. 보상 가중치는 $\alpha = 10$, $\beta = \gamma = 1$입니다.

정책과 갱신:

```math
\pi_\theta(a_{1:T})=\prod_{t=1}^{T}p_\theta(a_t\mid t),\qquad p_\theta(k\mid t)=\frac{\exp\theta_{t,k}}{\sum_{j}\exp\theta_{t,j}} \qquad (6)
```

```math
a_t=\arg\max_{k}\,\big(\theta_{t,k}+g_{t,k}\big),\qquad g_{t,k}\sim\mathrm{Gumbel}(0,1) \qquad (7)
```

```math
A_u=r_u-b_{u-1},\qquad b_u=0.9\,b_{u-1}+0.1\,r_u,\qquad b_0=r_1 \qquad (8)
```

```math
\mathcal{L}(\theta)=-A_u\,\log\pi_\theta(a_{1:T})-c_H\sum_{t=1}^{T}H\big(p_\theta(\cdot\mid t)\big),\qquad c_H=0.01 \qquad (9)
```

```math
\nabla_\theta J(\theta)=\mathbb{E}_{\pi\sim\pi_\theta}\Big[\big(r(\pi)-b\big)\,\nabla_\theta\log\pi_\theta(a_{1:T})\Big]\approx A_u\sum_{t=1}^{T}\nabla_\theta\log p_\theta(a_t\mid t) \qquad (10)
```

```math
\pi^{\star}=\arg\max_{\pi\in\Pi}\;r_{\mathrm{val}}(\pi),\qquad \Pi=\{\pi^{(1)},\dots,\pi^{(8)}\} \qquad (11)
```

$u$는 갱신 번호입니다. 기준선은 첫 보상으로 초기화하고, advantage는 갱신 전 기준선으로 계산합니다.

### PPO·GRPO 대신 REINFORCE를 쓴 이유

- **에피소드가 비교적 짧습니다.** 길이는 144~402 스텝이고 보상은 마지막 스텝에 한 번, 할인은 없습니다. 모든 스텝의 반환값이 같은 `r`이라 Monte Carlo 반환을 그대로 씁니다. PPO의 가치망·GAE가 bootstrapping으로 추정할 중간 보상이 없습니다.
- **에피소드 길이가 일정합니다.** 모델이 정해지면 길이가 고정이고 전이가 결정적입니다. 조기 종료·절단이 없어 패딩·마스킹이나 절단 지점의 가치 추정이 필요 없고, 스칼라 EMA 기준선 하나로 advantage를 만듭니다.
- **조합 전체가 대상인 탐색입니다.** 목표는 일반화되는 에이전트가 아니라 모델·백엔드마다 좋은 조합 하나입니다. logit을 0으로 두어 모든 조합이 같은 확률에서 출발하고, 엔트로피 항으로 탐색 폭을 유지한 뒤 Top-K 재평가로 고릅니다. 샘플을 한 번만 쓰므로 PPO·GRPO의 clip·KL 항(샘플 재사용 안정화)이 필요 없습니다.
- **느리지만 구조가 단순합니다.** 학습 대상은 logit 표 하나, 손실은 한 줄이고 조정할 값은 학습률, EMA β, 엔트로피 계수뿐입니다. 대가는 큰 분산과 낮은 샘플 효율이며, 실제로 102회 갱신 동안 보상이 거의 오르지 않았습니다(아래 6, 7번 절 참고).
- **유사한 문제에 선례가 있습니다.** NAS(Zoph & Le, 2017)의 controller는 구조를 이산 선택의 열로 샘플링하고 검증 정확도를 종료 보상으로 받아 REINFORCE + EMA 기준선으로 학습합니다. ENAS(Pham et al., 2018)도 REINFORCE를 씁니다. AutoAugment(Cubuk et al., 2019)는 같은 형태의 탐색 문제이지만 controller 학습에 PPO를 썼습니다.

이 환경은 갱신당 정책 1개만 평가합니다(평가 1회 = 실제 모델로 4,096 샘플 추론). 갱신당 gradient step이 1회면 PPO의 clip 목적함수는 ratio = 1이라 gradient가 정책 경사와 같고, GRPO는 그룹 크기가 1이면 그룹 평균을 뺀 advantage가 0이 됩니다.
PPO·GRPO와의 실험 비교는 하지 않았습니다. 위 내용은 설계 단계의 판단입니다.

## 2. 저장소 구조

```
train_search.py          탐색 루프 (Gumbel-REINFORCE + EMA 기준선, Top-K 재평가)
ppo_env.py               환경: 텐서 시퀀스, 관측, 보상(정확도/LUT 지연/BitOps)
latency_predictor.py     지연시간 LUT 로더·예측기
memory_predictor.py      가중치 파일 크기 추정 (로그용)
quant_wrappers.py        PTQ 래퍼 (CPU: W4/W8/FP32, GPU: FP4/FP8/FP16)
calibration.py           활성값 캘리브레이션 (percentile / minmax / MSE)
evaluate_latency.py      정책의 예측 지연 vs 실측 지연 비교
plot_results.py          탐색 trace 시각화
utils/                   실모델 평가기, 평가 스위트(ImageNet zero-shot, retrieval), 시드, 로거
config/                  모델별 탐색 설정(model_zoo), 평가 설정, 퀵스타트 설정
latency_lut/             LUT 측정 스크립트와 측정된 LUT(luts/*.json)
scripts/                 데이터·모델 다운로드, baseline 정책 생성, 평가, 결과 집계·그림
outputs/policies/        학습된 AutoQuant 정책과 baseline 정책 (JSON)
results/                 탐색 로그 48개, 평가 결과 CSV, 집계 요약, 퀵스타트 실행 예시
report/                  보고서 PPT·PDF, 그림, 수식 LaTeX 소스(equations/)
tests/                   단위 테스트
```

## 3. 설치

Python 3.10 이상이 필요합니다.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # torch는 사용 중인 CUDA 버전에 맞게 설치
```

- CPU 백엔드 탐색·평가는 추가 패키지 없이 동작합니다(Windows / Linux, 정확도 평가는 GPU에서 가속 가능).
- GPU 백엔드의 FP8/FP4는 Linux + NVIDIA Transformer Engine 또는 bitsandbytes가 필요합니다.
- CPU LUT를 새로 측정할 때만 `openvino`가 필요합니다. 측정된 LUT는 `latency_lut/luts/`에 포함되어 있습니다.
- Windows 콘솔에서 로그의 그리스 문자(τ)가 깨져 보이면 `set PYTHONIOENCODING=utf-8`을 먼저 실행하세요.

## 4. 실행 방법

### 4.1 빠른 동작 확인 (데이터·모델 다운로드 불필요)

```bash
python train_search.py --config config/quickstart_toy.yaml --backend cpu
```

합성 Transformer 블록 1개(텐서 6개)에 대해 REINFORCE를 40회 갱신합니다. CPU만으로 2~3분 걸리고
`outputs/quickstart_toy/`에 `layer_bits.json`(선택된 정책)과 `results.csv`(갱신별 보상)가 저장됩니다.

### 4.2 실제 파이프라인 축소 실행 (CLIP ViT-B/16 + COCO Karpathy)

```bash
python scripts/download_coco_karpathy.py --root data/eval/coco      # COCO 2014 이미지 + Karpathy split (약 20GB)
python train_search.py --config config/quickstart_clip_vit_b16.yaml --backend cpu
```

논문 설정과 같은 탐색 공간·보상·LUT를 쓰되 윈도우 256개 샘플, 갱신 30회(`arch.max_updates`)로 줄인 설정입니다.
RTX 3070 한 장에서 약 5분 걸립니다. 실제 실행 로그와 결과는 [`results/quickstart_example/`](results/quickstart_example)에 있습니다.

### 4.3 전체 실험 재현

```bash
# (1) 데이터와 모델
python scripts/download_coco_karpathy.py --root data/eval/coco
python scripts/download_eval_datasets.py --root data                 # ImageNet-1k 등 평가 데이터
python scripts/download_model_zoo.py                                 # config/model_registry.yaml의 24개 모델

# (2) (선택) 대상 하드웨어에서 LUT 재측정
python latency_lut/measure_gpu.py --out outputs/measure_gpu.json --timing events
python latency_lut/measure_cpu_openvino.py --out outputs/measure_cpu_openvino.json
python latency_lut/merge_lut.py --base latency_lut/luts/gpu_bnb.json --measure outputs/measure_gpu.json \
    --out latency_lut/luts/gpu_bnb.json --prefer measure

# (3) 정책 탐색: 모델 1개 또는 전체
python train_search.py --config config/model_zoo/clip/clip_vit_b16.yaml --backend gpu
bash scripts/run_all_models.sh --backends "gpu cpu"

# (4) baseline 정책 (FP32 / Uniform-W8 / Uniform-W4 / Evolutionary)
python scripts/build_baseline_policies.py

# (5) 평가: zero-shot ImageNet-1k + 실측 지연시간
python scripts/run_full_evaluation.py --policy outputs/policies/clip/vit_b16/gpu_autoquant.json \
    --backend gpu --out outputs/clip_vit_b16_gpu_autoquant/eval_gpu
python evaluate_latency.py --policy outputs/policies/clip/vit_b16/cpu_autoquant.json --backend cpu \
    --config config/model_zoo/clip/clip_vit_b16.yaml --batch-size 1      # LUT 예측 vs 실측 지연

# (6) 결과 집계와 그림
python scripts/summarize_results.py --outputs-root outputs --out-csv outputs/paper_main_table.csv
python scripts/analyze_results.py        # results/summary/*.csv, report/figures/*.png 생성 (GPU 불필요)
```

`run_all_models.sh`는 모델·백엔드별 로그를 `outputs/model_zoo_runs/`에 남깁니다. 이 저장소의
[`results/search_logs/`](results/search_logs)가 그 로그입니다.

### 4.4 테스트

```bash
pytest -q        # 99 passed
```

## 5. 학습된 모델 (정책) 다운로드

이 프로젝트에서 학습되는 대상은 신경망 가중치가 아니라 **텐서별 정밀도 정책**입니다. 백본은 공개된 사전학습 모델을
그대로 쓰고(PTQ), 학습 결과는 `layer → module → {w, a}` 형태의 JSON으로 저장됩니다.

| 계열 | 모델 | 학습된 정책 | 백본 (Hugging Face) |
|---|---|---|---|
| CLIP | ViT-B/16 | [GPU](outputs/policies/clip/vit_b16/gpu_autoquant.json) · [CPU](outputs/policies/clip/vit_b16/cpu_autoquant.json) | [openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16) |
| CLIP | ViT-B/32 | [GPU](outputs/policies/clip/vit_b32/gpu_autoquant.json) · [CPU](outputs/policies/clip/vit_b32/cpu_autoquant.json) | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) |
| CLIP | ViT-L/14 | [GPU](outputs/policies/clip/vit_l14/gpu_autoquant.json) · [CPU](outputs/policies/clip/vit_l14/cpu_autoquant.json) | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) |
| CLIP | ViT-L/14-336 | [GPU](outputs/policies/clip/vit_l14_336/gpu_autoquant.json) · [CPU](outputs/policies/clip/vit_l14_336/cpu_autoquant.json) | [openai/clip-vit-large-patch14-336](https://huggingface.co/openai/clip-vit-large-patch14-336) |
| SigLIP | 5개 모델 | [`outputs/policies/siglip/`](outputs/policies/siglip) | `google/siglip-*` ([`config/model_registry.yaml`](config/model_registry.yaml)) |
| SigLIP2 | 15개 모델 | [`outputs/policies/siglip2/`](outputs/policies/siglip2) | `google/siglip2-*` ([`config/model_registry.yaml`](config/model_registry.yaml)) |

각 모델 폴더에는 `{gpu,cpu}_autoquant.json`(탐색 결과)과 비교용 `{gpu,cpu}_{fp32,smoothquant,awq,hawq}.json`
(Full-Precision, Uniform-W8, Uniform-W4, Evolutionary)이 들어 있습니다. 정책을 모델에 적용하려면:

```python
import json
from transformers import CLIPModel
from quant_wrappers import apply_policy_to_model

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval()
policy = json.load(open("outputs/policies/clip/vit_b16/cpu_autoquant.json"))
apply_policy_to_model(model, policy=policy, backend="cpu")   # Linear 층을 양자화 래퍼로 교체
```

## 6. 실험 결과 요약

모델 24종(CLIP 4, SigLIP 5, SigLIP2 15) × 백엔드 2종 × 정책 5종 = 240개 조합을 ImageNet-1k 검증셋 전체(50,000장)로 평가했습니다.
아래는 FP32 대비 중앙값이며, 대괄호는 모델 24종에 대한 부트스트랩 95% 신뢰구간입니다
([`results/summary/delta_top1_by_method.csv`](results/summary/delta_top1_by_method.csv)).

| 백엔드 | 방법 | ΔTop-1 (pt) | 속도 (FP32/방법) | 크기 비 | BitOps 비 |
|---|---|---|---|---|---|
| GPU | **AutoQuant** | -0.52 [-0.75, -0.29] | 0.379 | 0.293 | 0.258 |
| GPU | Evolutionary | -0.46 [-0.71, -0.37] | 0.376 | 0.325 | 0.323 |
| GPU | Uniform-W8 | -0.12 [-0.16, -0.02] | 0.339 | 0.254 | 0.250 |
| GPU | Uniform-W4 | -1.26 [-1.69, -0.48] | 0.377 | 0.129 | 0.125 |
| CPU | **AutoQuant** | -2.13 [-3.03, -1.04] | 0.990 | 0.407 | 0.353 |
| CPU | Evolutionary | -0.01 [-0.02, +0.01] | 0.910 | 0.647 | 0.646 |
| CPU | Uniform-W8 | -0.00 [-0.04, +0.01] | 0.992 | 0.254 | 0.250 |
| CPU | Uniform-W4 | -22.84 [-27.04, -17.94] | 0.996 | 0.129 | 0.125 |

모델별 수치(정확도, 실측 지연, BitOps·크기 비, 탐색 요약)는 [`results/summary/per_model_results.csv`](results/summary/per_model_results.csv)에,
예측기 검증·타워 비중·retrieval·정책 구성 집계는 같은 폴더의 CSV에 있습니다. 모두 `python scripts/analyze_results.py`로 다시 만들 수 있습니다.

![ΔTop-1 with 95% CI](report/figures/delta_top1_ci.png)

![Top-1 vs latency and BitOps](report/figures/scatter_top1_vs_latency_bitops.png)

![Search reward trace](report/figures/learning_curve_clip_vit_b16.png)

주요 관찰:

- AutoQuant는 FP32 대비 크기·BitOps를 크게 줄이지만, 두 백엔드 모두 Uniform-W8보다 정확도와 BitOps가 함께 나쁩니다.
- LUT 예측과 실측 지연의 상관은 CPU에서 높고(r = 0.957) GPU에서 낮습니다(r = 0.402). GPU에서는 낮은 정밀도가 실제 속도 향상으로 이어지지 않았습니다.
- 탐색 로그에서 보상은 갱신이 진행되어도 뚜렷하게 오르지 않고, 학습된 정책의 정밀도 구성도 균등 분포에 가깝습니다
  (CPU: FP32 30% / W8 36% / W4 34%, GPU: FP16 35% / FP8 30% / FP4 35%). 원인 분석과 개선 방향은 보고서의 토의 부분에 정리했습니다.

## 7. 한계와 알려진 문제

- **탐색 예산**: 기본 설정(lr 3e-4, 약 100회 갱신)에서는 logit 변화가 작아 최종 정책이 Top-K 재평가에 크게 의존합니다.
- **윈도우 구성**: 학습 split의 캡션 수가 이미지 수의 5배라, 21번째 윈도우부터는 이미지가 소진되어 텍스트 타워만으로 보상이 계산됩니다.
- **시드**: 모든 탐색은 시드 42 한 번으로 수행했습니다. 신뢰구간은 시드가 아니라 모델 24종에 대한 것입니다. 다중 시드 실행은 `scripts/run_multi_seeds.py`로 할 수 있습니다.
- **설정 파일**: `config/model_zoo/`는 이 저장소의 결과를 만든 2025-10-31 시점 설정입니다(GPU 메뉴 {FP4, FP8, FP16}). 이 설정에서 SigLIP 계열은 비전 토큰 수를 197로 적었는데 실제는 196이라, LUT 조회 형상이 한 토큰 어긋나 있습니다.
- **LUT 한 항목 불일치**: `siglip2_giant_opt_patch16_256`의 `ffn1`은 LUT에 다른 폭(1408)으로 측정된 항목만 있어 현재 예측기의 strict 검사에서 걸립니다. 이 모델을 다시 탐색하려면 해당 연산을 재측정하거나 `latency.strict_missing: false`로 실행해야 합니다. 나머지 23개 모델은 두 백엔드 모두 LUT가 완전히 덮습니다.
- **Retrieval·ImageNet-V2 수치**는 이전 평가 파이프라인의 결과이며, 비-AutoQuant baseline이 백엔드별로 특징 캐시를 공유한 문제가 있어 참고용입니다.
- GPU 백엔드(FP8/FP4)는 Linux 서버(H100, Transformer Engine 2.7 / bitsandbytes 0.48)에서만 실행했습니다. CPU 백엔드 경로는 Windows + RTX 3070에서도 실행을 확인했습니다(4.1, 4.2, `evaluate_latency.py`, `pytest`).

## 8. 참고 문헌

- Williams, "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning", 1992 (REINFORCE)
- Jang et al., "Categorical Reparameterization with Gumbel-Softmax", ICLR 2017
- Schulman et al., "Proximal Policy Optimization Algorithms", arXiv 2017 (PPO)
- Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", arXiv 2024 (GRPO)
- Zoph & Le, "Neural Architecture Search with Reinforcement Learning", ICLR 2017
- Pham et al., "Efficient Neural Architecture Search via Parameters Sharing", ICML 2018
- Cubuk et al., "AutoAugment: Learning Augmentation Strategies from Data", CVPR 2019
- Wang et al., "HAQ: Hardware-Aware Automated Quantization with Mixed Precision", CVPR 2019
- Dong et al., "HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks", NeurIPS 2020
- Xiao et al., "SmoothQuant", ICML 2023 / Lin et al., "AWQ", MLSys 2024
- Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML 2021
