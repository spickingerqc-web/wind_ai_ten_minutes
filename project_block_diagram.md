# 해상 풍력발전 설비 예측 정비를 위한 AI 기반 풍속 예측 및 이상 감지 시스템

## 시스템 전체 블록도

```mermaid
flowchart TB
    subgraph DATA["① 데이터 수집 계층"]
        direction LR
        D1["🌤️ 기상 데이터<br/>(10분 단위)"]
        D2["⚙️ 풍력터빈 SCADA 데이터<br/>(진동, 온도, RPM, 발전량 등)"]
        D3["🌊 해양 환경 데이터<br/>(파고, 해류, 염분 등)"]
    end

    subgraph PREPROCESS["② 데이터 전처리 계층"]
        direction LR
        P1["결측치 보간<br/>& 이상치 제거"]
        P2["특징 엔지니어링<br/>(시간패턴, 이동통계,<br/>풍향, 습도 등)"]
        P3["시퀀스 생성<br/>(과거 2시간 → 미래 예측)"]
    end

    subgraph MODEL["③ AI 모델 계층"]
        direction TB
        M1["🧠 풍속 예측 모델<br/>BiLSTM + Attention"]
        M2["🔍 설비 이상 예측 모델<br/>예측 풍속 + SCADA 데이터 기반<br/>터빈 구성요소별 이상 징후 감지"]
        M1 -->|예측 풍속| M2
    end

    subgraph OPTIMIZE["④ 자동 최적화 계층"]
        direction LR
        O1["Optuna<br/>하이퍼파라미터<br/>자동 탐색"]
        O2["드리프트 감지<br/>& 자동 재학습"]
        O3["Claude AI<br/>분석 & 코드 수정"]
    end

    subgraph DASHBOARD["⑤ 예측 정비 대시보드"]
        direction LR
        DASH1["📊 실시간<br/>풍속 예측"]
        DASH2["🚨 설비별<br/>이상 확률 경고"]
        DASH3["🔧 정비 추천<br/>우선순위 & 일정"]
        DASH4["📈 이력 관리<br/>& 성능 추이"]
    end

    TURBINE["🌀 해상 풍력터빈<br/>(블레이드 · 발전기 · 베어링 · 요 시스템 · 피치 시스템<br/>기어박스(해당 시) · 타워 · 하부구조)"]

    DATA --> PREPROCESS
    PREPROCESS --> MODEL
    MODEL --> DASHBOARD
    OPTIMIZE -.->|모델 성능 개선| MODEL

    DASH2 -.->|정비 알림| TURBINE
    TURBINE -.->|운영 데이터 피드백| D2

    style DATA fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style PREPROCESS fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style MODEL fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style OPTIMIZE fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style DASHBOARD fill:#fce4ec,stroke:#c62828,stroke-width:2px
    style TURBINE fill:#fff9c4,stroke:#f57f17,stroke-width:2px
```

---

## 설비 이상 예측 흐름

```mermaid
flowchart LR
    subgraph INPUT["입력"]
        direction TB
        I1["예측 풍속<br/>(BiLSTM 출력)"]
        I2["SCADA 데이터<br/>진동 · 온도 · RPM<br/>피치각 · 발전량"]
    end

    subgraph ANALYSIS["이상 감지 분석"]
        direction TB
        A1["정상 운전 패턴<br/>학습 모델"]
        A2["실시간 데이터와<br/>정상 패턴 비교"]
        A3["이상 점수 산출<br/>(구성요소별)"]
    end

    subgraph COMPONENTS["터빈 구성요소별 진단"]
        direction TB
        C1["🔄 블레이드<br/>균열 · 결빙 · 피로"]
        C2["⚡ 발전기<br/>절연 · 과열 · 과부하"]
        C3["🔩 메인 베어링<br/>마모 · 진동 이상"]
        C4["↻ 요 시스템<br/>정렬 오류 · 구동 이상"]
        C5["🔧 피치 시스템<br/>유압/전기 구동 이상"]
        C6["⚙️ 기어박스<br/>마모 · 윤활 · 과열<br/>(기어드 방식 해당)"]
        C7["🏗️ 타워 · 하부구조<br/>부식 · 구조 피로 · 세굴"]
    end

    subgraph OUTPUT["출력"]
        direction TB
        O1["🟢 정상"]
        O2["🟡 주의<br/>모니터링 강화"]
        O3["🔴 경고<br/>정비 필요"]
    end

    INPUT --> ANALYSIS
    ANALYSIS --> COMPONENTS
    COMPONENTS --> OUTPUT

    style INPUT fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style ANALYSIS fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style COMPONENTS fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style OUTPUT fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
```

---

## 상세 블록도 — 풍속 예측 AI 학습 파이프라인

```mermaid
flowchart TD
    START(["시스템 시작"])

    subgraph DATAPIPE["데이터 파이프라인"]
        DP1["10분 단위 기상 데이터 로드"]
        DP2["10분 리샘플링 + 결측치 보간"]
        DP3["특징 엔지니어링<br/>━━━━━━━━━━━━━━━<br/>풍속, 온도, 기압, 풍향, 습도<br/>시간 sin/cos, 요일 sin/cos<br/>풍속 이동평균/표준편차/변화량<br/><b>→ 12개 특징</b>"]
        DP4["MinMaxScaler 정규화"]
        DP5["시퀀스 생성<br/>(과거 12스텝 → 1스텝 후 예측)"]
        DP6["Train / Val / Test 분할<br/>(70% / 15% / 15%)"]
    end

    subgraph OPTUNA["Optuna 하이퍼파라미터 탐색"]
        OPT1["TPE Sampler<br/>+ MedianPruner"]
        OPT2["탐색 공간<br/>━━━━━━━━━━━━━━━<br/>hidden_size: 64~512<br/>num_layers: 1~4<br/>dropout: 0.1~0.5<br/>fc_size: 32~256<br/>lr: 1e-4 ~ 1e-2<br/>weight_decay: 1e-6 ~ 1e-2"]
        OPT3["Trial 학습 + Pruning"]
        OPT4["최적 파라미터 선정"]
    end

    subgraph TRAIN["모델 학습"]
        TR1["BiLSTM + Attention 모델 생성"]
        TR2["AdamW + CosineAnnealing"]
        TR3["HuberLoss 기반 학습<br/>+ AMP 혼합 정밀도"]
        TR4["EarlyStopping<br/>(patience=20)"]
    end

    subgraph EVAL["평가 & 진단"]
        EV1["테스트 세트 평가<br/>(MAE, RMSE)"]
        EV2["과적합 진단<br/>(val/train loss 비율)"]
        EV3{"드리프트<br/>감지?"}
    end

    subgraph CLAUDE["Claude AI 분석"]
        CL1["성능 변화 분석"]
        CL2["과적합 위험도 평가"]
        CL3{"코드 수정<br/>필요?"}
        CL4["model.py 자동 수정"]
    end

    LOG["📁 로그 저장<br/>(JSON + 마크다운 + 그래프)"]
    BEST{"최고 성능<br/>갱신?"}
    SAVE["🏆 모델 저장<br/>(best_model.pt)"]
    WAIT["⏳ 대기 → 다음 Iteration"]

    START --> DATAPIPE
    DP1 --> DP2 --> DP3 --> DP4 --> DP5 --> DP6

    DP6 --> OPTUNA
    OPT1 --> OPT2 --> OPT3 --> OPT4

    OPT4 --> TRAIN
    TR1 --> TR2 --> TR3 --> TR4

    TR4 --> EVAL
    EV1 --> EV2 --> EV3
    EV3 -- "Yes" --> DP1
    EV3 -- "No" --> CLAUDE

    CL1 --> CL2 --> CL3
    CL3 -- "Yes" --> CL4
    CL3 -- "No" --> LOG
    CL4 --> LOG

    LOG --> BEST
    BEST -- "Yes" --> SAVE --> WAIT
    BEST -- "No" --> WAIT
    WAIT -->|"무한 반복"| OPTUNA

    style DATAPIPE fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style OPTUNA fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style TRAIN fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style EVAL fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style CLAUDE fill:#fce4ec,stroke:#c62828,stroke-width:2px
    style SAVE fill:#fff9c4,stroke:#f57f17,stroke-width:2px
```

---

## 모델 구조 — BiLSTM + Attention

```mermaid
flowchart LR
    INPUT["입력 시퀀스<br/>(B, 12, 12)<br/>━━━━━━━━━<br/>배치 × 타임스텝 × 특징"]

    LSTM["Bidirectional LSTM<br/>━━━━━━━━━━━━━━<br/>hidden_size: 64~512<br/>num_layers: 1~4<br/>dropout 적용"]

    DROP["Dropout<br/>(모든 레이어에 적용)"]

    ATTN["Attention Layer<br/>━━━━━━━━━━━━━━<br/>전체 타임스텝 가중합<br/>softmax 기반 가중치 학습"]

    NORM["LayerNorm"]

    FC["FC Layer<br/>━━━━━━━━━━━━━━<br/>Linear → GELU → Dropout<br/>→ Linear(1)"]

    OUTPUT["예측값<br/>10분 후 풍속<br/>(m/s)"]

    INPUT --> LSTM --> DROP --> ATTN --> NORM --> FC --> OUTPUT

    style INPUT fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style LSTM fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style ATTN fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style FC fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style OUTPUT fill:#fce4ec,stroke:#c62828,stroke-width:2px
```

---

## 자동 최적화 루프

```mermaid
flowchart LR
    A["Optuna<br/>하이퍼파라미터 탐색<br/>(TPE + Pruning)"]
    B["최적 파라미터로<br/>LSTM 학습"]
    C["테스트 평가<br/>(MAE, RMSE)"]
    D["드리프트 감지<br/>(이동평균 기반)"]
    E["Claude AI<br/>분석 + 코드 수정"]
    F["로그 저장<br/>+ 모델 갱신"]

    A --> B --> C --> D --> E --> F
    F -->|"무한 반복"| A

    style A fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style B fill:#fff3e0,stroke:#e65100,stroke-width:2px
    style C fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style D fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style E fill:#fce4ec,stroke:#c62828,stroke-width:2px
    style F fill:#fff9c4,stroke:#f57f17,stroke-width:2px
```

---

## 기술 스택

| 구분 | 기술 |
|------|------|
| 딥러닝 프레임워크 | PyTorch (BiLSTM, Attention) |
| 하이퍼파라미터 최적화 | Optuna (TPE Sampler, MedianPruner) |
| AI 분석 에이전트 | Claude API (자동 분석 + 코드 수정) |
| 데이터 전처리 | Pandas, NumPy, scikit-learn |
| GPU 가속 | CUDA AMP (혼합 정밀도 학습) |
| 시각화 | Matplotlib |
| 데이터 | 10분 단위 기상 관측 데이터 |
