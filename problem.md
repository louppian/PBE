# PBE — 동일한 소견 조합 안에서 영상은 판독문의 어떤 차이를 구별할 수 있는가

MIMIC-CXR의 한 판독문에는 **우측에 중등도의 흉수가 있고 좌측에는 흉수가 없다**고 적혀 있다. 다른 판독문에는 **좌측에 소량의 흉수가 있다**고 적혀 있다. 좌측 흉수에 대한 두 판독문의 기술은 정반대다. 그런데 CheXpert와 NegBio는 두 study 모두에서 흉수만 양성, 나머지 13개 소견은 미언급으로 기록했다.

이 두 영상에 같은 14개 상태를 예측하면 원본 레이블을 모두 맞힌다. 두 판독문을 서로 바꿔 연결해도 레이블 일치율은 그대로다. **그렇다면 소견 조합을 이미 알고 있을 때, 영상 표현에는 자기 판독문을 구별할 만큼 구체적인 의미가 남아 있는가?** 이것이 PBE의 연구 질문이다.

이 질문에 답하려면 먼저 두 가지를 구분해야 한다. **레이블을 만들 때 어느 문장을 읽었는가**는 자동 추출 과정이 결정한다. **어느 문장이 영상에서 관찰할 수 있는 정보를 담는가**는 그 문장의 내용에 달려 있다. 같은 Findings 문장이 첫 번째 조건에서 제외되면서 두 번째 조건을 만족할 수 있다.

## 1. 같은 14개 상태를 가진 실제 판독문 세 건

아래는 MIMIC-CXR validation의 서로 다른 세 study다. 판독문은 원본의 비식별 표시를 유지하고 줄바꿈과 공백만 정리했다. 세 건 모두 Impression이 있어 해당 구간이 두 자동 추출기의 입력이 된다.

### A · Study 53956979

> FINAL REPORT
>
> **INDICATION:** ___ year old man with pleural effusion // eval
>
> **TECHNIQUE:** PA and lateral views of the chest
>
> **COMPARISON:** ___
>
> **FINDINGS:** Cardiomediastinal silhouette is stable. Moderate right pleural effusion has decreased in size with better aeration of the right lung. The left lung is clear. There is no left pleural effusion. No pneumothorax.
>
> **IMPRESSION:** Interval decreased moderate right pleural effusion.

### B · Study 58918762

> FINAL REPORT
>
> **INDICATION:** Chronic low back pain, now with pleuritic chest pain.
>
> **COMPARISON:** None available.
>
> **FINDINGS:** PA and lateral views of the chest. Low lung volumes. There is a small left pleural effusion. Heart size is normal. There are no focal opacities concerning for pneumonia. The mediastinal and hilar contours are normal. No pneumothorax.
>
> **IMPRESSION:** Small left pleural effusion. Otherwise, unremarkable examination of the chest.

### C · Study 57415824

> FINAL REPORT
>
> **EXAMINATION:** CHEST (PA AND LAT)
>
> **INDICATION:** ___F COPD, dementia admitted s/p fall with UTI, with recurrent fever // r/o PNA
>
> **IMPRESSION:** As compared to ___ radiograph, the patient is rotated towards the left. The periphery of the left lung base is less well evaluated than on the prior exam. Remainder of the lungs are well visualized and grossly clear. Small bilateral pleural effusions are a persistent finding.

| 원문과 배포 레이블 비교 | A | B | C |
|---|---|---|---|
| 흉수 위치와 정도 | 우측 중등도, 좌측 없음 | 좌측 소량 | 양측 소량 |
| 시간적 변화 | 감소 | 비교 검사 없음 | 지속 |
| 원문에서 기흉 기술 | 명시적 음성 | 명시적 음성 | 미언급 |
| 추가 관찰 | 우측 폐 통기 개선 | 낮은 폐용적 | 좌측 회전, 좌측 폐기저부 평가 제한 |
| CheXpert 원본 14개 상태 | 흉수 1, 나머지 13개 null | 동일 | 동일 |
| NegBio 원본 14개 상태 | 흉수 1, 나머지 13개 null | 동일 | 동일 |

세 건의 상태는 배포 CSV에서 study ID로 대조했다. 여기에는 **두 종류의 정보 소실**이 함께 보인다. A와 B의 기흉 음성은 Findings에서 Impression으로 넘어갈 때 빠졌다. 반면 세 건의 흉수 위치와 정도는 Impression까지 남았지만, 흉수 양성이라는 한 상태로 변환될 때 차이가 사라졌다.

## 2. 원본 Structured Label이 만들어지는 과정

한 study의 영상 집합을 $\mathcal I=\{I_1,\ldots,I_M\}$, 전체 판독문을 $R$, 원문 순서와 반복을 유지한 문장 목록을 $\mathcal R=(r_1,\ldots,r_n)$으로 둔다. $E(R)$은 레이블 생성에 선택된 텍스트이고, $\mathcal R_E$는 그 구간을 문장 단위로 읽은 입력이다. $T$는 선택된 텍스트를 14개 소견 상태로 변환하는 추출기다.

$$
R\xrightarrow{\text{구간 선택 }E} E(R)
\xrightarrow{\text{상태 추출 }T} Y,\qquad
Y=T(E(R))=(y_1,\ldots,y_{14}),\qquad
y_i\in\{1,0,-1,\mathrm{null}\}.
$$

### 2.1. 두 추출기는 먼저 같은 텍스트를 받는다

[MIMIC-CXR-JPG 원논문 3쪽](https://arxiv.org/pdf/1901.07042#page=3)과 [PhysioNet v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/)은 Impression을 우선하고, 없으면 Findings를, 둘 다 없으면 마지막 구간을 사용한다고 설명한다. 한 구간을 선택한 뒤 그 텍스트에서 14개 소견을 함께 추출한다.

공개 코드는 형식이 특이한 판독문에 문자 위치 또는 구간명 예외를 먼저 적용한다. 일반 경로에서는 제목을 정규화하고 빈 Impression과 Findings를 제거한다. 같은 제목이 반복되면 해당 이름의 마지막 구간을 고른다. 아래는 로컬 원문 227,835건에 이 규칙을 적용한 결과다.

| 선택된 텍스트 | Study 수 | 선택 조건 |
|---|---:|---|
| Impression | 189,561 | Findings도 있는 128,032건과 Impression만 있는 61,529건 |
| Findings | 27,684 | Impression이 없고 Findings가 존재 |
| 마지막 문단 | 10,514 | 두 구간이 없고 파서가 마지막 문단을 분리 |
| Comparison | 22 | 앞선 일반 후보가 없어 Comparison 사용 |
| 지정된 구간명 | 23 | study별 예외 |
| 지정된 문자 위치 | 31 | study별 예외. 이 중 8건은 배포 레이블 행 누락 |
| **전체** | **227,835** | **두 자동 레이블 파일에 각각 227,827건 수록** |

전체의 **56.2%인 128,032건**에서 Findings와 Impression이 함께 존재했다. 이때 영상 관찰을 상세히 기술한 Findings가 추출 구간 밖에 놓인다. 반대로 Impression이 없으면 같은 종류의 Findings가 소견 예측의 근거가 된다.

### 2.2. 같은 구간을 읽어도 상태 판정은 달라질 수 있다

CheXpert는 소견명·동의어·약어를 찾아 각 언급의 문맥에서 양성·음성·불확실을 판정하고 여러 언급을 통합한다. MIMIC-CXR-JPG의 NegBio도 CheXpert의 소견 탐색 패턴을 쓰며 부정·불확실성 판정에 NegBio의 규칙을 적용한다. 따라서 **두 파일에 공통인 구간 선택의 영향**과 **선택된 텍스트를 해석하는 규칙의 차이**를 나눠 볼 수 있다.

| 배포 CSV 값 | 의미 | PBE 내부 인덱스 |
|---|---|---:|
| 1 | 양성 | 0 |
| 0 | 명시적 음성 | 1 |
| −1 | 불확실 | 2 |
| 레이블 행 안의 빈 셀 | 미언급으로 학습 | 3 |
| 레이블 행 전체 누락 | 소견 감독을 건너뛰고 문장 복원에만 사용 | — |

No Finding은 다른 13개 소견과 별도 이상 소견 목록을 함께 확인하는 규칙을 따른다. 특히 null은 해당 추출기가 선택된 텍스트에서 그 소견에 상태값을 부여하지 않았다는 뜻이다. 전체 판독문에 기술된 음성과 구분해야 한다.

**실제 판정 차이 · Study 52569432**의 Impression은 “Pigtail right base. No pneumothorax, reduced effusion.”이다.

| 원본 소견 | CheXpert | NegBio |
|---|---|---|
| Pneumothorax | 음성 | 음성 |
| Pleural Effusion | 양성 | 음성 |
| No Finding | 미언급 | 양성 |

두 배포 파일의 study ID는 모두 일치했다. 227,827건 중 205,668건은 14개 상태가 완전히 같고, 22,159건(9.73%)은 한 항목 이상 달랐다. 이 차이는 같은 문구를 각 추출기가 어떻게 판정했는지 보여준다. 반면 앞의 A와 B에서 두 추출기 모두 기흉을 미언급으로 기록한 이유는 입력 Impression에 기흉 문장이 빠졌기 때문이다. 두 결과를 결합하더라도 빠진 문장을 직접 읽으려면 원문으로 돌아가야 한다.

이하 PBE에서 $Y$는 **원본 CheXpert 행**을 가리킨다. NegBio는 동일한 원문을 사용한 비교 자료로 제시했다.

## 3. 어느 문장이 소견 예측의 근거이고, 어느 문장이 영상 정보를 담는가

| 구간 | 원문에서 맡는 역할 | 레이블 생성과의 관계 | 현재 영상과 연결할 때 |
|---|---|---|---|
| Findings | 위치·정도·형태와 명시적 음성 등 상세 관찰 | Impression이 있으면 일반적으로 제외 | 구체적인 영상 소견을 제공한다. |
| Impression | 관찰을 종합한 결론 | 우선 선택 | 현재 소견에 더해 이전 검사와의 비교도 들어갈 수 있다. |
| History / Indication | 병력·증상·검사 목적 | 일반적으로 제외 | 발열이나 흉통 등은 현재 영상만으로 확인하기 어렵다. |
| Technique / Examination | 촬영 방향·방법 | 일반적으로 제외 | 촬영 방향처럼 영상에서도 구별 가능한 정보가 있다. |

Study A의 “No pneumothorax.”는 외부에 있어도 실제 영상 관찰을 담는다. 반대로 Impression의 “Interval decreased”는 추출 구간 안에 있어도 이전 검사와의 비교가 필요하다. **추출 구간 여부를 영상에서 추론 가능한 정보의 경계로 사용하면 두 방향에서 모두 어긋날 수 있다.**

### 실제로 같은 소견 문장이 서로 다른 학습 경로를 타는 경우

다음 두 study는 뒤의 시각화에 사용한 validation 100건에 포함돼 있다. 표에는 문장 캐시에서 기흉과 관련된 부분을 발췌했다.

| 구분 | Study 58711037 | Study 58239562 |
|---|---|---|
| Findings의 실제 문장 | There is no pleural effusion or pneumothorax. | No evidence of pneumothorax. |
| Impression | No evidence of pneumonia. | 구간 없음 |
| $E(R)$ | Impression | Findings |
| 두 추출기의 기흉 상태 | 모두 미언급 | 모두 음성 |
| 전체 문장 수 / 추출 문장 수 | 7 / 1 | 5 / 4 |
| 해당 기흉 문장이 참여한 학습 | 문장 복원 | 문장 복원과 소견 예측 |

첫 study의 소견 그래프가 읽는 문장은 폐렴의 증거가 없다는 한 문장이다. 두 번째 study의 그래프는 Findings 네 문장을 함께 읽는다. 두 기흉 문장의 의미는 같은 방향이지만, 해당 문장이 원본 관측을 생성하는 데 참여했는지는 다르다.

## 4. 문장 임베딩에서 추출 구간 안팎이 겹치는 이유

### 4.1. 같은 100개 study에서 비교한 문장 분포

Validation 1,808건에서 추출 문장들이 전체 판독문에서 순서대로 한 곳에 대응하고 외부 문장도 존재하는 1,453건을 찾았다. 첫 문장에 붙은 구간 제목 차이를 허용하고 seed 42로 100건을 비복원 추출했다. 이 중 65건은 두 구간이 모두 있었고 20건은 Impression만, 11건은 Findings만, 4건은 두 제목 모두 없었다.

각 점은 전체 판독문 안에서 문장 한 개가 출현한 위치다. 고유 문장 ID 780개가 총 882회 등장했다. 같은 문장의 반복도 유지했다. 동결 CLEAR의 768차원 문장 특징을 BEST의 공유 Sentence Encoder에 통과시킨 **그래프 적용 전 256차원 표현**을 사용했다. 평가 모드에서 동일한 벡터에 PCA, t-SNE(perplexity 30), UMAP(이웃 15, min_dist 0.1)을 적용했다.

![PCA, t-SNE, UMAP에서 비교한 추출 구간 308문장과 외부 574문장](results/sentence_sections_100/sections.png)

**그림 1.** 주황색은 추출 구간 308회, 청록색은 외부 574회다. PCA의 중앙부에서 두 색이 겹치고 외부 문장이 더 넓게 분포한다. t-SNE와 UMAP에서는 한 색이 우세한 작은 군집과 두 색이 섞인 군집이 공존한다. 첫 두 주성분이 설명하는 분산은 15.8%다.

### 4.2. 원래 256차원에서도 겹치는가

각 문장에서 유클리드 거리가 가까운 문장 10개를 찾았다. 같은 study와 같은 문장 ID를 후보에서 제외했다. 질의별로 이웃 중 같은 구간의 비율을 계산한 다음 문장 출현 단위로 평균했다. 두 그룹의 크기가 달라 같은 후보 집합에서 균일하게 뽑을 때의 기대값을 함께 제시한다.

| 기준 문장 | 무작위로 뽑은 같은 구간 비율의 기대값 | 최근접 10개 중 같은 구간 비율 | 반대 구간이 한 번 이상 등장한 질의 |
|---|---:|---:|---:|
| 추출 구간 | 34.7% | 53.8% | 277 / 308 |
| 외부 | 64.9% | 72.9% | 430 / 574 |

두 그룹 모두 같은 구간의 문장이 무작위 기대보다 가까이 모인다. 동시에 **882개 중 707개(80.2%)**의 이웃에 반대 구간 문장이 포함됐다. 이 100건에서는 구간별 차이와 넓은 겹침이 함께 관찰된다.

왜 둘이 함께 나타나는지 세 가지 근거가 있다.

1. **문장 내용이 공유된다.** “No pneumothorax.”, “Lungs are clear.”를 비롯한 5개 문장 ID가 양쪽에서 총 26회 등장했다. 동일 ID는 같은 CLEAR 특징을 참조하고, 평가 모드의 같은 변환기를 거쳐 동일한 좌표를 갖는다. 위 이웃 계산은 동일 ID를 제외한 뒤에도 겹침이 이어짐을 보여준다.
2. **구간을 고르는 규칙은 보고서 전체 구성에 달려 있다.** 앞의 두 기흉 문장처럼 비슷한 소견이 Impression의 유무에 따라 서로 다른 그룹으로 분류된다. 외부에는 소견 문장과 검사 목적·촬영 조건도 함께 들어간다.
3. **구간 제목도 입력 특징에 포함된다.** 100건 중 96건은 추출 구간 첫 문장의 전체 판독문용 ID와 소견 예측용 ID가 달랐다. 예를 들어 Study 58711037에서 “Impression: No evidence of pneumonia.”는 ID 2028, 제목을 뺀 문장은 ID 461이다. 그림 1은 전체 판독문용 ID를 사용했다. 추출 구간만 실제 소견 예측용 ID로 바꿔 같은 계산을 반복하면 추출 구간의 같은 그룹 이웃 비율은 53.8%에서 47.2%로, 외부는 72.9%에서 73.5%로 변한다.

문장의 내용과 구간 제목, 공통된 변환 방식이 함께 작용한다. 이 비교로 확인한 범위는 관측된 이웃 구성과 제목 처리에 따른 변화다.

## 5. 왜 학습 신호는 구분하고 Sentence Encoder는 공유하는가

![전체 문장은 복원에 사용하고 추출 구간은 소견 그래프에도 넣으며 Sentence Encoder를 공유하는 구조](results/sentence_sections_100/stage1_paths.png)

**그림 2.** 위쪽 복원 경로는 추출 구간까지 포함한 전체 판독문을 읽는다. 아래쪽 소견 예측 경로는 레이블 행이 있는 study의 추출 구간을 읽는다. 두 경로가 같은 변환기를 각각 호출한다.

| 문장 출현 위치 | 문장 복원 | 소견 예측 | 학습 목적 |
|---|---|---|---|
| 추출 구간 | 참여 | 참여 | 세부 의미를 보존하고 원본 상태 조합을 설명한다. |
| 외부 구간 | 참여 | 직접 감독에서 제외 | 레이블에 반영되지 않은 상세 관찰까지 보존한다. |
| 레이블 행 누락 study | 참여 | 제외 | 사용할 수 있는 문장 특징으로 학습한다. |

### 5.1. 전체 문장을 복원하는 이유

문장 $r_j$의 CLEAR 특징을 $e_j^R\in\mathbb R^{768}$, 학습 표현을 $a_j^R=g_\theta(e_j^R)\in\mathbb R^{256}$으로 둔다. 문장 변환기는 선형 변환과 GELU, 학습 시 dropout 0.2를 사용한다. 복원기 $D_{\mathrm{sent}}$는 각 문장 표현에서 원래 CLEAR 특징을 복원한다.

$$
\ell_{\mathrm{rec}}(R)=\frac{1}{768n}
\sum_{j=1}^{n}\|D_{\mathrm{sent}}(a_j^R)-e_j^R\|_2^2.
$$

A와 B에 같은 흉수 양성 정답을 주더라도 좌측과 우측, 소량과 중등도를 기술한 문장의 CLEAR 특징은 서로 다를 수 있다. 문장별 복원은 그 차이를 보존할 학습 신호를 제공한다. 외부까지 포함해야 A의 ‘좌측 흉수 없음’처럼 Impression에서 생략된 문장도 이 신호를 받는다.

### 5.2. 소견 그래프에는 왜 추출 구간의 문장들을 넣는가

Study 58711037에서 외부의 기흉 음성 문장을 구간 표시 없이 함께 읽게 하면 모델은 명시적 음성 근거를 보면서 정답인 미언급을 예측해야 한다. 소견 예측 입력을 $E(R)$에 맞추면 원본 레이블을 생성한 텍스트와 학습 근거가 일치한다.

그 안에서도 한 문장이 여러 소견을 설명하고 여러 문장이 한 소견의 근거가 된다. 소견 $i$의 근거를 $\mathcal R_i\subseteq\mathcal R_E$로 두고, 실제 모델은 연속적인 가중치로 그 관련성을 학습한다. 소견별로 $w_{j\ell i}$가 문장 $\ell$에서 문장 $j$로 전달할 정보를 조절한다. 두 차례 갱신한 후 $\alpha_{ij}$가 문맥이 반영된 각 문장을 얼마나 읽을지 정한다. 여러 문장이 동시에 기여할 수 있도록 각 연결과 읽기에 독립 sigmoid를 쓴다.

이렇게 얻은 소견별 표현 $c_i^R$을 공통 헤드에서 읽는다. 이전 상태를 비워 둔 잠정 예측과 train에서 관측한 상태 조합의 빈도로 처리 순서 $\tau$를 먼저 정한다. 그 순서에 따라 원래 소견 ID별로 이전 상태를 기록한다.

$$
\ell_{\mathrm{set}}(R,Y)=
-\sum_{m=1}^{14}
\log p_\theta(y_{\tau_m}\mid c_{\tau_m}^R,Y_{\tau_{<m}}).
$$

결합 NLL에는 앞선 정답 상태를, 실제 예측에는 앞선 예측 상태를 넣는다. **소견 감독은 문장들을 함께 읽은 study 단위의 상태 조합에 걸린다.** 개별 문장은 그래프를 통해 이 손실에 기여하며 기울기의 크기는 연결과 읽기 가중치에 따라 달라진다.

### 5.3. 같은 문장을 같은 규칙으로 변환하는 이유

‘기흉 없음’의 직접적인 소견 감독 여부는 다른 구간의 존재에 따라 달라진다. 이때 같은 문장을 같은 방식으로 표현하려면 구간 선택과 문장 의미 변환을 분리하는 편이 자연스럽다. 두 경로가 공유하는 $g_\theta$의 업데이트는 다음과 같다.

$$
\mathcal L_1=\mathcal L_{\mathrm{rec}}+\mathcal L_{\mathrm{set}},\qquad
\nabla_\theta\mathcal L_1=
\nabla_\theta\mathcal L_{\mathrm{rec}}+\nabla_\theta\mathcal L_{\mathrm{set}}.
$$

복원은 전체 study에서, 소견 손실은 레이블 감독이 있는 study에서 평균한다. 외부 문장의 해당 출현은 복원 계산에만 들어간다. 추출 구간의 문장으로 소견 예측을 학습하며 바뀐 가중치는 다음번 외부 문장 변환에도 그대로 사용된다. 따라서 **문장의 출현 위치에 따라 직접 받는 감독이 다르면서도 두 그룹이 같은 의미 공간을 공유한다.**

### 5.4. 입력 범위를 바꿨을 때 실제로 어떤 오답이 늘었는가

같은 BEST 가중치로 test 3,269건에서 소견 예측 입력만 바꾼 기존 결과다. 정답은 원본 CheXpert이고 macro-F1은 14개 소견과 4개 상태의 F1을 동일 가중치로 평균한 값이다.

| 소견 그래프의 입력 | Test macro-F1 | 전체 오답 | 정답이 미언급인 항목의 오답 |
|---|---:|---:|---:|
| 레이블 추출 구간 | 0.771601 | 1,399 | 250 |
| 전체 판독문 | 0.566476 | 8,644 | 6,796 |

늘어난 오답 7,245개 중 6,546개(90.4%)가 미언급 상태에서 발생했다. 외부의 명시적 관찰과 원본의 미언급이 한 보고서 안에 공존한다는 사례와 일관된다. 이 비교가 보여주는 범위는 추출 구간으로 학습한 고정 모델에서 입력을 바꾼 효과다. 전체 판독문 재학습의 결과나 개별 오류의 원인은 따로 구분해야 한다.

## 6. 의미 투영과 같은 관측 안에서의 영상–판독문 대응

문장 의미 표현의 집합을 $\mathcal A_R=\{a_j^R\}_{j=1}^n$으로 둔다. $T\circ E$는 원문에서 실제 배포 레이블을 생성하는 절차이고, $\pi$는 학습한 의미 표현과 그 관측의 관계를 기술하는 개념적 투영이다.

$$
A_{i,t}=\{\mathcal A\in\mathfrak A:\pi_i(\mathcal A)=t\},\qquad
\mathcal E_Y=\pi^{-1}(Y)=\bigcap_{i=1}^{14}A_{i,y_i}.
$$

- **포함** — 흉수 양성에 기흉 미언급 조건을 추가하면 두 조건을 만족하는 범위는 흉수 양성 범위에 포함된다.
- **공존** — 흉수 양성과 무기폐 양성처럼 서로 다른 소견의 상태가 한 study에 함께 나타날 수 있다.
- **배타** — 동일한 소견의 최종 관측에서 서로 다른 두 상태는 배타적이다. A의 우측 흉수 양성과 좌측 흉수 음성은 위치가 다른 세부 기술이므로 한 판독문에 공존한다.

의미 공간에서 조건을 만족하는 범위가 $\mathcal E_Y$다. 레이블 출력 공간에서는 $B_{i,t}=\{Y':y'_i=t\}$와 $\Omega_Y=\bigcap_i B_{i,y_i}$를 정의한다. 결합 NLL이 높이려는 확률은 이 출력 사건의 확률 $P_\theta(\Omega_Y\mid\mathcal A)=p_\theta(Y\mid\mathcal A)$다.

세 판독문 A, B, C를 각각 $R_1,R_2,R_3$으로 두면 모두 흉수 양성, 나머지 13개 미언급이라는 관측 조건을 공유한다. 아래 식의 왼쪽은 학습 표현이 보존해야 할 차이이고, 오른쪽은 세 원본 관측이 같다는 조건이다.

$$
\mathcal A_{R_i}\ne\mathcal A_{R_j}\ (i\ne j),\qquad
\pi(\mathcal A_{R_1})=\pi(\mathcal A_{R_2})=\pi(\mathcal A_{R_3})=Y.
$$

**영상이 만족해야 하는 두 조건**은 다음과 같다.

$$
\mathcal A_I\leftrightarrow\mathcal A_R,\qquad
\mathcal A_I\in\mathcal E_Y.
$$

첫 조건은 자기 study의 세부 의미와 대응하는 것이고, 둘째는 같은 관측 기준으로 읽을 때 전체 상태 조합을 설명하는 것이다. A와 B를 서로 바꿔도 둘째 조건은 그대로다. 첫 조건을 확인하려면 같은 $Y$를 가진 후보끼리 비교해야 한다.

### 현재 구현이 이 질문을 다루는 방식

영상 한 장의 CLS에는 여러 소견에 관한 정보가 함께 담길 수 있다. 현재 구현은 각 영상의 CLS에 projection과 L2 정규화를 적용한 뒤 study 안에서 평균하고 256차원 $a_I$로 변환한다. 판독문은 그래프 전 전체 문장 표현의 평균 $a_R$로 대응시킨다.

$$
a_R=\frac1n\sum_{j=1}^{n}a_j^R,\qquad
\mathcal L_2=\mathcal L_{\mathrm{align}}+\mathcal L_{\mathrm{preserve}}+\mathcal L_{\mathrm{set}}.
$$

정렬 손실은 $a_I$와 $a_R$의 평균제곱오차를 계산한다. 복원 손실은 영상 벡터와 문장 위치를 고정된 판독문 복원기에 넣고 원래 문장별 CLEAR 특징과 비교한다. 소견 손실은 $a_I$를 단일 노드로 고정된 그래프와 공통 헤드에 전달해 $Y$의 결합 NLL을 계산한다. 따라서 현재의 문장 평균은 여러 의미 원소를 문장별로 대응시키는 연구 구상을 study당 벡터 하나로 구현한 실험 조건이다.

이 평균에는 외부 Findings의 좌우 위치와 병력·검사 목적이 동일한 문장별 가중치로 들어간다. 또 A의 ‘감소’와 C의 ‘지속’은 이전 영상과의 비교를 전제한다. 따라서 원문을 복원할 때 보존할 정보와 현재 영상에서 추론할 수 있는 정보의 차이가 남는다. 원본 레이블과 문장 복원의 목표가 다르다는 사실만으로 두 손실의 기울기가 충돌한다고 결론짓기는 이르다.

### 판독문을 서로 바꿔도 14개 상태가 같다면 무엇으로 평가할 것인가

Validation 1,808건 중 A와 같은 원본 CheXpert 조합을 가진 후보는 **22건**이다. 이 중 19건은 NegBio도 그 조합과 일치한다. PBE의 평가 후보는 CheXpert 전체 14개 상태로 정하므로 22건을 모두 사용한다.

$$
\mathcal C_b=\{m:Y_m=Y_b\},\qquad
d(b,m)=\frac{\|a_{I_b}-a_{R_m}\|_2^2}{256}.
$$

각 영상에 대해 후보를 거리 오름차순으로 정렬하고 자기 판독문이 상위 $k$개 안에 드는 비율을 Recall@$k$로 계산한다. 자기 자신 외에 비교 후보가 있는 질의만 포함한다. Validation에서는 1,155건, test에서는 2,067건이 해당한다. 후보가 적을수록 무작위 순위에서도 적중률이 높아지므로 질의별 $\min(1,k/|\mathcal C_b|)$의 평균을 함께 본다.

| Split | 평가 질의 | 후보 수 중앙값 | 무작위 Recall@1 | 무작위 Recall@5 | 무작위 Recall@10 |
|---|---:|---:|---:|---:|---:|
| Validation | 1,155 | 13 | 14.72% | 46.23% | 56.97% |
| Test | 2,067 | 11 | 16.69% | 51.67% | 63.43% |

위 수치는 후보 구성에서 계산한 기대값이다. 같은 관측 안에서 자기 판독문을 찾는 능력은 이 기준과 비교한다. 어떤 단서로 검색했는지 해석할 때는 흉수의 좌우와 양, 촬영 방법, 이전 검사 정보가 각각 기여할 가능성을 구분한다.

**PBE가 검증하려는 것은 14개 상태가 이미 일치하는 상황에서 남는 차이다.** Study A의 영상으로 A의 우측 중등도 흉수와 B의 좌측 소량 흉수를 구별하려면 레이블이 지정한 범위 안에서 각 판독문이 제공하는 구체적인 정보를 표현해야 한다. 전체 문장을 복원하고, 관측을 생성한 문장들로 소견을 예측하고, 두 경로가 같은 문장 변환기를 사용하는 이유가 여기에 있다.

---

### 자료와 재현 범위

- 판독문 원문과 split은 MIMIC-CXR의 [study 메타데이터](data/mimic_cxr_study_metadata/studies.parquet)에서 확인했다. 두 자동 레이블은 MIMIC-CXR-JPG v2.1.0의 [metadata.zip](<file:///D:/Oblique/data/mimic-cxr-jpg-2.1.0-archives/metadata.zip>) 안에 있는 **mimic-cxr-2.0.0-chexpert.csv.gz**와 **mimic-cxr-2.0.0-negbio.csv.gz**를 study ID로 대조했다. 웹 배포 설명의 개요와 원논문의 총수가 달라 본문에는 로컬 원문과 배포 CSV를 집계한 수치를 사용했다.
- 구간 선택은 [구간 파서](code/vendor/mimic_cxr/section_parser.py)와 [선택 코드](code/vendor/mimic_cxr/create_section_files.py#L72)를 사용했다. 공개 코드 버전은 e8d26fff0fe1632f6cf53d31158e888cffb18ab8이다.
- [100건 표본과 투영 코드](tmp/plot_pbe_sections.py) · [문장별 ID와 좌표](results/sentence_sections_100/points.npz) · [복원 및 소견 예측 입력](code/stage1_baseline.py#L109) · [공유 변환기와 그래프](code/stage1_best.py#L14) · [판독문 평균과 영상 감독](code/STAGE2_TEMP.py#L102)
- 소견 예측 입력에 따른 test 오답 수는 기존 [PBE 연구 기록](<file:///C:/Users/USER/iCloudDrive/Louppian's Archive/04 Research/PBE/Stage 1 — 문장 집합의 네 상태 관측과 빈도 기반 순서 학습.md>)의 고정 BEST 비교값이다. 문장 이웃 분석과 동일 관측 후보 수는 각각 validation 100개 study와 각 split 전체에서 집계했다.
