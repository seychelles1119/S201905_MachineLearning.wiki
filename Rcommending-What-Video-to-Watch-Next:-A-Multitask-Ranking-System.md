### Abstract

### Introduction
- 본 논문에서는 비디오 추천을 위한 large-scale 랭킹시스템에 대해 설명할 것임
- 즉, 현재 시청하고 있는 비디오가 있다는 가정하에 유저가 다음으로 시청할 비디오에 대한 추천을 말하는 것임.
- 일반적으로 이와같은 추천시스템은 다음의 두가지 스테이지로 설계됨
  - candidate generation
  - ranking <- 본 논문에서 포커싱할 부분
- 현실 세계애서 large-scale 의 비디오 추천시스템이 마주한 도전은 다음을 포함한다.
  - 최적화하고자 하는 목표가 모호하거나 혼란스러운 경우가 있음. 가령, 유저가 높은 평점을 주고자 하거나 그들의 친구와 같이 보고 싶은 등의 비디오를 추천하는 것
  - implicit bias 존재. 예를 들어 단순위 상위 랭크된 비디오를 클릭한 것이 잘못된 시그널을 줄 수 있음
- 이러한 도전들을 수행하ㅏ기 위해 multitask neural network architecture를 추천시스템에 제안함.
- Multigate Mixture of Experts를 이용한 Wide & Deep model로 확장시켜 봄.
- 특별히 multiple opbjective들을 다음의 두 카테고리로 분류함
  - engagement objectives: user clicks
  - satisfaction objectives: user liking a video on youtube, leaving a rating on the recommendation
- 잠재적으로 혼란스러운 objective들을 공유하기 위한 파라미터들을 자동으로 학습하기 위해 MMoE를 사용함.
- Mixture of Experts architecture는 input layer를 Expert들로 모듈화하며, 각 layer는 input의 다른 측면에 초점을 맞춘다. 
  - 이것은 여러 가지 modality에서 생성된 복잡한 feature space로부터 학습된 표현을 개선
  - 그런 다음, 여러 gating network를 사용 --> 각 objective들은 다른 것과 공유하거나 공유하지 않는 Expert를 선택할 수 있음
- 모형화하고 편향된 학습데이터로부터 selection bias를 줄이기 위해, main model에 shallow tower를 추가하는 것을 제안함.
  - Wode & Deep model에서 Wide part에 해당함.
- 이같은 랭킹시스템을 평가하기 위해 효용성 확인을 위한 오프라인, live-experiment를 수행함
  - 1) multitask learning
  - 2) removing a common type of selection bias(position bias)

### Related Work
#### Industrial Recommendation System
#### Multi-objective Learning for Recommendation Systems
#### Understanding and modeling Biases in Training Data

### Problem Description
- Multimodal feature space
  - 비디오컨텐츠, 썸네일, 오디오 등.
  - bridging the sematic gap from low-level content features for content filtering
  - learning from sparse distribution of items for collaborating filtering
- Scalability
  - 랭킹시스템은 수십억의 아이템들과 유저들의 현상을 학습해야될뿐만 아니라, 효과적으로 서빙되어야 함.
#### Candidate Generation
  - 일단 리콜 용도라고 생각하자.
  - 쿼리-비디오의 토픽 매칭에 의해 후보셋을 정하거나 co-watching에 의해 후보셋을 검색해둘 수 있을듯
#### Ranking
  - 이 부분에 포커싱이됨
  - 효용성 측면에서 피쳐들간의 관계와 협력성을 학습하기 위한 
  - 충분한 모델 표현력을 위해 뉴럴넷 architecture를 이용한 대부분의 advanced machine learning technique들을 적용할 것임.

### 4. Model Architecture
#### 4.1 System Overview
- 본 논문에서의 랭킹시스템에서는 유저 피드백의 두가지 타입으로부터 학습
  - 1) engagement behavior : such as click and watches
  - 2) satisfaction behavior : such as likes and dismissals
- multiple objective들에 대한 분류문제와 회귀문제로 모형화
- point-wise 접근. 왜?
  - At serving time, point-wise ranking is simple and efficient to scale to a large number of candidates.
#### 4.2 Ranking objectives
- Engagement Objectives
  - 클릭과 시청과 같은 유저의 행동
  - 두 태스크 타입으로 예측
    - binary classfication task: for behaviors such as clicks
    - regression task: for behaviors related to time spent
- Satisfaction Objectives
  - 마찬가지로 두 태스크 타입으로 예측
    - binary classfication task: clicking like
    - regression task: rating
- binary classification의 경우 크로스-엔트로피 손실을 계산, regression 의 경우 제곱 손실을 계산.
#### 4.3 Modeling Task Relations and Conflicts with Multi-gate Mixture-of-Experts
#### 4.4 Modeling and Removing Position and Selection Biases
- bias :: 본 논문에서의 랭킹시스템에서는 쿼리가 현재 시청중인 비디오이고, 연관된 비디오 대상 후보군의 경우 리스트의 상단과 가까운 비디오들이 클릭될 확률(가능성)이 높다.
- 본 논문에서는 이러한 position bias를 제거하는 것도 목표임.
- 본 논문에서는 두 컴포넌트로 모델 예측을 factorize 함.
  - main tower --> user-utility component
  - shallow tower --> bias component
- 특별히, selection bias에 contributing하는 피쳐들을 학습한다. 가령 포지션 bias에 대한 position feature. 그리고 나서 메인 모델의 최종 로짓에 추가함.
### Experiment Results
#### 5.4 Discussion 
