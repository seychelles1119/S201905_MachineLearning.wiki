## 1 INTRODUCTION AND RELATED WORK

### 1.1 CONDITIONAL COMPUTATION

- 학습데이터와 모델의 크기 모두에서 규모를 활용하는 것은 그동안 딥러닝이 성공하는데 중심이었음
- 즉, 데이터셋의 크기가 충분히 클때 뉴럴넷의 capacity를 증가시키는 것이 훨씬 더 나은 예측의 정확도를 제공할 수 있음. 텍스트, 이미지, 오디오와 같은 영역에서 확인
- 다만, 모델의 크기와 학습 의 수가 증가하면서 학습 비용이 엄청나게 커짐. 불행히도, 컴퓨팅 연산 능력과 분산 컴퓨팅의 발전은 이를 충족시키지 못함
- 다양한 형태의 조건부 계산 방식은 계산 비용의 비례적인 증가없이 모델의 capacity를 증가시키는 방법으로 제안됨
- 여기서는 많은 예시에 따라 네트워크의 많은 부분이 활성화 혹은 비활성화됨 --> 게이팅 결정은 바이너리이거나 sparse하고 연속적이며 활률적이거나 결정론적일 수 있음.?
  - 게이팅 결정의 학습을 위해 다양한 형태의 reinforcement learning 및 back propagation이 제안됨
- 이같은 아이디어가 이론적으로는 유망할수 있어도 아직까지 모델의 capacity나 학습시간 혹은 모델의 품질에 대규모 개선을 보여준 연구는 없음
- 아래것들의 조합으로 이같은 것을 비난할 것
  - gpu와 같은 현대의 장치는 branching 보다 산술에서 훨씬 빠름. 위의 대부분의 작업은 이를 인식하고 각 게이팅 결정과함께 큰 chunks를 끄거나 키는 것을 제안함
  - 큰 크기의 배치 사이즈는 파라미터의 transfer와 업데이트 비용을 amortize하기 때문에 성능에 중요함. 조건부 계산은 네트워크의 조건부적인(활성화된) chunk에 대한 배치사이즈를 감소시킴.
  - 네트워크의 bandwidth는 병목현상이 될 수 있음.
  - per-chunk 혹은 per-example에 따라 원하는 수준의 sparsity를 달성하기위해 loss term이 필요할 수 있음.
  - 모델의 capacity는 큰 데이터셋에 가장 중요함. 앞서의 기존의 조건부 계산에 관한 문헌/연구는 최대 60만개의 이미지로 구성된 비교적 작은 이미지 인식 데이터셋을 다루고 있음 --> 이러한 이미지 라벨이 수십억개의 파라미터나 수백만개의 모델을 적절하게 학습시킬 수 있는 충분한 signal을 제공한다고 생각하기 어려움.
- 본 논문에서는 바로 위에서 언급한 것들을 다루고 결과적으로 조건부 계산의 약속을 실현함. 즉, 계산 효울의 마이너한 loss만으로 모델 capacity의 1000배 이상의 향상을 얻음. 그리고 public 언어 모델링 및 번역 데이터셋에 대해 sota !!


### 1.2 OUR APPROACH: THE SPARSELY-GATED MIXTURE-OF-EXPERTS LAYER
- sparsely - MoE 도입
- 여기서 MoE는 다수의 Expert, 각각 심플한 FNN, 각 입력을 처리하기 위한 expert의 sparse한 조합을 선택하는 학습 가능한 게이팅 네트워크로 구성됨
  - 네트워크의 모든 부분은 back-propagation에 의해 jointly 훈련됨.
- 도입된 기술은 일반적이지만, 여기서는 매우 큰 모델로부터 이익을 얻는? 언어 모델링 및 번역작업에 포커싱
  - 특별히, 적층된 LSTM레이어 사이에 MoE를 convolutionally 적용.
  - MoE는 텍스트에서 각 위치에 대해 한 번 호출되며, 각 위치에서 잠재적으로 expert들의 다른 조합을 선택함.
  - 다른 expert들은 syntax와 semantic에 기반하여 고도로 specialized되는 경향이 있음
  - 언어 모델링과 기계번역 벤치마트 모두에서 '계산비용의 일부분'에 대해 기본의 베스트 결과를 더 개선함.


### 1.3 RELATED WORK ON MIXTURE OF EXPERTS
- 20년 전 소개된 이후 ....
- 위의 작업들은 expert들의 탑레벨 수분의 혼합에 관련된 것들임. expert들의 혼합은 전체 모델이다.?
- Eigen등(2013)은 자신의 게이팅 네트워크를 사용하여 여러 MoE를 심층 모델의 일부로 사용하는 아이디어를 소개
- 복잡한 문제에는 각각 다른 전문가가 필요한 많은 sub-problem이 포함될 수 있기 때문에 후자의 방식이 더 powerful하다는 것은 직관적인 것임
- 또한, 그들은 sparsity를 도입할 수 있는 잠재력에 대한 결론은 암시. --> MoE를 computational computation을 위한 vehicle로 전환시킴.
- 본 연구는 이러한 MoE를 일반적인 신경망 요소로 사용하는 것에 기초함.
- Eigen등(2013)은 두 set의 게이팅 결정을 허용하는 두개의 적층된 MoE를 사용하며 MoE의 convolution 적용은 텍스트의 각 위치에서 서로 다른 게이팅 결정을 허용함.
- 그리고, sparsity 게이팅을 실현하고, 모델의 capacity를 대량으로 증가시키는 practical한 방법으로 사용함을 시연함.


## 2 THE STURCTURE OF THE MIXTURE-OF-EXPERTS LAYER
- 본논문에서 expert는 스스로 neural network를 가정하며 동일한 크기의 input, 동일한 크기의 output. 그리고 여기서의 FFN은 동일한 구조(다만 파라미터는 구별도인 FFN인 경우로 제한함.)
- MoE모듈의 output y는 다음과 같음
  - y = SUM(G(x)i * Ei(x))
  - 여기서 G(x)의 output의 sparsity를 기반으로 computation을 저장.!?
  - 만약 G(x)i = 0인 경우, Ei(x)를 계산할 필요가 없음. 즉, 본 실험에서 수천개의 expert를 갖고 있지만, 모든 예에 대해서 소수의 expert들만 평가하면 됨.
  - 만약 expert의 수가 많으면 2단계 hirachical MoE를 사용하여 branching factor를 줄일 수 있음.
- Hirachical MoE
  - expert의 크기, 숫자가 많을 때 2단의 hirachical 구조를 사용. 즉, primary gating network는 각자의 gating-net을 갖는 secondary MoE를 갖는 expert들로 조합됨.
- 본 논문에서의 구현은 다른 조건부 계산 모델과 관련이 있음
  - expert가 단순한 가중치 행렬인 MoE는.. Cho&Bengio가 제안한 매개변수화된 가중치 행렬과 유사함.
  - expert가 하나의 hidden layer를 갖는 MoE는 dropped-out layer가 완전히 활성화된 layer 사이에 샌드위치되는 block-wise dropout과 유사함.


### 2.1 GATING NETWORK
- Softmax Gating
  - non-sparse gating 함수의 각단한 선택은 input에 훈련가능한 가중치 행렬 Wg를 곱한 다음, 소프트맥스 함수를 적용하는 것
- Noisy Top-K Gating
  - 우리는 소프트맥스 게이팅 네트워크에 sparsity와 noise라는 두가지 구성요소를 추가
  - 소프트맥스 함수를 취하기 전에 tunable한 가우시안 노이즈를 추가한 다음. top k 값만 유지하여 나머지를(해당 게이트 값이 0과 같도록) 설정함
  - sparsity는 위에서 묘사한 바와 같이 계산을 줄임. 
  - 이러한 형태의 sparsity는 gating 함수의 output에 이론적으로 scary 불연속성을 생성하지만, 실제로 문제가 되는 것을 관찰하지는 못함.
  - "The noise term helps with load balancing" .. ?
  - component당 노이즈의 양은 두번째 훈련가능한 가중치 행렬 W_noise에 의해 제어됨.
- Training the Gating Network
  - 여기서는 gating network를 다른 모델과 함께 간단한 back-propagation으로 훈련시킴
  - 만약, k > 1이면 top k expert의 게이트 값은 게이팅 네트워크의 가중치에 대해 0이 아닌 derivate값을 갖음.
  - gradient 또한 게이팅 네트워크를 통해 input으로 back-propagation.
  - 본 논문의 방법은 boolean 게이트와 REINFORCE스타일의 접근법을 하용하는 것(Bengio등 2015)과는 다름


## 3 ADDRESSING PERFORMANCE CHALLENGES
### 3.1 THE SHIRINKING BATCH PROBLEM
- 현대 CPU 및 GPU에서는 계산 효율을 위해 큰 배치 크기가 필요함. .. 배치 크기를 늘리기 위해 다음의 기술들을 제안함.
- Mixing Data Parallelism and Model Parallelism
  - 기존의 전통적인 분산 훈련 세팅에서는 서로다른 디바이스 상의 모델의 다수의 복사본?들은 서로 다른 데이터의 배치들을 비동기적(asynchronously)으로 처리하고, 파라미터들은 파라미터 서버들의 set를 통해 동기화됨
  - 우리 기술에서는 이러한 서로 다른 배치들은 MoE층에 대해 결합될 수 있도록 동기적으로 작동함.
  - 기존의 전통적인 데이터 병렬(parallel)방식에 따라 모델과 게이팅 네트워크의 표준 layer를 배포하지만.. 각 expert의 shared copy는 한개만 유지.
  - MoE layer의 각 expert는 모든 데이터 병렬 input batch로부터 관련된 예제들로 구성된 조합된 batch를 받음.
  - hirachical MoE의 경우 1차 게이팅 네트워크는 '데이터' parallelism을 사용하고, 2차 MoE는 '모델' parallelism을 사용
  - 이 기술을 통해 훈련 클러스터의 장치 갯수를 비례적으로 증가시킴 --> expert 숫자를 증가시킬 수 있음
  - 수조개의 단어 코퍼스에 수조개의 파라미터 모델을 훈련시키는 것이 목표임. 본 논문을 작성할때까지 시스템을 확장하지 않았음. 하드웨어를 더 추가하면 가능할 것이 분명함.

- Taking Advantage of Convolutionality
  - 우리의 언어 모델에서 이전 layer의 각 단계에 동일한 MoE를 적용
  - 이전 layer가 끝나기를 기다리면 --> 하나의 큰 배치로 모든 시간에 함께 적용할 수 있음
  - 그렇게 함으로써, unrolled time steps에 따라 MoE layer의 input batch사이즈를 증가시킬 수 있음

- Increasing Batch Size for a Recurrent MoE
  - 우리는 훨씬 더 powerful한 모델들이 MoE를 recurrently하게 적용할 수 있을꺼라고 의심/생각함
  - 예를 들어, LSTM 혹은 다른 RNN의 가중치 행렬은 MoE로 대체될 수 있음
    - 이러한 모델은 슬프게도.. 마지막 단계에서 convolution trick을 깨뜨림. 왜냐하면 한 단계에서 MoE에 대한 input은 이전 단계의 MoE output에 의존하기 때문.
    - Gruslys등(2016)은 urolled RNN에서 저장된 activation들의 수를 대폭 감소시키는 기술을 보임. 이것이 배치 크기를 크게 증가시킬 수 있음.


### NETWORK BANDWIDTH
- 분산 컴퓨팅에서 또다른 메이저한 이슈는 network bandwidth(네트워크 대역폭?)
- expert는 안정적 상태이며 게이팅 파라미터의 수는 적기 때문에 대부분의 communication에는 expert의 input과 output을 네트워크 전체에 보내는 것이 포함됨
- 계산의 효율을 유지하기 위해서, expert의 계산|input-output rate가 컴퓨팅 장치의 네트워크 capacity에 대한 계산|네트워크 capacity의 비율을 초과해야 함.
- ?

## 4 BALANCING EXPERT UTILIZATION

- 게이팅 네트워크가 항상 같은 소수의 expert들에게 큰 가중치를 생산하는 state로 수렴하는 경향이 있음을 관찰함
- 이같은 불균형은 (선호되는 expert들이 더 급속도로 훈련되고 그럼으로써 게이팅 네트워크에 의해 더 많이 선택되기 때문에) self-reinforcing (자기강화적)!
- Eigen등(2013)은 이와 동일한 현상에 대해 훈련 초기에 어려운 제약을 사용하여 이같은 local minimum 문제를 회피함
- Bengio등(2015)은 각 게이트의 배치별 평균에 대한 덜 어려운(soft)한 제약을 포함함.
- 본 논문에서는 후자의 제약 접근법을 취함.!
  - 우리는 훈련 예제들의 배치에 대한 expert의 중요성을 그 expert의 게이트 값의 배치별 합계로 정의함
  - 추가적인 손실(L_importance)를 정의하고 이를 모델의 전체 손실함수에 추가.
  - 이 추가적인 소실은 모든 expert들이 동등한 중요성을 갖도록 encourage함.
  - 이같은 손실함수는 동일한 중요성을 보장하는 반면에, expert들은 여전히 매우 다른 수의 예제들을 받을 수 있음.
    - 예를 들어, 한 expert는 큰 가중치를 가진 몇가지 예를 받을 수 있으며, 다른 expert는 작은 가중치를 가진 많은 예를 받을 수 있음.
    - 이는 분산 하드웨어에서 메모리나 성능 문제를 발생시킬 수 있음. --> 이 문제를 해결하기 위해 두번째 손실함수인 L_load를 추가 도입함.


## 5 EXPERIMENTS
### 5.1 1 BILLION WORD LANGUAGE MODELING BENCHMARK
### 5.2 100 BILLION WORD GOOGLE NEWS CORPUS
### 5.3 MACHINE TRANSLATION (SINGLE LANGUAGE PAIR)
### 5.4 MULTILINGUAL MACHINE TRANSLATION


## 6 CONCLUSION
- 조건부 컴퓨팅의 설계 고려사항과 challenge들을 신중히 확인하고 '알고리즘 솔루션 + 엔지니어링 솔루션'의 조합으로 해결했음







