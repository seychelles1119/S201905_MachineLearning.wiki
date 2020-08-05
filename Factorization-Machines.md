## Abstract
- svm과 factorization 모델들의 장점을 결합
- svm과 마찬가지로 어떤 실수값의 피쳐 벡터를 input으로 받아도 잘 동작하는 예측기
- svm과 다른 점은 factorized parameter를 이용하여 모든 상호작용을 모형화 --> 이를 통해 아주 sparse한 상황에서도 이러한 상호작용을 잘 예측할 수 있는 장점
- 선형시간 내에서 바로 최적화될 수 있음을 증명할 것임. svm과 달리 dual form에서의 변환이 필요없기 때문에 해를 구할때 support벡터의 도움없이 바로 예측가능
- 기존의 matrix factorization, SVD++, PITF, FPMC등과 같은 모델이 오직 특정한 input에서만 잘 동작하는 한계. 그러나 FM은 input 데이터를 특정화함으로써 이러한 모형들을 따라갈 수 있음. factorization 모형에 대한 전문지식이 없더라도 FM은 사용하기 쉬움.


## 1. INTRODUCTION
- FM의 장점 요약
  - 1) 매우 sparse한 데이터(SVM은 불가능했던)에 대해서도 파라미터 추정이 가능
  - 2) 선형 복잡도를 갖고 있기 때문에 primal하게 최적화될 수 있음
  - 3) 어떠한 실수값으로 이루어진 피쳐벡터에도 잘 동작함. (다른 sota들은 이와 다르게 인풋데이터에 매우 엄격함/제한적임)

## 2. PREDICTION UNDER SPARSITY
- 피쳐 튜플 (x^(A), x^(B)) --> x^(A)가 x^(B)보다 높은 순위를 지님을 의미.
- pairwise 랭킹 관계가 anti-symmetric하기 때문에 오직 positive training instances만 사용해도 충분함.
- 본 논문에서는 x가 매우 sparse한 경우를 다룬다.(즉, 벡터 x의 원소값 x_i들이 대부분 0)
- m(x) : 피쳐벡터 x에서 0이 아닌 원소의 갯수 --> 해당 변수가 얼마나 sparse한지 대략적으로 파악할 수 있을듯.
- m^bar_D : training set D에 속하는 모든 x에 대해 m(x)의 평균 --> 학습데이터 내의 평균적인 sparse함을 알 수 있을까.?
- *Eample 1* 
  - 영화 리뷰시스템의 평점데이터. 
  - 추정하고자 하는 y^hat은 특정 시점에서의 영화에 대한 유저의 평점을 예측한 값임.
  - fig.1 설명..


## 3. FACTORIZATION MACHINES (FM)
#### A. Factorization Machine Model
#### 1) Model Equation
- k는 factorization의 차원을 정의하는 하이퍼 파라미터
- v_i는 k개의 factor들로 이루어진 i번째 변수를 의미
- 2-way FM model
  - 이 모형의 경우, 단일 예측변수뿐만 아니라 (쌍, 페어의)예측변수와의 상호작용도 잡아낸다.
- Fm모델은 각 상호작용에 대해 w_i,j라는 모델 파라미터를 있는 그대로 사용하지 않음. 이를 factorize하여 사용함
  - 매우 중요한 키 포인트임!
#### 2) Expressiveness
- k(factorization의 차원)이 충분히 크다면, positive definite 행렬 W에 대해 W = V * V^t를 만족시키는 행렬 V는 반드시 존재함.
  - 이는 k가 충분히 클 경우, 어떠한 상호작용행렬 W도 표현할 수 있음을 나타냄.
  - 그럼에도 불구하고 sparse한 세팅에서는 보편적으로 데이터가 충분치 않기 때문에 작은 크기의 k를 선택할 수밖에 없음.
  - k를 제한하는 것은 sparsity하에서 행렬간의 상호작용을 향상시키고 일반화를 잘 작동하게 한다..? <<<?
#### 3) Parameter Estimation Under Sparsity
- sparse한 환경에서는 보통 변수들간의 상호작용을 직접적/독립적으로 추정하기위한 충분한 데이터가 없음.
- FM은 경우, 이러한 환경에서 조차도 상호작용들을 추정할 수 있음. 왜냐하면, 이 변수들을 factorizing함으로써 파라미터들의 상호작용의 독립성을 깨트리기 때문.
  - 즉, 하나의 상호작용을 위한 데이터가 다른 관계된 상호작용들의 파라미터들을 추정하는데 도움을 준다는 것임
- 앞서의 fig. 1.을 이용해서 다시 생각해보자..
  - Alice(A)와 StarTrek(ST) 사이의 상호작용을 추정하여 영화평점을 예측하고자 한다고 가정.
  - 학습데이터에는 두 변수 x_a와 x_ST가 모두 0이 아닌 경우는 존재하지 않으므로, direct estimate w_A,ST는 0이 될 것임.
  - 하지만 factorized 상호작용 파라미터인 <V_A, V_ST>를 통해 상호작용을 측정할 수 있음.
    - Bob과 Charlie는 모두 유사한 factor 벡터 V_B, B_C를 가질 것, 이는 두 사람 모두 V_SW(StarWars)와 관련하여 유사한 상호작용을 갖고 있기 때문 
      - 즉, <V_B, V_SW> =:= <V_C, V_SW>
      - (해석) StarWars 영화에 대한 target y의 값이 서로 비슷 4점, 5점
    - Alice(V_A)는 평점 예측에 있어서 Titanic과 StarWars 두 factor와 상호작용이 다르기 때문에 Charlie와는 다른 factor 벡터를 갖을 것임.
      - (해석) Titanic 영화에 대한 target y의 값이 서로 반대 5점, 1점
      - (해석) StarWars 영화에 대한 target y의 값이 서로 반대 1점, 5점 
      - (해석) 따라서 Charlie의 factor 벡터를 이용해서 상호작용을 예측하지 않는다!?
    - Bob은 StarWars와 StarTrek에 대해 유사한 상호작용을 갖기 때문에, StarTrek과 StarWars의 factor 벡터는 유사할 가능성이 높음.
      - (해석) StarWas와 StarTrek에 대한 target y의 값이 서로 비슷 4점, 5점
    - 따라서, Alice와 StarTrek의 factor 내적은 Alice와 StarWars의 factor내적값과 매우 유사할 것임.
      - ??
#### 4) Computaion
- (생략)

#### B. Factorization Machine as Predictors
- FM은 예측 task들을 위해 응용될 수 있음
  - Regression
  - Binary classification
  - Ranking

#### C. Learning Factorization Machines
- FM은 선형적으로 계산되는 closed-모델 방정식을 갖고 있음. 따라서 모델파라키터들은 gradient descent methods에 의해 효과적으로 학습될 수 있음

#### D. d-way Factorization Machine
- 2-way는 손쉽게 d-way로 확장 가능..

#### E. Summary
- FM들은 모든 피쳐 벡터들 대신에 factorized 상호작용들을 사용하여 모든 가능한 상관 관계들을 모형화함.
- 이러한 방식은 장점 2가지
  - 1) 큰 희소성 하에서도 상호작용항을 추정 가능. 관측되지 않은 데이터 사이의 상호작용도 일반화 가능
  - 2) 예측, 학습에 대한 시각뿐만 아니라 파라미터의 숫자도 선형화함. 이를 통해 sgd를 이용한 최적화 가능, 다양한 loss func.에서 최적화 가능

## 4. FMs VS. SVMs
#### A. SVM model
- 1) Linear kernel
  - d=1인 FM과 동일함
- 2) Polynomial kernel
  - FM과 비교하여 두 모델 모두 d=2까지 상호작용들이 nested되어있음
  - 주요한 차이점은 parameterization임.!
  - SVM의 모든 상호작용항들의 파라미터들은 완전히 독립적임.
  - FM의 경우, 상호작용항의 파라미터들이 factorized되었고 따라서 각 내적들은 서로 종속/중첩되어 있으며, 파라미터를 공유함.
#### B. Parameter Estimation Under Sparsity
- 1) Linear SVM
  - sparsity하에서 파라미터들에 대해 예측은 되겠지만 경험적인 예측 품질은 일반적으로 낮음.
- 2) Polynomial SVM
  - m(x)=2인 케이스에서, 결국 w_u,u^(2)=w_u이고, 이를 통해 결국 모형 방정식은 하나의 추가적인 상호작용항이 있는 linear케이스와 동일
  - 일반적인 협업필터링 문제에서, 각 상호작용항 파라미터들은 학습 데이터에서 기껏해야 겨우 한 번 정도 출현하기도 하고. 학습데이터에서 한 번도 출현한 적이 없는 케이스가 테스트셋에서 출현하기도 함. --> 이 경우 모든 테스트 셋에 대한 상호작용항 파라미터의 maximum margin solution이 0
  - 따라서, linear SVM보다 좋은 추정치를 제공할 수없음.
#### C. Summary
  - 1) svm의 dense parameterization은 sparse 세팅에서 주어지지 않은 상호작용에 대해서 직접적인 관찰을 필요로 함. (출현!) 이에 반해, FM의 파라미터들은 sparsity 하에서도 잘 추정할 수 있음.
  - 3) FM의 모형 방정식은 훈련데이터와 독립적임. SVM을 이용한 예측은 훈련데이터 일부(support vector)에 종속적임.

## 5. FMs vs. OTHER FACTORIZATION MODELS
- FM이 단지 모형에 따라 적합한 input데이터를 사용함으로써 많은 다른 모형들을 모방할 수 있다는 것을 보여줌.

#### A. Matrix and Tensor Factorization
#### B. SVD++
#### C. PITF for Tag Recommendation
#### D. Factorized Personalized Markov Chains (FPMC)
#### E. Summary
- PARAFAC 또는 MFare와 같은 표준적인 factorization 모델은 FM과 같은 일반적인 예측 모델이 아님. 
- 대신 이들은 특징 벡터가 m 부분으로 분할되고 각 부분에서 정확히 하나의 요소가 1이고 나머지는 0임.

## 6. CONCLUSION AND FUTURE WORK
- FM은 factorization model의 이점과 SVM의 일반성을 결합
  - (1) FM은 SVM과는 달리 엄청난 sparsity 하에서도 파라미터를 추정할 수 있음
  - (2) 모형 방정식은 선형이며 모델 파라미터에만 의존하기 때문에
  - (3) primal에서 직접 최적화될 수 있음.
- FM의 표현성은 다항 SVM들 중 하나와 comparable.
- PARAFAC과 같은 tensor factorization model들과는 반대로 FM은 실수값 벡터를 다룰수 있는 일반적인 예측변수임.
- 단지 input feature 벡터에서 적절한 지시값들을 사용함으로써. SOTA의 다른 모델들과 동일하거나 유사함.

