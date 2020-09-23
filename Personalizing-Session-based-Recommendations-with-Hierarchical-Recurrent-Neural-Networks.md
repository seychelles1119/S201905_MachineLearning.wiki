



## MODEL

### Session-based Recurrent Neural Network

- RNN은 세션 내에서 유저의 상호작용을 모델링하는 single-GRU 계층을 기반으로 함.
- 세션에서 현재 item ID를 입력하는 것으로 간주하며, ID는 세션에서 다음 item이 될 가능도(likelihood)를 나타내는 각 item에 대한 스코어를 출력함.
  - 각 세션 S_m = {i_m,1  ,  i_m,2  ,  ..  , i_m,Nm}에 대해 RNN은 다음을 계산
  - s_m,n = GRU_ses(i_m,n, s_m,n-1) , n= 1, ... , N_m -1
    - 여기서 GRU_ses는 session-level의 GRU이고
    - s_m,n은 n단계에서의 hidden state (s_m,0 = 0)
    - i_m,n은 현재 item ID의 one-hot vector임.
- RNN의 출력은 카탈로그 내의 모든 item에 대한 스코어 r^_m,n이며 이는 세션의 다음 item이 될 가능도(likelihood)를 나타냄(혹은, 이와 동일하게 세션에서의 다음 단계에 대한 관련성을 의미)
  - r^_m,n = g(s_m,n)  , n = 1,  .. , N_m - 1
    - 여기서 g( . ) 은 소프트맥스나 하이퍼블릭탄젠트와 같은 비션형 함수임.
  - 훈련하는 동안 스코어는 loss를 계산하기 위한 세션내에서의 다음 item ID의 one-hot vector에 비교될 수 있음
  - 네트워크는 훈련할 때, 크로스엔트로피, BPR, TOP1과 같은 여러 순위 loss로 훈련할 수 있으며, 본 논문에서는 TOP1 loss를 고려함.
    - TOP1 loss는 관련 순위의 상대적 순위의 정규화된 근사값임.
    - 관련있는 item의 상대적인 순위는 다음과 같음 
    - ![스크린샷 2020-09-23 오후 9 53 14](https://user-images.githubusercontent.com/50979948/94015017-467b9b80-fde7-11ea-9d70-cba2f5ac2052.png)
      - 여기서 r_s,j는 '관련없는 item' 표본의 스코어이며, I{ . }는 시그모이드로 근사된 것임\
      - 관련되지 않은 item의 점수를 0으로 강제하기 위해, 다음의 정규화된 term L_s를 loss에 추가한다. ![스크린샷 2020-09-23 오후 9 58 26](https://user-images.githubusercontent.com/50979948/94015505-ecc7a100-fde7-11ea-9fb0-393171193667.png)

- RNN은 세션-병렬 미니배치로 효율적으로 훈련됨.
- 각 훈련 단계에서 GRU_ses에 대한 인풋은 세션 배치의 모든 세션의 현재 item ID의 stacked one-hot으로 표현됨.
- 세션 병렬 매커니즘은 포인터를 미니배치의 모든 세션의 현재 item에 유지시키고, 세션이 종료되면 RNN의 hidden state를 재설정함.
- 계산 복잡도를 더 줄이기 위해 loss는 현재 item ID 및 negative item 샘플에 대해 계산됨. 특히, 각 세션의 현재 item ID는 positive item으로 사용되고, 나머지 세션의 ID는 loss를 계산할 때 negative item으로 사용됨.
- 이로 이해서, 명시적인 negative item sampling은 불필요해지고 popularity기반 샘플링이 가능해짐. 
- 하지만, 유저 identifier는 순수한 세션기반 시나리오를 알 수 없기 때문에 유저가 다른 세션에서 상호 작용하는 positive item에 의해 negative sample이 오염될 가능성이 높음.

### Personalized Session-based Hierarchical Recurrent Neural Network

- 본 논문에서의 HRNN은 (1) 유저 세션을 통해 정보를 모델링하고 시간에 따른 유저 관심들의 진화를 트랙킹하기 위해 GRU 레이어를 추가하며, 효율적인 훈련을 위해 강력한 유저 병렬 미니배치 매커니즘을 사용함.

#### Architecture

- 세션 레벨 GRU 외에도 HRNN 모델은 유저 활동 세션을 모델링하기 위해 하나의 유저 레벨 GRU를 추가함(그림1은 HRNN의 그래픽 표현을 보여줌.)
- 각 단계에서는 RNN에서와 같이 GRU_ses에 recommendation들이 생성됨. 하지만 세션이 종료되면, 유저의 대한 표현은 업데이트 되고.
- 새로운 세션이 시작되면, GRU_usr의 hidden state는 GRU_ses를 초기화하고 optionally 입력에서 GRU_ses로 전파됨.

![스크린샷 2020-09-23 오후 10 15 15](https://user-images.githubusercontent.com/50979948/94017344-4a5ced00-fdea-11ea-969c-7235d49fd837.png)

- 각 유저 u는 C^u로 표현되는 세션에 대해 유저레벨 GRU는 세션레벨의 representation들(![스크린샷 2020-09-23 오후 10 21 06](https://user-images.githubusercontent.com/50979948/94018080-22ba5480-fdeb-11ea-9f7e-5875256edfe8.png))을 인풋으로 취함. 
- 유저레벨 representation c_m은 ![스크린샷 2020-09-23 오후 10 20 50](https://user-images.githubusercontent.com/50979948/94018357-7b89ed00-fdeb-11ea-9f14-dc2459e5f02b.png)으로 업데이트됨. (여기서 c_0 = 0, 즉 null vector)
- 유저 레벨 GRU에 대한 입력은 세션 레벨 GRU의 마지막 hidden state에 연결됨. 이러한 방식으로, 유저레벨 GRU는 세션을 가로질러 유저의 진화를 추적할 수 있고, 다시 유저들의 흥미를 원할하게 모델링 할 수 있음. 
- 유저레벨 representation은 세션 전체에 고정되어 있으며 세션이 종료될 경우에만 업데이트된다는 것에 유의.
- 유저레벨 representation은 세션 레벨 GRU의 hidden state를 초기화하는데 사용됨. c_m이 주어졌을 때, 초기 hidden state s_m+1,0 은 다음과 같이 세팅됨 
  - ![스크린샷 2020-09-23 오후 10 29 57](https://user-images.githubusercontent.com/50979948/94019353-a294ee80-fdec-11ea-821b-af65c0511c81.png)
  - 여기서 W_inint과 b_init은 각각 초기 가중치와 편향값들임.
- 이런 방식으로, 이전의 세션에서 유저가 표현한 선호도에 대한 정보는 세션레벨로 전송됨. 세션 레벨의 표현은 다음과 같이 업데이트됨.
  - ![스크린샷 2020-09-23 오후 10 30 05](https://user-images.githubusercontent.com/50979948/94019610-f273b580-fdec-11ea-9d94-dd55d3df5905.png)
  - 여기서 중괄호[]안의 c_m은 세션레벨 GRU에 입력시 optional하게 전파될 수 있음을 나타냄.

- 모델은 백프로파게이션을 사용하여 엔드 투 엔드를 훈련함. GRU_usr의 가중치는 세션이 종료되는 경우와 다가오는 세션이 시작되는 경우 사이에서만 업데이트됨.
- 그러나 유저 표현이 GRU_ses입력에서 전파될 때, c_m을 고정한 경우에도 GRU_usr의 가중치는 세션 내에서 업데이트됨. <-- ?

- 여기서는 GRU_usr은 단순히 이전 유저 세션의 hidden state를 다음 세션으로 전달하는 것이 아니라 유저 세션이 어떻게 진화하는지 학습한다는 점에 유의.
- GRU_usr은 이전 유저 세션을 기반으로 하는 유저 프로필을 계산하고 진화하기 때문에 GRU를 개인화함. 
  - 원래의 RNN에서는 세션에서 동일한 item 순서로 클릭 / 상호작용한 유저가 동일한 추천을 받을 수 있음. HRNN에서는 더이상 그렇지 않음. 추천은 과거 세션에서의 유저 영향을 받을 것임.
- 요약하자면,, 유저 표현 c_m이 앞서의 ![스크린샷 2020-09-23 오후 10 30 05](https://user-images.githubusercontent.com/50979948/94019610-f273b580-fdec-11ea-9d94-dd55d3df5905.png) 에서 고려되는지에 따라 다음의 두 가지 HRNN 설정을 고려함
  - HRNN init. cm_이 다음 세션의 표현을 초기화하기 위해서만 사용되는 경우
  - HRNN all. c_m을 초기화에 사용하고 다음 세션의 각 단계에서 초기화하고 전파하는데 사용하는 경우.
- HRNN init에서 세션 레벨 GRU는 유저 관심의 세션레벨 dynamincs와 함께 historical한 선호도를 이용할 수 있음.
- HRNN all은 대신 약간 더 큰 모델 복잡성을 희생. 유저 표현 세션 레벨의 사용.
- 이것들은 추천 시나리오에 따라 실질적으로 다른 결과를 초래할 수 있음.

#### Learning
- 훈련의 효율성을 위해, 세션 병렬 미니배치 매커니즘을 훈련 중 유저 식별자를 처리하기 위해 수정함. 유저별 세션을 먼저 그룹화하고 그 다음. 각 그룹내의 세션 이벤트를 시간별로 정렬함. 그런다음 유저를 무작위로 정렬. 첫 이터레이션에서는 첫번째 B유저들의 첫번째 세션의 첫번째 item들이 HRNN의 입력을 구성하고, 각 세션의 두번째 item은 출력을 구성함. 그 후 출력은 다음 이터레이션을 위한 입력으로 사용됨.
- 미니배치 세션이 끝나면 GRU_user의 hidden state를 업데이트하고 다가오는 세션에 대한 GRUses의 hidden state를 초기화함. 유저가 완전히 처리되면 GRU_usr 및 GRU_ses의 hidden state가 재설정되고 다음 유저가 미니배치에서 그 자리에 위치하게 됨.
- 유저 병렬 미니배치로 다른 길이의 세션과 세션수를 갖는 유저들을  효율적으로 훈련시킬 수 있음. 또한 이 매커니즘은 유저 독립적인 방식으로 negative item을 샘플링할 수 있으므로, 실제 positive item으로 negative sample을 오염시킬 가능성을 줄임.
- 미니배치에 등장할 item의 유사성이 인기에 비례하기 때문에 샘플링 프로세스는 여전히 인기 기반임. 

## EXPERIMENTS

### Datasets

- 두 개의 데이터 셋을 사용
  - (1) XING
    - XING2 Recsys Challenge 2016
    - 유저 상호 작용은 시간 및 상호작용 유형(클릭, 북마크, 응답, 삭제 )와 함께 발생
    - 세션 내에서의 동일한 작업 게시에 반복 클릭은 제거됨.
  - (2) 비디오
    - 유튜부와 같은 웹사이트의 데이터. 2개월동안 13000명의 사용자가 시청한 비디오를 추적
    - 30분 동안의 기준을 사용하여 수동으로 상호작용 데이터를 세션으로 분할함.


### Baselines and parameter tuning

- BASELINES
  - Personal Pop (PPOP) : 유저가 가장 많은 수의 상호작용을 가진 item을 추천함.
  - Item-KNN : 세션 내 item 의 동시발생을 기반으로 item-item 코사인 유사도를 계산함.
  - RNN : TOP1 loss 함수와 세션 병렬 미니배치를 사용하여 기본 GRU를 모델링함. 동일한 유저로부터의 세션은 서로 독립적으로 RNN에 fedding.
  - RNN Concat : RNN과 동일하지만 동일한 사용자의 세션은 하나의 세션으로 연결됨.

### Results

- 유저 세션의 이벤트가 주어진 경우 알고리즘이 다음 이벤트를 얼마나 잘 예측하는지 평가함.
- 유저 세션에서 첫번째 이벤트를 다시 추천할 수 있는 경우는 무효화.
- 리콜, precision, Mean Reciprocal Rank(MRR) 모두 @5에 대해 평가
  - 리콜의 경우, 해당 item이 상위 5개 item 중 하나인 사례의 비율을 측정
  - precision의 경우, 추천 목록 상위 5위 위치에서 추천 item의 비율을 측정
  - MRR의 경우, 해당 item의 상호 순위.
- 순위에 대한 평가. 윌콕슨부호순위검정 사용.
- 결과
![스크린샷 2020-09-24 오전 12 18 43](https://user-images.githubusercontent.com/50979948/94033026-864c7e00-fdfb-11ea-9458-4b79c6ebc0d8.png)

#### Results on XING
- 데이터셋에 대한 선행연구에서 이미 확인되듯이, 세션내 및 세션간 유저의 활동은 높은 수준의 반복성을 갖고 있음. 이는 이 시나리오에서 'non-trivial' 개인화된 추천의 생성을 매우 도전적으로 만듬.
- HRNN은 recall, precision측면에서 RNN concat을 유의하게 능가하며, 대규모 네트워크에서 훨씬 더 나은 MRR을 보임.
- 두 HRNN의 variation의 비교는 유의한 차이를 보이는 것 같지는 않음. 리콜과 정확도는 통계적으로 유의하지 않았음. 
- 세션기반 추천 및 trivial concatenation에 대한 HRNN의 우위를 확립.

#### Results on VIDEO
- 이 데이터 셋에 대한 실험은 XING 데이터 셋과 현저히 다른 결과를 보여줌.
- item-KNN은 PPOP를 크게 능가하며 세션기반 RNN은 큰 마진으로 두개의 베이스라인을 모두 능가. 
- RNN concat은 세션기반 RNN과 관련하여 비슷한 리콜, 정확도를 가지며 큰 네트워크를 사용할 때, 흥미롭게도 훨씬더 나은 MRR을 갖고 있음
  - 이는 straight concatenation이 RNN추천자의 검색능력을 향상시키는 것이 아니라 item을 정확하게 순위화하는 능력을 강화시킨다는 것을 시사함. 
- HRNN Init은 모든 베이스라인보다 훨씬 더 나은 성능을 갖고 있음. 모든 베이스라인과 RNN을 크게 능가함(최대 6.5% 더 나은 리콜과 2.3% MRR)
- HRNN이 모든 시나리오에서 잘 수행되지 않는다는 점에 유의할 필요가 있음. 
- 멀티미디어 콘텐츠의 소비가 XING에서 표현된 job search 시나리오 보다 훨씬 강한 세션 기반 시나리오라는 것임. 세션 내에서의 유저 활동은 최근 세션과 완전히 단절될 수 있으며, 심지어 일반적인 관심사로부터도 완전히 단절될 수 있음(가령, 극한 스포츠 비디오에 대한 강한 일반적인 관심을 가지 사용자들도 때때로는 만화영화 예고편을 시청함.)
- HRNN Init은 유저 취향 dynamics를 모델링하고 세션 레벨 GRU가 유저 관심 내의 실제 진화에 따라 자유롭게 이용할 수 있도록 함. 유연성이 높아지면 추천 품질이 우수해짐....

![스크린샷 2020-09-24 오전 12 39 16](https://user-images.githubusercontent.com/50979948/94035729-6bc7d400-fdfe-11ea-9307-31551125c011.png)


#### Analysis on the user history length

- 유저 히스토리의 길이가 추천 품질에 영향을 미칠 것으로 예상하기 때문에 유저 히스토리의 세션 수에 따른 평가를 분석.
- 유저 히스토리 길이가 6을 기준으로 두 그룹으로 분류함.
- XING의 결과, 
  - 유저히스토리의 길이가 커짐에 따라 세션 기반 RNN을 포함하는 모든 방법론에서 리콜이 약간 증가하고 MRR이 약간 감소한다는 것을 알 수 있음.
  - 방법간의 상대적인 성능은 짧고/긴 유저 히스토리에 따라 크게 변하지 않음. 

- VIDEO의 결과,
  - 세션기반 RNN을 포함한 모든 방법의 리콜은 유저 히스토리의 길이에 따라 향상됨.
  - 다만, MRR 측면에서는 RNN concat과 HRNN init에 대해서만 향상. 이는 시스템을 많이 사용하는 유저를 위한 세션 수준에서 우수한 추천 품질을 얻기 위한. 효과적인 개인화 전략의 필요성을 강조함. 
  - 유저 히스토리의 길이는 예상대로 추천 품질에 유의한 영향을 미침. 
    - 유저활동이 세션 전반에 걸쳐 매우 반복적이고 덜 다양한 XIN과 같은 세션 레벨에서 유저 표현을 시행하면 더 간단한 초기화 접근법보다 나은 성능을 보임
    - 하지만, 세션간의 유저 활동이 더 높은 수준의 변동성을 가지며 유저 히스토리관심과 취향에서 현저히 차이가 나는 세션기반 시나리오에서는 더 간단하고 효율적인 HRNN init이 훨씬 더 나은 추천 품질을 갖음.

#### Anlaysis within sessions

- 세션 내에서 개인화의 영향을 측정하기 위해 세션내의 이벤트의 숫자로 분리해본다.?
- 세션은 beginning, middle, end로 구분/분리. 
- 세션의 시작에서의 추천은 세션의 후반에서의 추천보다 더 큰 영향을 미친다. 왜냐하면 시작부분(기반의?) 추천이 세션이 유저를 유지할 가능성을 증가시키기 더 쉽기 때문


#### Experiments on a large-scale dataset

- 이 데이터셋은 총 33M 이벤트와 8.5M 세션에 대해, 2개월 동안 380k 비디오에서 810k 유저의 상호 작용에 의해 구성됨. --> VIDEOXXL
- 모든 RNN과 HRNN을 한 번 실행함. 
- RNN concat은 효과적이지 않으며 세션 기반 RNN과 유사하게 성능이 좋음. 반면 HRNN은 세션기반 RNN을 능가함. HRNN init은 세션기반 RNN을 리콜@5에서 2.0%, MRR @5에서 41% 앞섬.
- 이같은 결과는 HRNN 모델의 효과를 더욱 확인시켜주고, 또한 개인화된 세션기반 추천을 위한 대안적 접근에 대한 HRNN init의 우수성을 확인시켜줌.


## CONCLUSION AND FUTURE WORK
- 본 논문에서는 세션간 유저 활동을 모델링하는 one additional GRU레벨과 시간이 지남에 따라 관심의 진화를 확장하는 모델기반 HRNN을 제안하여 세션기반 추천을 개인화하는 문제를 다룸.
- 본 논문에서 세션내 세션간 RNN모델의 동태를 연구하여, 제안된 HRNN init 접근법의 우수성에 대한 광범위한 증거를 제공하고 개인화된 세션 기반 추천을 위한 새로운 성능을 설정함. 
- 이후 작업으로서 유저 표현을 정제하고 세션기반 추천을 개선하기 위한 방법으로.. 관심모델과 item 및 유저 특징의 사용을 연구할 예정임. 또한 음악 추천, 전자상거래, 온라인 광고 등 다른 영역에서 개인화된 세션기반 모델을 조사할 예정.








