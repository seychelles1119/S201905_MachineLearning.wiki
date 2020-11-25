#### DeepST
- temporal dependent instances
  - temporal closeness, period and seasonal trend
- convolution neural networks
  - capturing near and far spatial dependencies
- early and late fusions
  - fusing similar and different domains' data


####
- ST data has properties
  - spatial properties, which consists of a geographical hierachy and distance
  - temporal properties, which is consisted of a sequential, periodic and seasonal trend pattern


#### 
- UrbanFlow
  - 시내혼잡도 추정을 위한 실시간 예측 시스템 구축


#### MODELS

##### Formulation of ST Prediction Problem
Region?
- M x N 개로 나뉘어진 grid map 사용. grid를 region으로 정의
Measurements?
- 다양한 응용 분야에서 서로 다른 measurement가 있음. 여기서는 crowd flows를 사용
- m x n 으로 나뉘어진 grid에서 두가지 타입의 crowd_flow가 발생할 수 있음
  - 이전에 없다가 유입된 경우 --> in-flow
  - 현재 있다가 유출 예정인 경우 --> out-flow

##### DeepST
1) Temporal-Dependent Instances
- some timestamps in the sequence own higher correlation than others for prediction.
- we can effectively select these higher-dependent timestamp to reduce the size of the input.
- a time serial always has one, or two, or all following temporal properties: temporal closeness, period, seasonal trend.
2) Convolution over Sequences
- one convolutional layer can commendably describe near dependency in spatial regions, and two convolutional layers can further depict far dependency. --> It means more convolutions can capture much farther dependency, and even city-wide dependency.
- H_c^(1), H_p^(1), H_s^(1) --> the outputs of the first convolution layer over close, periodic, trend sequences, respectively.
3) Fusions
- Early Fusion
  - which is good at fusing similar domain's data
  - H^(2) = f( W_c^(2) * H_c^(1) + W_p^(2) * H_p^(1) + W_s^(2) * H_s^(1) + b^(2) )
- Late Fusion
  - we use external factors (i.e. dayofweek, weekday/weekend) as the global features.
  - X_t_hat = tanh( W^(5) x H(4) + W_G^(5) x G_t + b^(5) )  , X_t_hat := predicted tensor.


#### Evaluation




