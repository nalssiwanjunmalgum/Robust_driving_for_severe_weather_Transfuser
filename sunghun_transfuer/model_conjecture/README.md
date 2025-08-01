# Model_conjecture

pretrained 된 정보가 존재한다는 가정하에 앞으로 학습시킬 전체적인 model overview와 관련된 코드입니다

- model_with_8_by_8 : feature dimension에서(transformer input으로 토큰화 되는 과정에서) 기존에는 CHx1x1 형태로 같은 값이 모두 반영된 반면, 이 모델에서는 CHx8x8 형태를 유지합니다. 
- model_with_spade : spade의 denormalization을 적용한 모델로 pretrained model에서 condition이 추출되었다고 가정했을 때, condition에 convolution network를 적용하여 감마, 베타를 구하고 condition을 반영하는 방식의 모델입니다

추가로 params 폴더안에는 pretrained_model의 가중치 정보입니다. 현재는 512x1x1, Resnet34의 output을 기준으로 128차원으로 prjoection해준 뒤 SupConLoss를 적용하여 학습시킨 모델입니다. 위에 있는 model 2개는 해당 가중치 정보를 로드하고, 로드된 모델에서 추출된 정보를 적용하여 학습하는 방식으로 보면 됩니다. 