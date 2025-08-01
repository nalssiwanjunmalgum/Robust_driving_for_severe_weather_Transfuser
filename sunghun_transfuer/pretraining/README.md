# pretraining

prtraining을 위한 모델로 triplet loss, supcon loss를 활용했습니다. 

- multi_featured_aggregation_for_pretraining : Resnet의 layer 1, 2, 3, 4 각각의 레이어에서 추출된 feature map에 대하여 global average pooling 을 진행하고 이를 CH 방향으로 concat합니다. 이후에 960 -> 480 -> 240 ->128 차원으로 projection을 진행하는 형태입니다. SupConLoss를 반영했습니다.
- triplet_for_pretraining : tripletLoss를 반영했으며 weather 정보를 기준으로 랜덤으로 날씨가 같은 이미지(자신을 제외한 랜덤 이미지 중 같은 날씨에 해당되는 날씨)를 positive, 랜덤으로 날씨가 다른 이미지를 negative로 설정하고 tripletLoss를 적용하여 학습합니다. 