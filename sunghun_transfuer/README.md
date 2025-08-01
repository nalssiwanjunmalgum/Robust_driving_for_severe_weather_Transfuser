1. check_dataset : 생성한 데이터가 올바르게 되어 있는지 확인하기 (ex. 날씨별로 서로 몇몇 개의 데이터가 반영되었는지 확인 가능)
2. config : 기존과 동일합니다
3. data.py : Carla Dataset 내 weather_id에 따라서 구분한 데이터 셋
4. modified_data.py : 기존 Carla dataset을 활용한 별개의 데이터 셋. 날씨 정보 그리고 전면 이미지 정보를 활용합니다.
5.  pretrain, pretrain_old 는 무시하셔도 됩니다
6. pretrain_renewal - pretrain 진행할 때 중간에 tsne 결과를 출력하고 모델의 가중치 정보를 저장합니다
7. sunghun_model - 기존 transfusr.model와 비교해서 활용하시면 됩니다
8. sunghun_train - 기존 transfuser.train과 비교해서 활용하시면 됩니다 
9. supcon_loss - SupCon pretrain 진행할 때 loss를 정의하기 위해 정의한 파일입니다
10. tsne - 수민이한테 받았던 contrastive learing metric 중 alignment, uniformity와 연관된 파일입니다. 

---

# 24.11.07 업데이트

구분을 먼저 해보자면

TripletLoss를 적용한 형태 
SupConLoss를 적용한 형태 