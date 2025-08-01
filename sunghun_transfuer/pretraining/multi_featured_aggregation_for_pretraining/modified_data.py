from torch.utils.data import Dataset 
from torchvision import transforms
from PIL import Image

import wandb

# Dataset 클래스 정의
class CARLA_ImageWeatherDataset(Dataset):
    def __init__(self, carla_data, transform=None):
        """
        Args:
            carla_data: 기존 CARLA_Data 클래스의 인스턴스
            transform: 이미지에 적용할 변환 (transformations)
        """
        self.carla_data = carla_data
        self.transform = transform

    def __len__(self):
        return len(self.carla_data)

    def __getitem__(self, idx):
        # 기존 CARLA_Data에서 텐서로 변환된 이미지와 weather_id를 추출
        data_item = self.carla_data[idx]
        fronts_tensor = data_item['fronts']
        weather_id = data_item['weather_id']  # weather_id (라벨)

        # 첫 번째 텐서 이미지 사용 (다중 이미지 처리 가능)
        # (H, W, C) = 300 400 3 - not using scale_crop_image in transfuer / should use permute(2,0,1)
        # (C, H, W) = 2 256 256 - using scale_crop image in trasfuser
        front_image = fronts_tensor[0].float() / 255.0
        # front_image = front_image.permute(2,0,1)


        if self.transform:
            # 같은 이미지에 두 개의 다른 변환을 적용
            # front_image_A = self.transform(front_image)
            front_image_B = self.transform(front_image)
        else:
            # 변환이 없을 경우 원본 이미지를 사용
            # front_image_A = front_image
            front_image_B = front_image

        # 원본 이미지, transform 반영한 이미지, weather_id
        return front_image, front_image_B, weather_id



"""
        # 이미지 데이터를 포함한 입력 데이터 (프론트 이미지, 라이다, 등)
        inputs = {
            'fronts': torch.stack(data['fronts']),  # 이미지 (앞쪽 카메라)
            'lidars': torch.stack(data['lidars']),  # 라이다 데이터
            'waypoints': torch.tensor(data['waypoints']),  # 경로 데이터
            'steer': torch.tensor(data['steer']),  # 조향 각도
            'throttle': torch.tensor(data['throttle']),  # 스로틀 (가속)
            'brake': torch.tensor(data['brake']),  # 브레이크
            'command': torch.tensor(data['command']),  # 명령
            'velocity': torch.tensor(data['velocity']),  # 속도
            'target_point': torch.tensor(data['target_point']),  # 타겟 포인트
        }
"""