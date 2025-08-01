import torch
from torch.utils.data import Dataset
import random


class CarlaTripletDataset(Dataset):
    def __init__(self, carla_data, transform=None, max_attempts=200):
        self.carla_data = carla_data
        self.transform = transform
        self.max_attempts = max_attempts  # 샘플링 최대 시도 횟수 설정
    
    def __len__(self):
        return len(self.carla_data)

    def __getitem__(self, idx):
        data_item = self.carla_data[idx]
        anchor_image = data_item['fronts'][0].float() / 255.0
        anchor_image = normalize_imagenet(anchor_image) # Imagenet Normalization
        anchor_weather_id = data_item['weather_id']

        # print(f'anchor_image.shape : {anchor_image.shape}') # 3 256 256 
        
        # Positive 이미지 설정
        if self.transform:
            positive_image = self.transform(anchor_image)
        else:
            positive_image = self.get_random_same_weather_image(anchor_weather_id, exclude_idx=idx)
        
        # Negative 이미지 설정
        negative_image = self.get_random_different_weather_image(anchor_weather_id)

        return anchor_image, positive_image, negative_image, anchor_weather_id

    def get_random_same_weather_image(self, weather_id, exclude_idx):
        """ 같은 weather_id를 가진 무작위 이미지 선택 (exclude_idx는 제외) """
        for _ in range(self.max_attempts):
            candidate_idx = random.randint(0, len(self.carla_data) - 1)
            candidate = self.carla_data[candidate_idx]
            if candidate['weather_id'] == weather_id and candidate_idx != exclude_idx:
                return candidate['fronts'][0].float() / 255.0
        raise ValueError(f"No suitable same-weather image found for weather_id {weather_id} after {self.max_attempts} attempts.")

    def get_random_different_weather_image(self, weather_id):
        """ 다른 weather_id를 가진 무작위 이미지 선택 """
        for _ in range(self.max_attempts):
            candidate_idx = random.randint(0, len(self.carla_data) - 1)
            candidate = self.carla_data[candidate_idx]
            if candidate['weather_id'] != weather_id:
                return candidate['fronts'][0].float() / 255.0
        raise ValueError(f"No suitable different-weather image found for weather_id {weather_id} after {self.max_attempts} attempts.")

# Using pretrained Resnet 
def normalize_imagenet(x):
    """ Normalize input images according to ImageNet standards.
    Args:
        x (tensor): input images
    """
    x = x.clone()
    x[:, 0] = (x[:, 0] - 0.485) / 0.229
    x[:, 1] = (x[:, 1] - 0.456) / 0.224
    x[:, 2] = (x[:, 2] - 0.406) / 0.225
    return x