import torch
import torch.optim as optim
import torch.nn as nn
import pickle
import random
from collections import Counter
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os
from common_network_supcon import CustomModel
from modified_data import CARLA_ImageWeatherDataset
from config import GlobalConfig
from data import CARLA_Data

import json
import torch
from collections import defaultdict
from tqdm import tqdm

# Config
config = GlobalConfig()

# 데이터셋 캐싱 및 로드
train_cache_file = "/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/data_cache/cached_train_set.pkl"
val_cache_file = "/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/data_cache/cached_val_set.pkl"

if os.path.exists(train_cache_file):
    print("캐시에서 train_set 로드 중...")
    train_set = pickle.load(open(train_cache_file, 'rb'))
else:
    print("CARLA_Data에서 train_set 로드 중 및 캐시로 저장...")
    train_set = CARLA_Data(root=config.train_data, config=config)
    pickle.dump(train_set, open(train_cache_file, 'wb'))

if os.path.exists(val_cache_file):
    print("캐시에서 val_set 로드 중...")
    val_set = pickle.load(open(val_cache_file, 'rb'))
else:
    print("CARLA_Data에서 val_set 로드 중 및 캐시로 저장...")
    val_set = CARLA_Data(root=config.val_data, config=config)
    pickle.dump(val_set, open(val_cache_file, 'wb'))

train_set_custom = CARLA_ImageWeatherDataset(train_set)
val_set_custom = CARLA_ImageWeatherDataset(val_set)

dataloader_train = DataLoader(train_set_custom, batch_size=512, shuffle=True, num_workers=4)
dataloader_val = DataLoader(val_set_custom, batch_size=512, shuffle=False, num_workers=4)

def count_labels_in_dataloader(dataloader):
    label_counter = Counter()  # 라벨별 카운트를 저장하는 Counter 객체
    
    for batch_data, batch_labels in tqdm(dataloader, desc="Counting labels"):
        # 배치에서 라벨을 Tensor로 변환 (혹시 Tensor가 아니면 변환)
        if not torch.is_tensor(batch_labels):
            batch_labels = torch.tensor(batch_labels)
        
        # 라벨을 CPU로 옮긴 후 numpy로 변환하여 카운트
        label_counter.update(batch_labels.cpu().numpy())
    
    return label_counter

# Train 데이터셋에서 라벨 개수 확인
train_label_count = count_labels_in_dataloader(dataloader_train)
print("Train set label counts:", train_label_count)

# Validation 데이터셋에서 라벨 개수 확인
val_label_count = count_labels_in_dataloader(dataloader_val)
print("Validation set label counts:", val_label_count)
