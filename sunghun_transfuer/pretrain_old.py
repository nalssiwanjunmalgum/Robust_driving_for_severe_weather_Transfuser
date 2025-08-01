import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import random
import numpy as np
import matplotlib.pyplot as plt
import os
import torch.optim as optim
import torchsummary
import torchvision.models as models 
import argparse
import wandb

from torch.utils.data import DataLoader
from modified_data import CARLA_ImageWeatherDataset
from config import GlobalConfig
from data import CARLA_Data
from tqdm import tqdm
from scipy.spatial import distance

# ArgumentParser
parser = argparse.ArgumentParser(description="Choose Encoder type for model")
parser.add_argument('--encoder', type=str, default='ClassificationEncoder', choices=['SupConEncoder', 'ClassificationEncoder'], help='Select the type of encoder: SupConEncoder or ClassificationEncoder')
parser.add_argument('--num_classes', type=int, default=4, help='Number of classes for classification (only for ClassificationEncoder)')
parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=256, help='Batch size for training')
parser.add_argument('--device', type=str, default='cuda:0', choices=['cuda', 'cpu'], help='Device to run the model on (cuda or cpu)')
parser.add_argument('--tsne_save_dir', type=str, default='/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/tsne_results/tsne_subcon', help='Directory to save t-SNE plots')
parser.add_argument('--dict_save_dir', type=str, default='/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/supcon_pretrained_params', help='Directory to save trained models')
args = parser.parse_args()

# WandB config
wandb.init(
    project="Robust_drivings_in_adversary_weather_conditions",  # WandB에서 생성할 프로젝트 이름
    name="Extracting_highdimensial_features_classification",  # 실험의 이름
    config={
        "batch_size": args.batch_size,
        "learning_rate": 0.0003,
        "epochs": args.epochs,
        "encoder": args.encoder,
        "num_classes": args.num_classes
    }
)

# Config
config = GlobalConfig()

# 데이터셋 캐싱 및 로드
train_cache_file = "/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/data_cache/cached_train_set.pkl"
val_cache_file = "/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/data_cache/cached_val_set.pkl"

if os.path.exists(train_cache_file):
    print("Loading train_set...")
    train_set = pickle.load(open(train_cache_file, 'rb'))
else:
    print("CARLA_Data에서 train_set 로드 중 및 캐시로 저장...")
    train_set = CARLA_Data(root=config.train_data, config=config)
    pickle.dump(train_set, open(train_cache_file, 'wb'))

if os.path.exists(val_cache_file):
    print("Loading val_set...")
    val_set = pickle.load(open(val_cache_file, 'rb'))
else:
    print("CARLA_Data에서 val_set 로드 중 및 캐시로 저장...")
    val_set = CARLA_Data(root=config.val_data, config=config)
    pickle.dump(val_set, open(val_cache_file, 'wb'))

# Get ImageWeatherDataset from train_set
train_set_custom = CARLA_ImageWeatherDataset(train_set)
val_set_custom = CARLA_ImageWeatherDataset(val_set)

# 시드 설정 함수
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Alignment 및 Uniformity 계산 함수
def calculate_alignment_and_uniformity(deep_features, actual_labels, num_classes, device):
    # Alignment: Calculate intra-class distances
    class_centroid = np.zeros((num_classes, deep_features.shape[-1]))  # Class centroids
    align_per_class = []  # Alignment per class

    for label in range(num_classes):
        idx = np.where(actual_labels == label)
        pdist = distance.pdist(deep_features[idx], metric='euclidean')  # Pairwise distances
        align = np.mean(pdist)  # Mean intra-class distance
        align_per_class.append(align)
        class_centroid[label] = np.mean(deep_features[idx], axis=0)
    
    align_per_class = np.array(align_per_class)
    
    # Uniformity: Calculate inter-class centroid distances
    class_centroid = torch.Tensor(class_centroid).to(device)
    pdist = nn.PairwiseDistance(p=2)
    center_pdist_list = []

    for one_label in range(num_classes):
        for other_label in range(one_label + 1, num_classes):
            center_pdist = pdist(class_centroid[one_label], class_centroid[other_label])
            center_pdist_list.append(center_pdist.item())
    
    center_pdist_list = np.array(center_pdist_list)
    uniformity = np.mean(center_pdist_list)  # Mean inter-class centroid distance
    
    return align_per_class, uniformity

# 모델 초기화 및 학습
device = torch.device(args.device if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
set_seed(42)

# DataLoader 구성
dataloader_train = DataLoader(train_set_custom, batch_size=args.batch_size, shuffle=True, num_workers=4)
dataloader_val = DataLoader(val_set_custom, batch_size=args.batch_size, shuffle=False, num_workers=4)

# ClassificationEncoder 정의
class ClassificationEncoder(nn.Module):
    def __init__(self, backbone='resnet34', feature_dim=128, num_classes=4):
        super(ClassificationEncoder, self).__init__()
        
        # Backbone으로 ResNet34를 사용
        self.encoder = models.__dict__[backbone](pretrained=True)
        
        # ResNet34의 마지막 FC 레이어를 제거
        self.encoder = nn.Sequential(*list(self.encoder.children())[:-2])

        # Adaptive Pooling 적용
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))  # 1x1 크기의 출력으로 변환

        # MLP Head 정의
        self.head = nn.Sequential(
            nn.Linear(512, 256),  # ResNet34의 마지막 출력 채널 크기는 512
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)  # 최종 feature_dim 크기의 임베딩을 생성
        )

    def forward(self, x):
        # ResNet34 backbone을 통과
        features = self.encoder(x)
        
        # Adaptive Pooling 적용
        pooled_features = self.adaptive_pool(features)
        pooled_features = pooled_features.view(pooled_features.size(0), -1)  # Flatten (batch_size, 512)

        # MLP Head를 통과하여 최종 출력 생성
        outputs = self.head(pooled_features)
        
        return outputs

# 모델을 선택하는 코드
if args.encoder == 'SupConEncoder':
    print("Using SupConEncoder")
    model = SupConEncoder(backbone='resnet34', feature_dim=128).to(device)
    criterion = SupConLoss(temperature=0.07).to(device)
else:
    print("Using ClassificationEncoder")
    model = ClassificationEncoder(backbone='resnet34', feature_dim=128, num_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss().to(device)

optimizer = optim.Adam(model.parameters(), lr=0.0003)

# using torchsummary
data_iter = iter(dataloader_train)
first_batch, _, _ = next(data_iter)
first_batch = first_batch  # 차원 변경
bz, channel, h, w = first_batch.shape

input_size = (channel, h, w)
print(f'input_size: {input_size}') # 3 256 256 

# DataLoader 구성
dataloader_train = DataLoader(train_set_custom, batch_size=args.batch_size, shuffle=True, num_workers=4)
dataloader_val = DataLoader(val_set_custom, batch_size=args.batch_size, shuffle=False, num_workers=4)

data_iter_train = iter(dataloader_train)
data_iter_val = iter(dataloader_val)

# 첫 번째 배치 가져오기
first_train_batch = next(data_iter_train)
first_val_batch = next(data_iter_val)

# 트레이닝 데이터에서 이미지와 레이블 추출
train_imageA, train_imageB, train_label = first_train_batch
val_imageA, val_imageB, val_label = first_val_batch

# 트레이닝 배치 타입과 크기 출력
print(f"Train Image A type: {type(train_imageA)}, dtype: {train_imageA.dtype}, shape: {train_imageA.shape}")
print(f"Train Image B type: {type(train_imageB)}, dtype: {train_imageB.dtype}, shape: {train_imageB.shape}")
print(f"Train Label type: {type(train_label)}, dtype: {train_label.dtype}, shape: {train_label.shape}")

# 검증 배치 타입과 크기 출력
print(f"Validation Image A type: {type(val_imageA)}, dtype: {val_imageA.dtype}, shape: {val_imageA.shape}")
print(f"Validation Image B type: {type(val_imageB)}, dtype: {val_imageB.dtype}, shape: {val_imageB.shape}")
print(f"Validation Label type: {type(val_label)}, dtype: {val_label.dtype}, shape: {val_label.shape}")

# about torch summary

# torchsummary에서는 구체적인 cuda index가 아니라 'cuda' 또는 'cpu'만 허용하므로 처리
device_for_summary = "cuda" if "cuda" in args.device else "cpu"
first_batch = first_batch.to(device)
# torchsummary 호출
torchsummary.summary(model, input_size, device=device_for_summary)

wandb.watch(model, log="all")

# Train 함수 정의
def train(model, dataloader_train, criterion, optimizer, device):
    model.train()  # 모델을 학습 모드로 설정 (dropout, batchnorm 활성화)
    running_loss = 0.0
    deep_features = []
    actual_labels = []

    for data, _, labels in tqdm(dataloader_train):
        data, labels = data.float().to(device), labels.to(device)
        
        # 모델의 출력을 얻고 손실 계산
        outputs = model(data)
        loss = criterion(outputs, labels)  # 모델에 맞는 손실 함수 사용
        
        # NaN 체크
        if torch.isnan(loss):
            print("NaN detected in loss during training")
            return
        
        # 역전파 및 최적화
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        
        # deep_features와 실제 레이블 저장
        deep_features.append(outputs.detach().cpu().numpy())
        actual_labels.append(labels.detach().cpu().numpy())

    avg_train_loss = running_loss / len(dataloader_train)

    deep_features = np.concatenate(deep_features, axis=0)
    actual_labels = np.concatenate(actual_labels, axis=0)
    align_per_class, uniformity = calculate_alignment_and_uniformity(deep_features, actual_labels, args.num_classes, device)

    return avg_train_loss, align_per_class, uniformity

# Validation 함수 정의 (Alignment 및 Uniformity 포함)
def validate(model, dataloader_val, device):
    model.eval()
    val_loss = 0.0
    deep_features = []
    actual_labels = []

    with torch.no_grad():  # 검증에서는 파라미터 업데이트가 없으므로 no_grad() 사용
        for data, _, labels in tqdm(dataloader_val):
            data = data  # bz, c, h, w
            data, labels = data.float().to(device), labels.to(device)

            # 모델의 출력을 얻고 손실 계산
            outputs = model(data)
            val_loss += criterion(outputs, labels).item()

            deep_features.append(outputs.cpu().numpy())
            actual_labels.append(labels.cpu().numpy())

    avg_val_loss = val_loss / len(dataloader_val)
    deep_features = np.concatenate(deep_features, axis=0)
    actual_labels = np.concatenate(actual_labels, axis=0)
    val_align_per_class, val_uniformity = calculate_alignment_and_uniformity(deep_features, actual_labels, args.num_classes, device)

    return avg_val_loss, val_align_per_class, val_uniformity

# 모델 학습 루프
best_val_loss = float('inf')
for epoch in range(args.epochs):
    avg_train_loss, train_align_per_class, train_uniformity = train(model, dataloader_train, criterion, optimizer, device)
    avg_val_loss, val_align_per_class, val_uniformity = validate(model, dataloader_val, device)

    print(f'Epoch [{epoch}/{args.epochs}], Train Loss: {avg_train_loss}, Train Alignment: {train_align_per_class}, Train Uniformity: {train_uniformity}')
    print(f'Epoch [{epoch}/{args.epochs}], Val Loss: {avg_val_loss}, Val Alignment: {val_align_per_class}, Val Uniformity: {val_uniformity}')

    # WandB에 학습 및 검증 결과 로깅
    wandb.log({
        "epoch": epoch,
        "train_loss": avg_train_loss,
        "train_alignment": train_align_per_class.tolist(),
        "train_uniformity": train_uniformity,
        "val_loss": avg_val_loss,
        "val_alignment": val_align_per_class.tolist(),
        "val_uniformity": val_uniformity,
    })

    # 가장 좋은 validation loss를 가진 모델을 저장하는 로직
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        save_path = os.path.join(args.dict_save_dir, f'{args.encoder}_resnet34_pretrained.pth')
        torch.save(model.state_dict(), save_path)
        print(f"Best model saved at epoch {epoch} with validation loss: {best_val_loss}")

# Pretraining 완료 후 모델 저장
save_dir = args.dict_save_dir
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

save_path = os.path.join(save_dir, f'{args.encoder}_resnet34_pretrained.pth')
torch.save(model.state_dict(), save_path)