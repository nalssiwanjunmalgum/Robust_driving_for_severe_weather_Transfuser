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
import seaborn as sns # seaborn
import plotly.graph_objs as go

from torch.utils.data import DataLoader
from torchvision import transforms
from data import CARLA_Data
# from triplet_dataset import CarlaTripletDataset
from modified_data import CARLA_ImageWeatherDataset
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from torch.nn import DataParallel


from config import GlobalConfig
from tqdm import tqdm

from utils import compute_alignment, compute_uniformity 

# Transform -> 사용하지 않고 랜덤으로 다른 weather_id를 가진 이미지를 Neg
# 랜덤으로 같은 weather_id를 가진 이미지를 Pos로 설정함

# transform_train = transforms.Compose([
#     transforms.ToPILImage(),
#     transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),  # 랜덤 ColorJitter
#     transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0)),  # 랜덤 블러 (약한 블러~강한 블러)
#     transforms.ToTensor(),  # 텐서로 변환
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet과 동일한 정규화
# ])

# ArgumentParser
parser = argparse.ArgumentParser(description="Choose Encoder type for model")
parser.add_argument('--encoder', type=str, default='TripletNetwork', choices=['SupConEncoder', 'ClassificationEncoder', 'TripletNetwork'], help='Select the type of encoder: SupConEncoder or ClassificationEncoder')
parser.add_argument('--num_classes', type=int, default=4, help='Number of classes for classification')
parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=512, choices=[512, 256, 128], help='Batch size for training') # wandb
parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='Device to run the model on (cuda or cpu)') # wandb
parser.add_argument('--tsne_save_dir', type=str, default='/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/tsne_results/multi_scale_hyperSphere', help='Directory to save t-SNE plots')
parser.add_argument('--dict_save_dir', type=str, default='/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/params/multi_scale_hypersphere', help='Directory to save trained models')
parser.add_argument('--model_name', type=str, default='visualization_triplet_loss', help='Directory to save trained models') # wandb
args = parser.parse_args()

# WandB config
# wandb.init(
#     project="Visualization of multiple contrastive learning",  # WandB에서 생성할 프로젝트 이름 / Robust_drivings_in_adversary_weather_conditions
#     name="Triplet_Network",          # 실험의 이름 / "no_experiment"
#     config={
#         "batch_size": args.batch_size,
#         "learning_rate": 0.0001,
#         "epochs": args.epochs,
#         "encoder": args.encoder,
#         "num_classes": args.num_classes,
#         "model_name": args.model_name
#     }
# )

# Config
config = GlobalConfig()

transform_train = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),  # 랜덤 ColorJitter
    transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0)),  # 랜덤 블러 (약한 블러~강한 블러)
    transforms.ToTensor(),  # 텐서로 변환
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet과 동일한 정규화
])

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

########## Preprocessing ################
# Get ImageWeatherDataset from train_set and val_set
train_set_custom = CARLA_ImageWeatherDataset(train_set, transform=transform_train)
val_set_custom = CARLA_ImageWeatherDataset(val_set, transform=None)

# Data 준비 
dataloader_train = DataLoader(train_set_custom, batch_size=args.batch_size, shuffle=True, num_workers=4)
dataloader_val = DataLoader(val_set_custom, batch_size=args.batch_size, shuffle=False, num_workers=4)

# Simple TSNE
def visualize_embeddings(embeddings, labels, epoch, save_dir):
    """
    TSNE를 사용해 임베딩을 시각화하는 함수
    Args:
        embeddings (torch.Tensor): 모델의 임베딩 벡터 (N, D)
        labels (torch.Tensor): 각 임베딩의 레이블 (N,)
        epoch (int): 현재 epoch, 시각화 파일 이름에 추가
        save_dir (str): 결과 이미지를 저장할 경로
    """
    tsne = TSNE(n_components=2, random_state=0)
    reduced_embeddings = tsne.fit_transform(embeddings)

    # 각 클래스의 색상 팔레트를 지정
    unique_labels = np.unique(labels)
    palette = sns.color_palette("hsv", len(unique_labels))
    
    # 시각화 생성
    plt.figure(figsize=(10, 10))
    for i, label in enumerate(unique_labels):
        idxs = labels == label
        plt.scatter(reduced_embeddings[idxs, 0], reduced_embeddings[idxs, 1],
                    s=10, color=palette[i], alpha=0.5, label=f'Class {label}')

    plt.legend(loc="upper right")
    plt.title(f'TSNE Embeddings (Epoch {epoch})')
    
    # 결과를 저장
    save_path = os.path.join(save_dir, f"tsne_epoch_{epoch}.png")
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()

# trval_hypersphere 함수 추가 (Unit shpere상에 표현하는 것을 말함)
# Class 별로 구분해서 진행하는 방식으로 설정
def trval_hypersphere(epoch, output, actual, val_output, val_actual, t_SNE_path):
    tsne = PCA(n_components=2)
    output = output / np.linalg.norm(output, axis=1, keepdims=True)
    val_output = val_output / np.linalg.norm(val_output, axis=1, keepdims=True)
    total_output = np.concatenate((output, val_output), axis=0)

    train_idx = output.shape[0]
    cluster = np.array(tsne.fit_transform(total_output))
    train_cluster = cluster[:train_idx]
    val_cluster = cluster[train_idx:]

    theta_train = np.arctan2(train_cluster[:, 1], train_cluster[:, 0])
    theta_val = np.arctan2(val_cluster[:, 1], val_cluster[:, 0])

    # 1. 전체 시각화 (모든 클래스 포함)
    fig, axs = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={'aspect': 'equal'})
    classes = ['Sunny', 'Night', 'HardRain', 'HardFoggy']
    colors = sns.color_palette("hsv", len(classes))

    # 전체 Train 데이터 시각화
    for i, label in enumerate(classes):
        idx_train = np.where(actual == i)
        axs[0].scatter(np.cos(theta_train[idx_train]), np.sin(theta_train[idx_train]), 
                       marker='.', s=20, color=colors[i], alpha=0.5, label=label)
    axs[0].set_title('Train - All Classes')
    axs[0].legend()
    axs[0].set_xlim(-1.05, 1.05)
    axs[0].set_ylim(-1.05, 1.05)
    axs[0].axis('off')

    # 전체 Validation 데이터 시각화
    for i, label in enumerate(classes):
        idx_val = np.where(val_actual == i)
        axs[1].scatter(np.cos(theta_val[idx_val]), np.sin(theta_val[idx_val]), 
                       marker='.', s=20, color=colors[i], alpha=0.5, label=label)
    axs[1].set_title('Validation - All Classes')
    axs[1].legend()
    axs[1].set_xlim(-1.05, 1.05)
    axs[1].set_ylim(-1.05, 1.05)
    axs[1].axis('off')

    # 전체 시각화 결과 저장
    plt.tight_layout()
    plt.savefig(os.path.join(t_SNE_path, f"{epoch}_all_classes_train_val_hypersphere.png"), format='png', dpi=150)
    plt.close()

    # 2. 각 클래스별 시각화
    for i, label in enumerate(classes):
        fig, axs = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={'aspect': 'equal'})
        
        # 각 클래스별 Train 데이터 시각화
        idx_train = np.where(actual == i)
        axs[0].scatter(np.cos(theta_train[idx_train]), np.sin(theta_train[idx_train]), 
                       marker='.', s=20, color=colors[i], alpha=0.5)
        axs[0].set_title(f'Train - {label}')
        axs[0].set_xlim(-1.05, 1.05)
        axs[0].set_ylim(-1.05, 1.05)
        axs[0].axis('off')
        
        # 각 클래스별 Validation 데이터 시각화
        idx_val = np.where(val_actual == i)
        axs[1].scatter(np.cos(theta_val[idx_val]), np.sin(theta_val[idx_val]), 
                       marker='.', s=20, color=colors[i], alpha=0.5)
        axs[1].set_title(f'Validation - {label}')
        axs[1].set_xlim(-1.05, 1.05)
        axs[1].set_ylim(-1.05, 1.05)
        axs[1].axis('off')
        
        # 각 클래스별 시각화 결과 저장
        plt.tight_layout()
        save_path = os.path.join(t_SNE_path, f"{epoch}_{label}_train_val_hypersphere.png")
        plt.savefig(save_path, format='png', dpi=150)
        plt.close()

# Triplet Loss 정의
class TripletLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        pos_dist = F.pairwise_distance(anchor, positive, p=2)
        neg_dist = F.pairwise_distance(anchor, negative, p=2)
        loss = torch.mean(F.relu(pos_dist - neg_dist + self.margin))
        return loss

# SupConLoss 정의
class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]

        # Cosine similarity를 구함
        dot_product = torch.matmul(features, features.T) / self.temperature

        # dot_product에 NaN이 발생하지 않도록 클램핑
        dot_product = torch.clamp(dot_product, min=-1e10, max=1e10)
        # 디버깅을 위해 dot_product에서 NaN 발생 여부 확인
        if torch.isnan(dot_product).any():
            print("NaN detected in dot_product")

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        
        # Exponentiate and mask
        exp_dot_product = torch.exp(torch.clamp(dot_product, max=88))  # 클램핑으로 오버플로우 방지
        mask_count = mask.sum(1)

        # exp_dot_product NaN 체크
        if torch.isnan(exp_dot_product).any():
            print("NaN detected in exp_dot_product")

        # Positive pair similarity만 남김
        pos_pairs = dot_product * mask
        neg_pairs = exp_dot_product * (1 - mask)

        # NaN 체크
        if torch.isnan(pos_pairs).any():
            print("NaN detected in pos_pairs")

        if torch.isnan(neg_pairs).any():
            print("NaN detected in neg_pairs")

        # NaN 방지를 위해 mask_count를 클램핑
        pos_loss = pos_pairs.sum(1) / torch.clamp(mask_count, min=1e-10)
        neg_loss = neg_pairs.sum(1)
        
        # NaN 체크
        if torch.isnan(pos_loss).any():
            print("NaN detected in pos_loss")

        if torch.isnan(neg_loss).any():
            print("NaN detected in neg_loss")

        # 손실 계산에서 NaN 방지 (클램핑 추가)
        loss = (- torch.log(torch.clamp(pos_loss / (pos_loss + neg_loss), min=1e-10))).mean()

        # NaN 체크
        if torch.isnan(loss).any():
            print("NaN detected in loss")

        return loss

# MultiScaleEncoder 구성하기 - pytorch 를 활용해서 모델 네트워크를 구성한다 
# Pretrained Resnet34를 적용하되 마지막의 adaptive 2D pooling은 사용하지 않음
# 입력데이터는 3 x 256 x 256 형태

# Multi-scale feature을 추출한다
# Resnet34 layer1, layer2, layer3, layer4 각각 추출한 feature을 추출한다 
# 각각 추출한 feature에서 adaptive average pooling을 적용한다

# layer 1 -> adaptive average pooling (64x1x1)
# layer 2 -> adaptive average pooling (128x1x1)
# layer 3 -> adaptive average pooling (256x1x1)
# layer 4 -> adaptive average pooling (512x1x1)

# 각 레이어에서 adaptive average pooling 을 거친 feature들을 .view(feat1.size(0), -1) 적용한다 (1, channel)
# concat(dim =1) -> (1, 960)

# 960 -> 480 -> 240 -> 128 linear한 차원 변환을 진행한다
# 128 차원에서 SupConLoss를 적용한다
# EPOCH 동안 train을 진행하면서 (EPOCH+1) % interval == 0 을 만족하면 validate을 진행한다
# validate을 진행하고 validate 결과를 토대로 visualization을 진행한다. 이 때 trval_hypersphere 함수를 적용한다

# MultiScaleEncoder 
class MultiScaleEncoder(nn.Module):
    def __init__(self):
        super(MultiScaleEncoder, self).__init__()
        resnet = models.resnet34(pretrained=True)
        self.layer1 = nn.Sequential(*list(resnet.children())[:5])  # layer1
        self.layer2 = nn.Sequential(*list(resnet.children())[5])   # layer2
        self.layer3 = nn.Sequential(*list(resnet.children())[6])   # layer3
        self.layer4 = nn.Sequential(*list(resnet.children())[7])   # layer4
        
        # Adaptive Average Pooling
        self.avg_pool1 = nn.AdaptiveAvgPool2d((1, 1))
        self.avg_pool2 = nn.AdaptiveAvgPool2d((1, 1))
        self.avg_pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.avg_pool4 = nn.AdaptiveAvgPool2d((1, 1))

        # Linear layers for dimension reduction
        self.fc1 = nn.Linear(960, 480)
        self.fc2 = nn.Linear(480, 240)
        self.fc3 = nn.Linear(240, 128)

    def forward(self, x):
        # 각 레이어별 feature 
        x1 = self.layer1(x)  # 64 x 1 x 1
        x2 = self.layer2(x1)  # 128 x 1 x 1
        x3 = self.layer3(x2)  # 256 x 1 x 1
        x4 = self.layer4(x3)  # 512 x 1 x 1

        # Adaptive average pooling
        x1 = self.avg_pool1(x1).view(x1.size(0), -1)  # (B, 64)
        x2 = self.avg_pool2(x2).view(x2.size(0), -1)  # (B, 128)
        x3 = self.avg_pool3(x3).view(x3.size(0), -1)  # (B, 256)
        x4 = self.avg_pool4(x4).view(x4.size(0), -1)  # (B, 512)

        # Concatenate pooled features (B, 960)
        x_concat = torch.cat([x1, x2, x3, x4], dim=1)

        # 차원 축소를 위한 Linear layers
        x_concat = F.relu(self.fc1(x_concat))  # (B, 480)
        x_concat = F.relu(self.fc2(x_concat))  # (B, 240)
        x_concat = self.fc3(x_concat)          # (B, 128)

        return x_concat

def train(model, train_loader, val_loader, epochs=20, interval=5, tsne_interval=10):
    device = torch.device(args.device)

    model.to(device)
    model.train()
    
    # SupConLoss
    # Not Augmented
    criterion = SupConLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    best_train_loss = float('inf')
    best_val_loss = float('inf')
    best_train_model_path = os.path.join(args.dict_save_dir, 'multiscale_best_train_model.pth')
    best_val_model_path = os.path.join(args.dict_save_dir, 'multiscale_best_val_model.pth')

    for epoch in range(epochs):
        total_loss = 0
        embeddings, labels = [], []
        
        # Training Loop
        model.train()
        for front_image, front_image_B, weather_id in tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{epochs}]"):
            # 두 개의 이미지와 라벨 가져오기
            front_image, front_image_B, weather_id = (
                front_image.to(device),
                front_image_B.to(device),
                weather_id.to(device),
            )

            # Forward pass
            features_A = model(front_image)
            # features_B = model(front_image_B)
            # features = torch.cat([features_A.unsqueeze(1), features_B.unsqueeze(1)], dim=1)
            # 두 이미지에 대한 임베딩을 결합
            features = features_A
            
            # Contrastive 손실 계산
            loss = criterion(features, weather_id)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # 시각화를 위한 임베딩 및 라벨 저장
            embeddings.append(features_A.detach())
            labels.append(weather_id.detach())

        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_train_loss:.4f}")

        # Check for best train loss and save model
        if avg_train_loss < best_train_loss:
            best_train_loss = avg_train_loss
            torch.save(model.state_dict(), best_train_model_path)
            print(f"Best train model saved with loss: {best_train_loss:.4f}")

        embeddings = torch.cat(embeddings).detach().cpu().numpy()
        labels = torch.cat(labels).detach().cpu().numpy()

        # Validation and Visualization
        # Hpyershpere visualization 진행한다
        if (epoch + 1) % interval == 0:
            val_embeddings, val_labels, avg_val_loss = validate(model, val_loader, device, criterion)
            print(f"Epoch [{epoch + 1}/{epochs}], Validation Loss: {avg_val_loss:.4f}")

            # Check for best validation loss and save model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), best_val_model_path)
                print(f"Best validation model saved with loss: {best_val_loss:.4f}")

            t_sne_path = args.tsne_save_dir
            trval_hypersphere(epoch+1, embeddings, labels, val_embeddings, val_labels, t_sne_path)

            # 10의 배수면 TSNE 시각화해서 저장하는 것도 진행한다 
            if (epoch+1) % tsne_interval == 0:
                visualize_embeddings(val_embeddings, val_labels, epoch+1, t_sne_path)

def validate(model, val_loader, device, criterion):
    model.eval()
    val_embeddings, val_labels = [], []
    total_val_loss = 0

    with torch.no_grad():
        for front_image, front_image_B, weather_id in val_loader:
            front_image, front_image_B, weather_id = (
                front_image.to(device),
                front_image_B.to(device),
                weather_id.to(device),
            )

            # 모델의 Forward Pass
            features_A = model(front_image)
            # features_B = model(front_image_B)
            # features = torch.cat([features_A.unsqueeze(1), features_B.unsqueeze(1)], dim=1)
            features = features_A 

            # 손실 계산
            loss = criterion(features, weather_id)
            total_val_loss += loss.item()

            val_embeddings.append(features_A.detach())
            val_labels.append(weather_id.detach())

    # Concatenate all validation embeddings and labels
    val_embeddings = torch.cat(val_embeddings).cpu().numpy()
    val_labels = torch.cat(val_labels).cpu().numpy()

    avg_val_loss = total_val_loss / len(val_loader)
    return val_embeddings, val_labels, avg_val_loss

# 시드 설정 함수
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
device = torch.device(args.device)
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 

model = MultiScaleEncoder()
model = DataParallel(model)
model.to(device)

print('----- START POINT -------')
train(model, dataloader_train, dataloader_val, epochs=args.epochs, interval=5, tsne_interval=10)
