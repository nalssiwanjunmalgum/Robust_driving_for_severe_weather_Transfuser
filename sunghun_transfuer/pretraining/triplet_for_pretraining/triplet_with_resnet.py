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
from triplet_dataset import CarlaTripletDataset
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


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

# Data shape 확인 (Debugging 하면 삭제하기)
# data_iter_train = iter(dataloader_train)
# data_iter_val = iter(dataloader_val)

# # 첫 번째 배치 가져오기
# first_train_batch = next(data_iter_train)
# first_val_batch = next(data_iter_val)

# # 트레이닝 데이터에서 이미지와 레이블 추출
# train_imageA, train_imageB, train_label = first_train_batch
# val_imageA, val_imageB, val_label = first_val_batch

# 트레이닝 배치 타입과 크기 출력
# print(f"Train Image A type: {type(train_imageA)}, dtype: {train_imageA.dtype}, shape: {train_imageA.shape}") # 256 3 256 256
# print(f"Train Image B type: {type(train_imageB)}, dtype: {train_imageB.dtype}, shape: {train_imageB.shape}")
# print(f"Train Label type: {type(train_label)}, dtype: {train_label.dtype}, shape: {train_label.shape}") # 256

# 검증 배치 타입과 크기 출력
# print(f"Validation Image A type: {type(val_imageA)}, dtype: {val_imageA.dtype}, shape: {val_imageA.shape}") # 256 3 256 256
# print(f"Validation Image B type: {type(val_imageB)}, dtype: {val_imageB.dtype}, shape: {val_imageB.shape}")
# print(f"Validation Label type: {type(val_label)}, dtype: {val_label.dtype}, shape: {val_label.shape}") # 256 

# ArgumentParser
parser = argparse.ArgumentParser(description="Choose Encoder type for model")
parser.add_argument('--encoder', type=str, default='TripletNetwork', choices=['SupConEncoder', 'ClassificationEncoder', 'TripletNetwork'], help='Select the type of encoder: SupConEncoder or ClassificationEncoder')
parser.add_argument('--num_classes', type=int, default=4, help='Number of classes for classification')
parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=256, choices=[512, 256, 128], help='Batch size for training')
parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='Device to run the model on (cuda or cpu)')
parser.add_argument('--tsne_save_dir', type=str, default='/data/sunghun/E2E_weather/sunghun_transfuser/tsne_plot', help='Directory to save t-SNE plots')
parser.add_argument('--dict_save_dir', type=str, default='/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/supcon_classifi_comparison_params', help='Directory to save trained models')
parser.add_argument('--model_name', type=str, default='visualization_triplet_loss', help='Directory to save trained models')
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

# 데이터셋 캐싱 및 로드
train_cache_file = "/data/sunghun/E2E_weather/sunghun_transfuser/data_cache/cached_train_set.pkl"
val_cache_file = "/data/sunghun/E2E_weather/sunghun_transfuser/data_cache/cached_val_set.pkl"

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
train_set_custom = CarlaTripletDataset(train_set, transform=None)
val_set_custom = CarlaTripletDataset(val_set, transform=None)

# Data 준비 
dataloader_train = DataLoader(train_set_custom, batch_size=args.batch_size, shuffle=True, num_workers=4)
dataloader_val = DataLoader(val_set_custom, batch_size=args.batch_size, shuffle=False, num_workers=4)

def visualize_embeddings(embeddings, labels, title, save_path):
    """
    임베딩을 원형으로 시각화하고 저장하는 함수.
    
    Args:
        embeddings (torch.Tensor): 임베딩 벡터 (N x D) -> bz 512
        labels (torch.Tensor): 각 임베딩의 레이블 (N,). -> bz, 
        title (str): 시각화 제목.
        save_path (str): 저장 경로.
    """
    # t-SNE로 2D 공간으로 투영
    tsne = TSNE(n_components=2, random_state=0)
    reduced_embeddings = tsne.fit_transform(embeddings.cpu().numpy())
    
    # 색상 팔레트 설정
    unique_labels = np.unique(labels.cpu().numpy())
    palette = sns.color_palette("hsv", len(unique_labels))
    
    # 플롯 생성
    plt.figure(figsize=(6, 6))
    for i, label in enumerate(unique_labels):
        idxs = labels.cpu().numpy() == label
        plt.scatter(reduced_embeddings[idxs, 0], reduced_embeddings[idxs, 1], 
                    s=10, color=palette[i], alpha=0.5, label=f'Class {label}')
    
    # 중앙에 제목 텍스트 추가
    plt.title(title, fontsize=15)
    
    # 원형 형태 유지 및 장식
    plt.legend(loc="upper right", fontsize=8)
    plt.axis('equal')
    plt.axis('off')  # 축 제거
    
    # 이미지 저장
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1, dpi=300)
    plt.close()

# trval_hypersphere 함수 추가 (Unit shpere상에 표현하는 것을 말함)
def trval_hypersphere(output, actual, val_output, val_actual, t_SNE_path):
    tsne = PCA(n_components=2)
    output = output / np.linalg.norm(output, axis=1, keepdims=True)
    val_output = val_output / np.linalg.norm(val_output, axis=1, keepdims=True)

    total_output = np.concatenate((output, val_output), axis=0)

    train_idx = output.shape[0]
    cluster = np.array(tsne.fit_transform(total_output))
    
    train_cluster = cluster[:train_idx]
    val_cluster = cluster[train_idx:]
    theta = np.arctan2(train_cluster[:, 1], train_cluster[:, 0])
    val_theta = np.arctan2(val_cluster[:, 1], val_cluster[:, 0])
    
    fig = plt.figure(figsize=(10, 10))
    classes = ['Sunny', 'Night', 'HardRain', 'HardFoggy']  # Example class names, customize as needed
    
    ax1 = fig.add_subplot(121, aspect='equal')    
    ax1.set_xlim(-1.05, 1.05)
    ax1.set_ylim(-1.05, 1.05)
    ax1.axes.xaxis.set_visible(False)
    ax1.axes.yaxis.set_visible(False)
        
    ax2 = fig.add_subplot(122, aspect='equal')    
    ax2.set_xlim(-1.05, 1.05)
    ax2.set_ylim(-1.05, 1.05)
    ax2.axes.xaxis.set_visible(False)
    ax2.axes.yaxis.set_visible(False)

    # Train 데이터 시각화
    for i, label in enumerate(classes):
        idx = np.where(actual == i)
        color = sns.color_palette("hsv", len(classes))[i]
        ax1.scatter(np.cos(theta[idx]), np.sin(theta[idx]), marker='.', label=label, s=20, color=color, alpha=0.1)

    # Validation 데이터 시각화
    for i, label in enumerate(classes):
        idx = np.where(val_actual == i)
        color = sns.color_palette("hsv", len(classes))[i]
        ax2.scatter(np.cos(val_theta[idx]), np.sin(val_theta[idx]), marker='.', label=label, s=20, color=color, alpha=0.1)

    plt.savefig(t_SNE_path, format='png', dpi=150)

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

# Triplet Network with EmbeddingNet
class EmbeddingNet(nn.Module):
    def __init__(self):
        super(EmbeddingNet, self).__init__()
        # Pretrained ResNet-34 모델 불러오기
        self.base_model = models.resnet34(pretrained=True)
        # 512 1 1 
        self.feature_extractor = nn.Sequential(*list(self.base_model.children())[:-1])

    def forward(self, x):
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1) # bz 512 로 변환한다
        return x

class TripletNet(nn.Module):
    def __init__(self, embedding_net):
        super(TripletNet, self).__init__()
        self.embedding_net = embedding_net

    def forward(self, anchor, positive, negative):
        anchor_emb = self.embedding_net(anchor)
        positive_emb = self.embedding_net(positive)
        negative_emb = self.embedding_net(negative)
        return anchor_emb, positive_emb, negative_emb

class TripletTrainer:
    def __init__(self, embedding_net, epchs, margin=1.0, lr=0.0001, device=args.device):
        self.device = torch.device(device)

        # Model, Loss, Optimizer 설정
        self.model = TripletNet(embedding_net).to(self.device)
        self.model = nn.DataParallel(self.model)  # 모델 병렬화 추가
        self.criterion = TripletLoss(margin=margin).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.epochs = epchs

    def train(self, train_dataloader, val_dataloader, validate_interval=1):
        self.model.train()
        
        for epoch in range(self.epochs):
            total_loss = 0.0
            train_embeddings, train_labels = [], []

            for anchor, positive, negative, anchor_weather_id in tqdm(train_dataloader, desc=f"Epoch [{epoch+1}/{self.epochs}]"):
                anchor, positive, negative = anchor.to(self.device), positive.to(self.device), negative.to(self.device)
                label = anchor_weather_id.to(self.device)
                
                # Forward pass
                anchor_emb, positive_emb, negative_emb = self.model(anchor, positive, negative) # bz 512
                
                # Compute loss
                loss = self.criterion(anchor_emb, positive_emb, negative_emb)
                total_loss += loss.item()

                # Backpropagation
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # Collection
                train_embeddings.append(anchor_emb)
                train_labels.append(label)
            
            avg_loss = total_loss / len(train_dataloader)
            print(f'[Train] Epoch [{epoch + 1}/{self.epochs}], Training Loss: {avg_loss:.4f}')

            # 검증 시 train, test 임베딩에 대해서 시각화 결과를 추출한다
            if (epoch + 1) % validate_interval == 0:
                # 메모리 상에 문제가 없는지를 확인해보고
                val_embeddings, val_labels, avg_val_loss, val_alignment_score, val_uniformity_score = self.validate(val_dataloader)
                print(f'[Validation] Epoch [{epoch + 1}/{self.epochs}]: {avg_val_loss:.4f} | {val_alignment_score:.4f} | {val_uniformity_score:.4f}')
                
                # visualization -> train, validation 각각 시각화한 결과를 이미지로 저장하기
                # train_embeddings_concat = torch.cat(train_embeddings).to(self.device)
                # train_labels_concat = torch.cat(train_labels).to(self.device)
                # train_save_path = os.path.join(args.tsne_save_dir, f"train_tsne_epoch_{epoch+1}.png")
                # visualize_embeddings(train_embeddings_concat, train_labels_concat, f"Train Epoch {epoch + 1}", train_save_path)

                # # Validation 임베딩 시각화
                # val_save_path = os.path.join(args.tsne_save_dir, f"val_tsne_epoch_{epoch+1}.png")
                # visualize_embeddings(val_embeddings, val_labels, f"Validation Epoch {epoch + 1}", val_save_path)

                # hypersphere
                train_embeddings_concat = torch.cat(train_embeddings).to(self.device)
                train_labels_concat = torch.cat(train_labels).to(self.device)
                
                # Hypersphere 시각화 파일 경로 설정
                hyper_path = os.path.join(args.tsne_save_dir, f"hypersphere_epoch_{epoch+1}.png")
                
                # trval_hypersphere 함수 호출
                # Check Memory!
                trval_hypersphere(train_embeddings_concat.detach().cpu().numpy(), train_labels_concat.detach().cpu().numpy(),
                                  val_embeddings.detach().cpu().numpy(), val_labels.detach().cpu().numpy(), hyper_path)
        
        train_embeddings = torch.cat(train_embeddings).to(self.device)
        train_labels = torch.cat(train_labels).to(self.device)

        alignment_score = compute_alignment(train_embeddings, train_labels, temperature=2.0, sample_ratio=0.2)
        uniformity_score = compute_uniformity(train_embeddings, temperature=2.0, sample_ratio=0.2)
        print(f'[Train] Epoch [{epoch + 1}/{self.epochs}], Train alignment: {alignment_score:.4f} | Train uniformity: {uniformity_score:.4f}')

    def validate(self, dataloader):
        self.model.eval()
        val_embeddings, val_labels = [], []
        total_loss = 0.0

        with torch.no_grad():
            for anchor, positive, negative, anchor_weather_id in tqdm(dataloader, desc="Validation"):
                anchor, positive, negative = anchor.to(self.device), positive.to(self.device), negative.to(self.device)
                label = anchor_weather_id.to(self.device)
                
                # Forward pass
                anchor_emb, positive_emb, negative_emb = self.model(anchor, positive, negative)
                
                # Compute loss
                loss = self.criterion(anchor_emb, positive_emb, negative_emb)
                total_loss += loss.item()

                # Collection
                val_embeddings.append(anchor_emb)
                val_labels.append(label)

        avg_val_loss = total_loss / len(dataloader)
        
        val_embeddings = torch.cat(val_embeddings).to(self.device)
        val_labels = torch.cat(val_labels).to(self.device)

        val_alignment_score = compute_alignment(val_embeddings, val_labels, temperature=2.0, sample_ratio=0.2)
        val_uniformity_score = compute_uniformity(val_embeddings, temperature=2.0, sample_ratio=0.2)
        return val_embeddings, val_labels, avg_val_loss, val_alignment_score, val_uniformity_score

device = torch.device(args.device)
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2" 

# embedding_net = EmbeddingNet().to(device)
# embedding_net = nn.DataParallel(embedding_net)
# embedding_net = embedding_net.to(device)

# trainer = TripletTrainer(embedding_net, args.epochs, device=device)

embedding_net = EmbeddingNet().to(device)
trainer = TripletTrainer(embedding_net, args.epochs, device=device)

print('----- START POINT -------')
trainer.train(dataloader_train, dataloader_val)