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
from modified_data import CARLA_ImageWeatherDataset  # 해당 모듈이 실제로 존재하는지 확인 필요
from config import GlobalConfig
from data import CARLA_Data
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from scipy.spatial import distance
from mpl_toolkits.mplot3d import Axes3D

# ArgumentParser
parser = argparse.ArgumentParser(description="Choose Encoder type for model")
parser.add_argument('--encoder', type=str, default='SupConEncoder', choices=['SupConEncoder', 'ClassificationEncoder'], help='Select the type of encoder: SupConEncoder or ClassificationEncoder')
parser.add_argument('--num_classes', type=int, default=4, help='Number of classes for classification')
parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=512, choices=[512, 256], help='Batch size for training')
parser.add_argument('--device', type=str, default='cuda:3', choices=['cuda', 'cpu'], help='Device to run the model on (cuda or cpu)')
parser.add_argument('--tsne_save_dir', type=str, default='/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/tsne_results/unit_sphere', help='Directory to save t-SNE plots')
parser.add_argument('--dict_save_dir', type=str, default='/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/supcon_classifi_comparison_params', help='Directory to save trained models')
parser.add_argument('--model_name', type=str, default='resnet34_supcon_embedding128', help='Directory to save trained models')
args = parser.parse_args()

# WandB config
wandb.init(
    project="Robust_drivings_in_adversary_weather_conditions",  # WandB에서 생성할 프로젝트 이름
    name="resnet34_embedding128_128_interactive_unit_sphere_circular",          # 실험의 이름 "no_experiment"
    config={
        "batch_size": args.batch_size,
        "learning_rate": 0.0001,
        "epochs": args.epochs,
        "encoder": args.encoder,
        "num_classes": args.num_classes,
        "model_name": args.model_name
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

# Transform for Resnet input
transform_train = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),  # 랜덤 ColorJitter
    transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0)),  # 랜덤 블러 (약한 블러~강한 블러)
    transforms.ToTensor(),  # 텐서로 변환
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet과 동일한 정규화
])

# Validation transform with proper order - nothing changed just for normalization from ImageNet
# transform_val = transforms.Compose([
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize는 ToTensor 뒤에 적용
# ])

# Get ImageWeatherDataset from train_set and val_set
train_set_custom = CARLA_ImageWeatherDataset(train_set, transform=transform_train)
val_set_custom = CARLA_ImageWeatherDataset(val_set, transform=None)

# image1, image2, label = train_set_custom[0]
# # code checkpoint
# print(f'checking image shape :{image1.shape}') # 3, 256, 256 (C H W) -> if not using scale_and crop then 300 400 3 (H W C)

# --------------------- Basic Setting competed -----------------------------
# DataLoader 구성
dataloader_train = DataLoader(train_set_custom, batch_size=args.batch_size, shuffle=True, num_workers=8)
dataloader_val = DataLoader(val_set_custom, batch_size=args.batch_size, shuffle=False, num_workers=8)

# data_iter_train = iter(dataloader_train)
# data_iter_val = iter(dataloader_val)

# # 첫 번째 배치 가져오기
# first_train_batch = next(data_iter_train)
# first_val_batch = next(data_iter_val)

# # 트레이닝 데이터에서 이미지와 레이블 추출
# train_imageA, train_imageB, train_label = first_train_batch
# val_imageA, val_imageB, val_label = first_val_batch

# # 트레이닝 배치 타입과 크기 출력
# print(f"Train Image A type: {type(train_imageA)}, dtype: {train_imageA.dtype}, shape: {train_imageA.shape}")
# print(f"Train Image B type: {type(train_imageB)}, dtype: {train_imageB.dtype}, shape: {train_imageB.shape}")
# print(f"Train Label type: {type(train_label)}, dtype: {train_label.dtype}, shape: {train_label.shape}")

# # 검증 배치 타입과 크기 출력
# print(f"Validation Image A type: {type(val_imageA)}, dtype: {val_imageA.dtype}, shape: {val_imageA.shape}")
# print(f"Validation Image B type: {type(val_imageB)}, dtype: {val_imageB.dtype}, shape: {val_imageB.shape}")
# print(f"Validation Label type: {type(val_label)}, dtype: {val_label.dtype}, shape: {val_label.shape}")

# print(f"--------data type valid!!!!------------")

# 시드 설정 함수
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 모델 초기화 및 학습
device = torch.device(args.device if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
set_seed(42)
# ---------------------------------------------------------------------------

# tsne additional metric
# Calculate alignment and uniformity
def calculate_alignment_and_uniformity(deep_features, actual_labels, num_classes):
    """
    Calculate alignment and uniformity metrics.
    
    Args:
        deep_features: numpy array of embeddings, shape [num_samples, feature_dim]
        actual_labels: numpy array of labels, shape [num_samples]
        num_classes: total number of classes in the dataset
    
    Returns:
        align_per_class: alignment metric per class
        uniformity: overall uniformity metric
    """
    # Alignment: Calculate intra-class distances
    class_centroid = np.zeros((num_classes, deep_features.shape[-1]))  # Class centroids
    align_per_class = []  # Alignment per class

    print('analyzing align_per_class....')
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
    
    print('analyzing uniformity....')
    for one_label in range(num_classes):
        for other_label in range(one_label + 1, num_classes):
            center_pdist = pdist(class_centroid[one_label], class_centroid[other_label])
            center_pdist_list.append(center_pdist.item())
    
    center_pdist_list = np.array(center_pdist_list)
    uniformity = np.mean(center_pdist_list)  # Mean inter-class centroid distance
    
    return align_per_class, uniformity

class SupConEncoder(nn.Module):
    def __init__(self, backbone='resnet34', feature_dim=128):
        super(SupConEncoder, self).__init__()
        # ResNet34의 backbone을 불러오되, pretrained 모델 사용
        self.encoder = models.__dict__[backbone](pretrained=True)
        
        # ResNet34의 fully connected 레이어 전까지 포함 (AdaptiveAvgPool2d 포함)
        num_ftrs = self.encoder.fc.in_features  # ResNet34의 마지막 FC 레이어 input 크기 (512)
        
        # self.encoder는 ResNet34 모델의 마지막 FC 레이어를 제외한 모든 레이어
        self.encoder = nn.Sequential(*list(self.encoder.children())[:-1])  # AdaptiveAvgPool2d까지 포함
        
        # Fully Connected 레이어 추가
        self.fc = nn.Sequential(
            nn.Linear(num_ftrs, 256),  # 512 -> 256
            nn.LeakyReLU(),
            nn.Dropout(p=0.5),  # Dropout 추가
            nn.Linear(256, feature_dim)  # 최종 임베딩을 feature_dim으로 변환 (default: 128)
        )
        
        # Contrastive learning을 위한 normalization
        self.head = nn.Linear(feature_dim, args.num_classes)  # 분류를 위한 head

    def forward(self, x):
        # ResNet34을 통해 512x8x8 텐서 추출
        features = self.encoder(x)  # [batch_size, 512, 8, 8]
        
        # Flatten: 512 * 8 * 8 -> [batch_size, 512*8*8]
        features = features.view(features.size(0), -1)  # Flatten
        
        # Fully connected layers 적용
        features = self.fc(features)
        
        # Normalize for contrastive learning
        features = F.normalize(features, dim=-1)
        return features

    def classify(self, x):
        # 분류를 위한 head
        features = self.forward(x)
        output = self.head(features)
        return output

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        Args:
            features: [batch_size, n_views, embedding_dim]
            labels: [batch_size]
        """
        device = features.device
        batch_size = features.shape[0]
        n_views = features.shape[1]
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        # 임베딩을 [batch_size * n_views, embedding_dim] 형태로 변환
        features = features.view(batch_size * n_views, -1)
        features = F.normalize(features, p=2, dim=1)

        # 코사인 유사도 계산
        similarity_matrix = torch.matmul(features, features.T) / self.temperature

        # 동일한 이미지의 다른 변환끼리는 제외
        logits_mask = torch.scatter(
            torch.ones_like(similarity_matrix),
            1,
            torch.arange(batch_size * n_views).view(-1, 1).to(device),
            0
        )
        mask = mask.repeat(n_views, n_views)
        mask = mask * logits_mask

        # 로그 확률 계산
        exp_sim = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_sim.sum(1, keepdim=True) + 1e-12)

        # 마스크된 로그 확률
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        # 손실 계산
        loss = -mean_log_prob_pos
        loss = loss.mean()

        return loss

class ClassificationEncoder(nn.Module):
    def __init__(self, backbone='resnet34', feature_dim=128, num_classes=10):
        super(ClassificationEncoder, self).__init__()
        # Backbone 설정 (ResNet34)
        self.encoder = models.__dict__[backbone](pretrained=True)
        num_ftrs = self.encoder.fc.in_features

        self.encoder.fc = nn.Sequential(
            nn.Linear(num_ftrs, 256), # 512 -> 256
            nn.LeakyReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, feature_dim)
        )

        # Head 추가 (분류용)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        features = self.encoder(x)
        features = F.normalize(features, dim=-1)
        return features

    def classify(self, x):
        features = self.forward(x)
        output = self.head(features)
        return output

# t-SNE를 수행하고 결과를 저장하는 함수 정의
# def generate_tsne_plot(deep_features, labels, epoch, save_dir, dataset_name='train', xlim=(-100, 100), ylim=(-100, 100)):
#     # deep_features가 4차원이면 2차원으로 변환 (batch_size * n_views, embedding_dim)
#     if len(deep_features.shape) > 2:
#         deep_features = deep_features.reshape(-1, deep_features.shape[-1])

#     # t-SNE 차원 축소
#     tsne = TSNE(n_components=2, perplexity=30, n_iter=300)
#     tsne_result = tsne.fit_transform(deep_features)

#     # 시각화를 위해 결과 플로팅
#     plt.figure(figsize=(8, 6))
#     sns.scatterplot(x=tsne_result[:, 0], y=tsne_result[:, 1], hue=labels, palette="deep", legend="full", s=60)
#     plt.title(f't-SNE Plot (Epoch {epoch+1}, {dataset_name})')
#     plt.legend(loc='best')

#     # x축과 y축 범위 고정
#     plt.xlim(xlim)
#     plt.ylim(ylim)

#     # t-SNE 결과 저장
#     plt.savefig(os.path.join(save_dir, f"tsne_epoch_{epoch+1}_{dataset_name}.png"))
#     plt.close()

# Modified function for GPU acceleration using CuPy and interactive Plotly visualization
def plot_unit_sphere_interactive(embeddings, labels, epoch, save_dir, phase='train'):
    """
    Plot 3D embeddings on a unit sphere using Plotly for interactive visualization.
    Args:
        embeddings: Tensor of shape [num_samples, embedding_dim]
        labels: Corresponding labels for the embeddings
        epoch: Current epoch number
        save_dir: Directory to save the plot
        phase: 'train' or 'val' indicating training or validation phase
    """
    # Move embeddings and labels to GPU if available for faster processing
    embeddings = embeddings.to(device) if torch.cuda.is_available() else embeddings
    labels = labels.to(device) if torch.cuda.is_available() else labels

    # Reduce dimensionality to 3D for visualization (128D to 3D reduction)
    tsne = TSNE(n_components=3, perplexity=30, n_iter=300)
    embeddings_3d = tsne.fit_transform(embeddings.cpu().detach().numpy())

    # Normalize the embeddings to fit on the surface of a unit sphere
    norm = np.linalg.norm(embeddings_3d, axis=1, keepdims=True)
    embeddings_sphere = embeddings_3d / norm  # Project onto unit sphere

    # Create a 3D interactive plot using Plotly
    fig = go.Figure()
    colors = labels.cpu().detach().numpy()  # Convert labels to numpy for use in Plotly

    # Add the 3D scatter plot trace
    fig.add_trace(
        go.Scatter3d(
            x=embeddings_sphere[:, 0],
            y=embeddings_sphere[:, 1],
            z=embeddings_sphere[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                color=colors,  # Set color based on label values
                colorscale='Viridis',  # Color scale used for different labels
                opacity=0.8  # Set marker opacity
            )
        )
    )

    # Set layout for the 3D plot
    fig.update_layout(
        title=f'3D Embeddings on Unit Sphere - {phase} (Epoch {epoch+1})',  # Title with phase and epoch info
        scene=dict(
            xaxis_title='X Axis',  # Label for X axis
            yaxis_title='Y Axis',  # Label for Y axis
            zaxis_title='Z Axis'   # Label for Z axis
        ),
        margin=dict(l=0, r=0, b=0, t=50)  # Set margin for the plot
    )

    # Save the plot as an HTML file for interactive viewing later
    plot_path = os.path.join(save_dir, f'unit_sphere_epoch_{epoch+1}_{phase}.html')
    fig.write_html(plot_path)
    print(f'{phase} unit sphere plot saved at: {plot_path}')
    # Uncomment the following line to render the plot directly in Jupyter Notebook
    # fig.show()


# 모델을 선택하는 코드
if args.encoder == 'SupConEncoder':
    print(f"Using SupConEncoder with {args.model_name}")
    model = SupConEncoder(backbone='resnet34', feature_dim=128).to(device)
    criterion = SupConLoss(temperature=0.07).to(device)
else:
    print(f"Using ClassificationEncoder with {args.model_name}")
    model = ClassificationEncoder(backbone='resnet34', num_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss().to(device)

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=wandb.config.learning_rate)

# For TorchSummary ------------------------------------------ initiating
# codecheckpoint
# data_iter = iter(dataloader_train)
# first_batch, _, _ = next(data_iter)

# # # first_batch는 이미 텐서로 변환된 상태이므로, 바로 permute() 적용
# bz, channel, h, w = first_batch.shape
# print(f'input_size (C, H, W): {channel, h, w}') # in custom_dataset 3 224 224 / in transfuser 3 256 256
# input_size = (channel, h, w)
# # Torch summary
# first_batch = first_batch.to(args.device)
# # torchsummary 호출
# torchsummary.summary(model, input_size, device=str(args.device))

wandb.watch(model, log="all")

# Pretraining 완료 후 모델 저장
dict_save_dir = args.dict_save_dir
tsne_save_dir = args.tsne_save_dir
# 경로가 존재하지 않으면 폴더 생성
if not os.path.exists(dict_save_dir):
    os.makedirs(dict_save_dir)
if not os.path.exists(tsne_save_dir):
    os.makedirs(tsne_save_dir)

# ------------------------------------------------------------

def calculate_accuracy(output, labels):
    """
    Calculate accuracy based on the model output and labels.
    Args:
        output: The output from the model's head after classification.
        labels: Ground truth labels.
    Returns:
        accuracy: Percentage of correctly classified samples.
    """
    _, predicted = torch.max(output, 1)
    correct = (predicted == labels).sum().item()
    total = labels.size(0)
    accuracy = 100 * correct / total
    return accuracy


# Train 함수 정의
def train(model, dataloader_train, criterion, optimizer, device, epoch, tsne_save_dir):
    model.train()  # 모델을 학습 모드로 설정 (dropout, batchnorm 활성화)
    running_loss = 0.0
    total_correct = 0
    total_samples = 0

    deep_features = []
    actual_labels = []

    for imageA, imageB, labels in tqdm(dataloader_train, total=len(dataloader_train)):
        imageA = imageA.to(device, dtype=torch.float32)
        imageB = imageB.to(device, dtype=torch.float32)
        labels = labels.to(device)
        
        featuresA = model(imageA) # features - 128 embedding(final layer's output) / output (Model's final output)
        featuresB = model(imageB) # features - 128 embedding(final layer's output) / output (Model's final output)
        total_features = torch.cat([featuresA.unsqueeze(1), featuresB.unsqueeze(1)], dim=1)

        # SupConEncoder에서는 contrastive learning 손실 적용
        if isinstance(model, SupConEncoder):
            loss = criterion(total_features, labels)
        else:
            # ClassificationEncoder에서는 CrossEntropyLoss 적용
            output = model.classify(imageA)
            loss = criterion(output, labels)
            accuracy = calculate_accuracy(output, labels)
            total_correct += (accuracy / 100) * labels.size(0)
            total_samples += labels.size(0)

        # NaN 체크
        if torch.isnan(loss):
            print("NaN detected in loss during training")
            # WandB에 NaN 발생 알림 기록
            wandb.alert(
                title="NaN detected",
                text="NaN detected in loss during training at epoch {}".format(epoch + 1),
            )
            # NaN 발생 시 현재 모델 저장 (디버깅용)
            torch.save(model.state_dict(), os.path.join(dict_save_dir, f'NaN_epoch_{epoch+1}.pth'))
            raise ValueError("NaN detected in loss during training")
        
        # 역전파 및 최적화
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        
        # SupConEncoder의 경우 accuracy는 분류 결과로 계산
        if isinstance(model, SupConEncoder):
            output = model.classify(imageA)
            accuracy = calculate_accuracy(output, labels)
            total_correct += (accuracy / 100) * labels.size(0)
            total_samples += labels.size(0)

        # 임베딩과 레이블 저장
        deep_features.append(featuresA)
        actual_labels.append(labels)

    avg_train_loss = running_loss / len(dataloader_train)
    avg_train_accuracy = 100 * total_correct / total_samples
    deep_features = torch.cat(deep_features, dim=0)
    actual_labels = torch.cat(actual_labels, dim=0)
    # align_per_class, uniformity = calculate_alignment_and_uniformity(deep_features, actual_labels, args.num_classes)

    # Unit Sphere 결과 시각화 및 저장
    plot_unit_sphere_interactive(deep_features, actual_labels, epoch, tsne_save_dir, phase='train')
    return avg_train_loss, avg_train_accuracy

# Validation 함수 정의
def validate(model, dataloader_val, device, epoch, tsne_save_dir):
    model.eval()  # 모델을 평가 모드로 설정
    total_correct = 0
    total_samples = 0

    deep_features_val = []
    actual_labels_val = []
    
    # 검증 데이터셋의 임베딩 추출
    with torch.no_grad():
        for imageA, imageB, labels in tqdm(dataloader_val, total=len(dataloader_val)):
            imageA = imageA.to(device, dtype=torch.float32) # src image
            labels = labels.to(device)

            # SupConEncoder와 ClassificationEncoder에서 동일하게 임베딩 사용
            featuresA = model(imageA)
            deep_features_val.append(featuresA)
            actual_labels_val.append(labels)

            # SupConEncoder에서는 head를 통과한 output을 통해 accuracy 계산
            output = model.classify(imageA)
            accuracy = calculate_accuracy(output, labels)
            total_correct += (accuracy / 100) * labels.size(0)
            total_samples += labels.size(0)
    
    avg_val_accuracy = 100 * total_correct / total_samples
    deep_features_val = torch.cat(deep_features_val, dim=0)
    actual_labels_val = torch.cat(actual_labels_val, dim=0)
    
    # Unit Sphere 결과 시각화 및 저장
    plot_unit_sphere_interactive(deep_features_val, actual_labels_val, epoch, tsne_save_dir, phase='val')

    # Alignment와 Uniformity 계산
    # val_align_per_class, val_uniformity = calculate_alignment_and_uniformity(deep_features_val, actual_labels_val, args.num_classes)

    return avg_val_accuracy

# 초기 변수 설정
best_val_alignment = float('inf')  # Alignment는 낮을수록 좋으므로 초기값을 무한대
best_val_uniformity = 0  # Uniformity는 높을수록 좋으므로 초기값을 0
best_model_path = os.path.join(dict_save_dir, f'best_model_{args.encoder}_{args.model_name}.pth')

# Engine()
for epoch in range(args.epochs):
    # Training 단계
    avg_train_loss, avg_train_accuracy = train(model, dataloader_train, criterion, optimizer, device, epoch, tsne_save_dir)
    print(f'Epoch [{epoch+1}/{args.epochs}], Training Loss: {avg_train_loss}, Training Accuracy: {avg_train_accuracy}%')
    # print(f'Training Alignment: {train_align_per_class}, Training Uniformity: {train_uniformity}')

    # Validation 단계
    avg_val_accuracy= validate(model, dataloader_val, device, epoch, tsne_save_dir)
    print(f'Epoch [{epoch+1}/{args.epochs}], Validation Accuracy: {avg_val_accuracy}%')
    # print(f'Validation Alignment: {val_align_per_class}, Validation Uniformity: {val_uniformity}')

    # WandB로 학습 및 검증 결과 로깅
    wandb.log({
        "epoch": epoch + 1,
        "train_loss": avg_train_loss,
        "train_accuracy": avg_train_accuracy,
        "val_accuracy": avg_val_accuracy,
    })
    
    # Validation 단계에서 Alignment와 Uniformity 기준으로 모델 저장
    # if np.mean(val_align_per_class) < best_val_alignment and val_uniformity > best_val_uniformity:
    #     print(f"Epoch [{epoch+1}] has the best alignment and uniformity. Saving model.")
    #     best_val_alignment = np.mean(val_align_per_class)
    #     best_val_uniformity = val_uniformity
    #     torch.save(model.state_dict(), best_model_path)

    # # 3 에폭마다 t-SNE 결과 저장 (원하는 에폭마다 저장)
    # if (epoch + 1) % 1 == 0:
    #     # Train 데이터에서의 deep features와 labels로 t-SNE 결과 생성
    #     print('Making tsne - train')
    #     deep_features_train = np.concatenate([f.cpu().detach().numpy() for f, _, _ in dataloader_train], axis=0)
    #     labels_train = np.concatenate([l.cpu().numpy() for _, _, l in dataloader_train], axis=0)
    #     generate_tsne_plot(deep_features_train, labels_train, epoch, tsne_save_dir, dataset_name='train', xlim=(-100, 100), ylim=(-100, 100))

    #     # Valid 데이터에서의 deep features와 labels로 t-SNE 결과 생성
    #     print('Making tsne - validation')
    #     deep_features_val = np.concatenate([f.cpu().detach().numpy() for f, _, _ in dataloader_val], axis=0)
    #     labels_val = np.concatenate([l.cpu().numpy() for _, _, l in dataloader_val], axis=0)
    #     generate_tsne_plot(deep_features_val, labels_val, epoch, tsne_save_dir, dataset_name='val', xlim=(-100, 100), ylim=(-100, 100))

# 모델 저장
save_path = os.path.join(dict_save_dir, f'{args.encoder}_{args.model_name}_pretrained.pth')
torch.save(model.state_dict(), save_path)