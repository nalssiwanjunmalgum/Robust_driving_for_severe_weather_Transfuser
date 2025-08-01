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
from torchvision import transforms
from modified_data import CARLA_ImageWeatherDataset  # 해당 모듈이 실제로 존재하는지 확인 필요
from config import GlobalConfig
from data import CARLA_Data
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier

# ArgumentParser
parser = argparse.ArgumentParser(description="Choose Encoder type for model")
parser.add_argument('--encoder', type=str, default='SupConEncoder', choices=['SupConEncoder', 'ClassificationEncoder'], help='Select the type of encoder: SupConEncoder or ClassificationEncoder')
parser.add_argument('--num_classes', type=int, default=4, help='Number of classes for classification (only for ClassificationEncoder)')
parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=256, help='Batch size for training')
parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='Device to run the model on (cuda or cpu)')
parser.add_argument('--tsne_save_dir', type=str, default='/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/tsne_results/tsne_subcon', help='Directory to save t-SNE plots')
parser.add_argument('--dict_save_dir', type=str, default='/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/supcon_pretrained_params', help='Directory to save trained models')
args = parser.parse_args()

# WandB config
wandb.init(
    project="Robust_drivings_in_adversary_weather_conditions",  # WandB에서 생성할 프로젝트 이름
    name="supcon_normalized_and_alert_512_128",          # 실험의 이름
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

# Transform for Resnet input
transform_train = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256), antialias=True),  
    transforms.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0), antialias=True),  # 임의 크기로 자르기
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),  # ToTensor 먼저 적용
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize는 ToTensor 뒤에 적용
])

# Validation transform with proper order
transform_val = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256), antialias=True), 
    transforms.CenterCrop(224),  # 224x224로 중앙 자르기
    transforms.ToTensor(),  # ToTensor 먼저 적용
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize는 ToTensor 뒤에 적용
])

# Get ImageWeatherDataset from train_set
# train set -> 이미지만 텐서로 들어간 상태임 (300 400 3)
train_set_custom = CARLA_ImageWeatherDataset(train_set, transform=transform_train)
val_set_custom = CARLA_ImageWeatherDataset(val_set, transform=transform_val)

image1, image2, label = train_set_custom[0]
print(f'checking image shape :{image1.shape}') # 3, 224, 224 (C H W)

# --------------------- Basic Setting competed -----------------------------
# DataLoader 구성
dataloader_train = DataLoader(train_set_custom, batch_size=args.batch_size, shuffle=True, num_workers=4)
dataloader_val = DataLoader(val_set_custom, batch_size=args.batch_size, shuffle=False, num_workers=4)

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
print(f"Using device: {device}")
set_seed(42)
# ---------------------------------------------------------------------------

class SupConEncoder(nn.Module):
    def __init__(self, backbone='resnet50', feature_dim=64):
        super(SupConEncoder, self).__init__()
        # Backbone을 ResNet50으로 설정
        self.encoder = models.__dict__[backbone](pretrained=True)
        num_ftrs = self.encoder.fc.in_features  # ResNet50의 fc 입력 차원은 2048
        self.encoder.fc = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Linear(512, 128)
        )

    def forward(self, x):
        features = self.encoder(x)
        features = F.normalize(features, dim=-1)  # Normalize for contrastive learning
        return features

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
    def __init__(self, backbone='resnet50', num_classes=10):
        super(ClassificationEncoder, self).__init__()
        self.encoder = models.__dict__[backbone](pretrained=True)
        num_ftrs = self.encoder.fc.in_features
        self.encoder.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        outputs = self.encoder(x)
        return outputs

# t-SNE를 수행하고 결과를 저장하는 함수 정의
def generate_tsne_plot(model, dataloader, device, save_dir, epoch, max_samples = 1000):
    model.eval()
    embeddings = []
    labels = []
    # if limit
    # total_samples = 0 

    with torch.no_grad():
        for imageA, imageB, label in tqdm(dataloader, desc="Extracting embeddings for t-SNE"):
            imageA = imageA.to(device)
            embedding = model(imageA)
            embeddings.append(embedding.cpu())
            labels.append(label)

            # erase if using every samples
            # total_samples += imageA.size(0)
            # if total_samples >= max_samples:
            #     break
            

    '''if using every samples
    embeddings = np.concatenate(embeddings, axis=0)
    labels = np.concatenate(labels, axis=0)
    '''

    # 리스트를 텐서로 변환하고 필요한 수만큼 자릅니다.
    embeddings = torch.cat(embeddings, dim=0)
    labels = torch.cat(labels, dim=0)

    # 텐서를 넘파이 배열로 변환
    embeddings = embeddings.numpy()
    labels = labels.numpy()

    # t-SNE 적용
    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, n_iter=1000, metric='cosine', init='random', random_state=42)
    tsne_results = tsne.fit_transform(embeddings)

    # t-SNE 결과 시각화 및 저장
    plt.figure(figsize=(10, 10))
    num_classes = len(np.unique(labels))

    for i in range(num_classes):
        idx = labels == i
        plt.scatter(tsne_results[idx, 0], tsne_results[idx, 1], label=f'Class {i}', alpha=0.5)

    plt.legend()
    plt.title(f't-SNE visualization at epoch {epoch+1}')
    # 저장할 경로 설정
    save_path = os.path.join(save_dir, f'tsne_epoch_{epoch+1}.png')
    plt.savefig(save_path)
    plt.close()
    print(f"t-SNE plot saved at {save_path}")

# 모델을 선택하는 코드
if args.encoder == 'SupConEncoder':
    print("Using SupConEncoder with ResNet50")
    model = SupConEncoder(backbone='resnet50', feature_dim=128).to(device)
    criterion = SupConLoss(temperature=0.07).to(device)
else:
    print("Using ClassificationEncoder")
    model = ClassificationEncoder(backbone='resnet50', num_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss().to(device)

optimizer = optim.Adam(model.parameters(), lr=0.0003)

# For TorchSummary ------------------------------------------
data_iter = iter(dataloader_train)
first_batch, _, _ = next(data_iter)

# # first_batch는 이미 텐서로 변환된 상태이므로, 바로 permute() 적용
bz, channel, h, w = first_batch.shape
print(f'input_size (C, H, W): {channel, h, w}') # 300 224 224 
input_size = (channel, h, w)
# Torch summary
first_batch = first_batch.to(args.device)
# torchsummary 호출
torchsummary.summary(model, input_size, device=str(args.device))

wandb.watch(model, log="all")

# Pretraining 완료 후 모델 저장
save_dir = args.dict_save_dir
# 경로가 존재하지 않으면 폴더 생성
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# ------------------------------------------------------------

# Train 함수 정의
def train(model, dataloader_train, criterion, optimizer, device):
    model.train()  # 모델을 학습 모드로 설정 (dropout, batchnorm 활성화)
    running_loss = 0.0

    for imageA, imageB, labels in tqdm(dataloader_train):
        imageA = imageA.to(device)
        imageB = imageB.to(device)
        labels = labels.to(device)
        
        featuresA = model(imageA)
        featuresB = model(imageB)

        total_features = torch.cat([featuresA.unsqueeze(1), featuresB.unsqueeze(1)], dim=1)
        
        # 모델의 출력을 얻고 손실 계산
        loss = criterion(total_features, labels)  # 모델에 맞는 손실 함수 사용
        
        # NaN 체크
        if torch.isnan(loss):
            print("NaN detected in loss during training")
            # WandB에 NaN 발생 알림 기록
            wandb.alert(
                title="NaN detected",
                text="NaN detected in loss during training at epoch {}".format(epoch + 1),
            )
            # NaN 발생 시 현재 모델 저장 (디버깅용)
            torch.save(model.state_dict(), os.path.join(save_dir, f'NaN_epoch_{epoch+1}.pth'))
            raise ValueError("NaN detected in loss during training")
        
        # 역전파 및 최적화
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_train_loss = running_loss / len(dataloader_train)
    return avg_train_loss

# Validation 함수 정의
def validate(model, dataloader_val, dataloader_train_embeddings, device):
    model.eval()  # 모델을 평가 모드로 설정 (dropout, batchnorm 비활성화)

    # 학습 데이터의 임베딩과 레이블 추출
    train_embeddings = []
    train_labels = []

    with torch.no_grad():
        for imageA, imageB, labels in tqdm(dataloader_train_embeddings):
            imageA = imageA.to(device)
            embeddings = model(imageA)
            if torch.isnan(embeddings).any():
                print("NaN detected in embeddings during validating")
                raise ValueError("NaN detected in embeddings during validating")

            train_embeddings.append(embeddings.cpu())
            train_labels.append(labels)

    train_embeddings = torch.cat(train_embeddings)
    train_labels = torch.cat(train_labels)

    # KNN 분류기 학습
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(train_embeddings.numpy(), train_labels.numpy())

    # 검증 데이터에 대한 정확도 계산
    correct = 0
    total = 0

    with torch.no_grad():
        for imageA, imageB, labels in tqdm(dataloader_val):
            imageA = imageA.to(device)
            labels = labels.to(device)

            embeddings = model(imageA)
            outputs = knn.predict(embeddings.cpu().numpy())
            outputs = torch.tensor(outputs).to(device)

            correct += (outputs == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    return accuracy

# Main training

best_accuracy = 0.0

for epoch in range(args.epochs):
    # Training 단계
    avg_train_loss = train(model, dataloader_train, criterion, optimizer, device)
    print(f'Epoch [{epoch+1}/{args.epochs}], Training Loss: {avg_train_loss}')

    # Train 데이터셋의 임베딩을 추출하여 시각화 (새로 추가?)
    generate_tsne_plot(model, dataloader_train, device, tsne_save_dir, epoch, max_samples=1000)

    # Validation 단계
    accuracy = validate(model, dataloader_val, dataloader_train, device)
    print(f'Epoch [{epoch+1}/{args.epochs}], Validation Accuracy: {accuracy}%')

    # 최고 성능일 경우 모델 저장
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        save_path = os.path.join(save_dir, f'best_model.pth')
        torch.save(model.state_dict(), save_path)
        print(f"Best model saved at {save_path}")

    # WandB에 학습 및 검증 결과 로깅
    wandb.log({
        "epoch": epoch + 1,
        "train_loss": avg_train_loss,
        "val_accuracy": accuracy,
        "best_accuracy": best_accuracy
    })

    if (epoch + 1) % 1 == 0:
        tsne_save_dir = args.tsne_save_dir  # t-SNE 결과를 저장할 경로로 변경 필요
        if not os.path.exists(tsne_save_dir):
            os.makedirs(tsne_save_dir)
        generate_tsne_plot(model, dataloader_val, device, tsne_save_dir, epoch, max_samples=1000)

save_path = os.path.join(save_dir, f'{args.encoder}_resnet50_pretrained.pth')
torch.save(model.state_dict(), save_path)