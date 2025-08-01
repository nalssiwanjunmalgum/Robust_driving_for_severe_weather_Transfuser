import torch
import torch.nn.functional as F

def compute_alignment(embeddings, labels, temperature=2.0, sample_ratio=0.2):
    """
    Alignment: Measures the similarity between embeddings of positive pairs (same label).
    
    Args:
        embeddings (torch.Tensor): Embedding vectors (N x D), on GPU if available.
        labels (torch.Tensor): Labels corresponding to embeddings, on GPU if available.
        temperature (float): Scaling factor to control the impact of similarity.
    
    Returns:
        alignment (float): Mean alignment score for positive pairs.
    """
    num_samples = int(sample_ratio * embeddings.size(0))

    # Choose sampling index
    indices = torch.randperm(embeddings.size(0))[:num_samples]
    sampled_embeddings = embeddings[indices]
    sampled_labels = labels[indices]

    pairwise_distances = F.pairwise_distance(sampled_embeddings.unsqueeze(1), sampled_embeddings.unsqueeze(0))  # N x N distance matrix
    mask = sampled_labels.unsqueeze(1) == sampled_labels.unsqueeze(0)  # Mask to select positive pairs
    positive_distances = pairwise_distances[mask].pow(2)  # Squared Euclidean distance for positive pairs

    alignment = positive_distances.mean() / temperature
    return alignment.item()

def compute_uniformity(embeddings, temperature=2.0, sample_ratio=0.2):
    """
    Uniformity: Measures the uniform spread of embeddings across the space.
    
    Args:
        embeddings (torch.Tensor): Embedding vectors (N x D), on GPU if available.
        temperature (float): Scaling factor to adjust sensitivity of the distance.
    
    Returns:
        uniformity (float): Uniformity score across all pairs.
    """
    # 샘플링할 개수 계산
    num_samples = int(sample_ratio * embeddings.size(0))
    
    # 샘플링 인덱스 선택
    indices = torch.randperm(embeddings.size(0))[:num_samples]
    sampled_embeddings = embeddings[indices]

    # 분표 균일도
    pairwise_distances = F.pairwise_distance(sampled_embeddings.unsqueeze(1), sampled_embeddings.unsqueeze(0))  # N x N distance matrix
    exponent = -2 * temperature * pairwise_distances

    uniformity = torch.logsumexp(exponent, dim=(0, 1)) - torch.log(torch.tensor(num_samples ** 2, device=embeddings.device))
    return uniformity.item()