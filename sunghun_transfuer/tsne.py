from __future__ import print_function

import sys
import argparse
import time
import math
import numpy as np
import torch
import os
import torch.nn as nn
import torch.backends.cudnn as cudnn
import tensorboard_logger as tb_logger
from main_supcon import set_loader
from util import AverageMeter
from util import adjust_learning_rate, warmup_learning_rate, accuracy
from util import set_optimizer,save_model,save_classifier
from networks.resnet_big import SupConResNet, LinearClassifier,SupConResNet2
from torchvision import transforms, datasets
from tensorboardX import SummaryWriter
import random 
from sklearn.manifold import TSNE 
from sklearn.decomposition import PCA
from matplotlib import pyplot as plt
from scipy.spatial import distance
try:
    import apex
    from apex import amp, optimizers
except ImportError:
    pass


random.seed(777)
torch.manual_seed(777)
torch.cuda.manual_seed_all(777)


USE_CUDA=torch.cuda.is_available()
device=torch.device("cuda" if USE_CUDA else "cpu")

def parse_option():
    parser = argparse.ArgumentParser('argument for training')

    parser.add_argument('--print_freq', type=int, default=10,
                        help='print frequency')
    parser.add_argument('--save_freq', type=int, default=50,
                        help='save frequency')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='batch_size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=1,
                        help='number of training epochs')

    # optimization
    parser.add_argument('--lr_decay_epochs', type=str, default='501',
                        help='where to decay lr, can be a list')# 기존 60,75,90
    parser.add_argument('--lr_decay_rate', type=float, default=0.2,
                        help='decay rate for learning rate')
    parser.add_argument('--weight_decay', type=float, default=0,
                        help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='momentum')
    
    parser.add_argument('--n_cls', type=int, default=2, help='number of classes')
    parser.add_argument('--dim', type=int, default=128, help='output dimension')

    # model dataset
    parser.add_argument('--model', type=str, default='resnet18u')
    parser.add_argument('--dataset', type=str, default='aug18',
                        choices=['cifar10', 'cifar100'], help='dataset')
    parser.add_argument('--loader', type=str, default='train', help='train / val')
    parser.add_argument('--classes', type=int, default=2,
                        help='number of classes')
    
    # parser.add_argument('--softmax', type=bool,default=False,
    #                         help='wheter to use softmax function in linear classifier')
    
    # other setting
    parser.add_argument('--cosine', action='store_true',
                        help='using cosine annealing')
    parser.add_argument('--warm', action='store_true',
                        help='warm-up for large batch training')

    parser.add_argument('--ckpt', type=str, default='./save/SupCon/dataset_models/0710SupCon_dataset_resnet18_lr_0.03_decay_0.0001_bsz_256_temp_0.07_trial_0/ckpt_epoch_1000.pth',
                        help='path to pre-trained model')
    parser.add_argument("--load_model_name", type=str, default="preCT0710", help="model name")

    opt = parser.parse_args()

    # set the path according to the environment
    opt.data_folder = './datasets/'
    opt.model_path = './save/SupCon/{}_models'.format(opt.dataset)
    opt.tb_path = './save/SupCon/{}_tensorboard'.format(opt.dataset)

    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = list([])
    for it in iterations:
        opt.lr_decay_epochs.append(int(it))

    return opt


def set_model(opt):
    if opt.dim==2:
        model = SupConResNet2(name=opt.model)
    else:
        model = SupConResNet(name=opt.model)
    criterion = torch.nn.CrossEntropyLoss()
    model.projection=nn.Identity() 
    ckpt = torch.load(opt.ckpt, map_location='cpu')
    state_dict = ckpt['model']

    model.load_state_dict(state_dict,strict=False)
    mode=model.cuda()
    return model,  criterion



def validate(loader, model, criterion, opt):
    """validation"""
    model.eval()
    actual=[]           
    deep_features=[]
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()

    with torch.no_grad():
        end = time.time()
        for idx, (images, labels) in enumerate(loader):
            if torch.cuda.is_available():
                images = images.to(device) #(bs,96,96)
                labels = labels.to(device)
            images=torch.unsqueeze(images,dim=-1)
            images=torch.cat([images,images,images],dim=-1)#bs,96,96,3
            images=images.permute(0,3,1,2)#(bs,channel,H,W)
        
            bsz = labels.shape[0]

            # forward
            output = model.encoder(images)
            # print("val output",output.shape )
            # loss = criterion(output, labels)
            deep_features+=output.cpu().numpy().tolist()
            actual+=labels.cpu().numpy().tolist()

            # update metric
            # losses.update(loss.item(), bsz)
            acc= accuracy(output, labels)
            top1.update(acc, bsz)

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if idx % opt.print_freq == 0:
                print('Test: [{0}/{1}]\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Acc@1 {top1.val:.3f} ({top1.avg:.3f})'.format(
                       idx, len(loader), batch_time=batch_time,
                       loss=losses, top1=top1))

    deep_features=np.array(deep_features)
    actual = np.array(actual)
    
    
    #Alignment
    class_centroid=np.zeros((opt.classes, deep_features.shape[-1]))

    align_per_class=[]
    center_pdist_list=[]    
    
    for label in range(opt.classes):
        idx=np.where(actual==label)
        pdist=distance.pdist(deep_features[idx],metric='euclidean')
        align=np.mean(pdist)
        align_per_class.append(align)
        
        class_centroid[label]=np.mean(deep_features[idx],axis=0)
        
    align_per_class=np.array(align_per_class)
    
    #Uniformity
    class_centroid=torch.Tensor(class_centroid)
    pdist=nn.PairwiseDistance(p=2)
    
    for one_label in range(opt.classes):
        for other_label in range(one_label+1,opt.classes):
            center_pdist=pdist(class_centroid[one_label],class_centroid[other_label])
            center_pdist_list.append(center_pdist)
    
    center_pdist_list=np.array(center_pdist_list)        
    
    assert center_pdist_list.shape[0]== (opt.classes*(opt.classes-1))/2
        
    uniformity=np.mean(center_pdist_list)
    
    
    
    
    return  deep_features,  actual, align_per_class, uniformity

def t_SNE(output,actual,val_output,val_actual):
    
    tsne=TSNE(n_components=2,random_state=0, perplexity=50)
    
    total_output=np.concatenate((output,val_output),axis=0)
    train_idx=output.shape[0]   
    
    cluster = np.array(tsne.fit_transform(total_output))
    
    train_cluster=cluster[:train_idx]
    val_cluster=cluster[train_idx:]
    
    fig = plt.figure(figsize=(10,10))
    cifar = ['non-nodule', 'nodule']
    
    ax1 = fig.add_subplot(221, aspect='equal')  #train
    ax2 = fig.add_subplot(222, aspect='equal')  #val
    ax3 = fig.add_subplot(223, aspect='equal')  # train + val
    
    for i, label in zip(range(2), cifar):
        idx = np.where(actual == i)
        ax1.scatter(cluster[idx, 0], cluster[idx, 1], marker='.', label=label,s=6)
        ax3.scatter(cluster[idx, 0], cluster[idx, 1], marker='.', label=label,s=6)
    
    
    for i, label in zip(range(2), cifar):
        idx = np.where(val_actual == i)
        if i==0:color='green'
        else:color='red'
        ax2.scatter(val_cluster[idx, 0], val_cluster[idx, 1], marker='.', label=label,s=6,color=color )
        ax3.scatter(val_cluster[idx, 0], val_cluster[idx, 1], marker='.', label=label,s=6)
   
    ax1.set_aspect('equal')
    ax2.set_aspect('equal')
    ax3.set_aspect('equal')
    
def main():
    best_acc = 0
    opt = parse_option()

    # build data loader
    train_loader, val_loader = set_loader(opt)

    # build model and criterion
    model, criterion = set_model(opt)

    deep_features,  actual, align_per_class, uniformity = validate(train_loader, model,  criterion, opt)
    
    val_deep_features,val_actual,val_align_per_class, val_uniformity= validate(val_loader, model,  criterion, opt)
    
    t_SNE(deep_features,actual,val_deep_features,val_actual)
        
        
    train_align=np.mean(align_per_class)
    val_align=np.mean(val_align_per_class)
        


    print("\n ")
    print("----------------------------------------------")
    
    print("train_align per class",align_per_class)
    print("train align",train_align)
    print("\n ")
    print("val_align per class",val_align_per_class)
    print("val align",val_align)
    
    print("----------------------------------------------")
    print("train uniformity: ", uniformity)
    print("val uniformity: ", val_uniformity)

    plt.show()

if __name__ == '__main__':
    main()
  