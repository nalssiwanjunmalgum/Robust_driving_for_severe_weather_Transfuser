import argparse
import json
import os
import torch.nn as nn
from tqdm import tqdm

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
torch.backends.cudnn.benchmark = True

from config import GlobalConfig
from model_supcon_condition import TransFuser
from data import CARLA_Data
# from spade_for_weather import Normalization

import cv2
import matplotlib.pyplot as plt
import pickle

torch.cuda.empty_cache()

parser = argparse.ArgumentParser()
parser.add_argument('--id', type=str, default='SubCon_Pretrained_before_GAP', help='Unique experiment identifier.')
parser.add_argument('--device', type=str, default='cuda', help='Device to use')
parser.add_argument('--epochs', type=int, default=100, help='Number of train epochs.')
parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate.')
parser.add_argument('--val_every', type=int, default=5, help='Validation frequency (epochs).')
parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
parser.add_argument('--logdir', type=str, default='log', help='Directory to log data to.')

args = parser.parse_args()
args.logdir = os.path.join(args.logdir, args.id)
# setting directory and id, device, epochs, lr, val_freq, batch_size, logdir

tensorboard_layout = {
    "Transfuser": {
        "Batch_loss": ["Multiline", ["loss/train", "loss/validation"]],
        "Sub_loss": ["Multiline", ["train"]],
    },
}

writer = SummaryWriter(log_dir=args.logdir)
writer.add_custom_scalars(tensorboard_layout) 

# pickle 파일 경로 설정 (train/val dataset을 저장할 파일)
train_pickle_file = '/data/sunghun/E2E_weather/Robust_driving_for_severe_weather-Transfuser/sunghun_transfuser/data_cache/cached_train_set.pkl'
val_pickle_file = '/data/sunghun/E2E_weather/Robust_driving_for_severe_weather-Transfuser/sunghun_transfuser/data_cache/cached_val_set.pkl'


class Engine(object):
	"""Engine that runs training and inference.
	Args
		- cur_epoch (int): Current epoch.
		- print_every (int): How frequently (# batches) to print loss.
		- validate_every (int): How frequently (# epochs) to run validation.
		
	"""
	def __init__(self,  cur_epoch=0, cur_iter=0):
		self.cur_epoch = cur_epoch
		self.cur_iter = cur_iter
		self.bestval_epoch = cur_epoch
		self.train_loss = []
		self.val_loss = []
		self.bestval = 1e10 # store lowest validation loss 

	def train(self):
		loss_epoch = 0.
		num_batches = 0
		model.train()

		# Train loop
		# modified - only fronts and lidars (09.04)
		for data in tqdm(dataloader_train):
			
			# efficiently zero gradients
			for p in model.parameters():
				p.grad = None
			
			# create batch and move to GPU
			fronts_in = data['fronts']
			# lefts_in = data['lefts']
			# rights_in = data['rights']
			# rears_in = data['rears']
			lidars_in = data['lidars']
			fronts = []
			# lefts = []
			# rights = []
			# rears = []
			lidars = []

			for i in range(config.seq_len):
				fronts.append(fronts_in[i].to(args.device, dtype=torch.float32))
				# if not config.ignore_sides:
				# 	lefts.append(lefts_in[i].to(args.device, dtype=torch.float32))
				# 	rights.append(rights_in[i].to(args.device, dtype=torch.float32))
				# if not config.ignore_rear:
				# 	rears.append(rears_in[i].to(args.device, dtype=torch.float32))
				lidars.append(lidars_in[i].to(args.device, dtype=torch.float32))

			# driving labels from calra measurements (.json data)
			command = data['command'].to(args.device)
			# gt_weather (weather_id 정보를 가지고 오는 방법은 어떤지???)
			# gt_weather = data['weather'].to(args.device, dtype=torch.float32)
			# gt_weather = data['weather_id'].to(args.device, dtype=torch.float32)
			gt_velocity = data['velocity'].to(args.device, dtype=torch.float32)
			gt_steer = data['steer'].to(args.device, dtype=torch.float32)
			gt_throttle = data['throttle'].to(args.device, dtype=torch.float32)
			gt_brake = data['brake'].to(args.device, dtype=torch.float32)
			# modified labels(09.04)
			
			# target point
			target_point = torch.stack(data['target_point'], dim=1).to(args.device, dtype=torch.float32)
			
			# pred_wp = model(fronts+lefts+rights+rears, lidars, target_point, gt_velocity)

			# Transfuser architecture 
			pred_wp = model(fronts, lidars, target_point, gt_velocity)
			
			gt_waypoints = [torch.stack(data['waypoints'][i], dim=1).to(args.device, dtype=torch.float32) for i in range(config.seq_len, len(data['waypoints']))]
			gt_waypoints = torch.stack(gt_waypoints, dim=1).to(args.device, dtype=torch.float32)
			loss = F.l1_loss(pred_wp, gt_waypoints, reduction='none').mean()
			
			loss.backward()
			loss_epoch += float(loss.item())

			num_batches += 1
			optimizer.step()

			writer.add_scalar('loss/train', loss.item(), self.cur_iter)
			
			# print("Sub_train_loss: {}".format(loss.item()))
			self.cur_iter += 1

		loss_epoch = loss_epoch / num_batches
		self.train_loss.append(loss_epoch)
		# writer.add_scalar('Batch_train_loss', loss_epoch, self.cur_epoch)
		writer.add_scalar('loss/train', loss_epoch, self.cur_epoch)
		self.cur_epoch += 1

	def validate(self):
		model.eval()

		with torch.no_grad():	
			num_batches = 0
			wp_epoch = 0.

			# Validation loop
			for batch_num, data in enumerate(tqdm(dataloader_val), 0):
				
				# create batch and move to GPU
				fronts_in = data['fronts']
				# lefts_in = data['lefts']
				# rights_in = data['rights']
				# rears_in = data['rears']
				lidars_in = data['lidars']
				fronts = []
				lefts = []
				rights = []
				rears = []
				lidars = []
				for i in range(config.seq_len):
					fronts.append(fronts_in[i].to(args.device, dtype=torch.float32))
					# if not config.ignore_sides:
					# 	lefts.append(lefts_in[i].to(args.device, dtype=torch.float32))
					# 	rights.append(rights_in[i].to(args.device, dtype=torch.float32))
					# if not config.ignore_rear:
					# 	rears.append(rears_in[i].to(args.device, dtype=torch.float32))
					lidars.append(lidars_in[i].to(args.device, dtype=torch.float32))

				# driving labels
				command = data['command'].to(args.device)
				gt_velocity = data['velocity'].to(args.device, dtype=torch.float32)
				# gt_weather = data['weather'].to(args.device, dtype=torch.float32)
				gt_steer = data['steer'].to(args.device, dtype=torch.float32)
				gt_throttle = data['throttle'].to(args.device, dtype=torch.float32)
				gt_brake = data['brake'].to(args.device, dtype=torch.float32)

				# target point
				target_point = torch.stack(data['target_point'], dim=1).to(args.device, dtype=torch.float32)

				pred_wp = model(fronts+lefts+rights+rears, lidars, target_point, gt_velocity)
				# pred_wp, image_features_layer1, image_features_layer2, image_features_layer3, image_features_layer4 = model(fronts, lidars, target_point, gt_velocity, gt_weather)

				gt_waypoints = [torch.stack(data['waypoints'][i], dim=1).to(args.device, dtype=torch.float32) for i in range(config.seq_len, len(data['waypoints']))]
				gt_waypoints = torch.stack(gt_waypoints, dim=1).to(args.device, dtype=torch.float32)
				wp_epoch += float(F.l1_loss(pred_wp, gt_waypoints, reduction='none').mean())

				num_batches += 1

			wp_loss = wp_epoch / float(num_batches)
			tqdm.write(f'Epoch {self.cur_epoch:03d}, Batch {batch_num:03d}:' + f' Wp: {wp_loss:3.3f}')

			# writer.add_scalar('val_loss', wp_loss, self.cur_epoch)
			writer.add_scalar('loss/validation', wp_loss, self.cur_epoch)
			
			self.val_loss.append(wp_loss)

	def save(self):
		save_best = False
		if self.val_loss[-1] <= self.bestval:
			self.bestval = self.val_loss[-1]
			self.bestval_epoch = self.cur_epoch
			save_best = True
		
		# Create a dictionary of all data to save
		log_table = {
			'epoch': self.cur_epoch,
			'iter': self.cur_iter,
			'bestval': self.bestval,
			'bestval_epoch': self.bestval_epoch,
			'train_loss': self.train_loss,
			'val_loss': self.val_loss,
		}

		# Save ckpt for every epoch
		torch.save(model.state_dict(), os.path.join(args.logdir, 'model_%d.pth'%self.cur_epoch))

		# Save the recent model/optimizer states
		torch.save(model.state_dict(), os.path.join(args.logdir, 'model.pth'))
		torch.save(optimizer.state_dict(), os.path.join(args.logdir, 'recent_optim.pth'))

		# Log other data corresponding to the recent model
		with open(os.path.join(args.logdir, 'recent.log'), 'w') as f:
			f.write(json.dumps(log_table))

		tqdm.write('====== Saved recent model ======>')
		
		if save_best:
			torch.save(model.state_dict(), os.path.join(args.logdir, 'best_model.pth'))
			torch.save(optimizer.state_dict(), os.path.join(args.logdir, 'best_optim.pth'))
			tqdm.write('====== Overwrote best model ======>')

# Config
config = GlobalConfig()

# pickle
def load_or_create_dataset(root, config, pickle_file):
    # pickle 파일이 존재하는지 확인
    if os.path.exists(pickle_file):
        print(f'Loading dataset from {pickle_file}...')
        with open(pickle_file, 'rb') as f:
            dataset = pickle.load(f)
    else:
        # pickle 파일이 없으면 dataset을 생성하고 저장
        print(f'Creating dataset and saving to {pickle_file}...')
        dataset = CARLA_Data(root=root, config=config)
        with open(pickle_file, 'wb') as f:
            pickle.dump(dataset, f)
    return dataset

# train/val 데이터셋 로드 또는 생성
train_set = load_or_create_dataset(root=config.train_data, config=config, pickle_file=train_pickle_file)
val_set = load_or_create_dataset(root=config.val_data, config=config, pickle_file=val_pickle_file)

# Data - before not using pickle
# train_set = CARLA_Data(root=config.train_data, config=config)
# val_set = CARLA_Data(root=config.val_data, config=config)

dataloader_train = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
dataloader_val = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=8, pin_memory=True)

# pretrained_drive_encoder_path = '/data/sunghun/Robust_driving_for_severe_weather-Transfuser/transfuser/sunghun_transfuser/supcon_classifi_comparison_params/best_model_SupConEncoder_resnet34_supcon_embedding128.pth'

os.environ["CUDA_VISIBLE_DEVICES"] = "6,7"  # 6번과 7번 GPU 사용

# Model
model = TransFuser(config, args.device)
# model.encoder.drive_encoder = DriveEncoder(feature_dim=128, pretrained_path=pretrained_drive_encoder_path).to(args.device)
model = nn.DataParallel(model)
model = model.to(args.device)
optimizer = optim.AdamW(model.parameters(), lr=args.lr)

trainer = Engine()

model_parameters = filter(lambda p: p.requires_grad, model.parameters())
params = sum([np.prod(p.size()) for p in model_parameters])
print ('Total trainable parameters: ', params)

# Create logdir
if not os.path.isdir(args.logdir):
	os.makedirs(args.logdir)
	print('Created dir:', args.logdir)
elif os.path.isfile(os.path.join(args.logdir, 'recent.log')):
	print('Loading checkpoint from ' + args.logdir)
	with open(os.path.join(args.logdir, 'recent.log'), 'r') as f:
		log_table = json.load(f)

	# Load variables
	trainer.cur_epoch = log_table['epoch']
	if 'iter' in log_table: trainer.cur_iter = log_table['iter']
	trainer.bestval = log_table['bestval']
	trainer.train_loss = log_table['train_loss']
	trainer.val_loss = log_table['val_loss']

	# Load checkpoint
	model.load_state_dict(torch.load(os.path.join(args.logdir, 'model.pth')))
	optimizer.load_state_dict(torch.load(os.path.join(args.logdir, 'recent_optim.pth')))

# Log args
with open(os.path.join(args.logdir, 'args.txt'), 'w') as f:
	json.dump(args.__dict__, f, indent=2)


for epoch in range(trainer.cur_epoch, args.epochs): 
	trainer.train()
	if epoch % args.val_every == 0: 
		trainer.validate()
		trainer.save()


# tensorboard --logdir=./graph --port=8080