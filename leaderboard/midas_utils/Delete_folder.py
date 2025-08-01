import os
import json
from PIL import Image

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import sys
from matplotlib import pyplot as plt
from transfuser.config import GlobalConfig


class CARLA_Data(Dataset):

    def __init__(self, root, config):

        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.ignore_sides = config.ignore_sides
        self.ignore_rear = config.ignore_rear

        self.input_resolution = config.input_resolution
        self.scale = config.scale

        self.lidar = []
        self.infos = []
        self.front = []
        self.left = []
        self.right = []
        self.rear = []
        self.x = []
        self.y = []
        self.x_command = []
        self.y_command = []
        self.theta = []
        self.steer = []
        self.throttle = []
        self.brake = []
        self.command = []
        self.velocity = []

        for sub_root in tqdm(root, file=sys.stdout):
            preload_file = os.path.join(sub_root,
                                        'rg_lidar_diag_pl_' + str(self.seq_len) + '_' + str(self.pred_len) + '.npy')

            # dump to npy if no preload
            if not os.path.exists(preload_file):
                preload_front = []
                preload_left = []
                preload_right = []
                preload_rear = []
                preload_lidar = []
                preload_infos = []
                preload_x = []
                preload_y = []
                preload_x_command = []
                preload_y_command = []
                preload_theta = []
                preload_steer = []
                preload_throttle = []
                preload_brake = []
                preload_command = []
                preload_velocity = []

                # list sub-directories in root
                root_files = os.listdir(sub_root)
                routes = [folder for folder in root_files if not os.path.isfile(os.path.join(sub_root, folder))]
                for route in routes:
                    route_dir = os.path.join(sub_root, route)
                    print(route_dir)
                    # subtract final frames (pred_len) since there are no future waypoints
                    # first frame of sequence not used

                    # num_seq = (len(os.listdir(route_dir + "/rgb_front/")) - self.pred_len - 2) // self.seq_len
                    num_seq = len(os.listdir(route_dir + "/rgb_front/"))-1
                    print("num_seq: {}".format(num_seq))
                    for seq in range(num_seq):
                        fronts = []
                        lefts = []
                        rights = []
                        rears = []
                        lidars = []
                        Infos = []
                        xs = []
                        ys = []
                        thetas = []

                        # read files sequentially (past and current frames)
                        for i in range(self.seq_len):
                            # images
                            filename = f"{str(seq * self.seq_len + 1 + i).zfill(4)}.png"
                            fronts.append(route_dir + "/rgb_front/" + filename)

                            # point cloud
                            lidars.append(route_dir + f"/lidar/{str(seq * self.seq_len + 1 + i).zfill(4)}.npy")
                            # position
                            with open(route_dir + f"/measurements/{str(seq * self.seq_len + 1 + i).zfill(4)}.json",
                                      "r") as read_file:
                                data = json.load(read_file)
                                Infos.append(route_dir + f"/measurements/{str(seq * self.seq_len + 1 + i).zfill(4)}.json")



                        preload_front.append(fronts)
                        preload_lidar.append(lidars)
                        preload_infos.append(Infos)
                        # print("Infos: {}".format(Infos))
                        preload_x.append(xs)
                        preload_y.append(ys)
                        preload_theta.append(thetas)

                # dump to npy
                preload_dict = {}
                preload_dict['front'] = preload_front
                preload_dict['lidar'] = preload_lidar
                preload_dict['infos'] = preload_infos

                np.save(preload_file, preload_dict)

            # load from npy if available
            preload_dict = np.load(preload_file, allow_pickle=True)
            self.front += preload_dict.item()['front']
            self.lidar += preload_dict.item()['lidar']
            self.infos += preload_dict.item()['infos']

            print("Preloading " + str(len(preload_dict.item()['front'])) + " sequences from " + preload_file)

    def __len__(self):
        """Returns the length of the dataset. """
        return len(self.front)

    def run_data(self, index):
        """Returns the item at index idx. """
        data = dict()
        data['fronts'] = []
        data['lidars'] = []

        seq_fronts = self.front[index]
        seq_lidars = self.lidar[index]
        seq_infos = self.infos[index]
        seq_front = seq_fronts[0]
        seq_lidar = seq_lidars[0]
        seq_info = seq_infos[0]
        # '/'를 기준으로 문자열을 분리하고 마지막 부분('0009.png')을 가져옴
        file_name = seq_fronts[0].split('/')[-1]

        # '.'를 기준으로 문자열을 분리하여 숫자 부분만 가져옴
        number_str = file_name.split('.')[0]

        # 문자열을 정수로 변환
        number_int = int(number_str) - 1
        print("file_name:{}".format(seq_front))
        print("number_int:{}".format(number_int))

        ##Delete
        if not number_int % 10 == 0:
            print("check folder(Camera): {}".format(seq_front))
            print("check folder(LiDAR): {}".format(seq_lidar))
            print("check folder(Measurement): {}".format(seq_info))
            # if os.path.exists(seq_info):  # 파일이 존재하는지 확인
            if os.path.exists(seq_front) and os.path.exists(seq_lidar) and os.path.exists(seq_info):  # 파일이 존재하는지 확인
                os.remove(seq_front)
                print(f"{seq_front} has been deleted.")
                os.remove(seq_lidar)
                print(f"{seq_lidar} has been deleted.")
                os.remove(seq_info)
                print(f"{seq_info} has been deleted.")
            else:
                print(f"The file {seq_front} does not exist.")
                print(f"The file {seq_lidar} does not exist.")
                print(f"The file {seq_info} does not exist.")

        # #Change name
        # delete_type = "none"
        # delete_item = seq_lidar
        # if delete_item == seq_front:
        #     delete_type = "png"
        # elif delete_item == seq_lidar:
        #     delete_type = "npy"
        # elif delete_item == seq_info:
        #     delete_type = "json"
        # else:
        #     return True
        #
        # if number_int % 10 == 0 and number_int is not 0:
        #     dir_path = os.path.dirname(delete_item)
        #     file_int = number_int
        #     new_file_name = "{}.{}".format(str(file_int//10).zfill(4),delete_type)
        #     new_filename = os.path.join(dir_path, new_file_name)
        #     print(f"Renamed {delete_item} to {new_filename}")
        #     os.rename(delete_item, new_filename)
        # return True



if __name__ == '__main__':
    # Config
    config = GlobalConfig()
    train_set = CARLA_Data(root=config.val_data, config=config)
    # print("train_set len: {}".format(train_set.__len__()))
    for i in range(train_set.__len__()):
        train_set.run_data(i)
