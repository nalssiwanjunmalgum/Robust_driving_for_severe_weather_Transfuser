import os
import shutil

# 'TOWN' 폴더의 경로를 지정합니다.
town_folder_path = '/home/park/Park/009_weather_e2e/003_Code/MIDAS/Midas_Transfuser/data/expert/Train/Town01_short'
# 삭제하고 싶은 폴더 이름들의 리스트
folders_to_delete = ['2d_bbs_front', '2d_bbs_left', '2d_bbs_rear', '2d_bbs_right', '3d_bbs', 'affordances',
                     'depth_front', 'depth_left', 'depth_rear', 'depth_right', 'rgb_left', 'rgb_rear', 'rgb_right',
                     'seg_front', 'seg_left', 'seg_rear', 'seg_right', 'semantic_lidar', 'topdown']

# `TOWN` 폴더 내의 날짜별 폴더들을 탐색합니다.
for date_folder in os.listdir(town_folder_path):
    date_folder_path = os.path.join(town_folder_path, date_folder)
    # 해당 경로가 폴더인지 확인
    if os.path.isdir(date_folder_path):
        # 날짜별 폴더 내에서 삭제할 폴더들을 순회
        for folder_name in folders_to_delete:
            folder_path = os.path.join(date_folder_path, folder_name)
            # 해당 폴더가 존재하는지 확인
            if os.path.exists(folder_path):
                # 폴더가 존재하면 삭제
                shutil.rmtree(folder_path)
                print(f"Deleted: {folder_path}")