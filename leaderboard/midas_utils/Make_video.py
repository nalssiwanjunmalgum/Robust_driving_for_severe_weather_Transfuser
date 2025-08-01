import cv2
import os
from tqdm import tqdm

routes_name = "routes_town05_long_RouteScenario_16_04_26_13_59_23"
# 이미지 파일들이 위치한 폴더 경로
image_folder = '/home/park/Park/009_weather_e2e/002_Data/001_Carla/evaluation/20240428/WeatherEB_Noapply/Town_05/'+routes_name+'/rgb'
# 저장될 비디오 파일의 이름
video_name = '/home/park/Park/009_weather_e2e/002_Data/001_Carla/evaluation/20240428/WeatherEB_Noapply/Town_05/'+routes_name+'/video.avi'

images = [img for img in sorted(os.listdir(image_folder)) if img.endswith(".png")]

# # 이미지들의 크기를 확인합니다 (모든 이미지가 같은 크기를 가져야 합니다)
# frame = cv2.imread(os.path.join(image_folder, images[0]))
new_width = 1200
new_height = 900

# 비디오 코덱과 비디오 라이터를 설정합니다
fourcc = cv2.VideoWriter_fourcc(*'XVID')
video = cv2.VideoWriter(video_name, fourcc, 10, (new_width, new_height))  # 20 FPS로 설정

for image in tqdm(images):
    resized_frame = cv2.resize(cv2.imread(os.path.join(image_folder, image)), (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    video.write(resized_frame)

cv2.destroyAllWindows()
video.release()