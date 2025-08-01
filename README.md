# Generating and evaluating transfuser using " " embedding for robust E2E driving

### Update (05/2024): We provide source for robust driving using transformer 

## [Notion Page](https://ap229997.github.io/projects/transfuser/) | [Paper](https://arxiv.org/pdf/2104.09224.pdf) |

[//]: # (<img src="transfuser/assets/teaser.svg" height="192" hspace=30> <img src="transfuser/assets/full_arch.svg" width="400">)

This repository contains the code for the CVPR 2021 paper [Multi-Modal Fusion Transformer for End-to-End Autonomous Driving](http://www.cvlibs.net/publications/Prakash2021CVPR.pdf). If you find our code or paper useful, please cite
```bibtex
@inproceedings{Prakash2021CVPR,
  author = {Prakash, Aditya and Chitta, Kashyap and Geiger, Andreas},
  title = {Multi-Modal Fusion Transformer for End-to-End Autonomous Driving},
  booktitle = {Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2021}
}
```

## Contents
1. [Setup](#setup)
2. [Dataset](#dataset)
3. [Data Generation](#data-generation)
5. [Evaluation](#evaluation)


## Setup
Install anaconda
```Shell
wget https://repo.anaconda.com/archive/Anaconda3-2020.11-Linux-x86_64.sh
bash Anaconda3-2020.11-Linux-x86_64.sh
source ~/.profile
```

Clone the repo and build the environment
but, check your torch version
```Shell
conda env create -f transfuser.yaml
conda activate transfuser
pip install -r requirements.txt
```

Download and setup CARLA 0.9.15 in MIDAS server
IP: 10.201.135.215
PORT: 1122
FILE PATH: /data/jinbok/CARLA_0.9.15.tar.xz

## Dataset
We used two datasets for different experimental settings:
-  We can set weather parameters
- We use 4 conditions (Clearnoon, Hard Foggy, Hard Rain, Night)

The dataset is structured as follows:
```
- TownX_{tiny,short,long}: corresponding to different towns and routes files
    - routes_X: contains data for an individual route
        - rgb_front: single-view camera images at 400x300 resolution
        - lidar: 3d point cloud in .npy format
        - lidar_0:  Vertical BEV lidar images
        - lidar_1:  horizontal BEV lidar images
        - measurements: contains ego-agent's position, velocity and other metadata
```

## Data Generation

### Running CARLA Server

#### With Display
```Shell
./CarlaUE4.sh --world-port=2000
```


#### Without Display

Without Docker:
```
./CarlaUE4.sh --world-port=2000 -RenderOffScreen
```
```
CUDA_VISIBLE_DEVICES=8 ./CarlaUE4.sh --world-port=2000 -RenderOffScreen
```

With Docker:

Instructions for setting up docker are available [here](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html#docker). Pull the docker image of CARLA 0.9.15 ```docker pull carlasim/carla:0.9.15```.

```Shell
sudo docker run --gpus "device=0" --net=host carlasim/carla:0.9.15 ./CarlaUE4.sh --world-port=2000 -RenderOffScreen
```

### Run the autopilot for Data generation

Use or Run "leaderboard/leaderboard/leaderboard_evaluator_debug_local.py"
#### In the main code, set parameters to generate data
We set arguments in leaderboard_evaluator_debug_local.py
- os.environ["ROOT"] = "/home/park/Park/009_weather_e2e/003_Code/MIDAS": project upper path
- os.environ["BASE"] = os.environ["ROOT"] + "/Midas_Transfuser_W_EB": project path

- os.environ["CARLA_ROOT"] = "/home/park/Park/009_weather_e2e/003_Code/MIDAS/CARLA_0.9.15": carla simulator path
- os.environ["CARLA_SERVER"] = os.environ["CARLA_ROOT"] + "/CarlaUE4.sh": fixed
- sys.path.append(os.environ["CARLA_ROOT"] + "/PythonAPI"): fixed
- sys.path.append(os.environ["CARLA_ROOT"] + "/PythonAPI/carla"): fixed
- sys.path.append(os.environ["CARLA_ROOT"] + "/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg"): fixed

- sys.path.append(os.environ["BASE"] + "/leaderboard"): fixed
- sys.path.append(os.environ["BASE"] + "/leaderboard/midas_code"): fixed
- sys.path.append(os.environ["BASE"] + "/scenario_runner"): fixed

- os.environ["LEADERBOARD_ROOT"] = os.environ["BASE"] + "/leaderboard": fixed
- os.environ["CHALLENGE_TRACK_CODENAME"] = "SENSORS": fixed
- os.environ["DEBUG_CHALLENGE"] = "1": fixed
- os.environ["REPETITIONS"] = "1": multiple evaluation runs

- os.environ["TEAM_AGENT"] = os.environ["LEADERBOARD_ROOT"] + "/midas_code/auto_pilot.py": for generation
- os.environ["TEAM_CONFIG"] = "/home/park/Park/009_weather_e2e/002_Data/001_Carla/000_Weights/Two_conditions/transfuser_we": model checkpoint, not required for expert

- os.environ["TOWN_NUM"] = "01": number of town
- os.environ["TOWN_AMOUNT"] = "long": length of road, select tiny, short and long
- os.environ["TOWN_TYPE"] = "additional": select training, validation, evaluation and additional
- os.environ["WEATHER_TYPE"] = "SHUFFLE": each weather condtions or  SHUFFLE
- os.environ["PORT"] = "2000": same as the carla server port
- os.environ["TM_PORT"] = "8000": port for traffic manager, required when spawning multiple servers/clientst
- os.environ["RESUME"] = "False": resume using log result file
- data_generation_path = "/home/park/Park/009_weather_e2e/002_Data/001_Carla/expert/": data generation path
- os.environ["SAVE_BASE_PATH"] = data_generation_path + os.environ["WEATHER_TYPE"]
- os.environ["SAVE_PATH"] = os.environ["SAVE_BASE_PATH"] + "/Town_" + os.environ["TOWN_NUM"] + "_" + os.environ[
    "TOWN_AMOUNT"]
- if not os.path.isdir(os.environ["SAVE_PATH"]):
    os.makedirs(os.environ["SAVE_PATH"], exist_ok=True)
- os.environ["CHECKPOINT_ENDPOINT"] = os.environ["SAVE_PATH"] + "/town" + os.environ["TOWN_NUM"] + "_" + os.environ[
    "TOWN_AMOUNT"] + ".json": log result file

- os.environ["SCENARIOS"] = os.environ["LEADERBOARD_ROOT"] + "/data/scenarios/town" + os.environ[
     "TOWN_NUM"] + "_all_scenarios.json"
- os.environ["SCENARIOS"] = os.environ["LEADERBOARD_ROOT"] + "/data/scenarios/no_scenarios.json"
- os.environ["ROUTES"] = os.environ["LEADERBOARD_ROOT"] + "/data/" + os.environ["TOWN_TYPE"] + "_routes/routes_town" + \
                       os.environ[
                           "TOWN_NUM"] + "_" + os.environ["TOWN_AMOUNT"] + ".xml"


I recommend to "debug the code" not run code using python3 command
```Shell
python3 ./leaderboard/leaderboard/leaderboard_evaluator_debug_local.py
```
The expert agent used for data generation is defined in ```leaderboard/team_code/auto_pilot.py```. Different variables which need to be set are specified in ```leaderboard/scripts/run_evaluation.sh```. The expert agent is based on the autopilot from [this codebase](https://github.com/bradyz/2020_CARLA_challenge).
#### In the auto_pilot code, set weather parameters to generate data
In "leaderboard/midas_code/auto_pilot.py", you want to write weather parameters for dictionary named "WEATHERS"
### Routes and Scenarios
Each route is defined by a sequence of waypoints (and optionally a weather condition) that the agent needs to follow. Each scenario is defined by a trigger transform (location and orientation) and other actors present in that scenario (optional). The [leaderboard repository](https://github.com/carla-simulator/leaderboard/tree/master/data) provides a set of routes and scenarios files. To generate additional routes, spin up a CARLA server and follow the procedure below.


## Evaluation
...ing
