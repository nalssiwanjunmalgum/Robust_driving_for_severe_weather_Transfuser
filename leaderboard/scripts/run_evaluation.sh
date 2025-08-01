#!/bin/bash

# Change root by yourself
export ROOT=/home/woonho/midas/Code
export BASE=${ROOT}/Autonomous-Driving
# export SAVE_PATH=/home/woonho/midas/Dataset/Autonomous-Driving/data/expert
export SAVE_PATH=${BASE}/data/expert

export CARLA_ROOT=${ROOT}/carla0.9.15
export CARLA_SERVER=${CARLA_ROOT}/CarlaUE4.sh
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg
export PYTHONPATH=$PYTHONPATH:${BASE}/leaderboard
export PYTHONPATH=$PYTHONPATH:${BASE}/leaderboard/midas_code
export PYTHONPATH=$PYTHONPATH:${BASE}/scenario_runner

export LEADERBOARD_ROOT=${BASE}/leaderboard
export CHALLENGE_TRACK_CODENAME=SENSORS
export PORT=2000 # same as the carla server port
export TM_PORT=8000 # port for traffic manager, required when spawning multiple servers/clients
export DEBUG_CHALLENGE=1
export REPETITIONS=1 # multiple evaluation runs

export TOWN_NUM='01'
export TOWN_AT="short"

export ROUTES=${LEADERBOARD_ROOT}/data/training_routes/routes_town${TOWN_NUM}_${TOWN_AT}.xml
export TEAM_AGENT=${LEADERBOARD_ROOT}/midas_code/auto_pilot.py # agent
export TEAM_CONFIG=${BASE}/aim/log/aim_ckpt # model checkpoint, not required for expert
export CHECKPOINT_ENDPOINT=${BASE}/results/sample_result.json # results file
export SCENARIOS=${LEADERBOARD_ROOT}/data/scenarios/town${TOWN_NUM}_all_scenarios.json
export RESUME=True

python3 ${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator.py \
--scenarios=${SCENARIOS}  \
--routes=${ROUTES} \
--repetitions=${REPETITIONS} \
--track=${CHALLENGE_TRACK_CODENAME} \
--checkpoint=${CHECKPOINT_ENDPOINT} \
--agent=${TEAM_AGENT} \
--agent-config=${TEAM_CONFIG} \
--debug=${DEBUG_CHALLENGE} \
--record=${RECORD_PATH} \
--resume=${RESUME} \
--port=${PORT} \
--trafficManagerPort=${TM_PORT}