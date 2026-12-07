set -x
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
OUT=/content/drive/MyDrive/PhysicalAI_Practice2; mkdir -p $OUT; cd $OUT
run() { name=$1; shift; if [ -f $OUT/done_$name ]; then return; fi; rm -rf $OUT/logs/$name; env EXP_NAME=$name "$@" python -u /content/p1/train_colab.py > $OUT/train_$name.txt 2>&1 && ck=$(ls $OUT/logs/$name/model_*.pt | sort -V | tail -1) && (cd /content/p1 && python inference.py --checkpoint $ck --episodes 10 --record $OUT/video_$name.mp4 > $OUT/inference_$name.txt 2>&1) && touch $OUT/done_$name; }
run baseline
run num_envs_2048 NUM_ENVS=2048
run box_target_strong "ENV_OVR=env_cfg.reward_config.scales.box_target = 40.0"
run qpos_strong "ENV_OVR=env_cfg.reward_config.scales.robot_target_qpos = 30.0"
run box_target_half "ENV_OVR=env_cfg.reward_config.scales.box_target = 4.0"
touch $OUT/ALL_DONE
