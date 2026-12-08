#!/bin/bash
# Запуск экспериментов с наградой на Kaggle (GPU), когда в Colab кончился лимит GPU.
set -x
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
W=/kaggle/working
cd $W
[ -d p1 ] || git clone -q https://git.sourcecraft.dev/practicum/ap-physicalai-1.git p1
cp $W/physical-ai-practice2/train_colab.py p1/
pip install -q "playground[learning]==0.1.0"
pip install -q -U "jax[cuda12]==0.6.2"
pip install -q mujoco==3.5.0 mujoco-mjx==3.5.0 tensorboard
nvidia-smi
python -c "import jax, torch; print(jax.devices(), torch.__version__, torch.cuda.is_available())"
OUT=$W/out; mkdir -p $OUT; cd $OUT
run() {
  name=$1; shift
  [ -f $OUT/done_$name ] && return
  rm -rf $OUT/logs/$name
  env EXP_NAME=$name "$@" python -u $W/p1/train_colab.py > $OUT/train_$name.txt 2>&1
  tail -5 $OUT/train_$name.txt
  ck=$(ls $OUT/logs/$name/model_*.pt | sort -V | tail -1) || return
  (cd $W/p1 && python inference.py --checkpoint $ck --episodes 10 > $OUT/inference_$name.txt 2>&1)
  grep -E "success rate|Итого" $OUT/inference_$name.txt
  touch $OUT/done_$name
}
run box_target_strong "ENV_OVR=env_cfg.reward_config.scales.box_target = 40.0"
run qpos_strong "ENV_OVR=env_cfg.reward_config.scales.robot_target_qpos = 30.0"
for f in $OUT/train_*.txt; do echo "== $f"; grep -E "Mean reward|mean_reward|Learning iteration" $f | tail -4; done
for f in $OUT/inference_*.txt; do echo "== $f"; grep -E "Итого" $f; done
touch $OUT/ALL_DONE
