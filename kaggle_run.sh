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
# как в Colab: убрать предустановленный плагин jax под CUDA 13, поставить cuda12 той же версии, что jax
pip uninstall -y -q jax-cuda13-plugin jax-cuda13-pjrt
pip install -q jaxlib==0.6.2 jax-cuda12-plugin==0.6.2 jax-cuda12-pjrt==0.6.2
NC=$(python -c "import importlib.metadata as m; print([r for r in m.requires('torch') if 'nccl' in r][0].split(';')[0].replace(' ',''))")
pip install -q --force-reinstall --no-deps "$NC"
pip list 2>/dev/null | grep -iE "^jax|nccl|^torch "
nvidia-smi
python -c "import jax, torch; print(jax.devices(), torch.__version__, torch.cuda.is_available())" || exit 1
OUT=$W/out; mkdir -p $OUT; cd $OUT
run() {
  name=$1; shift
  [ -f $OUT/done_$name ] && return
  rm -rf $OUT/logs/$name
  env EXP_NAME=$name "$@" python -u $W/p1/train_colab.py > $OUT/train_$name.txt 2>&1
  tail -5 $OUT/train_$name.txt
  ck=$(ls $OUT/logs/$name/model_*.pt 2>/dev/null | sort -V | tail -1); [ -n "$ck" ] || return
  (cd $W/p1 && python inference.py --checkpoint $ck --episodes 10 > $OUT/inference_$name.txt 2>&1)
  grep -E "success rate|Итого" $OUT/inference_$name.txt
  touch $OUT/done_$name
}
run box_target_strong "ENV_OVR=env_cfg.reward_config.scales.box_target = 40.0"
run qpos_strong "ENV_OVR=env_cfg.reward_config.scales.robot_target_qpos = 30.0"
# если какой-то из запусков разошёлся (NaN), делаем более мягкое изменение награды
grep -q "NaN or Inf" $OUT/train_*.txt && run box_target_half "ENV_OVR=env_cfg.reward_config.scales.box_target = 4.0"
for f in $OUT/train_*.txt; do echo "== $f"; grep -E "Mean reward|mean_reward|Learning iteration" $f | tail -4; done
for f in $OUT/inference_*.txt; do echo "== $f"; grep -E "Итого" $f; done
touch $OUT/ALL_DONE
