#  2.   PandaPickCube

  ,   ( ).
:  , , -23-13.

 PPO (rsl_rl + MuJoCo Playground)   Google Colab  GPU Tesla T4:   NVIDIA ,        Colab.
    `train.ipynb`  Practice_1   .    ,     :
- `train_colab.py` -    `train.ipynb`,  `NUM_ENVS`, `MAX_ITERS`, `EXP_NAME`   ,       `registry.load(...)` (`ENV_OVR`)   `build_runner_cfg(...)` (`CFG_OVR`);
- `run_p2.sh` -      .

SR    : `python3 inference.py --checkpoint logs/<exp_name>/model_<>.pt --episodes 10 --record video_<exp_name>.mp4` (  VNC,    Colab  ).

##  baseline
- num_envs = 4096, max_iters = 1001, seed = 1
- reward_config.scales: box_target = 8.0, gripper_box = 4.0, no_floor_collision = 0.25, robot_target_qpos = 0.3
- learning_rate = 0.001 (  PPO)

##  (   )
:         baseline.

| exp_name |  () |  |   mean_reward |   SR |  |
|---|---|---|---|---|---|
| baseline |  |   |      |  |     |
| num_envs_2048 | num_envs ( ) | 4096 -> 2048 |  baseline |  baseline   |           ;     ,     ,     |
| box_target_strong |     | box_target 8.0 -> 40.0 |  baseline |   baseline |   ,      ,   SR (   ) |
| qpos_strong |    | robot_target_qpos 0.3 -> 30.0 |  baseline |  ,   0 |    :     ,   ;   mean_reward  SR |
| box_target_half () |    | box_target 8.0 -> 4.0 |  baseline |  baseline |      ,  SR ,   box_target   gripper_box (  )       ; mean_reward  -     |

## 
   `train_<exp_name>.txt`  `inference_<exp_name>.txt`.

| exp_name |    |   | mean_reward () | SR (10 .) |   |    |
|---|---|---|---|---|---|---|
| baseline |  |  (Colab) | | | | |
| num_envs_2048 | `NUM_ENVS = 2048` |  (Colab) | | | | |
| box_target_strong | `env_cfg.reward_config.scales.box_target = 40.0` |  (Colab) | | | | |
| qpos_strong | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` |  (Colab) | | | | |
| box_target_half | `env_cfg.reward_config.scales.box_target = 4.0` |  (Colab) | | | | |

##     
  .
