# FR3 棒插孔 MuJoCo 仿真实验简要报告

日期：2026-07-03

## 1. 实验设置

本实验在 MuJoCo 中构建 Franka FR3 机械臂棒插孔任务。任务要求机械臂将直径 2.0 cm 的圆柱棒插入有效孔径 2.3 cm 的孔中，并在随机化和带噪观测条件下达到较高成功率。

主要设置如下：

- 机器人：Franka FR3 风格 7 自由度机械臂。
- 棒：圆柱棒，半径 0.010 m，直径 2.0 cm。
- 孔：有效半宽/半径 0.0115 m，对应有效孔径 2.3 cm。
- 孔位随机化：目标孔在 10 cm x 10 cm 的可达平面范围内随机初始化，即 `hole_xy_range = 0.05 m`。
- 抓取不确定性：棒相对 flange 的安装位置存在 0.5 cm x 0.5 cm 范围内的小幅随机偏差，即 `peg_mount_xy_range = 0.0025 m`。
- 观测噪声：策略不能直接获得无噪声的棒和孔真实位姿，位置观测加入高斯噪声，stage 4 中 `position_noise_std = 0.002 m`。
- 最终评估：开启孔壁碰撞/接触，即使用 `--enable-hole-contacts`。

环境主要文件如下：

```text
fr3_peg_in_hole/envs/peg_in_hole_cartesian_env.py
assets/scene/fr3_peg_in_hole_sanity.xml
```

策略输出为 5 维笛卡尔动作：

```text
dx, dy, dz, droll, dpitch
```

环境内部使用阻尼最小二乘 Jacobian 逆解，将笛卡尔动作转换为关节更新。

## 2. 测评方法与实验过程

策略网络采用 Stable-Baselines3 的 PPO MLP policy。实验初期先使用课程学习方式，从较简单的随机化设置逐步过渡到完整随机化的 stage 4 任务。

早期版本在关闭孔壁接触时可以达到较高成功率，但这不符合真实插孔任务的默认物理含义。因此后续改为接触版评估，即孔壁碰撞保持开启。开启接触后，原先的 PPO 策略成功率明显下降，说明策略只学到了几何对准和下插行为，但没有真正解决接触约束下的插入问题。

为了解决接触版任务，实验过程做了以下调整：

1. 修正棒的安装方向和孔的工作空间中心，使初始姿态下棒轴线接近竖直，保证接触环境本身是可插入的。
2. 在笛卡尔 IK 中加入较弱的插入轴稳定项，减少下插过程中的明显倾斜。
3. 采集接触环境下的专家轨迹，用于行为克隆初始化策略。
4. 使用 DAgger 方法进行训练：让当前策略实际 rollout，再对策略访问到的状态重新标注专家动作，逐步减少行为克隆中的分布偏移问题。

最终使用的模型为：

```text
models/dagger_contact_s0_v2.zip
```

最终评估命令为：

```powershell
conda run -n sft python scripts\eval_cartesian_policy.py --model models\dagger_contact_s0_v2.zip --stage 4 --episodes 1000 --enable-hole-contacts
```

## 3. 实验结果

最终在 stage 4 完整随机化设置下进行 1000 次评估，且孔壁接触开启。终端输出如下：

```text
stage=4
hole_contacts=enabled
episodes=1000
successes=977
success_rate=0.977
avg_return=52.6545
avg_final_xy_m=0.00305
avg_final_insert_depth_m=0.02437
```

也就是说，最终策略在 1000 次接触版随机评估中成功 977 次，成功率为 97.7%。

此外，为了复核结果，还进行了 200 次短评估：

```text
stage=4
hole_contacts=enabled
episodes=200
successes=196
success_rate=0.980
avg_final_xy_m=0.00314
avg_final_insert_depth_m=0.02449
```

短评估成功率为 98.0%，与 1000 次评估结果基本一致。

## 4. 小结

本实验完成了 MuJoCo 中 FR3 棒插孔任务的构建，并在完整随机孔位、抓取不确定性、带噪观测和开启孔壁接触的条件下训练得到可用策略。最终模型在 1000 次 stage 4 评估中达到 97.7% 成功率，超过 90% 的目标要求。

需要说明的是，当前机械臂模型为 FR3 风格的简化 MuJoCo 7 自由度模型，未引入完整官方 FR3 网格和精确执行器标定。无噪声真实位姿只用于仿真内部的奖励、成功判定和专家标注，策略输入仍为带噪观测。
