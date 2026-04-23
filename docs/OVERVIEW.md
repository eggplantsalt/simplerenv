# SimplerEnv 技术总览（OVERVIEW）

本文档面向新成员与开发者，基于当前仓库源码做静态分析，覆盖架构、运行方式、关键模块、扩展开发路径。

## 第一部分：项目架构分析

### 1. 项目整体架构

#### 1.1 目录树（tree）

    E:.
    |-- README.md
    |-- setup.py
    |-- pyproject.toml
    |-- requirements_full_install.txt
    |-- ADDING_NEW_ENVS_ROBOTS.md
    |-- example.ipynb
    |-- docs/
    |   |-- CONTEXT.md
    |-- ManiSkill2_real2sim/
    |-- scripts/
    |   |-- rt1_*.sh
    |   |-- octo_*.sh
    |   |-- rt1x_bridge.sh
    |   |-- misc/
    |-- simpler_env/
    |   |-- __init__.py
    |   |-- main_inference.py
    |   |-- simple_inference_visual_matching_prepackaged_envs.py
    |   |-- evaluation/
    |   |   |-- argparse.py
    |   |   |-- maniskill2_evaluator.py
    |   |-- policies/
    |   |   |-- rt1/rt1_model.py
    |   |   |-- octo/octo_model.py
    |   |   |-- octo/octo_server_model.py
    |   |-- utils/
    |   |   |-- env/env_builder.py
    |   |   |-- env/observation_utils.py
    |   |   |-- action/action_ensemble.py
    |   |   |-- metrics.py
    |   |   |-- io.py
    |   |   |-- visualization.py
    |-- tools/
        |-- calc_metrics.py
        |-- merge_videos.py
        |-- save_video_frame.py
        |-- coacd_process_mesh.py
        |-- sysid/
        |-- robot_object_visualization/

#### 1.2 核心模块与职责

- 环境封装层
  - 统一任务名到 ManiSkill2 环境名映射，提供简易创建入口。
  - 代码入口见 [simpler_env/__init__.py](simpler_env/__init__.py)。
- 评估编排层
  - 负责参数解析、环境构建、多组合 sweep、单回合执行与日志产出。
  - 代码入口见 [simpler_env/evaluation/argparse.py](simpler_env/evaluation/argparse.py)、[simpler_env/evaluation/maniskill2_evaluator.py](simpler_env/evaluation/maniskill2_evaluator.py)。
- 策略适配层
  - RT-1 与 Octo 推理包装，统一输出环境可执行动作格式。
  - 代码入口见 [simpler_env/policies/rt1/rt1_model.py](simpler_env/policies/rt1/rt1_model.py)、[simpler_env/policies/octo/octo_model.py](simpler_env/policies/octo/octo_model.py)、[simpler_env/policies/octo/octo_server_model.py](simpler_env/policies/octo/octo_server_model.py)。
- 环境与观测工具层
  - 控制模式选择、视觉匹配叠图配置、相机观测提取。
  - 代码入口见 [simpler_env/utils/env/env_builder.py](simpler_env/utils/env/env_builder.py)、[simpler_env/utils/env/observation_utils.py](simpler_env/utils/env/observation_utils.py)。
- 指标与可视化层
  - MMRV/Pearson 指标、视频写出、动作轨迹可视化。
  - 代码入口见 [simpler_env/utils/metrics.py](simpler_env/utils/metrics.py)、[simpler_env/utils/visualization.py](simpler_env/utils/visualization.py)、[tools/calc_metrics.py](tools/calc_metrics.py)。
- 复现实验脚本层
  - 预设 Visual Matching / Variant Aggregation 的批量运行脚本。
  - 目录见 [scripts](scripts)。

#### 1.3 模块依赖关系图

<pre class="mermaid">
flowchart LR
  A[scripts/*.sh] --> B[simpler_env/main_inference.py]
  B --> C[evaluation/argparse.py]
  B --> D[policies/rt1 + policies/octo]
  B --> E[evaluation/maniskill2_evaluator.py]
  E --> F[utils/env/env_builder.py]
  E --> G[utils/env/observation_utils.py]
  E --> H[utils/visualization.py]
  F --> I[ManiSkill2_real2sim envs]
  G --> I
  J[tools/calc_metrics.py] --> K[utils/metrics.py]
</pre>

#### 1.4 评估数据流图

<pre class="mermaid">
flowchart LR
  I1[CLI 参数] --> I2[参数展开: 机器人位姿/物体变量/场景变量]
  I2 --> I3[构建环境 gym.make]
  I3 --> I4[reset 得到 obs + instruction]
  I4 --> I5[策略 step(image, instruction)]
  I5 --> I6[动作后处理 world_vector rot gripper]
  I6 --> I7[env.step]
  I7 --> I8[循环至 terminate 或 truncated]
  I8 --> I9[保存视频 + 动作轨迹图]
  I9 --> I10[汇总 success_arr]
  I10 --> I11[计算统计指标 MMRV Pearson]
</pre>

#### 1.5 各模块技术栈与关键依赖

- 环境与仿真
  - gymnasium、SAPIEN、ManiSkill2_real2sim。
- 推理与模型
  - TensorFlow、tf-agents、tensorflow-hub（RT-1）。
  - JAX、OctoModel、transformers（Octo）。
- 工具与科学计算
  - numpy、scipy、matplotlib、mediapy、Pillow。
- 配置管理
  - argparse + 自定义 DictAction（键值字符串解析）。

### 第一部分 Checklist

- [x] 已给出目录树（tree 格式）
- [x] 已说明核心模块职责
- [x] 已提供模块依赖 Mermaid 图
- [x] 已提供数据流 Mermaid 图
- [x] 已标注主要技术栈与关键依赖

---

### 2. 模块详细说明

#### 2.1 simpler_env 包入口

- 文件
  - [simpler_env/__init__.py](simpler_env/__init__.py)
- 功能
  - 定义任务白名单 ENVIRONMENTS。
  - 定义任务到 ManiSkill2 环境名与初始化参数映射 ENVIRONMENT_MAP。
  - 暴露 make(task_name, **kwargs) 供快速环境创建。
- 接口
  - make(task_name, **kwargs) -> env
- 关键点
  - 默认 obs_mode 设为 rgbd，prepackaged_config=True。
  - 支持覆盖默认参数，并对覆盖行为给出 warning。

#### 2.2 参数解析与评估编排

- 文件
  - [simpler_env/evaluation/argparse.py](simpler_env/evaluation/argparse.py)
  - [simpler_env/evaluation/maniskill2_evaluator.py](simpler_env/evaluation/maniskill2_evaluator.py)
- 功能
  - 将命令行范围参数转换成 sweep 网格（例如 robot_init_x_range）。
  - 生成机器人初始姿态四元数序列。
  - 执行单回合评估 run_maniskill2_eval_single_episode。
  - 执行多组合批量评估 maniskill2_evaluator。
- 调用关系
  - main_inference 调用 get_args。
  - main_inference 构建 model 后调用 maniskill2_evaluator。
  - evaluator 内部调用 build_maniskill2_env、观测提取、视频写出、模型可视化。

#### 2.3 策略层（RT-1 / Octo / Octo-Server）

- 文件
  - [simpler_env/policies/rt1/rt1_model.py](simpler_env/policies/rt1/rt1_model.py)
  - [simpler_env/policies/octo/octo_model.py](simpler_env/policies/octo/octo_model.py)
  - [simpler_env/policies/octo/octo_server_model.py](simpler_env/policies/octo/octo_server_model.py)
- 统一接口约定
  - reset(task_description)
  - step(image, task_description) -> raw_action, action
  - visualize_epoch(predicted_raw_actions, images, save_path)
- action 字段语义
  - world_vector: 末端平移增量（3 维）。
  - rot_axangle: 轴角旋转增量（3 维）。
  - gripper: 夹爪控制（1 维）。
  - terminate_episode: 终止预测（1 维）。
- 关键实现差异
  - RT-1：可选动作反归一化（widowx_bridge），可按策略 setup 处理 gripper 语义。
  - Octo：支持动作时序集成 ActionEnsembler，支持 sticky gripper 机制。
  - Octo-Server：远程 HTTP 推理接口，适配服务端动作返回。

#### 2.4 环境构建与观测处理

- 文件
  - [simpler_env/utils/env/env_builder.py](simpler_env/utils/env/env_builder.py)
  - [simpler_env/utils/env/observation_utils.py](simpler_env/utils/env/observation_utils.py)
- 功能
  - 根据 robot 类型选择默认 overlay camera。
  - 根据 robot 类型选择 control_mode。
  - 从 obs 字典提取 policy 输入 RGB。

#### 2.5 指标、日志与工具脚本

- 文件
  - [simpler_env/utils/metrics.py](simpler_env/utils/metrics.py)
  - [tools/calc_metrics.py](tools/calc_metrics.py)
  - [simpler_env/utils/visualization.py](simpler_env/utils/visualization.py)
- 功能
  - 提供 REAL_PERF / SIMPLER_PERF 基准。
  - 计算 Pearson 与 MMRV。
  - 从视频文件名抽取成功失败统计。
  - 写评估视频与动作轨迹图。

#### 2.6 配置文件作用与参数说明

- 配置文件
  - [requirements_full_install.txt](requirements_full_install.txt)：完整依赖（RT-1/Octo/工具链）。
  - [setup.py](setup.py)：包名、版本、打包范围、Python 版本约束。
  - [pyproject.toml](pyproject.toml)：black/isort 代码风格约束。
- 关键参数（来自 argparse）
  - policy-model：rt1 / octo-base / octo-small / octo-server[需补充：是否稳定支持]。
  - policy-setup：google_robot 或 widowx_bridge。
  - env-name：ManiSkill2 环境名（如 GraspSingleOpenedCokeCanInScene-v0）。
  - scene-name：场景资源名。
  - rgb-overlay-path：真实背景图路径（visual matching）。
  - obj-variation-mode：xy 或 episode。
  - additional-env-build-kwargs：动态透传环境构建参数（如 lighting、distractor、urdf_version）。

### 第二部分 Checklist

- [x] 已给出各模块功能描述
- [x] 已说明模块接口与调用关系
- [x] 已给出关键类与函数职责
- [x] 已说明配置文件作用与关键参数

---

### 3. 代码组织逻辑

#### 3.1 命名规范与文件组织原则

- 组织原则
  - simpler_env 内聚推理与评估逻辑。
  - tools 放离线分析与可视化脚本。
  - scripts 放复现实验命令模板。
  - ManiSkill2_real2sim 承载底层环境资产与仿真实现。
- 命名模式
  - 文件名以功能域命名：argparse、evaluator、env_builder、metrics。
  - 脚本名体现策略 + 任务 + 评测设置（如 rt1_pick_coke_can_visual_matching.sh）。

#### 3.2 设计模式与架构风格

- 轻量策略适配器模式
  - 不同策略类实现同一推理接口 reset/step/visualize_epoch。
- 编排器模式
  - evaluator 统一处理 sweep、循环、日志、结果聚合。
- 配置驱动
  - 通过 CLI 参数和脚本组合实现多场景评估，而非硬编码流程。

#### 3.3 数据流与控制流说明

- 控制流
  - shell 脚本批量调用 main_inference。
  - main_inference 根据策略类型构造模型。
  - evaluator 遍历位姿/对象/场景组合并执行 episode。
- 数据流
  - 环境 obs image -> policy 输入。
  - policy raw_action -> 统一 action -> env.step。
  - 回合结果 -> 视频与动作图 -> success_arr -> 指标计算。

### 第三部分 Checklist

- [x] 已说明命名与组织原则
- [x] 已识别主要设计模式
- [x] 已解释控制流与数据流

---

## 第二部分：快速上手指南

### 1. 环境准备

#### 1.1 系统要求

- Python 3.10 或 3.11。
- 建议 Linux + NVIDIA GPU（完整推理链路需 CUDA，README 指出推荐 CUDA >=11.8 且 <13）。
- Windows 可用于代码阅读与文档开发；完整仿真推理通常在 Linux 环境进行。[需补充]

#### 1.2 最小安装（环境 + 包）

    # 1) 创建环境
    conda create -n simpler_env python=3.10 -y
    conda activate simpler_env

    # 2) 克隆仓库（含子模块）
    git clone https://github.com/simpler-env/SimplerEnv --recurse-submodules
    cd SimplerEnv

    # 3) 固定 numpy 版本（避免 IK 相关兼容问题）
    pip install numpy==1.24.4

    # 4) 安装 ManiSkill2_real2sim
    cd ManiSkill2_real2sim
    pip install -e .
    cd ..

    # 5) 安装 simpler_env
    pip install -e .

💡 提示：如果只做环境交互或基础结构阅读，上述最小安装通常足够。

#### 1.3 完整安装（RT-1 + Octo + 工具链）

配置文件路径：[requirements_full_install.txt](requirements_full_install.txt)

    # 在仓库根目录执行
    pip install tensorflow==2.15.0
    pip install -r requirements_full_install.txt
    pip install tensorflow[and-cuda]==2.15.1
    pip install git+https://github.com/nathanrooy/simulated-annealing

⚠️ 警告：TensorFlow 与 CUDA 驱动版本需严格匹配，否则容易出现导入失败或显存初始化错误。

#### 1.4 常见问题与解决方案

- 问题：Octo 导入失败（main_inference 启动时报错）。
  - 处理：确认完整依赖已安装，重点检查 jax、flax、transformers、dlimp。
- 问题：ray tracing 场景速度很慢。
  - 处理：在非 RTX GPU 尽量关闭 ray tracing，只在需要 drawer 任务视觉深度线索时开启。
- 问题：动作表现异常（抓取方向/夹爪语义不对）。
  - 处理：优先检查 policy_setup、gripper 语义反转逻辑与 action_scale。

### 第一节 Checklist

- [x] 已给出系统要求
- [x] 已给出最小安装步骤
- [x] 已给出完整安装步骤
- [x] 已给出常见问题与排查建议

---

### 2. 项目启动流程

#### 2.1 启动命令序列

最简评估（预打包 visual matching 环境）：

    # 文件: simpler_env/simple_inference_visual_matching_prepackaged_envs.py
    python simpler_env/simple_inference_visual_matching_prepackaged_envs.py \
      --policy rt1 \
      --ckpt-path ./checkpoints/rt_1_tf_trained_for_000400120 \
      --task google_robot_pick_coke_can \
      --logging-root ./results_simple_eval \
      --n-trajs 10

通用评估入口（支持 sweep 与高级配置）：

    # 文件: simpler_env/main_inference.py
    python simpler_env/main_inference.py \
      --policy-model rt1 \
      --ckpt-path ./checkpoints/rt_1_x_tf_trained_for_002272480_step/ \
      --robot google_robot_static \
      --env-name GraspSingleOpenedCokeCanInScene-v0 \
      --scene-name google_pick_coke_can_1_v4 \
      --control-freq 3 \
      --sim-freq 513 \
      --max-episode-steps 80 \
      --robot-init-x 0.35 0.35 1 \
      --robot-init-y 0.20 0.20 1 \
      --obj-init-x -0.35 -0.12 5 \
      --obj-init-y -0.02 0.42 5 \
      --robot-init-rot-quat-center 0 0 0 1 \
      --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1

#### 2.2 参数含义与可选值

- policy-model
  - 值：rt1 / octo-base / octo-small / octo-server。
- robot
  - 典型值：google_robot_static / widowx / widowx_sink_camera_setup。
- obj-variation-mode
  - xy：在连续平面网格上扫物体位置。
  - episode：按预设 episode id 扫配置。
- additional-env-build-kwargs
  - 典型键：urdf_version、distractor_config、slightly_darker_lighting、slightly_brighter_lighting。

#### 2.3 多场景启动配置实例

示例 A：Visual Matching（RT-1，可乐罐任务）

来源脚本：[scripts/rt1_pick_coke_can_visual_matching.sh](scripts/rt1_pick_coke_can_visual_matching.sh)

    CUDA_VISIBLE_DEVICES=0 python simpler_env/main_inference.py \
      --policy-model rt1 \
      --ckpt-path ./checkpoints/rt_1_tf_trained_for_000400120/ \
      --robot google_robot_static \
      --control-freq 3 --sim-freq 513 --max-episode-steps 80 \
      --env-name GraspSingleOpenedCokeCanInScene-v0 \
      --scene-name google_pick_coke_can_1_v4 \
      --rgb-overlay-path ./ManiSkill2_real2sim/data/real_inpainting/google_coke_can_real_eval_1.png \
      --robot-init-x 0.35 0.35 1 --robot-init-y 0.20 0.20 1 \
      --obj-init-x -0.35 -0.12 5 --obj-init-y -0.02 0.42 5 \
      --additional-env-build-kwargs lr_switch=True urdf_version=None

示例 B：Variant Aggregation（Octo，MoveNear/Grasp sweep）

来源脚本：[scripts/octo_pick_coke_can_variant_agg.sh](scripts/octo_pick_coke_can_variant_agg.sh)

    CUDA_VISIBLE_DEVICES=0 python simpler_env/main_inference.py \
      --policy-model octo-base \
      --ckpt-path None \
      --robot google_robot_static \
      --control-freq 3 --sim-freq 513 --max-episode-steps 80 \
      --env-name GraspSingleOpenedCokeCanDistractorInScene-v0 \
      --scene-name google_pick_coke_can_1_v4 \
      --robot-init-x 0.35 0.35 1 --robot-init-y 0.20 0.20 1 \
      --obj-init-x -0.35 -0.12 5 --obj-init-y -0.02 0.42 5 \
      --additional-env-build-kwargs upright=True distractor_config=more

示例 C：Bridge 任务（WidowX + Octo）

来源脚本：[scripts/octo_bridge.sh](scripts/octo_bridge.sh)

    CUDA_VISIBLE_DEVICES=0 python simpler_env/main_inference.py \
      --policy-model octo-base \
      --ckpt-path None \
      --robot widowx \
      --policy-setup widowx_bridge \
      --octo-init-rng 0 \
      --control-freq 5 --sim-freq 500 --max-episode-steps 60 \
      --env-name StackGreenCubeOnYellowCubeBakedTexInScene-v0 \
      --scene-name bridge_table_1_v1 \
      --rgb-overlay-path ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png \
      --robot-init-x 0.147 0.147 1 --robot-init-y 0.028 0.028 1 \
      --obj-variation-mode episode --obj-episode-range 0 24 \
      --robot-init-rot-quat-center 0 0 0 1 \
      --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1

### 第二节 Checklist

- [x] 已给出启动命令序列
- [x] 已解释关键参数与可选值
- [x] 已提供多场景可运行实例

---

### 3. 训练参数配置

本仓库主线是离线策略在仿真中的推理评测，不包含模型训练代码与训练入口，按要求跳过训练参数章节。

💡 提示：如果后续新增训练模块，建议在 [docs](docs) 下新增 training 子文档，至少补齐参数表、默认值、可复现实验模板。

### 第三节 Checklist

- [x] 已按仓库现状确认“无训练主流程”
- [x] 已给出后续补齐建议

---

## 第三部分：深入学习路线

### 1. 代码阅读顺序

#### 1.1 推荐阅读路径

1. 先读入口与最小调用链
   - [simpler_env/simple_inference_visual_matching_prepackaged_envs.py](simpler_env/simple_inference_visual_matching_prepackaged_envs.py)
   - 学习目标：理解策略输入输出与单回合循环。
2. 再读标准评估编排
   - [simpler_env/main_inference.py](simpler_env/main_inference.py)
   - [simpler_env/evaluation/argparse.py](simpler_env/evaluation/argparse.py)
   - [simpler_env/evaluation/maniskill2_evaluator.py](simpler_env/evaluation/maniskill2_evaluator.py)
   - 学习目标：理解批量 sweep 与日志目录结构。
3. 深入策略适配细节
   - [simpler_env/policies/rt1/rt1_model.py](simpler_env/policies/rt1/rt1_model.py)
   - [simpler_env/policies/octo/octo_model.py](simpler_env/policies/octo/octo_model.py)
   - 学习目标：理解动作解码、gripper 语义、sticky 机制。
4. 最后读指标与工具
   - [simpler_env/utils/metrics.py](simpler_env/utils/metrics.py)
   - [tools/calc_metrics.py](tools/calc_metrics.py)
   - 学习目标：理解 real2sim 对齐评价方法。

#### 1.2 必读与可选文件

- 必读
  - [README.md](README.md)
  - [simpler_env/main_inference.py](simpler_env/main_inference.py)
  - [simpler_env/evaluation/maniskill2_evaluator.py](simpler_env/evaluation/maniskill2_evaluator.py)
  - [simpler_env/policies/rt1/rt1_model.py](simpler_env/policies/rt1/rt1_model.py)
  - [simpler_env/policies/octo/octo_model.py](simpler_env/policies/octo/octo_model.py)
- 可选
  - [tools/sysid](tools/sysid)
  - [tools/robot_object_visualization](tools/robot_object_visualization)
  - [simpler_env/utils/debug](simpler_env/utils/debug)

#### 1.3 分阶段学习目标

- 第 1 阶段
  - 能在脑图中画出主调用链（脚本 -> main_inference -> evaluator -> policy/env）。
- 第 2 阶段
  - 能独立改写一条 scripts 命令，完成新环境参数 sweep。
- 第 3 阶段
  - 能新增一个 policy adapter 并接入评估流程。

### 第一节 Checklist

- [x] 已提供阅读路径
- [x] 已标注必读与可选
- [x] 已定义阶段目标

---

### 2. 核心概念理解

#### 2.1 关键术语

- Visual Matching
  - 用真实背景图 overlay 到仿真视角，尽量对齐真实观测分布。
- Variant Aggregation
  - 在背景、光照、干扰物、相机等变量上做多配置评估并聚合。
- MMRV
  - 平均最大排序违例，用于衡量模拟评估对真实策略排名的保持能力。
- Pearson
  - 模拟成功率与真实成功率的线性相关性。

#### 2.2 核心算法/业务逻辑

- 动作处理主线
  - 策略输出 raw_action。
  - 进行动作尺度变换、旋转表示转换（欧拉角 -> 轴角）、夹爪语义适配。
  - 拼接为 7 维控制量送入 env.step。
- 长时任务处理
  - 当策略预测 terminate 且当前不是最终子任务时，调用 advance_to_next_subtask。

#### 2.3 理论基础与参考资料

- Sim2Real / Real2Sim 评估思想：见论文主页与 README 引用。
- 指标实现参考：见 [simpler_env/utils/metrics.py](simpler_env/utils/metrics.py)。
- 新环境与机器人扩展手册：见 [ADDING_NEW_ENVS_ROBOTS.md](ADDING_NEW_ENVS_ROBOTS.md)。

### 第二节 Checklist

- [x] 已解释关键术语
- [x] 已概括核心流程
- [x] 已给出参考资料入口

---

### 3. 二次开发指南

#### 3.1 可扩展点与自定义方法

- 扩展点 A：新增策略
  - 新增目录：simpler_env/policies/你的策略
  - 必备方法：reset、step、visualize_epoch。
  - 接入点：在 [simpler_env/main_inference.py](simpler_env/main_inference.py) 添加策略分支。
- 扩展点 B：新增任务简名
  - 在 [simpler_env/__init__.py](simpler_env/__init__.py) 增补 ENVIRONMENTS 与 ENVIRONMENT_MAP。
- 扩展点 C：新增环境构建参数
  - 通过 additional-env-build-kwargs 透传到 [simpler_env/utils/env/env_builder.py](simpler_env/utils/env/env_builder.py)。

#### 3.2 贡献规范与开发流程

- 推荐流程
  - 先补脚本样例于 [scripts](scripts)。
  - 再补说明文档到 [docs](docs)。
  - 最后补指标统计入口到 [tools/calc_metrics.py](tools/calc_metrics.py)。
- 代码风格
  - black line-length=120，isort profile=black（见 [pyproject.toml](pyproject.toml)）。

#### 3.3 调试技巧与测试方法

- 调试策略行为
  - 使用 [simpler_env/utils/debug](simpler_env/utils/debug) 中 real video 驱动脚本。
- 调试环境资产
  - 使用 [tools/robot_object_visualization](tools/robot_object_visualization) 与手动控制示例。
- 结果核验
  - 检查输出目录中视频命名是否含 success/failure 及 episode_stats。

⚠️ 警告：若更换机器人或 gripper 语义，不同步调整 policy_setup 与 action 后处理，结果会出现系统性偏差。

#### 3.4 二开示例（2-3 个）

示例 1：新增 MyPolicy 适配器

    # 1) 新建 simpler_env/policies/my_policy/my_policy_model.py
    # 2) 实现统一接口
    class MyPolicyInference:
        def reset(self, task_description):
            pass

        def step(self, image, task_description=None):
            # 返回 raw_action 与 action
            # action 需含 world_vector / rot_axangle / gripper / terminate_episode
            return raw_action, action

        def visualize_epoch(self, predicted_raw_actions, images, save_path):
            pass

    # 3) 在 main_inference.py 注册 --policy-model my-policy

示例 2：新增预打包任务别名

    # 文件路径: simpler_env/__init__.py
    # 1) 加入 ENVIRONMENTS
    # 2) 在 ENVIRONMENT_MAP 中映射到具体 ManiSkill2 env 与默认 kwargs
    # 3) 用 simpler_env.make("my_task") 验证构建

示例 3：新增 Variant Aggregation 维度

    # 文件路径: scripts/my_variant_eval.sh
    # 通过 --additional-env-build-kwargs 传入新变量
    CUDA_VISIBLE_DEVICES=0 python simpler_env/main_inference.py \
      --policy-model octo-base \
      --ckpt-path None \
      --env-name GraspSingleOpenedCokeCanInScene-v0 \
      --scene-name google_pick_coke_can_1_v4 \
      --additional-env-build-kwargs my_new_factor=True

💡 提示：先在小样本（单场景、单位姿、少量 episode）确认行为，再放大 sweep 规模，可显著降低排障成本。

### 第三节 Checklist

- [x] 已给出可扩展点
- [x] 已给出贡献与开发流程建议
- [x] 已给出调试与测试方法
- [x] 已提供 3 个二开示例

---

## 附录：常用命令速查

计算论文中使用的关键指标：

    python tools/calc_metrics.py

查看可用简化任务名（Python 交互）：

    import simpler_env
    print(simpler_env.ENVIRONMENTS)

基于手动控制调环境（参考 README 指向脚本）：

    python ManiSkill2_real2sim/mani_skill2_real2sim/examples/demo_manual_control_custom_envs.py
