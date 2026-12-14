# H3a · LaFAN1 开发数据与骨架配置

H3a 为 H3b 提供读取和骨架配置。分析和放行要求见 [H 组优化方案](OPTIMIZATION_PLAN.md)。此阶段只处理受试者 1–4。受试者 5 的 13 条序列仅计入 ZIP 目录清点，待 H3b 审批和冻结后才打开 BVH。

## 来源与运行

使用 [Ubisoft 官方 LaFAN1 发布](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/tree/94084601bacdf9cc3764b5c73daaeccae6035fac)，CC BY-NC-ND 4.0。[固定版本 ZIP](https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/94084601bacdf9cc3764b5c73daaeccae6035fac/lafan1/lafan1.zip) 为 144,051,503 字节，SHA-256 为 `ea918082b500a5d158e9d3aa39039df04cd42e25f5c02fe8f7e88e8e9365a977`。

```text
python -B fractional_motion_repair/src/build_lafan1_cache.py --archive <官方 ZIP> --output-dir <新的开发缓存目录>
```

导入器核对源 ZIP 的摘要、序列清单、22 关节树、BVH 通道、每序列帧数和采样间隔。按 BVH 声明顺序组合局部旋转并做正向运动学，保留原生 30 Hz。逐帧减去 Hips 全局位置，再以该序列静止骨架上 Hips→Spine→Spine1→Spine2→Neck→Head 的骨长和归一化。缓存的 `scales` 保存厘米因子，乘回即可恢复以髋为中心的厘米坐标。用于根中心化的全局平移在此任务中被移除。使用 `RawWindowDataset` 的连续 `motions_f32.npy` 与 `metadata.npz` 格式，后者额外标注受试者。将输出目录放在本地 D 盘或实验机项目数据盘。分发代码与汇总，不提交原始或衍生动作缓存。

## 22 关节的遮挡分组和 Patch 部位

[骨架配置](../../fractional_motion_repair/src/skeleton_config.py) 以官方 BVH 顺序为准。L 的候选分组保持原 AIST++ 采样结构，各单侧上肢及下肢各组，加双臂和双腿，共六个等候选组。上肢包括 Shoulder、Arm、ForeArm、Hand，下肢包括 UpLeg、Leg、Foot、Toe。左右两组的并集分别构成双臂和双腿组。Patch 的顺序如下。

| 部位 | 关节 |
| --- | --- |
| 头颈 | Neck、Head |
| 躯干与四肢基座 | Hips、Spine、Spine1、Spine2、LeftUpLeg、RightUpLeg、LeftShoulder、RightShoulder |
| 左臂 | LeftArm、LeftForeArm、LeftHand |
| 右臂 | RightArm、RightForeArm、RightHand |
| 左腿 | LeftLeg、LeftFoot、LeftToe |
| 右腿 | RightLeg、RightFoot、RightToe |

每个关节只分配给一个 Patch 部位。该布局供 H3b 审批时锁定。AIST++ 沿用原 COCO17 顺序、骨骼边和掩码分组。H3 的 30 Hz 缺口持续时间、拆分和统计口径在后续 H3b 登记。

## 开发验证

- ZIP 目录核对到 77 条序列。开发缓存含 64 条序列、406,819 帧。Ubisoft 报告的整库 496,672 帧，留待受试者 5 开放后用全量本地计算复核。
- 将开发缓存中固定种子抽取的一条 6,771 帧序列与 Ubisoft 的官方 BVH/FK 实现逐帧比较。还原厘米后的最大坐标差为 4.17e−6 cm，开发分区最大骨长偏差为 1.28e−13 cm。已目视核对前视与侧视骨架。
- 开发缓存 SHA-256，动作数组为 `89ec704dd40b0ed835e649c20a30012c11b5b71c3461bda857a6fa39bf651015`，汇总元信息为 `9d99dc5811053c1c148e3fde541ddbe716c66c4092a454984767c5e48dc53846`。哈希对应此次验证缓存，后续读取以本次导入生成的清单校验。
- 固定种子对照修改前源码，AIST++ 的 12 个掩码和逐序列/汇总指标、中心化与缩放、骨长、Patch 输出、损失及反向梯度逐元素相同。在本机 PyTorch 2.6 CPU 环境验证，核心模型烟雾测试通过。22 关节的 Patch 与 B3_K5 合成前向、损失和诊断形状通过核对。已通过项目的 `RawWindowDataset` 读取开发缓存并生成 22 关节遮挡。
