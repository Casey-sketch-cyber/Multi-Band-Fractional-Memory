# Skeletal motion imputation · manuscript plan

采用 paperwrite 的 research-paper-story-writing 步骤。按作者本轮要求，由 Codex 同时完成算法、图和英文稿，并自行复核。外审、投稿与合并均未发生。数字从文末列明的本项目汇总表读取，按作者确认保留归档稿署名、通讯作者和基金号。具体分工、AI 辅助输出、投稿声明和既往数据使用手续需在投稿前由作者核对。

## 1. 主线

1. 补全器可以精确保留可见帧，第一帧缺失姿态依然可能突跳。
2. 可见处的残差受输出覆盖机制影响。直接把同样的偏移量传给整个缺口，又会在深处引入偏差。
3. 在第一和最后缺失点构造一步预测，用各深度的两个统计量求风险增量的最坏情形，进而确定不增风险的最大增益和一整条非增修正曲线。
4. 数学结果包括上确界的紧性、线性时间求解和每个深度后缀的误差减小量下界。与无上限的有序解相比，保护上限在两套数据上的平均校准降幅代价分别为 0.053 和 0.078 个百分点。
5. 跨分区时，长肢体缺口的 SAITS 位置误差分别下降 7.54% 和 9.20%。全身缺口上修正后的 Patch 更强，整段修正这种简单对照的平均降幅更大。跨分区效果只作开发证据。

核心认识是相同的两个统计量同时给出一个可实现的优化目标和一条不能普遍放宽的保护界。允许同一修正对应多个误差时，即便给定修正的边缘分布，可行域内的目标仍然是精确的最坏损失。最坏情况的抽象向量可以互不相容，不能解释为某个真实动作。

## 2. 关键内容

| 项 | 内容 |
|---|---|
| 问题 | 给定冻结的骨架补全器，缺口端部应当修正多少，向内应传多远 |
| 目标 | 缺失位置上未平方的欧氏误差，保留每种校准条件在每个深度以及接缝处的平均表现 |
| 可见失效 | 硬覆盖能固定观测点，却不能固定相邻缺失点 |
| 根因 | 可见位置原始预测在覆盖后不可识别，未衰减的全段平移缺乏深度控制 |
| 方案 | 一步外推、两端修正向量插值、逐层上限、带上限反向保序回归 |
| 理由 | 相切上界给出精确的两统计量最坏风险，最小化它得到唯一解 |
| 其他结果 | 后缀下界、约束下的稳定性、接缝指标恒等式、窗口边缘退化情况 |
| 证据 | 见第 8 节 |

## 3. 题名和摘要

- 采用 Minimax Calibration of Monotone Boundary Corrections for Skeletal Motion Imputation。题名点明优化量、顺序约束和任务，不预设单一模型在所有遮挡上领先。
- 关键词为 skeletal motion imputation, robust optimization, isotonic regression, calibration, missing data。
- 摘要按缺口、统计量、极小极大目标、解法、效果与保证范围组织。期刊不要求独立 Highlights。

## 4. 结构与段落职责

- 引言先用一帧跳变说明实际问题，再解释可见点覆盖和整段平移的局限。随后给出可用信息、优化任务和相对已有方法的增量。
- 方法依次定义观测约定与一步外推、平移方向、损失增量、最坏情形、分层约束、保序求解、后缀保证、推理实现。
- 结果先回答数学界在实际校准中有多紧，再回答外层位置误差和接缝误差改变多少，最后考察对照、运动代价、短缺口及跨人迁移。按原模型和任务分别给出基准值、降幅及适用的不确定性说明。
- 讨论分清统计量的紧性、物理可实现性、校准保护与迁移效果，说明协议局限、相近方法及代价。
- 附录和电子材料给出算例、实现细节、完整汇总、参数与复核方式。

## 5. 图

| 图 | 要回答的问题 | 源 |
|---|---|---|
| 1 | 从哪一帧构造修正，约束如何让它向内衰减 | fractional_motion_repair/figures/boundary，手绘标量算例 |
| 2 | 为什么是两统计量下的紧上界 | 论文定理的解析构造，公式生成 |
| 3 | 两种补全器按深度保留了多少权重 | boundary_profiles.csv 的中位数与四分位区间 |
| 4 | 误差降幅集中在哪些深度 | boundary_scores.csv，最后一档全身遮挡只含有支持的序列 |

## 6. 术语

| 统一用法 | 指代 | 避免 |
|---|---|---|
| boundary forecast | 从观测端外推一步 | 使用被遮挡真值的端点 |
| depth | 到最近可见帧的帧数 | 时间间隔秒数 |
| gain | 随深度非增的系数 | 神经注意力 |
| protected stratum | 一个条件、一个深度的校准点，或一种条件的可计接缝 | 单个任意样本 |
| junction error | 可计接缝的相邻缺失点误差 | 独立的运动平滑度证据 |
| transfer | 不参与本次拟合的开发分区表现 | 全新盲测、临床外推 |

## 7. 不作的主张

- 不声称一般动作轨迹达到向量空间中的最坏情形，也不声称给定更多信息后仍是最紧上限。
- 不把通用 PAVA、Weiszfeld 类步长、相切不等式、已有插值方法或已有补全器当作原创贡献。
- 不把全身根相对姿态恢复说成绝对世界坐标跟踪。不得把 AIST++ 的已使用分区或 LaFAN1 的开发受试者称作未触碰的独立确证。
- 不将原稿的分数阶或筛选结果挪作新方法的证据。完整披露表现较强的消融、未改善指标和之前的期刊投稿历史。

## 8. 证据对照

| 主张 | 证据 | 状态 |
|---|---|---|
| 方法先于本轮评分固定 | docs/revision/analysis_plans/BoundaryCorrection.md 与 BoundaryComparison.md | 已固定 |
| 端部定义与特殊情况 | fractional_motion_repair/src/boundary_correction.py 与 check_boundary_correction.py | 合成核对完成 |
| 上确界、有限误差、固定一侧向量场的保护上限 | 定理 1–2 和推论 1，boundary_implementation_checks.json、boundary_fixed_field_checks.json | 已用两组各 2048 个合成例和 256 个线性规划复核 |
| 已知修正分布后的最坏损失与不可拆分的差别 | 定理 3、boundary_shift_law_checks.json | 2048 组向量和 128 个有限线性规划通过 |
| 原误差总量与修正长度总量联合给定后的紧界 | 附录 A.1、check_joint_information.py 与 boundary_joint_checks.json | 2048 组合成向量与 128 个线性规划通过，算法仍使用两个统计量 |
| 同时给定每个位置的误差和修正长度后的增益上限与评分权重 | 附录 A 的命题、boundary_paired_length_checks.json 及 boundary_metric_checks.json | 512 个极值问题和两种骨架的 264 项独立评分检查通过 |
| 轻量实现与既定实验程序的一致性 | numpy_mbc.py、check_portable.py 和 boundary_portable_checks.json | 576 个合成校准窗口与 512 种推理掩码通过 |
| 保序解的独立验证 | 附录 A 的区间公式与 check_run_tables.py | 2048 个合成问题和两套数据的 84 份拟合通过，最大曲线差异小于 4e-16 |
| 归一化输入与窗口数 | check_cache.py 和 boundary_inputs.json | AIST++ 1363 条、8974 个评估窗口，LaFAN1 64 条、3206 个评估窗口 |
| 校准最优及实际收益 | fractional_motion_repair/results/revision/boundary_fits.csv、boundary_profiles.csv 与 boundary_diagnostics.csv | 84 份拟合，588 行复算，33432 个保护组，零个实测增加越过容差 |
| 外层比较与运动代价 | 同目录 boundary_scores.csv、boundary_effects.csv 和 boundary_splits.csv | 重算 768 行得分、1716 行分区汇总与 800 个配对比较，按 197 个编舞组重抽样 10000 次 |
| 代价与训练 | 同目录 boundary_timing.csv、boundary_training.csv、boundary_manifest.json | 八组计时、24 次 LaFAN1 训练共 3865 轮，包含选中第 5 轮的短训练 |
| 迁移到较深区域的代价 | boundary_transfer.csv 与由 boundary_splits.csv 复算的误差变化幅度 | 1008 个比较中 978 个改善、30 个在容差内不变。深度至少为 17 时，去掉上限有 9 个比较恶化，最大 0.874%。计数口径在本轮外层评分前确定，变化幅度为补充描述 |
| 同骨干近邻方法 | 同目录 boundary_pcr_effects.csv、boundary_pcr_training.csv 与 boundary_pcr_manifest.json | 待核 |
| 文献 | submission_mathematics/references.bib | [35 条来源](../submission_mathematics/CITATION_VERIFICATION.md)，29 条通过 DOI 元数据交叉核对，6 条使用会议、预印本与软件来源 |

## 9. 最终自检

在定稿前逐项检查每段主旨、术语、引用覆盖、图文一致性、限制条件和读取难度。对照实际汇总逐一核验数值，对数学最坏情形的范围作单独检查。
