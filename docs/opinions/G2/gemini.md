# G2 独立意见与方案：G2 之后这篇论文怎么定位（Gemini）

# 阶段一：独立思考与方案（先想，并留下记录）

## 独立性声明与阅读清单

- **独立性声明**：**阶段一提交并推送前未读其他 AI 对 G2 的任何方案**（未读 `docs/opinions/G2/claude.md` 及该目录下其他意见文件，未读任何 PR/issue 讨论或提交日志，也未读过 `docs/PROGRESS.md`、`docs/DECISIONS.md`、`docs/PAPER_STORY.md`、`docs/ARCHITECTURE.md`、`docs/revision/` 下的写作/作图任务书与计划，以及 `submission_mathematics/` 下的现有稿件）。本会话从零开始，仅基于下方所列事实材料独立推导。
- **阶段一实际读过的全部材料清单**（共 35 项）：
  1. `docs/opinions/G2/REQUEST.md`（已拉取最新 `main` 后复核）
  2. `AGENTS.md`（已拉取最新 `main` 后复核）
  3. 本地克隆的 `ai-workflow/skills/independent-opinion/SKILL.md`（以及此前访问的同源远程 URL 版本）
  4. 外部写作规范：`https://raw.githubusercontent.com/Casey-sketch-cyber/paperwrite/main/skills/research-paper-story-writing/SKILL.md`
  5. `fractional_motion_repair/protocols/mathematics_revision_protocol.md`
  6. `docs/revision/check_kernel_claims.py`（并本地运行核对全部输出）
  7. `fractional_motion_repair/results/revision/main_table.csv`
  8. `fractional_motion_repair/results/revision/kernel_hypotheses.csv`
  9. `fractional_motion_repair/results/revision/kernel_ablation.csv`
  10. `fractional_motion_repair/results/revision/kernel_ablation_summary.csv`
  11. `fractional_motion_repair/results/revision/bridge_ablation.csv`
  12. `fractional_motion_repair/results/revision/duration_response.csv`
  13. `fractional_motion_repair/results/revision/kernel_shape_fit.csv`
  14. `fractional_motion_repair/results/revision/kernel_shape_profiles.csv`
  15. `fractional_motion_repair/results/revision/efficiency.csv`
  16. `fractional_motion_repair/results/revision/efficiency_environment.json`
  17. `fractional_motion_repair/results/revision/baseline_test.csv`
  18. `fractional_motion_repair/results/revision/baseline_cap300_validation_summary.csv`
  19. `fractional_motion_repair/results/revision/baseline_convergence.csv`
  20. `fractional_motion_repair/src/fractional_models.py`
  21. `fractional_motion_repair/src/external_baselines.py`
  22. `fractional_motion_repair/src/kernel_shapes.py`
  23. `fractional_motion_repair/src/bridge_ablation.py`
  24. `fractional_motion_repair/src/kernel_test.py`
  25. `fractional_motion_repair/src/pilot.py`
  26. `fractional_motion_repair/src/fractional_screen.py`
  27. `fractional_motion_repair/src/baseline_train.py`
  28. `fractional_motion_repair/src/revision_metrics.py`
  29. `fractional_motion_repair/src/aggregate_main_table.py`
  30. `fractional_motion_repair/src/raw_suite.py`
  31. `fractional_motion_repair/src/kernel_inference.py`
  32. `fractional_motion_repair/src/baseline_convergence_gate.py`
  33. `fractional_motion_repair/src/run_suite.py`
  34. `fractional_motion_repair/src/kernel_diagnostics.py`
  35. git 标签 `v1-fractalfract-submission` 中的旧稿：`submission/manuscript_source/Fractional_Dance_Memory_FractalFract.tex`

---

## 零、从顶点往回推：这篇论文做到极致是什么样？

### 1. 这篇论文做到极致是什么样子？（让 MDPI *Mathematics* 审稿人觉得"非收不可"的形态）

对于 MDPI *Mathematics* 常规刊的审稿人，真正让人拍案叫绝的论文不是"又换了一个重型 Transformer 在某数据集上多降了 1% MPJPE"，而是同时满足以下四个标准的**干净、自洽、有反直觉洞见的应用数学研究**：

1. **核心数学对象极度清晰，理论与实验严丝合缝**：把 3D 骨架缺口修复提炼为一个**仅增 2,811 参数（+0.093%）的闭式双阶段数学算子**——输出端端点约束正交投影 `B3`（$P = I - \mathbf{1}\mathbf{1}^\top / L$ 累加）+ 输入端可见增量回火 Grünwald–Letnikov（GL）双向桥 `K5`。五条命题（P1–P4、P6）不是装饰性公式，而是**直接预测并解释实验现象**：P1 统一核族，P2 解释为何 `B3` 把边界速度跳变误差（`EVJ`）腰斩 >53%，P3 揭示有限均匀窗的盲区与零空间退化。
2. **提出一个颠覆直觉的科学新认知（`paperwrite` 强调的"新理解"）**：审稿人原本以为"长缺口需要未回火重尾长记忆核"，但本文用严格预注册 5 折群组交叉验证证明恰恰相反——**未回火重尾 GL 核（`B3_K3`）在所有条件上反而输给均匀窗（`B3_K1`）**，真正通吃局部长肢体遮挡（`L`）与全身体缺口（`W`）的，是**输出端点投影 `B3` + 强回火至亚帧平均滞后（0.04–0.52 帧）但保持全 97 阶严格正支撑的回火核 `K5`**。再由可见性重归一化公式给出漂亮解释：可见处靠 75.5%–97.4% 零滞后质量保锐度，缺口内靠严格正支撑消盲区且由最近左右边界指数级主导插值、不被远距陈旧动作污染！
3. **关键数学漏洞与 G2 质疑全部前置封死**：
   - 在核族层面，补上**可学习衰减率的纯指数核对照（`B3_K4_learnable`，固定 $\beta=1$，自由学 $\lambda$）**，把"分数阶幂律因子 $\beta < 1$ 与 $\lambda > 0$ 协同是否真正超越可学习短记忆指数核"彻底验证清楚，不留任何数学审稿人的致命攻击口；
   - 在系统与跨架构层面，**把 `B3` / `B3_K5` 算子直接挂载到全表最强外部基线 `Patch Transformer` 上**！如果挂载后能进一步压低 `Patch Transformer` 的 `EVJ` 甚至再降 MPJPE，论文就从"3M 老旧 TCN 在 `L` 上落后 853K `Patch Transformer` 4.84%"的被动防守，瞬间跃升为**"跨架构通用的轻量数学算子插件：既能大幅提升 TCN，又能赋能最强时空 Transformer 实现精度与边界连续性双冠"**；
   - 在真实性层面，补上**零重训的 AIST++ 2D 关键点置信度真实遮挡验证**与**真实数据上的 P3 盲区实测 + 位置/增量 DFA & local Whittle 动力学诊断**，完成"闭式定理 -> 预注册受控核族验证 -> 跨骨干插件通用性 -> 真实遮挡验证"的完整闭环。
4. **审稿人一眼能看懂的克制与诚信**：明确区分预注册确认性检验（H1–H3 全票通过）与事后探索性实验，所有已测基线如实列报但结构聚焦主线，适用边界清晰（离线/缓冲非因果修复），毫无夸大。

### 2. 要达到那个样子，最关键的突破口是什么？

有两个按投入产出比排序的决定性突破口：

- **第一突破口（认知与定位重构——零新增算力即可立竿见影）**：彻底抛弃两条死路——既不打"全系统绝对 MPJPE 刷榜战"（TCN 宿主已客观落后 `Patch Transformer` 4.84%），也不沿用旧稿"未回火长记忆幂律"故事（已被 `B3_K3` 证伪）；改为围绕 **"闭式双阶段算子（`B3` 端点投影 + `K5` 回火 GL 增量桥）+ 互补分工 + 缺口重归一化机制 + 边界运动学连续性（全神经最低 `EVJ`）"** 重写全文主线。
- **第二突破口（2 项低成本"破局/止血"新实验）**：
  1. **数学止血实验**：补 `B3_K4_learnable`（固定 $\beta=1$、自由学习 $\lambda$，与 `B3_K5` 同协议 8 轮微调），堵死"是不是只靠学大 $\lambda$ 就能赢、$\beta$ 根本没用"的最大数学审稿漏洞；
  2. **G2 破局实验**：先在单折快速测试 `Patch Transformer + B3`（零训练推理投影）与 `Patch Transformer + B3_K5`（轻量微调），若有效再扩 5 折——把最大的竞争对手直接变成我们算子的验证宿主。

### 3. 我的方案是什么？考虑过、但放弃了哪些路线，为什么放弃？

- **我的核心方案（一主干、两档落地）**：
  - **统一主干**：按"端点约束回火分数阶记忆算子：代数性质、机制解构与受控实证"定位投稿 MDPI *Mathematics* 常规刊；正文前 3 个实验节全部聚焦算子突破（桥消融 -> 核族 H1–H3 全胜 -> 回火重归一化机理），将 `main_table.csv` 7 个外部基线精简为最后一节的紧凑多维定位表（完整 10 条件与收敛审计入附录）。
  - **推荐巅峰档（增量代价低、中稿率最高）**：在现有数据之上，优先补做（1）`B3_K4_learnable`（必做）；（2）`Patch Transformer + B3/B3_K5` 先单折试探、有效扩 5 折；（3）零重训的 AIST++ 2D 置信度真实遮挡评估；（4）纯 CPU 的 AIST++ 真实数据 P3 盲区实测 + 位置/增量 DFA & local Whittle 诊断。放弃 LAFAN1 全套重训、`ignore_list` 重训（改零重训推理核查）与 256 帧窗口重训。
  - **保底快速档（若不扩跑 `Patch Transformer` 插件，或单折试探显示对 `Patch Transformer` 仅降 `EVJ` 不降 MPJPE）**：依旧完全支撑投 *Mathematics* 常规刊——牢牢守住"固定骨干上的轻量算子机理研究"边界，以 P1–P4/P6 + H1–H3 全通过 + 反直觉重归一化机理 + 全 10 条件神经最低 `EVJ` / `L` 最低骨长误差 / batch-32 算力显存优势为核心卖点，仅强烈建议仍补极便宜的 `B3_K4_learnable`。

- **考虑过、但明确放弃的 4 条路线及放弃原因**：
  1. **放弃路线 1：沿用旧稿（`v1-fractalfract-submission`）"未回火长记忆分数阶核仅帮长肢体缺口"的旧定位**。
     - 放弃依据：新数据已彻底证伪未回火 GL 核——`kernel_ablation_summary.csv` 中未回火 `B3_K3` 在 `L`（`0.213248` vs `0.212421`）和 `W`（`0.170056` vs `0.163760`）上全面输给均匀窗 `B3_K1`；`B3_K5` 学到的是平均滞后 `0.040–0.517` 帧、零滞后质量 `75.5%–97.4%` 的强回火核（`kernel_ablation.csv`）；且 `duration_response.csv` 显示增益在 `limb36`（`+7.329%`）最大、随后随缺口变长单调递减至 `limb96`（`+2.885%`）。死守旧故事等于拿已被实验推翻的叙事撞枪口。
  2. **放弃路线 2：隐藏或剔除 `patch_transformer` 和 `saits`，只保留赢了的基线包装成 SOTA**。
     - 放弃依据：直接违反科学诚信、`paperwrite` 的诚实原则以及 `mathematics_revision_protocol.md` 第 10 节报告规则；且审稿人必然要求对比现代时空 Transformer / SAITS 插补基线，隐瞒已有测试结果一旦被问及就是致命硬伤。
  3. **放弃路线 3：给当前 1D-TCN + `B3_K5` 解除 8 轮限制、强行扩训到 300 轮去硬刚 `patch_transformer` 的 `L` MPJPE**。
     - 放弃依据：首先违背冻结协议；其次从 `main_table.csv` 分关节误差看，`patch_transformer` 在 `L` 上的优势高度集中在远端关节（腕/踝 `9,10,15,16`：`0.33298` vs `0.35772`），源于 `external_baselines.py` 中 5 身体部位切分 + 2 层显式跨部位空间自注意力；而在近端关节（肩/髋 `5,6,11,12`）上 `B3_K5` 已经更低（`0.05778` vs `0.06182`），在无可见肢体可借的 `W` 上两者更是统计持平（`0.16058` vs `0.15960`，`-0.613%`，CI 跨零）。给平铺 51 通道的 1D-TCN 盲目加训练轮数很难弥补跨部位空间注意力结构差，还可能过拟合；不如直接把 `B3_K5` 挂载到 `patch_transformer` 上做插件验证，投入更小、格局高一个维度。
  4. **放弃路线 4：优先投入数周做 LAFAN1 第二数据集 + 256 帧窗口 192 帧缺口 + 不剔除 `ignore_list` 全量重训**。
     - 放弃依据：这三项算力与工程成本极高，但**没有一项直击 G2 的核心问题**——在第二个数据集上重跑 TCN 依然无法回答"为什么不用 `Patch Transformer`"，也回答不了"分数阶 $\beta$ 相比可学习指数核是否多余"；把窗口拉到 256 帧测 192 帧缺口更与 `K5` 亚帧滞后及 `duration_response.csv` 递减趋势背道而驰。

---

## 问题 1：这篇论文最有说服力的核心优势（突破点）是什么？用哪些结果支撑？

我认为最有说服力的核心优势由 **4 个互相咬合的突破点**组成（前 3 项为学术核心创新，第 4 项为关键运动学与工程支撑）；文末同时标出 **3 个切忌误判的伪优势**。

### 突破点 1：闭式双阶段算子构造与可证明的数学性质（直击 *Mathematics* 定位与旧稿"创新不足"拒稿原因）

旧稿（`v1-fractalfract-submission`）没有数学命题，只在输入侧使用 `B2` 式桥和固定范围的未回火 GL 核，仅在单一固定划分（221 条测试序列）的 `limb72` 上得 `+0.279%`，在全身体缺口反而倒退 `-2.718%`（32 帧）与 `-2.597%`（48 帧）。本轮升级为**输入端可见增量回火 GL 双向桥（`K5`）+ 输出端端点约束正交投影（`B3`）**的双阶段闭式算子（`fractional_models.py`），其 5 条闭式命题（P1–P4、P6）经 `docs/revision/check_kernel_claims.py` 数值核对全部通过：
- **P1（统一回火 GL 参数族与闭式矩）**：$\omega_k = a_k(\beta)e^{-\lambda k}$ 未截断时为负二项分布，总和 $(1-e^{-\lambda})^{-\beta}$、平均滞后 $\beta/(e^\lambda - 1)$、方差 $\beta e^\lambda/(e^\lambda-1)^2$；在单一连续族内统一了瞬时核（$\beta \to 0^+$）、均匀窗（$\beta=1,\lambda=0$）、指数核（$\beta=1,\lambda>0$）与未回火 GL 核（$\lambda=0, \beta\in(0,1)$）。
- **P2（端点投影与范数界）**：输出端点桥等价于对缺口内残差增量施加幂等正交去均值投影 $P = I - \mathbf{1}\mathbf{1}^\top/L$ 后再累加，解析保证两端点位置修正恒为零，并具备明确 $L_2$ 与 $L_\infty$ 上界。
- **P3（零空间与有限均匀窗的结构性退化）**：桥算子零空间为常数增量；$W$ 抽头均匀窗在长度 $g$ 缺口内的盲区帧数为 $\max(0, g + 3 - 2W)$。`check_kernel_claims.py` 给出精确退化比例：9 帧均匀窗在 `limb60–96` 上有 **75.0%–84.4%** 盲区帧，33 帧窗在 `limb72–96` 上有 **12.5%–34.4%** 盲区帧；而 97 帧均匀窗在合成随机游走 24–96 帧缺口中有 **65.0%–77.3%** 的帧取完全相同常数值、落入桥零空间。
- **P4 & P6（零泄漏与二阶差分表示）**：适配器严格仅依赖 $(M, M \odot X)$，无目标泄漏；全可见时 $(K-\delta)*d$ 化为二阶中心差分加权算子。

### 突破点 2：仅增 2,811 参数（+0.093%），在预注册 5 折 × 3 种子受控核族检验中全票通过 H1–H3 且 10/10 条件全胜

在 `mathematics_revision_protocol.md` 冻结的 1,363 条序列、197 个舞风+编舞组、每条件 8,974 窗口、3 训练种子、10,000 次聚类自助法（Holm 校正）下，`kernel_hypotheses.csv` 显示**全部预注册确认性假设 H1、H2a、H2b、H3 均通过**：

| 比较组 | 假设标签 | `L` (`limb60–96`) 增益与 95% CI | `W` (`temporal32–48`) 增益与 95% CI | Holm $p$ / 判定 | 来源 |
|---|---|---|---|---|---|
| `B3_K5` vs `B0`（`+2,811` 参，`+0.093%`） | **H1** | **+3.521%** `[2.954, 4.170]%` (`0.219558 -> 0.211829`) | **+7.862%** `[7.051, 8.736]%` (`0.174285 -> 0.160583`) | `0.0004` / 通过 | `kernel_hypotheses.csv` |
| `B3_K5` vs `B3_K1`（均匀窗 9/33/97） | **H2a / H3** | **+0.279%** `[0.194, 0.375]%` (`0.212421 -> 0.211829`) | **+1.940%** `[1.683, 2.210]%` (`0.163760 -> 0.160583`) | `0.0008` / 优效且远超 `-0.5%` 非劣效界 | `kernel_hypotheses.csv` |
| `B3_K5` vs `B3_K4`（滞后匹配指数核） | **H2b** | **+0.699%** `[0.579, 0.821]%` (`0.213319 -> 0.211829`) | **+5.754%** `[5.204, 6.312]%` (`0.170386 -> 0.160583`) | `0.0008` / 通过 | `kernel_hypotheses.csv` |
| `B3_K5` vs `B3_K0`（瞬时核） | G1 探索 | **+0.695%** `[0.544, 0.846]%` (`0.213310 -> 0.211829`) | **+6.710%** `[6.043, 7.407]%` (`0.172132 -> 0.160583`) | 拒绝等效（显著更优） | `kernel_hypotheses.csv` |

结合 `kernel_ablation_summary.csv` 与 `duration_response.csv`，**`B3_K5` 在全部 10 个测试条件上一致排在 9 个受控模型（`B0` 与 `B3_K0`–`B3_K7`）第 1 名，无任何退化**：
- 相对 `B0`：`limb24–48` 均值降 **+6.075%**（`0.156102 -> 0.146619`），`mixed` 降 **+5.061%**（`0.099780 -> 0.094730`）。
- 相对未回火固定 GL（`B3_K3`）：`L` 降 **+0.666%**（`0.213248 -> 0.211829`），`W` 降 **+5.571%**（`0.170056 -> 0.160583`）。
- 相对自由 97 抽头核（`B3_K6`）：`L` 降 **+0.408%**（`0.212697 -> 0.211829`），`W` 降 **+3.281%**（`0.166030 -> 0.160583`）。
- 相对单带回火核（`B3_K7`）：`L` 降 **+0.051%**（`0.211936 -> 0.211829`），`W` 降 **+0.490%**（`0.161374 -> 0.160583`），说明核心收益主要来自**回火机制**，多带在 `W` 上带来额外 `+0.49%` 稳定收益。
- **彻底反转旧稿硬伤**：从旧稿 `W` 上输给有限窗 `-2.718% / -2.597%`，翻转为本轮在 `W` 上反超均匀窗 `B3_K1` **+1.940%**（`temporal32`: `+2.058%`，`temporal48`: `+1.854%`）。

### 突破点 3：两个反直觉的机制新认知（全篇最具学术思想深度的发现）

1. **双算子的严格功能分工**（`bridge_ablation.csv` 内层验证 + `kernel_ablation_summary.csv` 测试集）：
   - 在**局部肢体遮挡 `L`** 上，仅加输入回火桥 `B2_K5` 相对 `B0` 几乎无增益（内层验证 **+0.027%**，`0.21720 -> 0.21714`；`EVJ` 几乎不变，`0.05730 -> 0.05692`）；把 P2 投影放到输出残差变成 `B3_K5` 后，`L` 骤升至 **+3.326%**（`0.20997`），`EVJ` 腰斩 **-53.7%**（`0.05730 -> 0.02652`）。测试集上 `B3_K0`（瞬时核+输出投影）单独拿走 `L` 总增益的 81%（`+2.846% / +3.521%`）。
   - 在**全身体缺口 `W`** 上正好反过来：`B3_K0` 仅比 `B0` 降 **+1.235%**，而仅输入回火桥 `B2_K5` 在内层验证 `W` 上已贡献 **+4.411%**，叠加 `B3` 后达到 **+7.482%**（测试集 `+7.862%`，`K5` 相对 `K0` 单独贡献 **+6.710%**）。
   - 结论：局部肢体缺口的瓶颈是**残差边界漂移与速度不连续**（由 `B3` 解决），全身体缺口的瓶颈是**缺口内部跨边界速度传播**（由 `K5` 解决），两阶段算子高度互补、缺一不可。

2. **反直觉的强回火重归一化机理**（`kernel_ablation.csv`、`kernel_shape_profiles.csv`、`fractional_models.py`）：
   - 全部 15 个 fold–seed 检查点高度一致地把 `B3_K5` 学到极强回火区间：
     - Band 1：$\beta = 0.0351 \pm 0.0031, \lambda = 0.6538 \pm 0.0998$，平均滞后 **0.040 帧**，零滞后质量 **97.39%**；
     - Band 2：$\beta = 0.1239 \pm 0.0098, \lambda = 0.4974 \pm 0.0804$，平均滞后 **0.201 帧**，零滞后质量 **88.84%**；
     - Band 3：$\beta = 0.2593 \pm 0.0188, \lambda = 0.4216 \pm 0.0670$，平均滞后 **0.517 帧**，零滞后质量 **75.53%**。
     （单带 `B3_K7` 亦收敛到同一区间：$\beta = 0.1175 \pm 0.0091, \lambda = 0.5337 \pm 0.0852$，平均滞后 `0.175` 帧，零滞后质量 `89.95%`。）
   - 与此同时，未回火重尾 GL 核 `B3_K3`（平均滞后 `17.6/32.0/41.9` 帧）全面输给 `B3_K1`（`L` 差 `-0.39%`，`W` 差 `-3.84%`）。
   - **背后的数学解释**（由 `masked_bidirectional_context` 的可见性重归一化决定）：在可见帧（$\nu_t = 1$）处，75.5%–97.4% 零滞后质量保留瞬时锐度，避免 `K2/K3/K4` 的远距过平滑；**在缺口内部（$\nu_t = 0$）**，归一化分母仅对可见滞后求和 $\sum_{k=0}^{96} w_k(\nu_{t-k} + \nu_{t+k})$，而 `K5` 在全部 97 阶上**严格为正**（无 `K0` 及 `K1` 9/33 帧带的 P3 盲区）且**陡峭单调衰减**（不落入 `K1` 97 帧带的常数零空间），因此重归一化后缺口内每一帧自动由**最近左右可见边界帧指数级主导**，实现从左边界速度到右边界速度的光滑过渡、不被 30–50 帧外的陈旧舞蹈动作污染。

### 突破点 4：跨全部神经基线的边界连续性（`EVJ`）、骨长一致性、训练稳定性与批处理效率（`main_table.csv` + `efficiency.csv`）

- **`endpoint_velocity_jump_error`（`EVJ`）在全部 10 个独立条件以及 `L`、`W` 上均为全部神经方法中最低**：
  - `L`：`B3_K5 = 0.02626`（低于 `patch_transformer = 0.02900` [-9.4%]、`bigru = 0.03467` [-24.3%]、`transformer = 0.04531` [-42.0%]、`B0 = 0.05655` [-53.6%]、`saits = 0.07713` [-66.0%，差近 3 倍]）；
  - `W`：`B3_K5 = 0.02444`（低于 `patch_transformer = 0.02651` [-7.8%]、`bigru = 0.02668`、`transformer = 0.03317`、`B0 = 0.03521`、`saits = 0.06602`）；
  - `mixed`：`B3_K5 = 0.00630`（低于 `patch_transformer = 0.00895` [-29.6%]、`transformer = 0.01156`、`bigru = 0.01650`、`saits = 0.05676` [差 9 倍]）。
  - （仅解析 $C^1$ 样条 `pchip` 在 `EVJ` 上略低，如 `L` 为 `0.02459`，但 MPJPE 暴涨 24.9%。）
- **骨长与一二阶运动学**：`L` 上 `bone_relative_error` 为全表 9 法最低（`0.06689` vs `patch_transformer = 0.06711`、`transformer = 0.06814`、`bigru = 0.07170`、`saits = 0.07247`、`B0 = 0.07279`）；`limb24–48` 均值骨长误差亦最低（`0.04879` vs `0.04881`）；`L` 与 `mixed` 的 `velocity_error`（`0.02428` / `0.01451`）和 `acceleration_error`（`0.01254` / `0.01206`）优于 `patch_transformer`、`transformer` 与 `saits`。
- **低种子方差与批处理算力**：`L` 上训练种子标准差 `0.00098` 为 `patch_transformer`（`0.00391`）的 1/4，`W` 上 `0.00084` vs `0.00320`；RTX A6000 部署模式（`cached_fused`）下 `B3_K5` 为 `0.787 GFLOP/win`、`0.367 ms/win`（batch 32）、`69.5 MiB` 显存，相比 `patch_transformer`（`1.420 GFLOP/win`、`0.416 ms/win`、`148.6 MiB`）省 44.6% GFLOP、省 53.2% 显存、批处理更快 11.6%。

### 必须主动排除的 3 个伪优势
1. ✗ **不是"长记忆幂律核胜出"**（`B3_K3` 输给 `B3_K1`；`B3_K5` 强回火至 `<0.52` 帧；`B3_K6` 受 GL 初值影响且 8 轮内未充分移动，精度劣于 `B3_K5` 与 `B3_K1`）。
2. ✗ **不是"总参数最少或 batch=1 最快"**（继承了双专家 TCN `B0` 的 `3.018M` 参数与 `9.19 ms` batch-1 延迟；真正轻量的是**算子自身 `+2,811` 参数 / `+0.093%`** 以及 **batch-32 吞吐/FLOP/显存**）。
3. ✗ **不是"全系统绝对 MPJPE 排名第一"**（`L` 上落后 `patch_transformer` 与 `saits`）。

---

## 问题 2：投 MDPI *Mathematics* 常规刊，题目、主张和整体定位应当怎么定？

### 1. 整体定位

遵循 `paperwrite`（"一文一核心故事、诚实划定边界"）并回应作者 2026-12-10 "突出核心突破、不把正文写成无重点的弱项清单"的诉求，整体定位应定为：

> **面向 3D 骨架缺口修复的端点约束回火分数阶记忆算子：代数性质、机制解构与受控实证研究（Operator-Theoretic Formulation, Mechanistic Analysis, and Controlled Empirical Study）**。

这一地位把论文从"与时空 Transformer 拼绝对 MPJPE 的深度学习打榜稿"，精准切换为 *Mathematics* 常规刊最欢迎的**应用数学算子与机制实证稿**：正文 80% 篇幅聚焦双算子命题（P1–P4、P6）-> 桥位置消融 -> 预注册核族 H1–H3 全胜 -> 反直觉强回火重归一化机理 -> 边界连续性 `EVJ` 优势；外部独立骨干对比作为后段紧凑的坐标定位节，清晰划定研究边界而非喧宾夺主。

### 2. 推荐题目（3 个备选 + 避坑词）

- **首推（最贴合 *Mathematics* 常规刊、准确无夸大）**：
  > *Endpoint-Constrained Tempered Fractional-Memory Operators for 3D Skeletal Motion Completion: Algebraic Properties and Controlled Empirical Analysis*
- **备选 2（更突出"回火 GL 增量桥 + 端点投影"具体数学对象）**：
  > *Tempered Grünwald–Letnikov Incremental Bridges with Endpoint Projection for Incomplete 3D Dance Skeleton Reconstruction*
- **备选 3（若后续补做 `Patch Transformer + B3_K5` 插件实验证实有效，可升级为通用插件视角）**：
  > *A Lightweight Endpoint-Constrained Tempered Fractional-Memory Operator for Continuous 3D Skeletal Gap Repair*
- **避坑词**：不用 `"Long-Memory"`（与 `<0.52` 帧平均滞后矛盾）；不局限为 `"Long-Duration Limb Occlusions"`（实际 `W` `+7.86%` 与 `limb24–48` `+6.08%` 增益大于 `L` `+3.52%`）；不写 `"State-of-the-Art"`。

### 3. 主张边界清单（核对 `mathematics_revision_protocol.md` 第 10 节与 `paperwrite`）

- **强硬主张**：
  1. 双阶段闭式算子（`B3` 输出端点投影 + `K5` 回火 GL 增量桥）及其 5 条闭式性质（P1–P4、P6）；
  2. 仅增 `+2,811` 参数（`+0.093%`），在 1,363 序列 / 197 编舞组 5 折交叉验证中通过全部预注册假设（H1、H2a、H2b、H3），10/10 条件全面胜过 `B0` 及 7 种对照核，并彻底消除旧稿 `W` 退化；
  3. 揭示 `B3`/`K5` 互补分工以及强回火核在缺口重归一化下"无盲区 + 边界主导 + 零过平滑"的反直觉数学机理；
  4. 全 10 条件取得所有神经方法最低边界跳变误差 `EVJ` 与 `L` 最低骨长误差，且在 `W` 上与 87–219 轮训练的 `Patch Transformer` 统计持平、batch-32 更省算力与显存。
- **不主张**：不声称在 `L` MPJPE 上全面超越独立时空注意力架构；不声称未回火长记忆有效或 `B3_K6` 独立证明了长记忆幂律；在未补做 `B3_K4_learnable` 前，不断言 `K5` 胜 `K4` 全部来自 $\beta < 1$ 而非可学习大 $\lambda$。
- **摘要与局限必须写明的边界**（兼顾 MDPI 200 词摘要限制与协议第 10 节）：非因果离线/缓冲修复；当前主要受控验证在 AIST++ 与给定 1D-TCN 宿主上完成；`L` 绝对 MPJPE 仍受限于无显式空间注意力的 1D-TCN 宿主与 8 轮微调预算，低于长轮训练的时空部位注意力模型（`Patch Transformer`）和 `SAITS`（但后者在 `W` 与 `EVJ` 上严重退化）。

---

## 问题 3：已经在测试集上评估过的各个基线（见 `main_table.csv`），论文里应当怎么呈现？

### 1. 原则：全部诚实报告，绝不删除或隐藏；通过结构降维与多维对照守住论文焦点

既不能违背学术规范和协议第 10 节藏起 `patch_transformer` 和 `saits`，也不能把 `main_table.csv` 放成 Table 1 让全文变成"打榜失败报告"。建议采用 **"主体后移 + 精简主表 + 分群机理剖析 + 附录托底"**：

1. **章节安排**：
   - 正文 **Sec 4.1–4.3** 完全服务于核心突破（桥消融 `bridge_ablation.csv` -> 预注册核族检验 `kernel_hypotheses.csv`/`kernel_ablation_summary.csv`/`duration_response.csv` -> 学到的核形状与重归一化机制 `kernel_ablation.csv`/`kernel_shape_profiles.csv`）。
   - **Sec 4.4** 设独立小节 *Contextual Comparison with Standalone Imputation Architectures and Efficiency Trade-offs*，作为全文坐标定位，篇幅克制紧凑。
2. **正文主表极度精简，细目全部入附录**：
   - 正文只放 1 张精炼表（9 行，按"传统无参插值 / 通用神经序列 / 专门时空插补 / 宿主与本文算子"分组），列项仅保留核心对照维：**参数量、实际训练轮数（`≤24+8` vs `61–219` 轮）、`L` MPJPE、`W` MPJPE、`L` EVJ、`W` EVJ、`L` Bone Err、Batch-32 GFLOP / ms（与显存）**。
   - 完整 10 个独立条件误差、411 序列毫米误差、逐关节误差、`baseline_convergence.csv`（60 次收敛审计）与 `baseline_cap300_validation_summary.csv` 全部放入 **Appendix / Supplementary**。
3. **分三群清晰解读（将劣势转化为结构洞见，切忌写成"抱怨不公平"）**：
   - **传统无参插值（`Linear`、`Hankel`、`PCHIP`）**：`B3_K5` 在 `L` 上领先 `+24.91%` 至 `+27.23%`，在 `W` 上领先 `+4.56%` 至 `+13.43%`；客观注明 `PCHIP` 凭解析 $C^1$ 连续性在 `EVJ` 上略低（`0.02459` vs `0.02626`），但牺牲近 25% 位置精度。
   - **通用序列基线（`BiGRU`、`Transformer`）**：`B3_K5` 在 `L` 上显著领先二者（`+3.36%` `[2.65, 4.07]%`、`+3.20%` `[2.22, 4.14]%`），在 `W` 上显著领先 `Transformer`（`+9.53%` `[8.45, 10.54]%`）且略优于 `BiGRU`（`+1.02%`，CI `[-0.55, +2.40]%` 跨零），`EVJ` 与 `L` 骨长误差全面占优。
   - **专门时空插补架构（`SAITS`、`Patch Transformer`）**：
     - **`SAITS`**：`L` MPJPE 领先 `B3_K5` 3.98%（`0.2037` vs `0.2118`），但在其他几乎所有关键指标上严重崩盘：`W` 落后 `B3_K5` **13.67%**（`0.1860` vs `0.1606`，不如线性插值），`mixed` 落后 **21.24%**，`limb24–48` 均值落后 **9.83%**，`EVJ` 高达 `0.07713`（`L`）/ `0.06602`（`W`）/ `0.05676`（`mixed`），是 `B3_K5` 的 **2.7–9.0 倍**！反面印证了缺少端点约束的插补模型会以严重边界撕裂和场景失衡为代价换取单一局部指标。
     - **`Patch Transformer`**：明确承认其 `L`（`-4.84%`）、`limb24–48`（`-7.96%`）与 `mixed`（`-5.40%`）的位置精度优势，并用三项硬证据客观剖析差异来源：（i）**显式跨部位空间注意力**（`external_baselines.py` 5 身体部位切分 + 2 层空间自注意力）使其在局部遮挡时能直接从可见部位恢复缺失远端关节——`main_table.csv` 逐关节均值直接证实其优势在远端腕/踝（`0.3330` vs `0.3577`），而在近端肩/髋 `B3_K5` 反超（`0.0578` vs `0.0618`），且无其他可见肢体可借的 `W` 上两者统计持平（`0.1606` vs `0.1596`，`-0.613%`，CI `[-1.845%, +0.553%]`，`temporal48` 上 `B3_K5` `0.18531` 略优于 `0.18534`）；（ii）**训练范式层级不同**（从头训练 `87–219` 轮、中位 `165` 轮，vs `≤24` 轮 1D-TCN 上仅微调 `7–8` 轮）；（iii）**多维互补**（`B3_K5` 全 10 条件 `EVJ` 更低、`L` 骨长误差更低、种子方差小 4 倍、batch-32 GFLOP 省 45% / VRAM 省 53%）。

---

## 问题 4：尚未做的实验（见 `REQUEST.md` "实验现状"）里，哪些值得做，哪些可以不做？是否还需要其他实验？

按投入产出比分级裁决——核心观点是：**有 2+1 项原列表之外的轻量新实验，其战略价值远高于原列表中几项高成本重训实验。**

### A. 强烈建议新增的 2+1 项高 ROI 实验

1. **【P0 必做 — 极低成本，堵死最大数学漏洞】可学习衰减率 $\lambda$ 的纯指数核对照（`B3_K4_learnable`：固定 $\beta=1$，自由学 3 带 $\lambda > 0$，同 8 轮协议）**
   - 依据：`B3_K4` 被强行锁在 $\lambda = 0.0536/0.0219/0.0078$（匹配未回火 `K3` 的 17.6–41.9 帧滞后），而 `B3_K5` 自由学到 $\lambda = 0.42\text{--}0.65, \beta = 0.035\text{--}0.259$（`kernel_ablation.csv`）。不跑 `B3_K4_learnable` 就无法区分"分数阶幂律因子 $\beta < 1$"与"仅仅放开 $\lambda$ 变大"的贡献。
   - 成本极低（1 个变体 × 5 折 × 3 种子 × 8 轮），需标注为 G2 后补充的事后控制实验。
   - **不确定性**：目前**不确定** `B3_K5` 是否显著胜过 `B3_K4_learnable`；但无论结果如何都能提前定准数学主张、避免被审稿人当场击穿。

2. **【P0/P1 强烈建议先试单折 — G2 真正翻盘的王牌】将 `B3` / `B3_K5` 算子挂载到 `Patch Transformer` 上（跨骨干插件验证）**
   - 依据：`B3`（零参数）与 `K5`（`+2.8K` 参数）数学上完全与 TCN 无关，而 `Patch Transformer` 的 `EVJ`（`L: 0.02900`, `W: 0.02651`）与 `L` 骨长误差（`0.06711`）均劣于 `B3_K5`。
   - 推荐低成本试探：先在已有 `Patch Transformer` 检查点做零重训 `B3` 输出投影测试，再在 1 个折上测试 `Patch Transformer + B3_K5` 轻量微调；若 MPJPE 进一步下降或 `EVJ` 大降且 MPJPE 不退化，则扩至全 5 折（明确标为事后跨骨干泛化实验）。
   - **不确定性**：实测前**不确定**挂载到 `Patch Transformer` 上能带来多大 MPJPE 增益（存在仅明显降 `EVJ` 而 MPJPE 持平的可能），故先单折试水。

3. **【P1 纯 CPU 零重训】在真实 AIST++ 测试窗口上实测 P3 均匀窗盲区与常数帧占比**
   - `check_kernel_claims.py` 末尾标明当前 `65.0%–77.3%` 常数帧比例仅基于随机游走合成信号。在真实 AIST++ 上实测几乎零成本，可直接补齐 P3 理论到真实数据的实证闭环。

### B. 对 `REQUEST.md` 中 5 项尚未做实验的裁决

| 尚未做的实验 | 裁决 | 优先级 | 依据与不确定性说明 |
|---|---|---|---|
| **1. 基于 AIST++ 2D 关键点置信度的真实遮挡评估** | **值得做** | **P1（推荐）** | 复用已有 AIST++ 与 5 折检查点，**无需重训**，直接化解"仅人工块状掩码"的最高频质疑。**不确定点**：已读材料未核实本地 AIST++ 是否已包含 2D 关键点置信度文件及对应缺失阈值定义，需先核查本地数据。 |
| **2. 长记忆诊断（DFA、local Whittle）** | **值得做（须换叙事角度）** | **P1（低成本推荐）** | 纯 CPU 统计计算，零重训。**关键转向**：不要用来硬凑"未回火长记忆"，而是对**原始位置轨迹 $X_t$** 与 **一阶速度增量 $d_t$** 分别估测标度指数，用于从数据动力学侧检验"为何作用于增量空间的核需要强回火"。具体标度数值目前**不确定**，需实测后据实写。 |
| **3. LAFAN1 第二数据集（骨架抽象 + 留一 5 折重训）** | **常规刊可不做** | **P2（可选，低 ROI）** | 需重写不同骨架拓扑配置并按受试者 5 折重训全套模型与基线，成本最高；且 LAFAN1 当前公开直链、体积及许可是否完全符合"公开、免注册、直连、体积不大"硬约束在本地**不确定**，需核实。对 G2 破局而言，**跨骨干（`Patch Transformer + B3_K5`）+ `B3_K4_learnable`** 的收益远大于跨数据集重复跑 TCN。 |
| **4. 不剔除 `ignore_list` 的全数据敏感性分析（需重训）** | **不做全量重训**（改零重训推理核查） | **不建议重训** | 仅为加入 45/1,408（3.2%）条官方标记有缺陷的序列就重训全部 5 折 × 3 种子 × 多模型，算力投入极大而无新意。因 `mathematics_revision_protocol.md` 第 2、9 节曾约定该项敏感性对照，建议改用**已有 5 折检查点对全 1,408 条序列做零重训推理核查**作为折中，并书面透明记录这一协议偏离。 |
| **5. 256 帧窗口下 96–192 帧缺口评估** | **明确不做** | **放弃** | 需改窗口与重训；且 `duration_response.csv` 已证明从 `limb36` 到 `limb96`，`B3_K5` 相对 `B0`（`+7.329% -> +2.885%`）与相对 `B3_K1`（`+0.566% -> +0.234%`）增益均单调递减，`K5` 学得平均滞后不足 1 帧。拉到 192 帧（3.2 秒）既不会支撑长记忆逆转，又远离本文优势区，ROI 极低。 |

---

## 问题 5：按你的定位，最大的拒稿风险是什么，怎么应对？

按致命程度排序列出 **5 个核心拒稿风险与对策**：

1. **风险 1（最直接）："`L` MPJPE 输给 `Patch Transformer`（-4.84%）和 `SAITS`（-3.98%），且总参（3.02M）是 `Patch Transformer`（853K）的 3.5 倍——提出这个算子有什么实用价值？"**
   - **应对**：题目、摘要、引言从一开始锁死"轻量数学算子机理研究"而非打榜；明确拆账算子增量（`+2,811` 参，`+0.093%`）与宿主 TCN 成本（`3.018M`）；用全 10 条件神经最佳 `EVJ`、`L` 最佳骨长误差、1/4 种子方差、batch-32 算力/显存优势及 `SAITS` 的 `W`/`EVJ` 崩盘构建多维护城河；**治本之策是执行 `Patch Transformer + B3/B3_K5` 插件实验**。
2. **风险 2（*Mathematics* 最容易一剑封喉的数学质疑）："`B3_K5` 零滞后质量 75.5%–97.4%、平均滞后 0.04–0.52 帧——这根本不是长记忆，而且没对比可学习 $\lambda$ 的纯指数核，凭什么说分数阶阶次 $\beta$ 有用？"**
   - **应对**：主动弃用"长记忆"标签，把强回火核的缺口重归一化机理（零滞后保锐度 + 全 97 阶严格正支撑消盲区 + 最近边界指数主导防过平滑，从而在 `W` 上赢 `K0` `+6.710%`）正面写成核心理论发现；**强烈建议补跑 `B3_K4_learnable`**，若不跑则必须在正文明确限定主张归属于统一回火参数族，不夸大 $\beta$ 的独立贡献。
3. **风险 3（重蹈 *Fractal and Fractional* "创新不足"覆辙）："`B3_K0` 已占 `L` 增益的 81%（+2.846% / +3.521%），`K5` 相对均匀窗 `K1` 在 `L` 上仅多 +0.279%——核心贡献是不是太单薄？"**
   - **应对**：绝不把 `B3` 降格为工程背景而孤注一掷押在 `+0.279%` 上！要把 **`B3` 输出投影 + `K5` 回火增量桥**立为一个统一双阶段算子整体提出，用 `bridge_ablation.csv` 和 `kernel_ablation_summary.csv` 证明严格互补（缺 `B3` 失 `L` 与 53% `EVJ` 降幅，缺 `K5` 失 `W` 达 `+6.710%` 相对 `K0`、`+1.940%` 相对 `K1`），配合 P1–P4/P6 完整命题与预注册 5 折统计框架，理论与实证厚度远超旧稿。
4. **风险 4（方法论与学术透明度雷区）："把 `B3_K6`（自由核）的幂律 AIC 胜出当独立证明，或隐瞒基线/未说明协议偏差（`ignore_list`、训练轮数差）。"**
   - **应对**：如实指出 `B3_K6` 从 GL 幂律初值仅微调 8 轮、精度差于 `B3_K5` 与 `B3_K1` 且 lag 96 上翘，反过来用于说明"2 参数回火 GL 比 97 抽头自由核具有更优的有限预算优化几何"；全部基线如实列报，严格区分确认性（H1–H3）与事后探索性实验，所有协议偏离书面透明说明。
5. **风险 5（泛化边界质疑）："单一舞蹈数据集 AIST++ + 纯合成块状遮挡 + 离线非因果。"**
   - **应对**：清晰界定离线/缓冲修复应用边界；强调 AIST++ 跨 10 舞风、197 独立编舞组、1,363 序列、8,974 窗口/条件的分组验证规模；通过低成本补做 **AIST++ 2D 置信度真实遮挡评估**化解"仅人工合成掩码"痛点，并在 Limitations 诚实交代跨非舞蹈动作域泛化留待后续工作。
