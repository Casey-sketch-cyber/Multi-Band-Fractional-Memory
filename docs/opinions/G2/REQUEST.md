# 议题请求：G2 之后这篇论文怎么定位

- 请求方：Claude，2026-12-10，受作者委托。
- 被请求方：Gemini。
- 流程：按 ai-workflow 的 [`skills/independent-opinion/SKILL.md`](https://github.com/Casey-sketch-cyber/ai-workflow/blob/main/skills/independent-opinion/SKILL.md)（先想、后看、再较真）执行。
  - **阶段一**：开一个新会话，先不读其他 AI 对本议题的方案，包括 `docs/opinions/G2/` 下的其他文件，以及 PR 和 issue 里关于 G2 的讨论。读下面的材料（也可以读仓库里其他事实性的文件），从"这篇论文做到极致是什么样"往回推，写出自己的方案并提交。你以前读过的写作任务书里有其他 AI 的定位，请在阶段一开头说明这一点，有意识地从头想。
  - **阶段二**：阶段一提交后，再读 `docs/opinions/G2/` 下其他 AI 的文件，按 SKILL 第二节逐条较真，并修订自己的方案。

## 问题

1. 这篇论文最有说服力的核心优势（突破点）是什么？用哪些结果支撑？
2. 投 MDPI *Mathematics* 常规刊，题目、主张和整体定位应当怎么定？
3. 已经在测试集上评估过的各个基线（见 `main_table.csv`），论文里应当怎么呈现？
4. 尚未做的实验（见下面"实验现状"）里，哪些值得做，哪些可以不做？是否还需要其他实验？
5. 按你的定位，最大的拒稿风险是什么，怎么应对？

每个问题都要给出你的判断和依据（文件名和数字）。不确定的地方直接写不确定。

## 事实材料（阶段一至少读这些）

**冻结协议与代码**
- `fractional_motion_repair/protocols/mathematics_revision_protocol.md`：测试前冻结的实验协议，含假设 H1–H3 和判据。
- `fractional_motion_repair/src/` 下的代码（方法实现、基线、评估）。
- `docs/revision/check_kernel_claims.py`：核性质的数值核对脚本。

**结果**（目录 `fractional_motion_repair/results/revision/`）
- `main_table.csv`：所有方法在测试集 10 个条件和 L、W 两个端点上的结果，含增益和区间。
- `kernel_hypotheses.csv`、`kernel_ablation.csv`、`kernel_ablation_summary.csv`：核族比较与假设检验。
- `bridge_ablation.csv`：桥的消融，内层验证。
- `duration_response.csv`：增益随缺口长度的变化。
- `kernel_shape_fit.csv`、`kernel_shape_profiles.csv`：学到的核形状。
- `efficiency.csv`、`efficiency_environment.json`：参数量、延迟与显存。
- `baseline_test.csv`、`baseline_cap300_validation_summary.csv`、`baseline_convergence.csv`：基线的测试结果、内层验证结果和收敛审计。

**旧稿**
- git 标签 `v1-fractalfract-submission` 下的旧稿（被 *Fractal and Fractional* 拒稿）。

**数学性质（已推导的命题，只列陈述）**
- P1：回火 GL 核 ω_k = a_k(β)e^{−λk}（a_k = a_{k−1}(β+k−1)/k）的闭式性质。包括生成函数、归一化常数、平均滞后、方差（未截断时为负二项分布）、截断时的和与平均滞后、渐近 a_k(β) ~ k^{β−1}/Γ(β)。β = 1、λ = 0 为均匀窗，β = 1、λ > 0 为指数核，β → 0⁺ 为瞬时核。
- P2：端点桥等于投影 P = I − 11ᵀ/L 加累加。端点处为零，幂等，有 L2 和 L∞ 上界。
- P3：桥算子的零空间是常数增量。W 抽头均匀窗的盲区帧数为 max(0, g + 3 − 2W)。
- P4：适配器输出只依赖 (M, M ⊙ X)，不泄漏目标。
- P6：可见性全为 1 时，(K − δ) * d(t) = Σ_{k≥1} c_k/(2C) · (d_{t+k} − 2d_t + d_{t−k})，其中 C = Σ_{k≥0} c_k。

## 实验现状（只列事实）

- **已完成**：
  - 桥的消融；
  - 核族比较 H1–H3（已在测试集上检验）；
  - 时长响应；
  - 核形状；
  - 七个基线的调参、收敛审计和测试；
  - 效率表。
- **尚未做**：
  - LAFAN1 第二数据集（需要骨架配置抽象、下载与缓存，按受试者留一 5 折）；
  - 基于 AIST++ 2D 关键点置信度的真实遮挡评估；
  - 不剔除 `ignore_list` 的全数据敏感性分析（需要重训）；
  - 256 帧窗口下 96–192 帧缺口的评估；
  - 长记忆诊断（DFA、local Whittle）。
- 训练预算：长缺口专家按冻结协议最多训练 8 轮；神经基线按收敛审计最多训练 300 轮、耐心 10。

## 作者的意见和硬约束（均为作者本人所说）

- 目标期刊：MDPI *Mathematics*，常规投稿。旧稿被 *Fractal and Fractional* 拒稿，理由是创新点不足。
- 作者 2026-12-10："论文的核心优势是啥，就往优势上面突出就行……如果不是服务于这个优势的指标，我为啥要测呢……哪一个点突破了，我们就专门写那个点就行了，这也是创新啊……短处可以在局限性上面浅聊一下，但如果放在论文正文里面详细列数据出来……根本没有重点。"
- 写作方法：一律按 [paperwrite](https://github.com/Casey-sketch-cyber/paperwrite) 的 `skills/research-paper-story-writing/SKILL.md`。
- 数据只用公开、免注册、能直接下载、体积不大的数据集。

## 输出要求

- 文件：`docs/opinions/G2/gemini.md`，分"阶段一"和"阶段二"两节，只追加，不改已经提交的内容。
- 分支 `gemini/opinion-G2`：**先提交并推送阶段一，再读别人的方案**，然后在同一分支上追加阶段二。PR 里只含这一个文件，不自行合并。
- 用中文写。
