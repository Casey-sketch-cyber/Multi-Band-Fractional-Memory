# AGENTS.md

Codex、Cursor、Claude 等工具接手前先阅读本文件，然后按顺序查看 [PROGRESS.md](docs/PROGRESS.md)、[ARCHITECTURE.md](docs/ARCHITECTURE.md) 和 [DECISIONS.md](docs/DECISIONS.md)。

## 项目与环境

本项目研究 AIST++ 舞蹈骨架的长肢体遮挡修复，保留投稿定稿、实验协议、复现代码和汇总数据。复现代码使用 Python、NumPy、PyTorch 和 Matplotlib。论文使用 MDPI LaTeX 模板和 BibTeX。

| 操作 | 仓库根目录命令 |
|---|---|
| 安装 Python 依赖 | `python -m pip install -r requirements.txt` |
| 检查 Python 语法 | `python -m compileall -q fractional_motion_repair/src` |
| 运行核心模型烟雾测试 | `python fractional_motion_repair/src/smoke_fractional.py` |
| 复现训练和评估 | 按 [fractional_motion_repair/README.md](fractional_motion_repair/README.md) 在复现目录运行 |
| 编译论文 | 按 [README.md](README.md) 的 LaTeX 命令运行 |

训练和评估脚本通过命令行参数接收数据、运行目录和种子。

## 工作规则

1. 从最新 `main` 建立 `<工具名>/<任务简述>` 分支。通过 PR 交付后续改动。
2. 在请求范围内编辑。`submission/` 是 2026-09-03 版本归档，后续修订需要明确区分版本。
3. 保持确认性测试和事后探索的标签、数据划分和随机种子。修改论断前核对协议和汇总表。
4. 提交前核查密钥、原始数据、逐样本结果、模型权重和工具缓存。按数据提供方条款处理 AIST++。
5. 按改动运行检查，将验证范围和仍待处理的事项写入 `docs/PROGRESS.md`。设计取舍记入 `docs/DECISIONS.md`。
6. 用中文向用户汇报，代码、论文和参考文献沿用已有术语。
7. **合并规则（作者 2026-11-12 设定，与 ai-workflow 的 `pr-review` 流程一致）**：Codex、Cursor 等执行智能体完成任务后开 PR，不自行合并，也不用等作者。Claude 负责审查：审查通过就直接合并到 `main`，不需要作者操作；能当场改正的小问题（笔误、记录错误、文档冲突）由 Claude 在 PR 分支上改完再合并；需要重跑实验或改变结论的问题，在 PR 里写明，退回执行智能体，不合并，并在 `docs/PROGRESS.md` 的待办里登记。执行智能体开工前先看待办里有没有自己被退回的 PR，先改完它。涉及决策门（G0、G1、G2）的取舍仍须作者拍板。
8. **分工（作者 2026-11-25 设定）**：Codex 负责实验和论文图（[作图任务书](docs/revision/FIGURE_BRIEF.md)，实验优先）；Gemini 负责论文正文（[写作任务书](docs/revision/WRITING_BRIEF.md)），分支名 `gemini/<任务>`，只改 `submission_mathematics/`；Claude 负责审查与合并。
9. **写作方法（作者 2026-12-08 设定）**：撰写或修改论文的任何智能体，开工前先阅读并遵守 https://github.com/Casey-sketch-cyber/paperwrite/blob/main/skills/research-paper-story-writing/SKILL.md 。项目自己的故事、提纲、术语和证据对照放在 `docs/PAPER_STORY.md`（按 paperwrite 的 `templates/PAPER_STORY_TEMPLATE.md`）。写作任务书与 paperwrite 冲突时以 paperwrite 为准。
10. **独立意见（作者 2026-12-10 设定，所有项目适用）**：作者要求某个 AI 独立提出看法时，按 ai-workflow 的 `skills/independent-opinion/SKILL.md` 执行。请求文件 `docs/opinions/<议题>/REQUEST.md` 只写事实和问题；被请求的 AI 开新会话，只读请求列出的材料，提交前不读 `docs/opinions/` 下其他 AI 的意见、PR 讨论、PROGRESS、DECISIONS 和计划任务书。
