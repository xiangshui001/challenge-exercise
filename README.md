# challenge-exercise

**[图文实验完整索引](experiments/image-text/)** · [17 页课堂讲稿](experiments/image-text/talk/) · [离线复核](experiments/image-text/check.py)

归档按实验五、结构绑定、GPU 诊断、十轮专家路由和 SceneProp 案例组织，保留失败对照、数据范围与复核条件。下文保留早期 M0 阶段的计划和记录。

## 当前主线：M0｜先验证视觉语言模型的语义关系问题是否成立

**研究问题**：模型是否会系统性混淆“同义改写、方向性蕴含、冲突、视觉证据不足和义项歧义”？辞书中的义项与有类型的关系能否提供超过普通释义文本的独立帮助？

### 按实验查找材料

| 实验 | 入口 | 阅读提示 |
| --- | --- | --- |
| 实验五与图文结构绑定 | [完整索引](https://github.com/xiangshui001/challenge-exercise/tree/4d5f9fc151ca5b3f192038e813dc78ea198fbce1/experiments/image-text)、[课堂讲稿](https://github.com/xiangshui001/challenge-exercise/tree/4d5f9fc151ca5b3f192038e813dc78ea198fbce1/experiments/image-text/talk)、[复核脚本](https://github.com/xiangshui001/challenge-exercise/blob/4d5f9fc151ca5b3f192038e813dc78ea198fbce1/experiments/image-text/check.py) | 来自 [PR #12](https://github.com/xiangshui001/challenge-exercise/pull/12) 的固定版本，含独立测试与多轮路由对照 |
| GPU 初步实验 | [V1 报告](https://github.com/xiangshui001/challenge-exercise/blob/93b87c294eb0dd32b45135a92720d4d0dd0d2b2c/results/gpu-v1-20261209/report.md) | [PR #11](https://github.com/xiangshui001/challenge-exercise/pull/11) 保留早期配置与诊断 |
| M0 视觉证据 | [原图、错配图和无图对照](docs/m0-grounding/README.md) | [PR #8](https://github.com/xiangshui001/challenge-exercise/pull/8) 和 [PR #9](https://github.com/xiangshui001/challenge-exercise/pull/9) 另存语义诊断与敏感性分析 |
| SigLIP 基线 | [PR #3](https://github.com/xiangshui001/challenge-exercise/pull/3) 和 [PR #5](https://github.com/xiangshui001/challenge-exercise/pull/5) | 旧验证集成绩与实验五独立测试分开读取 |

下文记录 M0 阶段的研究目标与实验条件。

**本阶段不训练新模型，不预设实验结果，不采集或生成新图片。** 先复用公开基准、现成模型和人工核验，得到能够复算的问题诊断报告。A/B 级论文是长期目标，不是本轮成果承诺。

- **[M0任务与验收](docs/18_M0_TASKS.md)**：Astra/Codex 当前的执行入口，四阶段及停止条件
- **[M0实验协议](docs/17_M0_PROBLEM_VALIDATION.md)**：数据、指标、对照、语义干预、泄漏风险
- **[M0文献与数据入口](docs/19_M0_SOURCES.md)**：应优先使用的官方来源
- **[AGENTS.md](AGENTS.md)**：仓库协作约定

### 2026-11-22 图文证据核查

200 张探索图和 150 张确认图的原图、错配图及无图对照已完成。在确认批中，Qwen 对 42 条基准困难描述答 Yes。其中 18 条属于对象互换，助手逐图初审判定 16 条有明确画面反证、2 条证据不足。42 条的独立人工复核仍待完成。下一阶段的同场景成对图片已准备 5 对实拍示意，模型尚未运行。[实验结果和复算入口](docs/m0-grounding/README.md) · [同场景实验方案](docs/m0-grounding/paired-study.md)

### 现有资产与状态（2026-11-02 核对）

- main 保留原实验五基础 CLI、CPU 测试与指标代码；**PR #4 已合并**，修复 Flickr30K 原始验证集 1014 图 / 5070 描述的审计，正式 test 为 1000 图 / 5000 描述。
- **PR #3**：SigLIP-base 训练框架与接口小试，尚未合并；与 PR #4 存在合并冲突。
- **PR #5（草稿）**：依赖 PR #3，包含 SigLIP-base S0 的真实服务器试验记录：2026-10-16 在 1014 图 / 5070 文本的完整 **验证集** T2I R@10=0.958383、R@1=0.756016。**这不是独立 test，且原始大文件/逐查询预测保存在服务器上；不能冒充最终结果。** 该 PR 暂不强行合并。
- 原开题重排路线与之后的 SigLIP-base 微调探索均保留为**历史和可复用资产**。当前 M0 优先于微调、Qwen 重排和全新双塔训练。任何路线切换应说明理由与证据。

### M0 的最低交付

1. 复核 SugarCrepe++、SNLI-VE/e-SNLI-VE、Visual-WSD，Winoground 可作补充；固定探索性样本清单和人工标注规则。
2. 完成至少一个现成双编码器基线，力争增加一个独立强模型对照；保存逐样本分数、输入身份和错误类型。
3. 在同一批固定样本上，比较 **无知识 / 等信息量普通释义 / 带类型的义项关系**，配合移除图片、替换图片或打乱关系的控制；先不训练。
4. 写出 **有证据支持的问题、哪些没有证实、下一步应该训练什么**，包括负结果。

严禁把不同基准的数值硬平均，禁止根据模型输出来回改测试样本或标注。无结果位置保持“未运行”，不能填预测成绩。

### 历史资料

- [原课程实验开题报告](docs/02_PROJECT_PROPOSAL.md)、[检索评测协议](docs/03_EXPERIMENT_PROTOCOL.md)、[基础版运行说明](docs/10_RUNNING_BASELINE.md)、[Flickr30K 服务器数据准备](docs/12_DATA_PREPARATION.md)。
- [旧版研究与顶会文献](docs/01_LITERATURE_REVIEW.md)、[原任务交接](docs/09_HANDOFF.md)、[参考资料](references/SOURCES.md)。
- [PR #3](https://github.com/xiangshui001/challenge-exercise/pull/3) · [PR #4 已合并](https://github.com/xiangshui001/challenge-exercise/pull/4) · [PR #5 待整合](https://github.com/xiangshui001/challenge-exercise/pull/5)。

### 安全与复现

仓库公开：不提交图像数据、受限原文、模型权重、API 密钥、未审查的大型原始日志。记录数据授权、划分、模型 revision、完整样本 ID、随机种子、依赖、命令、设备、费用/时间。数据缺失或不可访问时要报告缺口，不绕开权限或偷偷换数据。