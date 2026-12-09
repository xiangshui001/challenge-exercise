# GPU-V1 复现说明

本包包含一次单卡 BF16 运行。主试验使用 GQA 官方场景图和 Visual Genome 原图，为 Oracle-assisted。训练和测试输入提供候选框及查询谓词，框类别、颜色、角色目标和连边标签只用于训练监督和评估。两跳任务给定谓词节点集合，要求预测角色与结构节点间的连接。A 是原始冻结 SigLIP 的完整图文打分，角色槽位、实体分类和两跳连边指标对 A 不适用。B、C1、C2、C4、C8 加载同一个 checkpoint。

## 实现

- SigLIP-base patch16-224，固定 revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`。两侧编码器完全冻结。每图缓存 196×768 Patch Tokens，每个查询谓词缓存 64×768 Text Tokens，正文掩码只用于结构词表示。G0 验证原生池化输出与既有编码器一致。历史定向训练复用了末层及原生池化，并以缓存做等价性检查。本次复用的是原始 SigLIP 编码器及缓存核验方法，训练参数为独立适配器。
- 实体节点由候选框几何、基于 Patch 的软局部汇聚、类别投影和颜色投影组成。结构节点由谓词 Token 和独立槽位向量生成。每轮保留指向有效候选的分布。图中的第三角色能指向实体或其他结构节点。槽位顺序随机扰动，模型输入不含金标连边。
- 首轮把实体局部特征和关系条件的全图 Patch 重读结果合并。后续轮使用共享 GRU 更新，并把初始结构表征输入每轮更新。NLP Thinking V3.1 的 `ThinkingAlbert.encode_steps` 直接递归运行 ALBERT 的共享层组并支持输入回注，张量与掩码面向语言 Token。本次沿用共享迭代和初始表征回注的设计，更新器按两类节点、角色分布和视觉证据重新实现。CPU V4 的已知噪声似然、固定阈值和 Monte Carlo 求解器均未用于 GPU 模型。结构打分由角色指向和节点类别概率计算。
- G1 单边角色初始化。G2 以 1–4 轮训练，每三步抽取一个两跳批次。最终 checkpoint 取验证集严格角色匹配率与严格两跳匹配率之和最高的一次，平局取先到者。G3 测试 1、2、4、8 轮，冻结之后才提取测试特征与打分。8 轮是训练范围外推。

## 数据边界

- GQA 官方训练图按图像 ID 模 8 划分训练池和验证池，官方验证图作为本试验内部测试。候选框按有效尺寸筛选，并用固定种子打乱再截断至 32 个。下载时验证尺寸、编码字节和 RGB 像素哈希。各划分排除了相同 RGB 像素的重复图，未做 GQA 内部近重复的穷尽检索。
- 预先保留五组有序谓词组合。训练和验证不使用它们的两跳查询，单个谓词仍可出现。GQA 主测试保持原取样，额外补取最多 48 个真实图像上的保留组合，只进入合并保留组合指标。
- What’sUp Controlled-A 使用官方图文题。模型 B/C 用 31 个按坐标固定的多尺度网格区域，属于固定候选区域的迁移测试。两幅图同一组物体，左右或上下相对关系构成四格。严格四格要求两个图像方向比较和两个文本方向比较都成立，平局计错。
- SugarCrepe++ 使用已有 swap_att 标注和图片缓存。A 对全部可用题评估，结构模型评估原句与负句仅互换两个颜色词且相邻实体词可按预设规则提取的样本。该子任务使用局部类别和颜色绑定，B/C 共用实体读出。缺图和疑似 GQA 重复图在测前剔除。检查依据是 RGB 像素哈希和 dHash 汉明距离 ≤4，仍可能遗漏裁切等近重复。
- Winoground 官方分发需要授权，已有两台服务器未找到可用缓存，因此没有产生该数据的分数。
- 抽检训练图的接触表包含明显噪声或难以复核的例子。图 2335772 的 `windows above clock` 框中心方向与标签冲突，图 2379346 的 `animal on water` 存在语义歧义，图 2374161 的袜子目标很小。保留公共标注与原始实验规则，结果按标注一致性解释。

## 运行与验证

[实验报告](report.md)包含正式结果与局限。公开版附冻结配置、模型代码、训练曲线、摘要指标以及无原始样本 ID 的记分记录。使用 Python 3 运行 `python replay.py` 可复算主指标。这是保存结果复算。训练和推理复现需要另行取得下列数据和 SigLIP 权重。

1. 将 GQA 官方 `sceneGraphs.zip` 存为 `data/official_sceneGraphs.zip`。运行 `python prepare.py plan data/official_sceneGraphs.zip -`、`python prepare.py download`、`python held_supplement.py`。
2. 将 What’sUp Controlled-A 标注和图像包分别存为 `data/controlled_images_dataset.json` 和 `data/controlled_a.tar.gz`。在 `data/sugarcrepe_pp` 准备 `swap_att.json` 和 `images/`，也可通过 `GPU_V1_SUGAR_DIR` 指定缓存。数据来源见实验报告。
3. 参照 `requirements-lock.txt` 配置 CUDA Python 环境，缓存上文固定版本的 SigLIP。将 `CUDA_VISIBLE_DEVICES` 指向获分配的单卡，执行 `bash launch.sh` 和 `bash evaluate.sh`。可用 `GPU_V1_PYTHON` 指向该环境的 Python。
4. 服务器实现与这里的模型和配置相同。发布时将服务器专有路径和 GPU 标识参数化。原图、原始预测、完整日志和权重保存在实验包。
