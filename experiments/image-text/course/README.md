> 这里保留原实验记录。公开版所含输入和可直接运行的检查见[归档说明](../README.md#复核)。

# 《数据结构》挑战性实验四 · 实验五提交代码

  
图文检索评估与空间关系核验

## 先运行复算

将整个压缩包解压，在含本文件的目录执行以下命令。推荐 Python 3.11 或更高版本。复算只依赖 NumPy，安装依赖后可断网运行，普通 CPU 即可。

```sh
python -m pip install -r requirements.txt
python -B reproduce.py
```

程序根据逐查询名次或逐题预测重新计算指标，与封存的汇总文件核对。最后输出 `PASS: all four experiment modules verified.` 即通过。程序不改写输入数据。请勿使用 Python 的 -O 模式。

## 演示内容与代码位置

| 内容 | 主要入口 | 可复核结果 |
|---|---|---|
| Flickr30K 双向检索、稳定排序、NDCG、配对重抽样 | 01_retrieval/exp5/metrics.py、experiment.py、stats.py | 文搜图 R@10，CLIP 4602/5000，SigLIP 2 为 4910/5000 |
| 同图两条参考句与一条困难负句 | 02_hard_cases/analyze.py、run.py | SigLIP 2 严格排序通过 98/150；对象互换 12/30 |
| 保留词汇、互换对象的负例训练 | 03_training/candidates.py、experiment.py、model.py | 96 张留出左右题，三个种子的 A 组为 48、46、47，B 组为 45、46、46 |
| 三尺度 45 窗口定位与有向坐标比较 | 04_spatial/results/spatial_verifier.py、vsr/vertical_verifier.py | 左右 109/200 → 151/200，上下 62/123 → 87/123 |

## 从一张照片运行局部核验

安装 PyTorch、transformers==4.57.3、Pillow、sentencepiece，并准备本地完整的 google/siglip-base-patch16-224 模型目录和自己的照片。例如：

```sh
python 04_spatial/results/spatial_verifier.py MODEL_DIR PHOTO.jpg "The orange is to the left of the laptop." --method local --device cpu
```

把 MODEL_DIR 与 PHOTO.jpg 换为实际路径。将 local 改为 contrast，即运行整图方向双问。

## 完整推理与训练

各目录的 README、protocol 和冻结清单记录对应的数据来源、样本选择、随机种子和原运行环境。01_retrieval/exp5 是双向检索实现，03_training 是两个负例训练条件的原始代码，04_spatial 还包括对照训练与 VSR 评测代码。完整重跑须另行准备有使用权限的数据和模型，按原脚本所需的文件布局配置路径。原服务器目录是历史记录；一键复算无需连接服务器。提交包包含代码、冻结协议及复算输入，原始数据集和大模型权重另行获取。
