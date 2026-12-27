> 这里保留原实验记录。公开版所含输入和可直接运行的检查见[归档说明](../../README.md#复核)。

# GPU-V2 运行说明

先阅读 [实验报告](实验报告.md)。本包还保留运行日志、冻结哈希、使用的 GPU-V1 数据清单，以及 GPU-V2 实际权重和逐样本诊断。

运行 `python verify_results.py .` 可使用 Python 标准库复算核心指标与核对冻结哈希。原图和浮点特征缓存位于服务器，完整复现需要 GPU-V1 的同一目录和原始冻结 SigLIP 缓存。当前运行根为 `/root/gpu-v2-20261209/gpu-v2-20261209`，GPU-V1 数据和基线根通过 `GPU_V1_RUN_ROOT` 指定。将本目录的 `reference/` 加入 `PYTHONPATH`，或沿 Git 工作树结构提供同级 `gpu-v1-20261209/reference/siglip_model.py`。使用 `requirements-lock.txt` 对应的环境。

在新的独立目录运行下列命令。记录实际分配的 GPU UUID，保持 `CUDA_VISIBLE_DEVICES` 只有一张卡。原始执行命令和参数可在 `logs/` 核对。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
python encode_regions.py train
python encode_regions.py val
bash run_v2.sh
python transfer.py
```

`run_v2.sh` 先执行验证门槛，通过时才训练 Thinking，随后冻结权重和清单再提取测试裁剪。分离运行的 `transfer.py` 记录外部清单和基线哈希后，评估同一批 GQA 角色互换、What’sUp 和 SugarCrepe++ 题。保留三份已训练基础权重。没有产生 P4 权重。

`run/test_failures.json` 使用相同样本列出修正、退化和仍然错误的候选绑定。报告中的 MATCH 长尾分层依据训练框标签频次和验证框的相对面积计算。
