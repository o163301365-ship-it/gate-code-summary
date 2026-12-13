# 预测层融合：训练脚本与汇总结果

这个压缩包只含本次比较的代码和汇总数字，供作者自行下载后上传。打包时没有上传到 GitHub 或 Zenodo。

## 包含

- `code/cyclic/`：父模型训练、门控训练、评分、权重提取、配对差值
- `code/hist_gp/`、`code/PredictionModule/`、`code/util/`：这些脚本实际调用的模型代码
- `code/figures/`：图 2–6 的绘图脚本
- `results/config/`：八折划分和训练设置
- `results/scores/`：切片、患者和队列的评分汇总
- `results/tests/`：门控权重和配对差值审计
- `results/figure_inputs/`：切片 71_2 上的门控权重网格，不是图像，也不是表达矩阵
- `figures/`：六张图的矢量 PDF

## 没有包含

- H&E 图像
- 空转计数和表达矩阵
- Wu 等已经公开的 Zenodo 19123188 里的任何文件。本稿只引用该记录，不在这里再发一份
- GigaPath、CTransPath 的预训练权重
- 模型检查点（约 9.4 GB）
- 预测数组（约 9.7 GB）
- 组织掩膜 `71_2.npy`。它来自来源切片的分区标注，不是本次的汇总表
- 论文 PDF 和投稿信

脚本里的绝对路径指向原来的训练机器。这个压缩包不能单独把实验重跑一遍，因为图像、计数和权重都不在里面。表 2、表 3 和图 2–6 的数字来自 `results/scores/per_patient.json`、`results/tests/gate_weight_summary.json` 和 `results/tests/paired_difference_audit.json`。

`code/PredictionModule/model.py` 和 `code/util/seed.py` 来自 HiST（Wei Li，MIT 许可）。同目录下的 `LICENSE` 必须和这两份代码一起上传。
