# CSRL 外眼病变少样本识别实验代码

本文使用与天津市眼科医院合作整理的外眼病变临床照片数据集（external ocular lesions），共 3,303 张照片，涵盖 22 类病变。训练集、验证集和测试集分别包含 12、5、5 类，对应 2,818、187、298 张照片。

本套代码对应 3-way 3-shot 和 3-way 5-shot，每个任务每类 15 张查询图像，每种设置正式测试 2,000 个任务。

## 方法和入口

- run_experiments.py 负责依赖调度、训练、评估和成绩汇总。
- code/train_stage1_ddp.py 训练 ProtoNet 和 Dual 两个编码器。code/train_primary_ddp.py 训练主分类器。
- code/main_method.py 包含跨阶段匹配、BCAA、双向空间关系、整图原型融合、五路辅助评分和选择性修正。code/run_main_method.py 在验证集校准并在测试集评估。code/episode_feature_cache.py 提供特征缓存。
- external/ 包含 DN4、FRN、DeepEMD、FEAT、MSENet、RelationNet、TRNA、DSN、CTX、Label Propagation、DeepBDC、QSFormer、HELA-VFA 的统一适配实现及训练脚本。
- npj/paper_backbone_linear_probe.py 包含 DenseNet121 与 EfficientNetV2-S 两个特征提取器及支持集岭分类器。EfficientNetV2-S 是本项目对原论文骨干的适配。
- 16 项对比方法包括上述 13 项、两个骨干模型和独立训练的 ProtoNet。ProtoNet 在主方法测试时按同批任务评估。

## 运行条件

建议在 Linux 或 WSL 的 Python 3.10 以上环境运行。安装与 GPU、驱动匹配的 CUDA 版 PyTorch 和 torchvision。原 5080 的正式运行记录为 torch 2.12.1+cu130、torchvision 0.27.1+cu130。其他依赖见 requirements.txt。若运行 tests/ 下的原始测试，另装 pytest。

本压缩包只含代码、说明和输入校验清单。重新训练时，将原数据集目录复制到本包的 data 目录下，将复制后的文件夹命名为 external_ocular_lesions。把原项目的 weights 文件夹复制到 run_experiments.py 同级。保留数据集内的图片、类别文件和划分清单，目录如下。

    data/external_ocular_lesions/
        base/
        val/
        test/
        classes.txt
        dataset_manifest.json
    weights/
        densenet121-a639ec97.pth
        efficientnet_v2_s-dd5fe13b.pth
        torch/hub/checkpoints/resnet18-f37072fd.pth

在解压后的项目根目录内依次执行以下命令。

    python -m pip install -r requirements.txt
    python run_experiments.py check
    python run_experiments.py all --jobs 2

check 会读取 reference/DATA_WEIGHTS_SHA256SUMS.txt，校验原数据及预训练权重。all 会依次完成所有实验，--jobs 2 允许独立阶段双进程并行。也可单独选择一组执行。

    python run_experiments.py main
    python run_experiments.py fewshot
    python run_experiments.py npj

短流程验证用 python run_experiments.py all --smoke 。正式训练需要 CUDA。已有输出时，原调度器会跳过完成的阶段。另起一轮可加 --run-dir runs/new_run 。

## 成绩位置

- runs/full/main_method/evaluation/final_3.json 和 final_5.json 分别对应 3-shot 和 5-shot。protonet_reference 对应 ProtoNet，primary_only 对应 CSRL-primary，main_method 对应 CSRL-correction。
- runs/full/comparison.csv 由原脚本生成，收录完整主方法和 15 项外部对比方法。读取全部 16 项对比成绩时还需使用上述 JSON 的 protonet_reference 字段。
- runs/full/logs/ 保存各阶段运行日志。
