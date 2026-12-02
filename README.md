# CIFAR‑10图像分类运行说明
环境：Python3.14，PyTorch2.15（CPU）
依赖安装：
pip install torch torchvision matplotlib seaborn numpy scikit‑learn

运行命令：
python cifar10_classify.py

模型切换：修改代码头部 MODEL_SELECT 参数
0：基线CNN；1：CNN+CBAM；2：ResNet18预训练微调

输出说明：
1.output_imgs：保存loss曲线、混淆矩阵、错分样本、Grad‑CAM热力图
2.checkpoint.pth：模型断点权重文件
3.data文件夹：CIFAR‑10数据集
