# deeplearn

个人机器学习 / 深度学习练习仓库。

当前内容：

## 1. SVM on Iris dataset (`svm_iris.py`)

- 使用 scikit-learn 自带的 Iris 数据集
- 仅使用前两个特征（sepal length, sepal width）做二维可视化
- 使用线性核 SVM 进行三分类
- 输出训练/测试集准确率与分类报告
- 绘制决策边界与支持向量，并保存为 `svm_iris_decision.png`

### 使用方法

```bash
# 创建并进入目录
mkdir deeplearn
cd deeplearn

# （可选）创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install scikit-learn matplotlib numpy

# 运行示例
python svm_iris.py
