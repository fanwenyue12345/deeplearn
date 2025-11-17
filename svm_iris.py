# svm_iris.py
# --source .venv/bin/activate--------------------------
# 一个简单的 SVM 例子：
# - 使用 sklearn 自带的 Iris 数据集
# - 选取前两个特征做 2D 可视化
# - 用线性核 SVM 进行分类
# - 打印训练/测试准确率和分类报告
# - 画出决策边界 + 训练点 + 支持向量
# ----------------------------

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


def main():
    # 1. 加载数据集（Iris 一共 150 个样本，3 类，每个 4 个特征）
    iris = datasets.load_iris()
    X = iris.data[:, :2]   # 这里只用前两个特征：sepal length, sepal width
    y = iris.target        # 0, 1, 2 三个类别

    # 2. 划分训练集 / 测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        random_state=0,
        stratify=y
    )

    # 3. 标准化（非常重要：SVM 对特征尺度比较敏感）
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)

    # 4. 建立 SVM 分类器（线性核）
    #    C 是惩罚系数：越大越不愿意出错，间隔可能更小
    clf = SVC(kernel="linear", C=1.0, decision_function_shape="ovr", random_state=0)
    clf.fit(X_train_std, y_train)

    # 5. 打印性能指标
    train_acc = clf.score(X_train_std, y_train)
    test_acc = clf.score(X_test_std, y_test)
    print(f"训练集准确率: {train_acc:.3f}")
    print(f"测试集准确率: {test_acc:.3f}")

    y_pred = clf.predict(X_test_std)
    print("\n分类报告：")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # 6. 画出决策边界（只在训练集范围内画）
    x_min, x_max = X_train_std[:, 0].min() - 1, X_train_std[:, 0].max() + 1
    y_min, y_max = X_train_std[:, 1].min() - 1, X_train_std[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.predict(grid_points)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(6, 5))

    # 决策区域（不同颜色代表 SVM 判定的不同类别）
    plt.contourf(xx, yy, Z, alpha=0.3)

    # 训练样本散点图
    colors = ["C0", "C1", "C2"]
    for i, color, label in zip([0, 1, 2], colors, iris.target_names):
        mask = (y_train == i)
        plt.scatter(
            X_train_std[mask, 0],
            X_train_std[mask, 1],
            s=40,
            edgecolor="k",
            label=f"train: {label}",
        )

    # 支持向量（clf.support_vectors_ 已经是标准化后的坐标）
    sv = clf.support_vectors_
    plt.scatter(
        sv[:, 0], sv[:, 1],
        s=80,
        facecolors="none",
        edgecolors="k",
        linewidths=1.5,
        label="support vectors",
    )

    plt.xlabel("sepal length (standardized)")
    plt.ylabel("sepal width (standardized)")
    plt.title("SVM on Iris (linear kernel, 2 features)")
    plt.legend()
    plt.tight_layout()

    # 保存图片
    plt.savefig("svm_iris_decision.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
