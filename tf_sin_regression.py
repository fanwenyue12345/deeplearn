# tf_sin_regression.py
# --------------------------------------
# 用 TensorFlow / Keras 拟合 y = sin(x)
# 演示：
# 1. 构造一维回归数据集
# 2. 搭建一个简单的全连接神经网络
# 3. 使用 MSE 损失训练
# 4. 可视化预测效果并保存图片
# --------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf


def build_dataset(n_samples=1024, noise_std=0.1, seed=0):
    """构造训练数据：x ~ Uniform[-2π, 2π], y = sin(x) + 噪声"""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2 * np.pi, 2 * np.pi, size=(n_samples, 1))
    y = np.sin(x) + rng.normal(0.0, noise_std, size=(n_samples, 1))
    return x, y


def build_model():
    """构建一个简单的全连接网络"""
    model = tf.keras.Sequential([
        # 输入是一维 (1,) 的标量 x
        tf.keras.layers.Input(shape=(1,)),
        # 隐藏层：64 个神经元 + ReLU
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        # 输出层：1 个神经元，线性激活，用于回归
        tf.keras.layers.Dense(1)
    ])

    # 选择优化器和损失函数
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],  # 再监控一个 MAE（平均绝对误差）方便看
    )
    return model


def main():
    # 1. 构造数据集
    x, y = build_dataset(n_samples=1024, noise_std=0.1, seed=0)

    # 划分训练集 / 测试集（简单 8:2 划分）
    n_train = int(0.8 * x.shape[0])
    x_train, y_train = x[:n_train], y[:n_train]
    x_test, y_test = x[n_train:], y[n_train:]

    # 2. 构建模型
    model = build_model()
    model.summary()  # 打印网络结构，帮助理解每一层

    # 3. 训练模型
    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=200,
        batch_size=32,
        verbose=0,  # 想看训练过程可以改成 1
    )

    # 4. 在更密集的网格上做预测，方便画出平滑曲线
    x_plot = np.linspace(-2 * np.pi, 2 * np.pi, 400).reshape(-1, 1)
    y_true = np.sin(x_plot)
    y_pred = model.predict(x_plot)

    # 5. 画图：真实曲线 + NN 拟合曲线 + 训练数据点
    plt.figure(figsize=(7, 5))
    plt.plot(x_plot, y_true, label="true sin(x)", linewidth=2)
    plt.plot(x_plot, y_pred, label="NN prediction", linewidth=2, linestyle="--")
    plt.scatter(x_train, y_train, s=10, alpha=0.4, label="train samples")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("TensorFlow: Fit y = sin(x)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("tf_sin_regression.png", dpi=300)
    plt.show()

    # 6. 打印最终在测试集上的损失
    test_loss, test_mae = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test MSE: {test_loss:.6f}, Test MAE: {test_mae:.6f}")


if __name__ == "__main__":
    # 让 TensorFlow 在 CPU/GPU 上自动选择设备
    print("TensorFlow version:", tf.__version__)
    main()
