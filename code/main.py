import numpy as np  # 导入 numpy 包，在当前文件中命名为 np

# 把一个 int 标签转换成 one-hat 向量
# 0 -> [1, 0, 0]
# 1 -> [0, 1, 0]
# 2 —> [0, 0, 1]
def one_hat(iris_class):
    label_v = [0.0, 0.0, 0.0]
    label_v[iris_class] = 1.0
    return label_v

# 导入数据集
def load_dataset(path):
    # [] 是 python 的数组容器
    # python 的数组长度是可变的
    x = []
    y = []
    # {} 是 python 中的字典
    # 语法：
    # 变量名 = {
    #     键1 ：值1,
    #     键2 : 值2,
    #     ...
    # }
    label_map = {
        'Iris-setosa': 0,
        'Iris-versicolor': 1,
        'Iris-virginica': 2,
    }
    f = open(path) # 打开数据集文件
    for line in f.readlines(): # 逐行读取
        line = line.strip() # 移除前导和后置空白字符
        if not line: # 跳过空行
            continue
        line = line.split(',') # 把 line 分割成几部分，分割符是逗号
    
        sepal_length = float(line[0])   # 第一个特征
        sepal_width = float(line[1])    # 第二个特征
        petal_length = float(line[2])   # 第三个特征
        petal_width = float(line[3])    # 第四个特征
        iris_class = label_map[line[4]] # 标签
        
        feature = sepal_length, sepal_width, petal_length, petal_width
        x.append(feature) # 整合特征
        label_v = one_hat(iris_class)
        y.append(label_v)
    x = np.array(x) # 把数组转换成 numpy.array 方便进行矩阵运算
    y = np.array(y)
    return x, y

def softmax(z):
    # z: batch x num_classes
    z = z - np.max(z, axis=1, keepdims=True) # 为了数值稳定，防止指数爆炸
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

# 交叉熵损失
# yp: 预测概率向量
# y: 真实概率向量
def cross_entropy_loss(yp, y):
    yp += 1e-9 # 为了数值稳定，防止除零
    return -np.mean(np.sum(y * np.log(yp), axis=1))

# 前向传播：计算预测概率向量
def forward(x, W, b):
    z = x @ W + b # @是 numpy 的矩阵乘运算符，*是逐元素乘
    yp = softmax(z)
    return yp

# 误差反向传播
def backward(x, yp, y):
    batch_size = x.shape[0]
    dz = (yp - y) / batch_size
    dW = x.T @ dz
    db = np.sum(dz, axis=0)
    return dW, db

def predict(x, W, b):
    yp = forward(x, W, b)
    return np.argmax(yp, axis=1)

def accuracy(x, y, W, b):
    pred_label = predict(x, W, b)
    true_label = np.argmax(y, axis=1)
    return np.mean(pred_label == true_label)

def main():
    # 读取数据
    x, y = load_dataset('iris/iris.data')
    
    # 模型参数
    W = np.random.random([4, 3]) # W: features x num_classes
    b = np.zeros(3)              # b: num_classes

    # 超参数
    lr = 0.1     # 学习率
    epochs = 200 # 训练轮次

    # 训练
    for epoch in range(epochs):
        yp = forward(x, W, b)            # 预测概率向量
        loss = cross_entropy_loss(yp, y) # 交叉熵损失

        dW, db = backward(x, yp, y)      # 交叉熵损失关于参数的偏导数

        W -= lr * dW # 梯度下降更新参数
        b -= lr * db

        # 评估这一轮训练结果
        acc = accuracy(x, y, W, b)
        print(f'epoch={epoch:3d}, loss={loss:.6f}, acc={acc:.4f}')

    # 打印训练结果
    final_acc = accuracy(x, y, W, b)
    print('final accuracy:', final_acc)

if __name__ == '__main__':
    main()
