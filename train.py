import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os
import pandas as pd
from PIL import Image
import densenet
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
from densenet import DenseNetWithLSTM
from sklearn.metrics import roc_curve, auc

class CustomDataset(Dataset):
    def __init__(self, img_dir, label_file, transform=None):
        self.img_dir = img_dir
        self.transform = transform

        # 读取标签文件
        self.labels = pd.read_excel(label_file)

        # 过滤掉不存在的图片
        self.valid_data = []
        for idx, row in self.labels.iterrows():
            img_name = os.path.join(self.img_dir, row[0])
            if os.path.exists(img_name):
                self.valid_data.append((img_name, row[1]))

        print(f"有效样本数：{len(self.valid_data)}")

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, idx):
        img_name, label = self.valid_data[idx]
        image = Image.open(img_name).convert('L')  # 'L' 模式用于灰度图像

        if self.transform:
            image = self.transform(image)

        return image, label

def plot_auc_curve(fpr, tpr, auc_score, epoch):
    plt.figure()
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'AUC = {auc_score:.2f}')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve at Epoch {epoch}')
    plt.legend(loc="lower right")
    plt.show()


def plot_accuracy_curve(train_accuracies, test_accuracies, epochs):
    plt.figure(figsize=(10, 6))  # 设置图像大小
    plt.plot(epochs, train_accuracies, label='Train Accuracy', color='blue', marker='o', markersize=3, linestyle='-',
             linewidth=2)
    plt.plot(epochs, test_accuracies, label='Test Accuracy', color='green', marker='x', markersize=3, linestyle='--',
             linewidth=2)

    plt.xlabel('Epoch', fontsize=14)  # 设置x轴标签和字体大小
    plt.ylabel('Accuracy (%)', fontsize=14)  # 设置y轴标签和字体大小
    plt.title('Train and Test Accuracy Over Epochs', fontsize=16)  # 设置标题和字体大小

    plt.legend(loc='best', fontsize=12)  # 设置图例位置和字体大小
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, color='gray')  # 自定义网格线
    plt.xticks(fontsize=12)  # 设置x轴刻度字体大小
    plt.yticks(fontsize=12)  # 设置y轴刻度字体大小

    # 可选：为每个标记添加数据值
    """
    for i, txt in enumerate(train_accuracies):
        plt.annotate(f'{txt:.2f}', (epochs[i], train_accuracies[i]), textcoords="offset points", xytext=(0, 5),
                     ha='center', fontsize=10)
    for i, txt in enumerate(test_accuracies):
        plt.annotate(f'{txt:.2f}', (epochs[i], test_accuracies[i]), textcoords="offset points", xytext=(0, 5),
                     ha='center', fontsize=10)
"""
    plt.tight_layout()  # 自动调整布局
    plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batchSz', type=int, default=64)
    parser.add_argument('--nEpochs', type=int, default=70)
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--save')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--opt', type=str, default='sgd', choices=('sgd', 'adam', 'rmsprop'))
    parser.add_argument('--l2-lambda', type=float, default=1e-4)  # 添加 L2 正则化强度参数
    args = parser.parse_args()

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    args.save = args.save or 'work/densenet.base'

    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)

    normMean = [0.5]
    normStd = [0.5]
    normTransform = transforms.Normalize(normMean, normStd)

    transform = transforms.Compose([
        transforms.Resize((549, 364)),  # 确保所有图像都是 549*364
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])  # 对单通道图像进行归一化
    ])

    # 创建数据集
    dataset = CustomDataset(img_dir='E:\\data\\完整数据\\图像\\PNG\\plane3-c扩1',
                            label_file='E:\\data\\完整数据\\图像\\labels-c.xlsx',
                            transform=transform)
    # 使用K折交叉验证
    k_folds = 5
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=None)

    # 在main函数中定义scaler
    scaler = GradScaler()

    for fold, (train_idx, test_idx) in enumerate(
            skf.split(np.zeros(len(dataset)), [label for _, label in dataset.valid_data])):
        print(f'Fold {fold + 1}/{k_folds}')

        train_subsampler = torch.utils.data.Subset(dataset, train_idx)
        test_subsampler = torch.utils.data.Subset(dataset, test_idx)

        trainLoader = DataLoader(train_subsampler, batch_size=args.batchSz, shuffle=True)
        testLoader = DataLoader(test_subsampler, batch_size=args.batchSz, shuffle=False)

        # 获取实际的类别数量
        nClasses = len(set([label for _, label in dataset.valid_data]))
        print(f"类别数量：{nClasses}")

        net = DenseNetWithLSTM(growthRate=12, depth=60, reduction=0.5, nClasses=nClasses, bottleneck=True, lstm_hidden_size=256)

        print('  + Number of params: {}'.format(
            sum([p.data.nelement() for p in net.parameters()])))
        if args.cuda:
            net = net.cuda()

        if args.opt == 'sgd':
            optimizer = optim.SGD(net.parameters(), lr=1e-1, momentum=0.9, weight_decay=1e-4)
        elif args.opt == 'adam':
            optimizer = optim.Adam(net.parameters(), weight_decay=1e-5)
        elif args.opt == 'rmsprop':
            optimizer = optim.RMSprop(net.parameters(), weight_decay=1e-4)

        train_accuracies = []
        test_accuracies = []
        epochs = []

        for epoch in range(1, args.nEpochs + 1):
            adjust_opt(args.opt, optimizer, epoch)
            train_accuracy = train(args, epoch, net, trainLoader, optimizer, scaler)
            test_accuracy, cm = test(args, epoch, net, testLoader, optimizer)

            train_accuracies.append(train_accuracy)
            test_accuracies.append(test_accuracy)
            epochs.append(epoch)

            # 每225个epoch输出ROC曲线、混淆矩阵和准确率变化图
            if epoch % 70 == 0:
                print(f"Epoch {epoch}: Train Accuracy: {train_accuracy:.2f}%, Test Accuracy: {test_accuracy:.2f}%")
                evaluate_and_plot_auc(args, net, testLoader, epoch)
                plot_accuracy_curve(train_accuracies, test_accuracies, epochs)

                # 输出混淆矩阵
                print(f"Confusion Matrix at Epoch {epoch}:\n{cm}")

def train(args, epoch, net, trainLoader, optimizer, scaler):
    net.train()
    correct = 0
    total = 0
    for batch_idx, (data, target) in enumerate(trainLoader):
        if args.cuda:
            data, target = data.cuda(), target.cuda()
        optimizer.zero_grad()

        with autocast():
            output = net(data)
            loss = F.cross_entropy(output, target)

            # 计算 L2 正则化项
            l2_norm = sum(p.pow(2).sum() for p in net.parameters())
            loss += args.l2_lambda * l2_norm

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

    accuracy = 100. * correct / total
    return accuracy  # 返回单一的数值


def test(args, epoch, net, testLoader, optimizer):
    net.eval()
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, target in testLoader:
            if args.cuda:
                data, target = data.cuda(), target.cuda()
            output = net(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)

            # 保存所有预测值和目标值
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    accuracy = 100. * correct / total

    # 计算混淆矩阵
    cm = confusion_matrix(all_targets, all_preds)

    # 打印混淆矩阵
    print(f"Confusion Matrix at Epoch {epoch}:\n{cm}")

    return accuracy, cm




def evaluate_and_plot_auc(args, net, testLoader, epoch):
    net.eval()
    all_targets = []
    all_preds = []

    with torch.no_grad():
        for data, target in testLoader:
            if args.cuda:
                data, target = data.cuda(), target.cuda()
            output = net(data)
            prob = F.softmax(output, dim=1)[:, 1]  # 取正类概率
            all_preds.extend(prob.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    # 计算ROC曲线和AUC值
    fpr, tpr, _ = roc_curve(all_targets, all_preds)
    auc_score = auc(fpr, tpr)

    # 绘制ROC曲线
    plot_auc_curve(fpr, tpr, auc_score, epoch)


def plot_auc_curve(fpr, tpr, auc_score, epoch):
    plt.figure()
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'AUC = {auc_score:.2f}')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve at Epoch {epoch}')
    plt.legend(loc="lower right")
    plt.show()



def adjust_opt(optAlg, optimizer, epoch):
    if optAlg == 'sgd':
        if epoch < 20:
            lr = 1e-1
        elif epoch == 20:
            lr = 1e-2
        elif epoch == 50:
            lr = 1e-3
        else:
            return

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


if __name__ == '__main__':
    main()
