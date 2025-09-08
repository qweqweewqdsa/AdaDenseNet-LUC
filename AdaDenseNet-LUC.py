import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Bottleneck(nn.Module):
    def __init__(self, nChannels, growthRate):
        super(Bottleneck, self).__init__()
        interChannels = 4 * growthRate
        self.bn1 = nn.BatchNorm2d(nChannels)
        self.conv1 = nn.Conv2d(nChannels, interChannels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(interChannels)
        self.conv2 = nn.Conv2d(interChannels, growthRate, kernel_size=3, padding=1, bias=False)
        self.prelu1 = nn.PReLU()
        self.prelu2 = nn.PReLU()

    def forward(self, x):
        out = self.conv1(self.prelu1(self.bn1(x)))
        out = self.conv2(self.prelu2(self.bn2(out)))
        out = torch.cat((x, out), 1)
        return out

class SingleLayer(nn.Module):
    def __init__(self, nChannels, growthRate):
        super(SingleLayer, self).__init__()
        self.bn1 = nn.BatchNorm2d(nChannels)
        self.conv1 = nn.Conv2d(nChannels, growthRate, kernel_size=3, padding=1, bias=False)
        self.prelu = nn.PReLU()

    def forward(self, x):
        out = self.conv1(self.prelu(self.bn1(x)))
        out = torch.cat((x, out), 1)
        return out

class Transition(nn.Module):
    def __init__(self, nChannels, nOutChannels):
        super(Transition, self).__init__()
        self.bn1 = nn.BatchNorm2d(nChannels)
        self.conv1 = nn.Conv2d(nChannels, nOutChannels, kernel_size=1, bias=False)
        self.prelu = nn.PReLU()

    def forward(self, x):
        out = self.conv1(self.prelu(self.bn1(x)))
        out = F.avg_pool2d(out, 2)
        return out

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction, bias=False)
        self.fc2 = nn.Linear(channels // reduction, channels, bias=False)

    def forward(self, x):
        batch_size, channels, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(batch_size, channels)  # Squeeze
        y = F.relu(self.fc1(y))  # Excitation
        y = torch.sigmoid(self.fc2(y)).view(batch_size, channels, 1, 1)  # Reshape
        return x * y.expand_as(x)  # 重标定特征图

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.Wa = nn.Linear(hidden_size, hidden_size)
        self.Ua = nn.Linear(hidden_size, hidden_size)
        self.Va = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out, hidden):
        score = self.Va(torch.tanh(self.Wa(lstm_out) + self.Ua(hidden)))
        weights = F.softmax(score, dim=1)
        context = (weights * lstm_out).sum(dim=1)
        return context

class DenseNetWithLSTM(nn.Module):
    def __init__(self, growthRate, depth, reduction, nClasses, bottleneck, lstm_hidden_size, dropout_rate=0.5, num_layers=1):
        super(DenseNetWithLSTM, self).__init__()

        nDenseBlocks = (depth - 4) // 3
        if bottleneck:
            nDenseBlocks //= 2

        nChannels = 2 * growthRate
        self.conv1 = nn.Conv2d(1, nChannels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(nChannels)
        self.prelu = nn.PReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.dense1 = self._make_dense(nChannels, growthRate, nDenseBlocks, bottleneck)
        self.se1 = SEBlock(nChannels + nDenseBlocks * growthRate)
        nChannels += nDenseBlocks * growthRate
        nOutChannels = int(math.floor(nChannels * reduction))
        self.trans1 = Transition(nChannels, nOutChannels)

        nChannels = nOutChannels
        self.dense2 = self._make_dense(nChannels, growthRate, nDenseBlocks, bottleneck)
        self.se2 = SEBlock(nChannels + nDenseBlocks * growthRate)
        nChannels += nDenseBlocks * growthRate
        nOutChannels = int(math.floor(nChannels * reduction))
        self.trans2 = Transition(nChannels, nOutChannels)

        nChannels = nOutChannels
        self.dense3 = self._make_dense(nChannels, growthRate, nDenseBlocks, bottleneck)
        self.se3 = SEBlock(nChannels + nDenseBlocks * growthRate)
        nChannels += nDenseBlocks * growthRate

        self.bn_final = nn.BatchNorm2d(nChannels)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.dropout = nn.Dropout(dropout_rate)  # 添加 Dropout 层
        self.lstm = nn.LSTM(nChannels, lstm_hidden_size, num_layers=num_layers, batch_first=True)
        self.attention = Attention(lstm_hidden_size)

        self.fc = nn.Linear(lstm_hidden_size, nClasses)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.weight is not None:
                    nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_dense(self, nChannels, growthRate, nDenseBlocks, bottleneck):
        layers = []
        for i in range(int(nDenseBlocks)):
            if bottleneck:
                layers.append(Bottleneck(nChannels, growthRate))
            else:
                layers.append(SingleLayer(nChannels, growthRate))
            nChannels += growthRate
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.prelu(out)
        out = self.maxpool(out)

        out = self.dense1(out)
        out = self.se1(out)
        out = self.trans1(out)

        out = self.dense2(out)
        out = self.se2(out)
        out = self.trans2(out)

        out = self.dense3(out)
        out = self.se3(out)

        out = self.bn_final(out)
        out = self.prelu(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)

        out = self.dropout(out)  # 在 LSTM 之前使用 Dropout

        # LSTM expects input of shape (batch_size, seq_len, input_size)
        out = out.unsqueeze(1)  # 添加序列维度
        lstm_out, _ = self.lstm(out)

        # 使用注意力机制
        context = self.attention(lstm_out, lstm_out[:, -1, :])  # 使用最后一个时间步的输出作为 hidden
        out = self.fc(context)
        return F.log_softmax(out, dim=1)
