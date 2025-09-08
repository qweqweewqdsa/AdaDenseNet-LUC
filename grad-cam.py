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
import cv2

def generate_grad_cam(model, input_tensor, target_class, last_conv_layer):
    # 获取最后一个卷积层的特征图和梯度
    conv_output = None
    gradients = None

    def forward_hook(module, input, output):
        nonlocal conv_output
        conv_output = output

    def backward_hook(module, grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0]

    # 注册 forward 和 backward hook
    handle_forward = last_conv_layer.register_forward_hook(forward_hook)
    handle_backward = last_conv_layer.register_backward_hook(backward_hook)

    # 前向传播
    model.zero_grad()
    output = model(input_tensor)
    pred_class = output.argmax(dim=1).item()

    # 如果没有指定 target_class，就使用预测类别
    target_class = target_class or pred_class

    # 计算目标类别的梯度
    target = output[:, target_class]
    target.backward()

    # 获取卷积层输出和梯度
    conv_output = conv_output[0].detach().cpu().numpy()  # 卷积层输出
    gradients = gradients[0].detach().cpu().numpy()  # 梯度

    # 计算每个通道的权重
    weights = np.mean(gradients, axis=(1, 2))

    # 生成加权的激活图
    cam = np.zeros(conv_output.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * conv_output[i]

    # 归一化
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
    cam = cam - np.min(cam)
    cam = cam / np.max(cam)

    # 移除 hooks
    handle_forward.remove()
    handle_backward.remove()

    return cam
