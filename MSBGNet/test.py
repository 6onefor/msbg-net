import os
import json
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from tqdm import tqdm
import pandas as pd

# 假设 resnet50 定义在 model6.py 中
from m19 import resnet50

import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics
import time
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, accuracy_score
from sklearn.preprocessing import label_binarize
from collections import OrderedDict

# 自定义 ImageFolder 类，处理损坏图像
class CustomImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except Exception as e:
            print(f"Skipping corrupted image at index {index}: {self.samples[index][0]}, Error: {e}")
            return None

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    data_transform = {
        "val": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize
        ])}

    val_data = 'E:/data/data/实验用的数据/test'
    # '/home/230320040562/Dataset/data/test'
    validate_dataset = CustomImageFolder(val_data,
                                            transform=data_transform["val"])
    # 过滤掉 None 数据
    valid_data = [data for data in validate_dataset if data is not None]
    val_num = len(valid_data)
    validate_loader = torch.utils.data.DataLoader(valid_data,
                                                  shuffle=True,
                                                  num_workers=16)

    print("{} images.".format(val_num))
    print('Using {} dataloader workers every process'.format(16))

    flower_list = validate_dataset.class_to_idx
    cla_dict = dict((val, key) for key, val in flower_list.items())

    net = resnet50(num_classes=len(flower_list))
    model_weight_path = "E:/服务器训练的/m19best_val.pth"
    net.load_state_dict(torch.load(model_weight_path, map_location="cpu", weights_only=True) if hasattr(torch.load, 'weights_only') else torch.load(model_weight_path, map_location="cpu"))
    net.to(device)

    val_steps = len(validate_loader)
    acc_val = []
    net.eval()
    predlist = []
    scorelist = []
    targetlist = []
    labels = sorted(list(flower_list.values()))

    with torch.no_grad():
        val_bar = tqdm(validate_loader)
        for val_data in val_bar:
            if val_data is None:
                continue
            val_images, val_labels = val_data
            outputs = net(val_images.to(device))
            predict_y = torch.max(outputs, dim=1)[1]
            predlist.extend(predict_y.cpu().numpy())
            targetlist.extend(val_labels.cpu().numpy())

    # 计算每一类的评价指标
    val_lab = label_binarize(targetlist, classes=labels)
    val_pre = label_binarize(predlist, classes=labels)

    print("每一类的评价指标：")
    for i in range(len(labels)):
        class_label = labels[i]
        class_name = cla_dict[class_label]
        precision = precision_score(val_lab[:, i], val_pre[:, i], average='binary')
        recall = recall_score(val_lab[:, i], val_pre[:, i], average='binary')
        f1 = f1_score(val_lab[:, i], val_pre[:, i], average='binary')
        print(f"类别 {class_name}：准确率 {precision:.4f}，召回率 {recall:.4f}，F1值 {f1:.4f}")

    # 计算整体的评价指标
    overall_precision_macro = precision_score(targetlist, predlist, average='macro')
    overall_recall_macro = recall_score(targetlist, predlist, average='macro')
    overall_f1_macro = f1_score(targetlist, predlist, average='macro')
    overall_accuracy = accuracy_score(targetlist, predlist)

    print("整体的评价指标：")
    print(f"Macro 准确率: {overall_precision_macro:.4f}")
    print(f"Macro 召回率: {overall_recall_macro:.4f}")
    print(f"Macro F1 值: {overall_f1_macro:.4f}")
    print(f"准确率: {overall_accuracy:.4f}")

    print('Finished！')


if __name__ == '__main__':
    main()