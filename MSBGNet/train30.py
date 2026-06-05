import os
import json
from datetime import datetime
import torch
import time
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from tqdm import tqdm
import pandas as pd
from PIL import ImageFile, Image
import random
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from sklearn.preprocessing import label_binarize
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, accuracy_score, confusion_matrix, \
    roc_curve
from sklearn.metrics import auc as sk_auc
from PIL import Image, ImageOps

# 设置字体为支持中文的字体，例如 SimHei（黑体）
mpl.rcParams['font.family'] = 'SimHei'
# 解决负号显示问题2
mpl.rcParams['axes.unicode_minus'] = False

# 需要修改1.model，output，besttrain——pth
from m30 import resnet50  # 你需要确认这个路径


def compute_class_metrics(targetlist, predlist, num_classes, class_names):
    # 将标签二值化，用于计算 AUC
    target_binarized = label_binarize(targetlist, classes=[i for i in range(num_classes)])
    pred_binarized = label_binarize(predlist, classes=[i for i in range(num_classes)])

    metrics = {}
    for i in range(num_classes):
        # 计算每个类的评估指标
        precision = precision_score(targetlist, predlist, labels=[i], average='micro', zero_division=0)
        recall = recall_score(targetlist, predlist, labels=[i], average='micro', zero_division=0)
        f1 = f1_score(targetlist, predlist, labels=[i], average='micro', zero_division=0)

        # 检查 y_true 中是否至少有两个不同的类别
        if len(np.unique(target_binarized[:, i])) < 2:
            auc = np.nan
        else:
            auc = roc_auc_score(target_binarized[:, i], pred_binarized[:, i])

        metrics[class_names[i]] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc
        }

    return metrics


def plot_roc_curve(targetlist, predlist, num_classes, class_names, output_folder):
    target_binarized = label_binarize(targetlist, classes=[i for i in range(num_classes)])
    pred_binarized = label_binarize(predlist, classes=[i for i in range(num_classes)])

    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(num_classes):
        # 检查 y_true 中是否至少有两个不同的类别
        if len(np.unique(target_binarized[:, i])) < 2:
            continue
        fpr[i], tpr[i], _ = roc_curve(target_binarized[:, i], pred_binarized[:, i])
        roc_auc[i] = sk_auc(fpr[i], tpr[i])

    plt.figure()
    for i in range(num_classes):
        if i in roc_auc:
            plt.plot(fpr[i], tpr[i], label=f'ROC curve of class {class_names[i]} (area = {roc_auc[i]:.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic for Each Class')
    plt.legend(loc="lower right")
    # 修改保存路径
    plt.savefig(os.path.join(output_folder, 'roc_curve.png'))
    plt.close()


def plot_confusion_matrix(targetlist, predlist, class_names, output_folder):
    cm = confusion_matrix(targetlist, predlist)
    plt.figure(figsize=(10, 10))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    # 修改保存路径
    plt.savefig(os.path.join(output_folder, 'confusion_matrix.png'))
    plt.close()


class CustomImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except OSError:
            print(f"Skipping corrupted image at index {index}: {self.samples[index][0]}")
            # 返回一个默认值或者跳过该样本
            return None


def filter_none_collate(batch):
    batch = list(filter(lambda x: x is not None, batch))
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)


def convert_palette_image(image):
    if image.mode == "P" and "transparency" in image.info:
        return image.convert("RGBA")
    return image


# 自定义RandomEqualize
class RandomEqualize(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            return ImageOps.equalize(img)
        return img

    def __repr__(self):
        return self.__class__.__name__ + '(p={})'.format(self.p)


# 自定义RandomAutocontrast
class RandomAutocontrast(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            return ImageOps.autocontrast(img)
        return img

    def __repr__(self):
        return self.__class__.__name__ + '(p={})'.format(self.p)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using {} device.".format(device))

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # 自定义变换函数
    def add_artifact(img, prob=0.3):
        if random.random() < prob:
            img = np.array(img)
            noise = np.random.randint(0, 60, size=img.shape[:2], dtype=np.uint8)
            mask = np.random.random(size=img.shape[:2]) < 0.01
            img[mask] = noise[mask][..., np.newaxis]
            return Image.fromarray(img)
        return img

    data_transform = {
        "train": transforms.Compose([
            transforms.Lambda(convert_palette_image),
            transforms.Resize(320),  # 增大初始尺寸，提供更多裁剪空间
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),  # 更激进的裁剪范围
            transforms.RandomRotation(degrees=45),  # 增加旋转角度
            transforms.RandomHorizontalFlip(p=0.7),  # 提高水平翻转概率
            transforms.RandomApply([transforms.RandomVerticalFlip(p=0.5)], p=0.3),  # 降低垂直翻转频率
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.08  # 增强色彩抖动
            ),
            transforms.RandomApply([RandomEqualize(p=0.5)], p=0.2),  # 直方图均衡化
            transforms.RandomApply([RandomAutocontrast(p=0.5)], p=0.2),  # 自动对比度
            transforms.RandomApply([
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.2, 0.2),  # 增加平移幅度
                    shear=20,  # 增加剪切强度
                    scale=(0.9, 1.1)  # 添加轻微缩放
                )
            ], p=0.6),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 3.0))
            ], p=0.5),  # 提高模糊概率
            transforms.RandomPerspective(distortion_scale=0.2, p=0.4),  # 增强透视变换
            # transforms.RandomApply([transforms.Lambda(lambda x: add_artifact(x))], p=0.2),  # 保留伪影添加
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(
                p=0.5,  # 提高随机擦除概率
                scale=(0.05, 0.3),  # 调整擦除区域大小范围
                ratio=(0.3, 3.3)
            ),
            # 新增：MixUp或CutMix（需要在训练循环中实现）
        ]),

        "val": transforms.Compose([
            transforms.Lambda(convert_palette_image),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ]),
    }

    # 数据集路径
    train_data = r'E:/data/data/实验用的数据/train'
    val_data = r'E:/data/data/实验用的数据/val'

    # 加载数据集
    train_dataset = CustomImageFolder(train_data, transform=data_transform["train"])
    validate_dataset = CustomImageFolder(val_data, transform=data_transform["val"])

    train_num = len([i for i in train_dataset if i is not None])
    val_num = len([i for i in validate_dataset if i is not None])

    # 动态提取类别
    classes_list = train_dataset.class_to_idx
    class_names = list(classes_list.keys())
    num_classes = len(class_names)

    # 保存类别索引
    cla_dict = {val: key for key, val in classes_list.items()}
    with open('class_indices.json', 'w') as json_file:
        json.dump(cla_dict, json_file, indent=4)

    # DataLoader
    batch_size = 16
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 16])
    print('Using {} dataloader workers every process'.format(nw))

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=nw,
                                               collate_fn=filter_none_collate)
    validate_loader = torch.utils.data.DataLoader(validate_dataset, batch_size=batch_size, shuffle=True, num_workers=nw,
                                                  collate_fn=filter_none_collate)

    print("Using {} images for training, {} images for validation.".format(train_num, val_num))

    # 模型定义
    net = resnet50(num_classes=num_classes)
    net.to(device)

    # 计算参数量
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")

    # 损失函数和优化器
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=0.0001)

    # 训练配置
    epochs = 300
    train_best_acc = 0.0
    val_best_acc = 0.0
    train_steps = len([i for i in train_loader if i is not None])
    val_steps = len([i for i in validate_loader if i is not None])
    loss_train, acc_train, loss_val, acc_val = [], [], [], []

    # 输出路径
    output_folder = r'./m30'
    os.makedirs(output_folder, exist_ok=True)

    # 记录开始时间
    start_time = time.time()

    # 用于记录每一轮每个类别的错误数量
    per_epoch_error_counts = {epoch: {class_name: 0 for class_name in class_names} for epoch in range(epochs)}
    # 用于记录所有轮次每个类别的总错误数量
    total_error_counts = {class_name: 0 for class_name in class_names}
    # 用于记录所有轮次中每个类别分错的图片路径
    error_image_paths = {class_name: [] for class_name in class_names}

    # 开始训练
    for epoch in range(epochs):
        # 训练阶段
        net.train()
        running_loss, acc0 = 0.0, 0.0
        train_bar = tqdm(train_loader)
        for step, data in enumerate(train_bar):
            if data is None:
                continue
            images, labels = data
            optimizer.zero_grad()
            logits = net(images.to(device))
            loss = loss_function(logits, labels.to(device))
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            predict_y = torch.max(logits, dim=1)[1]
            acc0 += torch.eq(predict_y, labels.to(device)).sum().item()
            train_bar.desc = "train epoch[{}/{}] loss:{:.3f}".format(epoch + 1, epochs, loss)

        train_loss = running_loss / train_steps
        train_accurate = acc0 / train_num
        loss_train.append(train_loss)
        acc_train.append(train_accurate)

        # 验证阶段
        net.eval()
        acc, val_loss_sum = 0.0, 0.0
        predlist, targetlist = [], []
        with torch.no_grad():
            val_bar = tqdm(validate_loader)
            # 新增全局索引
            global_idx = 0
            for val_data in val_bar:
                if val_data is None:
                    continue
                val_images, val_labels = val_data
                outputs = net(val_images.to(device))
                predict_y = torch.max(outputs, dim=1)[1]
                acc += torch.eq(predict_y, val_labels.to(device)).sum().item()
                val_loss = loss_function(outputs, val_labels.to(device))
                val_loss_sum += val_loss.item()
                predlist.extend(predict_y.cpu().numpy())
                targetlist.extend(val_labels.cpu().numpy())

                for idx, (true_label, pred_label) in enumerate(zip(val_labels.cpu().numpy(), predict_y.cpu().numpy())):
                    if true_label != pred_label:
                        # 使用全局索引
                        img_path = validate_dataset.samples[global_idx + idx][0]
                        per_epoch_error_counts[epoch][class_names[true_label]] += 1
                        total_error_counts[class_names[true_label]] += 1
                        error_image_paths[class_names[true_label]].append(img_path)

                # 更新全局索引
                global_idx += len(val_labels)

                val_bar.desc = "valid epoch[{}/{}]".format(epoch + 1, epochs)

        val_loss = val_loss_sum / val_steps
        val_accurate = acc / val_num
        loss_val.append(val_loss)
        acc_val.append(val_accurate)

        # 打印每一轮分类错误最多的类别
        max_error_class = max(per_epoch_error_counts[epoch], key=per_epoch_error_counts[epoch].get)
        print(f"Epoch {epoch + 1}: The class with the most classification errors is {max_error_class}")

        # 打印日志
        print(f'Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.3f}, Train Acc: {train_accurate:.3f}, '
              f'Val Loss: {val_loss:.3f}, Val Acc: {val_accurate:.3f}')

        # 获取每一类的评价指标
        class_metrics = compute_class_metrics(targetlist, predlist, num_classes, class_names)
        print("Classwise Metrics:")
        for class_name, metrics in class_metrics.items():
            print(f"{class_name}: Precision: {metrics['precision']:.3f}, Recall: {metrics['recall']:.3f}, "
                  f"F1: {metrics['f1_score']:.3f}, AUC: {metrics['auc']:.3f}")

        # 保存最佳模型
        if train_accurate > train_best_acc:
            train_best_acc = train_accurate
            torch.save(net.state_dict(), os.path.join(output_folder, 'best_train.pth'))
        if val_accurate > val_best_acc:
            val_best_acc = val_accurate
            torch.save(net.state_dict(), os.path.join(output_folder, 'best_val.pth'))

    # 记录结束时间
    end_time = time.time()
    total_time = end_time - start_time
    print(f"Total training time: {total_time:.2f} seconds")

    # 绘制损失曲线
    plt.figure()
    plt.plot(range(epochs), loss_train, label='Train Loss')
    plt.plot(range(epochs), loss_val, label='Val Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    # 修改保存路径
    plt.savefig(os.path.join(output_folder, 'loss_curve.png'))
    plt.close()

    # 绘制准确率曲线
    plt.figure()
    plt.plot(range(epochs), acc_train, label='Train Acc')
    plt.plot(range(epochs), acc_val, label='Val Acc')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.savefig(os.path.join(output_folder, 'acc_curve.png'))
    plt.close()

    # 绘制 ROC 曲线
    plot_roc_curve(targetlist, predlist, num_classes, class_names, output_folder)

    # 绘制混淆矩阵
    plot_confusion_matrix(targetlist, predlist, class_names, output_folder)

    # 找出所有轮次中错误数量最多的三类
    top_3_classes = sorted(total_error_counts.items(), key=lambda item: item[1], reverse=True)[:3]

    # 保存这三类的信息以及分错的图片路径
    error_info = {}
    for class_name, count in top_3_classes:
        error_info[class_name] = {
            'error_count': count,
            'error_image_paths': error_image_paths[class_name]
        }

    with open(os.path.join(output_folder, 'error_classes_info.json'), 'w') as json_file:
        json.dump(error_info, json_file, indent=4)

    print("Training complete.")


if __name__ == '__main__':
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    main()