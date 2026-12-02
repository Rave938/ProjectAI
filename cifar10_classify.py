import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights

# ===================== 配置区 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
MAX_EPOCH = 30
LR = 0.001
PATIENCE = 6
# 模型选择：0基线CNN，1 CNN+CBAM，2 ResNet18预训练微调
MODEL_SELECT = 2
OUTPUT_DIR = "output_imgs"
CKPT_PATH = "checkpoint.pth"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# CIFAR10均值方差
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

# ===================== CBAM注意力模块 =====================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, in_planes//ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes//ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        max,_ = torch.max(x, dim=1, keepdim=True)
        cat = torch.cat([avg, max], dim=1)
        return self.sigmoid(self.conv(cat))

class CBAM(nn.Module):
    def __init__(self, in_planes):
        super().__init__()
        self.ca = ChannelAttention(in_planes)
        self.sa = SpatialAttention()
    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x

# ===================== 原生CNN / CNN+CBAM =====================
class BaseCNN(nn.Module):
    def __init__(self, use_cbam=False):
        super().__init__()
        self.use_cbam = use_cbam
        self.block1 = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25)
        )
        self.cbam1 = CBAM(32) if use_cbam else nn.Identity()
        self.block2 = nn.Sequential(
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25)
        )
        self.cbam2 = CBAM(64) if use_cbam else nn.Identity()
        self.block3 = nn.Sequential(
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25)
        )
        self.cbam3 = CBAM(128) if use_cbam else nn.Identity()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*4*4, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512,10)
        )
    def forward(self, x):
        x = self.block1(x)
        x = self.cbam1(x)
        x = self.block2(x)
        x = self.cbam2(x)
        x = self.block3(x)
        x = self.cbam3(x)
        x = self.fc(x)
        return x

# ===================== ResNet18 适配CIFAR10 预训练微调 =====================
def get_resnet18_cifar():
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    # 修改第一层适配32x32
    model.conv1 = nn.Conv2d(3,64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    # 冻结主干，只微调后面几层
    for name, param in model.named_parameters():
        if "layer3" not in name and "layer4" not in name and "fc" not in name:
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model

# ===================== GradCAM 工具类（原生实现，无第三方包） =====================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        def save_act(module, inp, out):
            self.activations = out.detach()
        def save_grad(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()
        self.hook_handles.append(target_layer.register_forward_hook(save_act))
        self.hook_handles.append(target_layer.register_backward_hook(save_grad))

    def __call__(self, img_tensor, target_class):
        self.model.eval()
        out = self.model(img_tensor)
        self.model.zero_grad()
        score = out[0, target_class]
        score.backward()
        weights = torch.mean(self.gradients, dim=(2,3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam / (cam.max() + 1e-8)
        cam = nn.functional.interpolate(cam, size=(32,32), mode="bilinear", align_corners=False)
        return cam.squeeze().cpu().numpy()

    def release(self):
        for h in self.hook_handles:
            h.remove()

def generate_gradcam_vis(model, test_loader):
    # 取一张样本生成GradCAM
    model.eval()
    img, label = next(iter(test_loader))
    img = img[:1].to(DEVICE)
    pred = model(img).argmax(dim=1).item()
    # 选择最后一个卷积层
    if isinstance(model, BaseCNN):
        target_layer = model.block3[-3]
    else:
        target_layer = model.layer4[-1].conv2
    gc = GradCAM(model, target_layer)
    cam_map = gc(img, pred)
    gc.release()
    # 反归一化原图
    inv_norm = transforms.Normalize(
        mean=[-MEAN[i]/STD[i] for i in range(3)],
        std=[1/STD[i] for i in range(3)]
    )
    img_np = inv_norm(img[0].cpu()).permute(1,2,0).numpy()
    img_np = np.clip(img_np,0,1)
    plt.figure(figsize=(5,5))
    plt.imshow(img_np)
    plt.imshow(cam_map, cmap="jet", alpha=0.5)
    plt.title(f"GradCAM | True:{CLASS_NAMES[label[0]]}, Pred:{CLASS_NAMES[pred]}")
    plt.axis("off")
    plt.savefig(os.path.join(OUTPUT_DIR, "gradcam_vis.png"), bbox_inches="tight")
    plt.close()

# ===================== 数据集加载 =====================
def get_dataloaders():
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])
    train_full = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    train_sub, val_sub = random_split(train_full, [40000, 10000])
    # val不要增强
    val_set = datasets.CIFAR10(root="./data", train=True, download=False, transform=transform_test)
    val_set = torch.utils.data.Subset(val_set, val_sub.indices)
    train_loader = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader

# ===================== 训练、验证、测试函数 =====================
def train_one_epoch(model, loader, criterion, opt):
    model.train()
    total_loss, correct, total = 0,0,0
    for x,y in loader:
        x,y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        logit = model(x)
        loss = criterion(logit,y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * x.size(0)
        pred = logit.argmax(dim=1)
        correct += (pred==y).sum().item()
        total += x.size(0)
    return total_loss/total, correct/total

def val_one_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0,0,0
    with torch.no_grad():
        for x,y in loader:
            x,y = x.to(DEVICE), y.to(DEVICE)
            logit = model(x)
            loss = criterion(logit,y)
            total_loss += loss.item() * x.size(0)
            pred = logit.argmax(dim=1)
            correct += (pred==y).sum().item()
            total += x.size(0)
    return total_loss/total, correct/total

def test_and_plot(model, loader):
    model.eval()
    all_pred, all_true = [], []
    err_imgs = []
    inv_norm = transforms.Normalize(mean=[-MEAN[i]/STD[i] for i in range(3)], std=[1/STD[i] for i in range(3)])
    with torch.no_grad():
        for x,y in loader:
            x,y = x.to(DEVICE), y.to(DEVICE)
            logit = model(x)
            pred = logit.argmax(dim=1)
            all_pred.extend(pred.cpu().numpy())
            all_true.extend(y.cpu().numpy())
            # 收集错分样本
            mask = pred != y
            if mask.any() and len(err_imgs)<16:
                for i in torch.where(mask)[0]:
                    err_imgs.append( (inv_norm(x[i].cpu()).permute(1,2,0).numpy(), y[i].item(), pred[i].item()) )
                    if len(err_imgs)>=16: break
    # 混淆矩阵
    cm = confusion_matrix(all_true, all_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predict"); plt.ylabel("True"); plt.title("Confusion Matrix")
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), bbox_inches="tight")
    plt.close()
    # 错分样本图
    fig, axes = plt.subplots(4,4,figsize=(8,8))
    for idx, ax in enumerate(axes.flatten()):
        if idx < len(err_imgs):
            img, t, p = err_imgs[idx]
            img = np.clip(img,0,1)
            ax.imshow(img)
            ax.set_title(f"T:{CLASS_NAMES[t]}\nP:{CLASS_NAMES[p]}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "error_samples.png"), bbox_inches="tight")
    plt.close()
    # 各类准确率
    accs = []
    for c in range(10):
        mask = np.array(all_true)==c
        acc_c = (np.array(all_pred)[mask]==c).mean()
        accs.append(acc_c)
        print(f"Class {CLASS_NAMES[c]} acc: {acc_c:.4f}")
    overall = (np.array(all_pred)==np.array(all_true)).mean()
    print(f"Overall Test Acc: {overall:.4f}")
    return overall

# ===================== 主训练入口 =====================
def main():
    train_loader, val_loader, test_loader = get_dataloaders()
    # 选择模型
    if MODEL_SELECT == 0:
        model = BaseCNN(use_cbam=False).to(DEVICE)
        print("=== 基线原生CNN ===")
    elif MODEL_SELECT == 1:
        model = BaseCNN(use_cbam=True).to(DEVICE)
        print("=== CNN + CBAM注意力 ===")
    else:
        model = get_resnet18_cifar().to(DEVICE)
        print("=== ResNet18 预训练微调 ===")

    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(filter(lambda p:p.requires_grad, model.parameters()), lr=LR)
    scheduler = StepLR(opt, step_size=10, gamma=0.6)

    best_val_loss = float("inf")
    wait = 0
    history = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}

    # 断点加载
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scheduler.load_state_dict(ckpt["scheduler"])
        best_val_loss = ckpt["best_loss"]
        wait = ckpt["wait"]
        history = ckpt["history"]
        print("Loaded checkpoint, continue training")

    for epoch in range(len(history["train_loss"]), MAX_EPOCH):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, opt)
        va_loss, va_acc = val_one_epoch(model, val_loader, criterion)
        scheduler.step()
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        print(f"Epoch {epoch+1:02d} | TrLoss:{tr_loss:.4f} TrAcc:{tr_acc:.4f} | VaLoss:{va_loss:.4f} VaAcc:{va_acc:.4f}")
        # 早停保存
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            wait = 0
            torch.save({
                "model":model.state_dict(), "opt":opt.state_dict(),
                "scheduler":scheduler.state_dict(), "best_loss":best_val_loss,
                "wait":wait, "history":history
            }, CKPT_PATH)
        else:
            wait +=1
            if wait >= PATIENCE:
                print(f"Early stop at epoch {epoch+1}")
                break
    # 加载最优权重
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    # 绘制loss acc曲线
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.plot(history["train_loss"], label="train loss")
    plt.plot(history["val_loss"], label="val loss")
    plt.legend(); plt.title("Loss")
    plt.subplot(1,2,2)
    plt.plot(history["train_acc"], label="train acc")
    plt.plot(history["val_acc"], label="val acc")
    plt.legend(); plt.title("Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_acc_curve.png"), bbox_inches="tight")
    plt.close()
    # 测试+绘图
    test_and_plot(model, test_loader)
    # GradCAM热力图
    generate_gradcam_vis(model, test_loader)
    print("All figures saved to output_imgs")

if __name__ == "__main__":
    main()
