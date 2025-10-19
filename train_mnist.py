# train_mnist.py
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models import SmallCNN
from diffjpeg import DiffJPEGGray
from utils import pil_compress_gray
import random
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparams
batch_size = 128
epochs = 10
poison_rate = 0.05    # 5% poisoned per batch
target_label = 0      # target class for the backdoor
lr_model = 1e-3
lr_q = 1e-2
q_min, q_max = 1.0, 50.0
t_round = 50.0

# Data
transform = transforms.Compose([transforms.ToTensor()])
trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
testloader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=2)

# Models
net = SmallCNN().to(device)
jpeg = DiffJPEGGray(device=device, init_q=4.0, t=t_round, q_min=q_min, q_max=q_max).to(device)

# Optimizers
opt = optim.Adam(net.parameters(), lr=lr_model)
opt_q = optim.SGD([jpeg.q_table], lr=lr_q)

criterion = nn.CrossEntropyLoss()

def train_one_epoch():
    net.train()
    for imgs, labels in trainloader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        # create poisoned subset
        bsz = imgs.size(0)
        n_poison = max(1, int(poison_rate * bsz))
        idx = random.sample(range(bsz), n_poison)
        imgs_poison = imgs[idx]
        # forward pass through differentiable jpeg
        poisoned_imgs = jpeg(imgs_poison)

        # create labels: copy original for clean, target_label for poisoned
        labels_poison = torch.full((n_poison,), target_label, dtype=torch.long, device=device)

        # forward: full batch on clean
        logits_clean = net(imgs)
        loss_clean = criterion(logits_clean, labels)

        # forward poisoned (only on poisoned subset)
        logits_p = net(poisoned_imgs)
        loss_p = criterion(logits_p, labels_poison)

        loss = loss_clean + loss_p

        opt.zero_grad()
        opt_q.zero_grad()
        loss.backward()
        opt.step()
        opt_q.step()
        # clamp q
        with torch.no_grad():
            jpeg.q_table.data.clamp_(q_min, q_max)

def eval_ba():
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in testloader:
            imgs = imgs.to(device); labels = labels.to(device)
            logits = net(imgs)
            preds = logits.argmax(dim=1)
            correct += (preds==labels).sum().item()
            total += labels.size(0)
    return correct/total

def eval_asr(quality=90):
    # ASR: take test images, compress them via Pillow JPEG (grayscale) and see fraction predicted as target_label
    net.eval()
    correct = 0
    total = 0
    for imgs, labels in testloader:
        bs = imgs.size(0)
        for i in range(bs):
            img = imgs[i,0,:,:]  # [H,W]
            comp = pil_compress_gray(img, quality=quality).to(device)  # [1,H,W]
            comp = comp.unsqueeze(0)  # [1,1,H,W]
            with torch.no_grad():
                pred = net(comp).argmax(dim=1).item()
            if pred == target_label:
                correct += 1
            total += 1
    return correct / total

# Run
for epoch in range(epochs):
    train_one_epoch()
    ba = eval_ba()
    asr90 = eval_asr(quality=90)
    print(f"Epoch {epoch+1}/{epochs}  BA={ba:.4f}  ASR(Q=90)={asr90:.4f}  q_table_mean={jpeg.q_table.mean().item():.3f}")
