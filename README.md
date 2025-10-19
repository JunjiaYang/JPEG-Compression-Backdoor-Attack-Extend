一、准备（环境）

Python 3.10/3.11

PyTorch 2.x（CPU 能跑；若有 CUDA 更快）

torchvision, pillow, numpy
安装（建议用 venv / conda）：

pip install torch torchvision pillow numpy

二、文件与结构（最小）
mnist_jpeg_poison/
├─ diffjpeg.py        # 可微 JPEG（灰度）
├─ models.py          # 简单 5-layer CNN
├─ train_mnist.py     # 训练与评估（包含 BA & ASR 计算）
├─ utils.py           # 若干工具：保存/加载、PIL compress
└─ README.md


下面把关键文件的完整代码贴出来（你可以直接复制成文件运行）。

diffjpeg.py
# diffjpeg.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# Create 8x8 DCT transform matrices (type-II) and inverse
def dct_matrix(N=8, device='cpu', dtype=torch.float32):
    k = torch.arange(N, dtype=dtype, device=device)
    n = torch.arange(N, dtype=dtype, device=device)
    alpha = torch.ones(N, dtype=dtype, device=device) * (2.0 / N)**0.5
    alpha[0] = (1.0 / N)**0.5
    K, Nn = torch.meshgrid(k, n, indexing='ij')
    M = alpha.view(-1,1) * torch.cos((torch.pi * (2*Nn + 1) * K) / (2.0 * N))
    return M

class DiffJPEGGray(nn.Module):
    """
    Differentiable JPEG-like pipeline for single-channel (MNIST).
    Quant table q is an 8x8 learnable parameter (but clamped).
    The 'round' is approximated via a sigmoid-based soft rounding.
    """
    def __init__(self, device='cpu', init_q=1.0, t=50.0, q_min=1.0, q_max=50.0):
        super().__init__()
        self.device = device
        self.N = 8
        M = dct_matrix(self.N, device=device)
        self.register_buffer('D', M)            # D
        self.register_buffer('D_T', M.t())      # D^T
        # Initialize quant table as parameter (log space helps positivity)
        q_init = torch.ones((8,8), device=device) * float(init_q)
        self.q_table = nn.Parameter(q_init)    # will clamp in forward
        self.t = t
        self.q_min = q_min
        self.q_max = q_max

    def _soft_round(self, x):
        # x assumed any real; we want nearest integer rounding, approximate with sigmoid
        # A common trick: round(x) = x - frac(x) + 0.5 -> approximate frac with sigmoid
        frac = x - torch.floor(x)
        # s in (0,1): approximate sign of (frac - 0.5). Use sigmoid with large t.
        s = torch.sigmoid(self.t * (frac - 0.5))
        # soft rounding: x - frac + s  => close to round(x)
        return x - frac + s

    def forward(self, img):
        """
        img: tensor [B,1,H,W], values in [0,1]
        returns: tensor [B,1,H,W] reconstructed (poisoned)
        """
        B, C, H, W = img.shape
        assert C == 1, "only single-channel supported for this script"

        # map [0,1] -> [0,255] and shift to -128..127 (JPEG center)
        x = img * 255.0
        x = x - 128.0

        # pad to multiple of 8
        pad_h = (8 - (H % 8)) % 8
        pad_w = (8 - (W % 8)) % 8
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        _, _, H2, W2 = x.shape

        # reshape into non-overlapping 8x8 blocks
        x_blocks = x.unfold(2,8,8).unfold(3,8,8)  # shape B,1, nH, nW,8,8
        bsz, _, nH, nW, _, _ = x_blocks.shape
        x_blocks = x_blocks.contiguous().view(bsz, nH*nW, 8,8)  # B,blocks,8,8

        # DCT: X = D * block * D_T
        D = self.D
        D_T = self.D_T
        # perform batch matmul: D @ block @ D_T
        # reshape to (B*blocks, 8,8)
        blocks = x_blocks.view(-1,8,8)
        X = D @ blocks @ D_T  # (B*blocks,8,8)

        # quantization: divide by q_table, soft round, then multiply back
        q = torch.clamp(self.q_table, self.q_min, self.q_max)
        # ensure q broadcast
        q_expand = q.view(1,8,8)
        Xq = X / q_expand
        Xq_round = self._soft_round(Xq)
        X_deq = Xq_round * q_expand

        # IDCT
        rec_blocks = D_T @ X_deq @ D
        rec_blocks = rec_blocks.view(bsz, nH*nW, 8,8)

        # reconstruct image
        rec = rec_blocks.view(bsz, nH, nW, 8,8).permute(0,1,3,2,4).contiguous()
        # permute/reshape back to B,1,H2,W2: careful with ordering
        rec = rec.permute(0,1,3,2,4).contiguous()
        # alternative simpler way: use inverse of unfold transform by looping / view
        # We'll use a simpler reconstruct using zeros and assign:
        out = torch.zeros((bsz,1,H2,W2), device=x.device)
        idx = 0
        for i in range(nH):
            for j in range(nW):
                out[:,:, i*8:(i+1)*8, j*8:(j+1)*8] = rec_blocks[:, idx:idx+1, :, :].permute(0,1,2,3)
                idx += 1

        # shift back and map to [0,1]
        out = out + 128.0
        out = torch.clamp(out / 255.0, 0.0, 1.0)
        # crop to original H,W
        out = out[:, :, :H, :W]
        return out


说明：上面实现是最小可运行版本（清晰易读）。若要更高效/更正经的 block 重组可以用 fold / unfold 精细实现。我保留了可微 rounding（sigmoid 温度 t 可调）。训练时我们会把 q_table 作为 nn.Parameter 一并优化，并在优化步后 clamp 到 [q_min,q_max]。

models.py
# models.py
import torch.nn as nn
import torch.nn.functional as F

class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1,32,3,padding=1)
        self.conv2 = nn.Conv2d(32,64,3,padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.fc1 = nn.Linear(64*14*14//4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self,x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

utils.py
# utils.py
import io
from PIL import Image
import numpy as np
import torch

def pil_compress_gray(tensor, quality=75):
    """
    tensor: torch tensor [H,W] float in [0,1]
    returns tensor [1,H,W] float in [0,1] after Pillow JPEG compress (grayscale)
    """
    arr = (tensor.cpu().numpy() * 255.0).astype(np.uint8)
    pil = Image.fromarray(arr, mode='L')
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=int(quality))
    buf.seek(0)
    pil2 = Image.open(buf).convert('L')
    arr2 = np.array(pil2).astype(np.float32) / 255.0
    return torch.from_numpy(arr2).unsqueeze(0)

train_mnist.py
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

三、运行说明 & 预期

保存上述文件，进入目录执行：

python train_mnist.py


预期（经验值，仅供参考）：

干净准确率 BA：接近常规 MNIST 的水平（> 95% 取决于模型/epoch）

ASR (Pillow Q=90)：应明显上升（如果训练成功，可能达到几十%到接近 100%）；若初始 q 或 lr_q 不合适，ASR 可能较低——可通过调大 poison_rate、延长 epochs、提高 lr_q 或降低 q_min 促使 q 学到更强的量化差异以触发目标。

论文里对 MNIST 的实验是最容易达到高 ASR 的场景——主要是灰度且模型简单，所以这作业适合先拿到可观察的 ASR 曲线。

四、建议调试步骤（如果 ASR 很低）

检查 differentiable pipeline：把 poisoned_imgs 与 imgs_poison 做差可视化，确认能看到微小结构差异（用 matplotlib 展示）；若完全相同说明量化表没学习到变化。

增大学习率 lr_q（比如 1e-1）短期内观察 q_table 变化。

提高 poison_rate 到 10% 或 20% 试试。

增加 epochs 到 50 或 100（MNIST 训练速度快）。

打印 q_table：观察是否被 clamp 在边界；若一直被 clamp 在 q_min，说明优化力不够或方向有问题。

降低可微 round 的温度 t 到 10 或 5 试试（有时过大 t 导致梯度不稳定）。

五、扩展（可选）

把灰度版改为三通道（YCbCr）并对 q_y/q_c 分开建参；

用更精确的 DCT + 高效 block 汇合（unfold/fold）；

增加去噪/防御测试（对 test 图做再压 JPEG(90→50)、Gaussian blur，观察 ASR 变化）。

六、引用（论文）

本实验设计与原论文方法一致（联合训练量化表 q 与模型参数，使 JPEG 行为成为触发条件）。详情请参阅原文。