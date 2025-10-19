diffjpeg.py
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
