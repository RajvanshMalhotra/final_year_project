"""Level 6: kernels that real LLM, speech and multimodal training actually spends time in, at real model sizes.

Why (5 Dec, user): KernelBench level 1 is mostly textbook single ops at arbitrary sizes; production training needs
specific fused kernels at specific shapes. Sizes come from public configs: Qwen2.5-1.5B (hidden 1536, MLP 8960,
12 query / 2 KV heads, head dim 128, vocab 151,936), Whisper (80 mel bins, 201 FFT bins, 3,000 frames per 30 s),
Mamba (causal conv width 4), Conformer (depthwise conv 31), BigVGAN-style vocoders (Snake activation), ViT-B/16
and SigLIP (patch 16, width 768), DiT-XL (width 1152, adaLN), CLIP (contrastive loss).
Limits, stated plainly: FORWARD pass only and fp32 (the checker's current mode). Training also needs the backward
pass and bf16; both are the next checker extension, not covered here. Several tasks overlap level-1 operations
(RMSNorm, attention, cross-entropy), so this set is a production benchmark and RL task pool, never mixed into the
level-1 test or used to claim level-1 results.
Run with KA_MAX_INPUT_ELEMS=536870912 so the loader does not shrink real sizes (the 16M default was for a T4).

  python -m kernel_agent.real_tasks write
"""
from __future__ import annotations

import pathlib

OUT = pathlib.Path(__file__).parent / "real_tasks"
H = "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n"

TASKS = {
    # ---------------- LLM (Qwen2.5-1.5B) ----------------
    "QwenRMSNorm": '''tokens = 8192
hidden = 1536


class Model(nn.Module):
    """RMSNorm of a decoder layer (Qwen2 / Llama): x * rsqrt(mean(x^2) + eps) * weight, over the hidden dim."""
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(1.0 + 0.1 * torch.randn(hidden))

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + 1e-6) * self.weight


def get_inputs():
    return [torch.randn(tokens, hidden)]


def get_init_inputs():
    return [hidden]
''',
    "QwenSwiGLU": '''tokens = 8192
intermediate = 8960


class Model(nn.Module):
    """SwiGLU activation of the MLP: silu(gate) * up (gate and up are the two projections' outputs)."""
    def forward(self, gate, up):
        return F.silu(gate) * up


def get_inputs():
    return [torch.randn(tokens, intermediate), torch.randn(tokens, intermediate)]


def get_init_inputs():
    return []
''',
    "QwenRoPE": '''batch = 4
heads = 12
seq = 2048
head_dim = 128


class Model(nn.Module):
    """Rotary position embedding applied to queries: q * cos + rotate_half(q) * sin (cos, sin: [seq, head_dim])."""
    def forward(self, q, cos, sin):
        half = q.shape[-1] // 2
        rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
        return q * cos + rot * sin


def get_inputs():
    pos = torch.arange(seq, dtype=torch.float32)[:, None]
    inv = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ang = torch.cat((pos * inv, pos * inv), dim=-1)
    return [torch.randn(batch, heads, seq, head_dim), ang.cos(), ang.sin()]


def get_init_inputs():
    return []
''',
    "FusedLinearCrossEntropy": '''tokens = 4096
hidden = 1536
vocab = 151936


class Model(nn.Module):
    """LM head + loss: mean cross-entropy of (hidden @ weight^T) against labels, vocab 151,936. Materialising the
    [tokens, vocab] logits is one of the largest memory costs of LLM training; fusing the matmul and the loss
    avoids it."""
    def forward(self, h, weight, labels):
        return F.cross_entropy(h @ weight.t(), labels)


def get_inputs():
    return [torch.randn(tokens, hidden), torch.randn(vocab, hidden) * 0.02, torch.randint(0, vocab, (tokens,))]


def get_init_inputs():
    return []
''',
    "GQACausalAttention": '''batch = 2
q_heads = 12
kv_heads = 2
seq = 2048
head_dim = 128


class Model(nn.Module):
    """Causal grouped-query attention (12 query heads share 2 KV heads, Qwen2.5-1.5B)."""
    def forward(self, q, k, v):
        g = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def get_inputs():
    return [torch.randn(batch, q_heads, seq, head_dim), torch.randn(batch, kv_heads, seq, head_dim),
            torch.randn(batch, kv_heads, seq, head_dim)]


def get_init_inputs():
    return []
''',
    "MoETopKRouter": '''tokens = 8192
experts = 64
top_k = 8


class Model(nn.Module):
    """Mixture-of-experts router: softmax over experts, keep the top 8, renormalise, return dense [tokens, experts]
    routing weights (zero for unselected experts)."""
    def forward(self, logits):
        p = torch.softmax(logits, dim=-1)
        w, idx = torch.topk(p, top_k, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        return torch.zeros_like(p).scatter(-1, idx, w)


def get_inputs():
    return [torch.randn(tokens, experts)]


def get_init_inputs():
    return []
''',
    # ---------------- speech ----------------
    "WhisperLogMel": '''batch = 8
n_freq = 201
frames = 3000
n_mels = 80


class Model(nn.Module):
    """Whisper log-mel features from a power spectrogram: mel filterbank, log10 with floor, clamp to (max - 8),
    then (x + 4) / 4."""
    def forward(self, power, filters):
        mel = filters @ power
        log_spec = torch.log10(torch.clamp(mel, min=1e-10))
        log_spec = torch.maximum(log_spec, log_spec.amax(dim=(-2, -1), keepdim=True) - 8.0)
        return (log_spec + 4.0) / 4.0


def get_inputs():
    return [torch.rand(batch, n_freq, frames) ** 2, torch.rand(n_mels, n_freq) * 0.05]


def get_init_inputs():
    return []
''',
    "CausalDepthwiseConv1dSiLU": '''batch = 8
channels = 1536
seqlen = 2048
width = 4


class Model(nn.Module):
    """Mamba-style causal depthwise conv1d (width 4) + SiLU: each channel sees only past positions."""
    def __init__(self, channels, width):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(channels, 1, width) * 0.3)
        self.bias = nn.Parameter(torch.randn(channels) * 0.1)

    def forward(self, x):
        L = x.shape[-1]
        y = F.conv1d(x, self.weight, self.bias, padding=self.weight.shape[-1] - 1, groups=x.shape[1])
        return F.silu(y[..., :L])


def get_inputs():
    return [torch.randn(batch, channels, seqlen)]


def get_init_inputs():
    return [channels, width]
''',
    "ConformerGLUDepthwiseConv": '''batch = 8
channels = 512
frames = 1500
kernel = 31


class Model(nn.Module):
    """Conformer convolution module core: GLU over channels, depthwise conv (kernel 31, same padding), SiLU."""
    def __init__(self, channels, kernel):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(channels, 1, kernel) * 0.1)

    def forward(self, x):
        y = F.glu(x, dim=1)
        y = F.conv1d(y, self.weight, padding=self.weight.shape[-1] // 2, groups=y.shape[1])
        return F.silu(y)


def get_inputs():
    return [torch.randn(batch, 2 * channels, frames)]


def get_init_inputs():
    return [channels, kernel]
''',
    "SnakeActivation": '''batch = 8
channels = 512
time = 8192


class Model(nn.Module):
    """Snake activation of neural vocoders (BigVGAN): x + sin(alpha * x)^2 / alpha, alpha per channel."""
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(0.5 + torch.rand(channels))

    def forward(self, x):
        a = self.alpha.view(1, -1, 1)
        return x + torch.sin(a * x) ** 2 / (a + 1e-9)


def get_inputs():
    return [torch.randn(batch, channels, time)]


def get_init_inputs():
    return [channels]
''',
    "GroupNormSiLU": '''batch = 8
channels = 512
height = 64
width = 64


class Model(nn.Module):
    """GroupNorm (32 groups, affine) + SiLU: the normalisation block of diffusion U-Nets and audio decoders."""
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        with torch.no_grad():
            self.norm.weight.add_(0.1 * torch.randn(channels)); self.norm.bias.add_(0.1 * torch.randn(channels))

    def forward(self, x):
        return F.silu(self.norm(x))


def get_inputs():
    return [torch.randn(batch, channels, height, width)]


def get_init_inputs():
    return [channels]
''',
    # ---------------- vision / multimodal ----------------
    "ViTPatchEmbed": '''batch = 32
image = 224
patch = 16
width = 768


class Model(nn.Module):
    """ViT / SigLIP patch embedding: 16x16 patches -> width-768 tokens, [batch, patches, width]."""
    def __init__(self, patch, width):
        super().__init__()
        self.proj = nn.Conv2d(3, width, kernel_size=patch, stride=patch)

    def forward(self, images):
        return self.proj(images).flatten(2).transpose(1, 2)


def get_inputs():
    return [torch.randn(batch, 3, image, image)]


def get_init_inputs():
    return [patch, width]
''',
    "CLIPContrastiveLoss": '''pairs = 4096
dim = 768


class Model(nn.Module):
    """CLIP contrastive loss: L2-normalise image and text embeddings, scaled similarity matrix, mean of the
    cross-entropy over rows (image->text) and columns (text->image)."""
    def forward(self, img, txt):
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        logits = (1.0 / 0.07) * img @ txt.t()
        labels = torch.arange(logits.shape[0], device=logits.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


def get_inputs():
    return [torch.randn(pairs, dim), torch.randn(pairs, dim)]


def get_init_inputs():
    return []
''',
    "DiTAdaLNModulate": '''batch = 8
tokens = 4096
width = 1152


class Model(nn.Module):
    """DiT adaLN-zero modulation: LayerNorm without affine, then x * (1 + scale) + shift per sample."""
    def forward(self, x, shift, scale):
        x = F.layer_norm(x, (x.shape[-1],), eps=1e-6)
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def get_inputs():
    return [torch.randn(batch, tokens, width), torch.randn(batch, width) * 0.1, torch.randn(batch, width) * 0.1]


def get_init_inputs():
    return []
''',
}


def write():
    OUT.mkdir(exist_ok=True)
    for f in OUT.glob("*.py"):
        f.unlink()
    for i, (name, body) in enumerate(TASKS.items(), 1):
        (OUT / f"{i}_{name}.py").write_text(H + body)
    print(f"{len(TASKS)} real-model tasks -> {OUT}")


if __name__ == "__main__":
    import sys
    {"write": write}[sys.argv[1]]()
