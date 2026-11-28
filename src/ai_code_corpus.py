"""Curated 5-era landmark AI / Computer Vision Python source code corpus for the 5-piece exhibition.

Every preset parses as valid Python (verified by ast.parse) and also exports raw continuous
code streams + punchy hero equation fragments for BSOD-style direct overlay without strict
formatting/indentation constraints:
  1. genesis     (1943-1957): McCulloch & Pitts Artificial Neuron + Frank Rosenblatt Perceptron
  2. backprop    (1986):      Rumelhart, Hinton & Williams Error Backpropagation (Nature)
  3. cnn_resnet  (1998-2015): Yann LeCun LeNet-5 + He et al. Deep Residual Learning (ResNet, #1 cited)
  4. transformer (2017):      Vaswani et al. "Attention Is All You Need" (Self-Attention)
  5. diffusion   (2020):      Ho, Jain & Abbeel Denoising Diffusion Probabilistic Models (DDPM)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CodeDocument:
    """Landmark AI source code corpus entry."""

    left_title: str
    left_code: str
    right_title: str | None = None
    right_code: str | None = None
    hero_fragments: tuple[str, ...] = ()
    default_layout: str = "stream-tear"


_GENESIS_CODE = """\
# [1943] McCulloch & Pitts — A Logical Calculus of the Ideas Immanent in Nervous Activity
import numpy as np


def mcculloch_pitts_neuron(x: np.ndarray, weights: np.ndarray, theta: float) -> int:
    potential = float(np.dot(x, weights))
    return 1 if potential >= theta else 0


# [1957] Frank Rosenblatt — The Perceptron: A Perceiving and Recognizing Automaton
class Perceptron:
    def __init__(self, dim: int, lr: float = 0.01):
        self.weights = np.zeros(dim, dtype=np.float32)
        self.bias = 0.0
        self.lr = lr

    def net_input(self, x: np.ndarray) -> float:
        return float(np.dot(x, self.weights) + self.bias)

    def predict(self, x: np.ndarray) -> int:
        return 1 if self.net_input(x) >= 0.0 else 0

    def fit_step(self, x: np.ndarray, y_true: int) -> float:
        error = y_true - self.predict(x)
        self.weights += self.lr * error * x
        self.bias += self.lr * error
        return abs(error)
"""

_BACKPROP_CODE = """\
# [1986] Rumelhart, Hinton & Williams — Learning Representations by Back-Propagating Errors
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(a: np.ndarray) -> np.ndarray:
    return a * (1.0 - a)


class BackpropLayer:
    def __init__(self, d_in: int, d_out: int):
        self.W = np.random.randn(d_in, d_out) * np.sqrt(2.0 / d_in)
        self.b = np.zeros((1, d_out))

    def forward(self, a_prev: np.ndarray) -> np.ndarray:
        self.a_prev = a_prev
        self.z = a_prev @ self.W + self.b
        self.a = sigmoid(self.z)
        return self.a

    def backward(self, grad_out: np.ndarray, lr: float = 1e-2) -> np.ndarray:
        # Chain Rule: dL/dW = a_prev^T @ (dL/da * sigma'(z))
        delta = grad_out * sigmoid_prime(self.a)
        dW = self.a_prev.T @ delta
        db = np.sum(delta, axis=0, keepdims=True)
        grad_prev = delta @ self.W.T
        self.W -= lr * dW
        self.b -= lr * db
        return grad_prev
"""

_CNN_RESNET_CODE = """\
# [1998] LeCun et al. LeNet-5 & [2015] He, Zhang, Ren & Sun — Deep Residual Learning (ResNet)
import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNetStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), kernel_size=2)
        return F.relu(self.conv2(x))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)  # H(x) = F(x) + x
"""

_TRANSFORMER_CODE = """\
# [2017] Vaswani et al. — Attention Is All You Need (Transformer Architecture)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, value)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8):
        super().__init__()
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        b, t, c = x.shape
        q = self.w_q(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        ctx = scaled_dot_product_attention(q, k, v, mask)
        return self.w_o(ctx.transpose(1, 2).contiguous().view(b, t, c))
"""

_DIFFUSION_CODE = """\
# [2020] Ho, Jain & Abbeel — Denoising Diffusion Probabilistic Models (DDPM)
import torch
import torch.nn.functional as F


def linear_beta_schedule(timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
    betas = torch.linspace(beta_start, beta_end, timesteps)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bar


def q_sample(x_0: torch.Tensor, t: torch.Tensor, alpha_bar: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    # Forward diffusion: q(x_t | x_0) = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
    sqrt_ab = torch.sqrt(alpha_bar[t]).view(-1, 1, 1, 1)
    sqrt_one_minus_ab = torch.sqrt(1.0 - alpha_bar[t]).view(-1, 1, 1, 1)
    return sqrt_ab * x_0 + sqrt_one_minus_ab * eps


def p_losses(denoise_model, x_0: torch.Tensor, t: torch.Tensor, alpha_bar: torch.Tensor) -> torch.Tensor:
    noise = torch.randn_like(x_0)
    x_t = q_sample(x_0, t, alpha_bar, noise)
    pred_noise = denoise_model(x_t, t)
    return F.mse_loss(noise, pred_noise)


def p_sample_step(denoise_model, x_t: torch.Tensor, t: int, betas, alphas, alpha_bar) -> torch.Tensor:
    eps_theta = denoise_model(x_t, t)
    coef = betas[t] / torch.sqrt(1.0 - alpha_bar[t])
    mean = (1.0 / torch.sqrt(alphas[t])) * (x_t - coef * eps_theta)
    return mean if t == 0 else mean + torch.sqrt(betas[t]) * torch.randn_like(x_t)
"""

# Canonical 5-piece exhibition order
EXHIBITION_5_PRESETS: tuple[str, ...] = (
    "genesis",
    "backprop",
    "cnn_resnet",
    "transformer",
    "diffusion",
)

PRESETS: dict[str, CodeDocument] = {
    "genesis": CodeDocument(
        left_title="01_genesis_1943_1957.py",
        left_code=_GENESIS_CODE,
        hero_fragments=(
            "1943::McCulloch_Pitts(dot(x,w)>=theta)",
            "1957::Perceptron::w+=lr*(y-y_hat)*x",
            "potential=float(np.dot(x,weights))",
            "return 1 if net_input(x)>=0.0 else 0",
            "error=y_true-self.predict(x);self.bias+=lr*error",
        ),
        default_layout="stream-tear",
    ),
    "backprop": CodeDocument(
        left_title="02_backprop_1986.py",
        left_code=_BACKPROP_CODE,
        hero_fragments=(
            "1986::Rumelhart_Hinton_Williams::BACKPROP",
            "delta=grad_out*a*(1.0-a)",
            "dW=a_prev.T@delta;W-=lr*dW",
            "sigmoid(z)=1.0/(1.0+exp(-z))",
            "grad_prev=delta@self.W.T  # CHAIN_RULE",
        ),
        default_layout="edge-cascade",
    ),
    "cnn_resnet": CodeDocument(
        left_title="03_cnn_resnet_1998_2015.py",
        left_code=_CNN_RESNET_CODE,
        hero_fragments=(
            "2015::ResNet::H(x)=F(x)+x",
            "return F.relu(out+identity)",
            "nn.Conv2d(ch,ch,3,padding=1,bias=False)",
            "1998::LeNet5::max_pool2d(relu(conv1(x)))",
            "out=self.bn2(self.conv2(F.relu(bn1(conv1(x)))))",
        ),
        default_layout="block-patch",
    ),
    "transformer": CodeDocument(
        left_title="04_transformer_2017.py",
        left_code=_TRANSFORMER_CODE,
        hero_fragments=(
            "2017::Attention(Q,K,V)=softmax(Q@K.T/sqrt(d_k))@V",
            "scores=matmul(q,k.transpose(-2,-1))/sqrt(d_k)",
            "class MultiHeadAttention(d_model=512,h=8)",
            "weights=F.softmax(scores,dim=-1)",
            "ctx=scaled_dot_product_attention(q,k,v,mask)",
        ),
        default_layout="diagonal-matrix",
    ),
    "diffusion": CodeDocument(
        left_title="05_diffusion_ddpm_2020.py",
        left_code=_DIFFUSION_CODE,
        hero_fragments=(
            "2020::DDPM::x_t=sqrt(ab)*x_0+sqrt(1-ab)*eps",
            "loss=F.mse_loss(noise,eps_theta(x_t,t))",
            "q(x_t|x_0)=N(sqrt(alpha_bar)*x_0,(1-alpha_bar)*I)",
            "mean=(1/sqrt(alpha_t))*(x_t-coef*eps_theta)",
            "alpha_bar=torch.cumprod(1.0-betas,dim=0)",
        ),
        default_layout="radial-dissolve",
    ),
    # Backward-compatible aliases
    "lineage": CodeDocument(
        left_title="ai_lineage_1943_2020.py",
        left_code=_GENESIS_CODE + "\n" + _BACKPROP_CODE,
        right_title="modern_ai_2015_2020.py",
        right_code=_CNN_RESNET_CODE + "\n" + _TRANSFORMER_CODE + "\n" + _DIFFUSION_CODE,
        hero_fragments=(
            "1943::McCulloch_Pitts",
            "1986::dW=a_prev.T@delta",
            "2015::H(x)=F(x)+x",
            "2017::softmax(Q@K.T/sqrt(d_k))@V",
            "2020::x_t=sqrt(ab)*x_0+sqrt(1-ab)*eps",
        ),
        default_layout="stream-tear",
    ),
    "resnet": CodeDocument(
        left_title="03_cnn_resnet_1998_2015.py",
        left_code=_CNN_RESNET_CODE,
        hero_fragments=(
            "2015::ResNet::H(x)=F(x)+x",
            "return F.relu(out+identity)",
            "nn.Conv2d(ch,ch,3,padding=1,bias=False)",
        ),
        default_layout="block-patch",
    ),
}


def load_ai_code(preset: str = "genesis", code_file: str | None = None) -> CodeDocument:
    """Load one of the 5 curated AI landmark code presets or a custom Python source file."""
    if code_file:
        p = Path(code_file)
        text = p.read_text(encoding="utf-8")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:6]
        return CodeDocument(
            left_title=p.name,
            left_code=text,
            hero_fragments=tuple(lines) if lines else (p.name,),
            default_layout="stream-tear",
        )
    if preset not in PRESETS:
        raise ValueError(f"Unsupported ai-code-preset: {preset}. Choose from {list(PRESETS.keys())}")
    return PRESETS[preset]


def build_raw_code_stream(
    preset: str = "genesis",
    code_file: str | None = None,
    seed: int = 42,
) -> tuple[str, list[str], str]:
    """Flatten landmark AI Python code into a raw unbroken BSOD-style continuous character stream.

    Intentionally breaks strict line breaks and indentation so code flows like a corrupted memory
    dump / error-text overlay directly onto the inherited pixel-coded canvas.
    Returns (continuous_stream, hero_fragments, default_layout).
    """
    import numpy as np

    doc = load_ai_code(preset=preset, code_file=code_file)
    combined = doc.left_code + ("\n" + doc.right_code if doc.right_code else "")
    raw_lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]

    rng = np.random.default_rng(seed + 19)
    seps = [" ; ", " :: ", " // ", "  ", " | ", " => "]
    chunks: list[str] = []
    for ln in raw_lines:
        chunks.append(ln)
        chunks.append(str(rng.choice(seps)))

    # Interleave hero equation fragments so iconic math recurs reliably across the frame
    heroes = list(doc.hero_fragments) if doc.hero_fragments else raw_lines[:4]
    stream = "".join(chunks)
    if not stream:
        stream = "0x00 // AI_CORE"
    return stream, heroes, doc.default_layout
