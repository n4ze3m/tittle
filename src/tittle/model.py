"""The network: word pieces in, three guesses for every piece out."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rotary_tables(t, dim, device, dtype):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    angles = torch.arange(t, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.dropout = dropout

    def forward(self, x, mask):
        b, t, d = x.shape
        dh = d // self.h
        qkv = self.qkv(x).view(b, t, 3, self.h, dh).permute(2, 0, 3, 1, 4)
        cos, sin = rotary_tables(t, dh, x.device, x.dtype)
        q, k, v = rotate(qkv[0], cos, sin), rotate(qkv[1], cos, sin), qkv[2]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(b, t, d))


class ConvModule(nn.Module):
    """A depthwise convolution over the neighbouring pieces."""

    def __init__(self, d, k):
        super().__init__()
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw2 = nn.Conv1d(d, d, 1)

    def forward(self, x, valid):
        x = F.glu(self.pw1(x.transpose(1, 2)), dim=1) * valid[:, None, :]
        return self.pw2(F.silu(self.bn(self.dw(x)))).transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, d, dropout, mult=4.0):
        super().__init__()
        hidden = int(round(mult * d))
        self.a = nn.Linear(d, hidden)
        self.b = nn.Linear(hidden, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.b(self.drop(F.silu(self.a(x))))


class Block(nn.Module):
    """Half a feed-forward layer, attention, convolution, the other half of the feed-forward layer."""

    def __init__(self, d, heads, k, dropout):
        super().__init__()
        self.n1, self.n2, self.n3, self.n4, self.n5 = (nn.LayerNorm(d) for _ in range(5))
        self.ff1 = FeedForward(d, dropout)
        self.att = Attention(d, heads, dropout)
        self.conv = ConvModule(d, k)
        self.ff2 = FeedForward(d, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, valid):
        x = x + 0.5 * self.drop(self.ff1(self.n1(x)))
        x = x + self.drop(self.att(self.n2(x), mask))
        x = x + self.drop(self.conv(self.n3(x), valid))
        x = x + 0.5 * self.drop(self.ff2(self.n4(x)))
        return self.n5(x)


class Tittle(nn.Module):
    """Word pieces in, and for the last piece of every word three guesses out: the mark after the word
    (none, comma, full stop, question mark), its case (lower, Capital, UPPER, special spelling) and its part
    in a number that is written in digits (none, first word of one, later word of one)."""

    def __init__(self, pieces, d=128, layers=4, heads=4, kernel=7, dropout=0.1, numbers=True):
        super().__init__()
        self.embed = nn.Embedding(pieces + 1, d, padding_idx=0)
        self.blocks = nn.ModuleList(Block(d, heads, kernel, dropout) for _ in range(layers))
        self.mark = nn.Linear(d, 4)
        self.case = nn.Linear(d, 4)
        self.number = nn.Linear(d, 3) if numbers else None

    def forward(self, tokens):
        """tokens: (B, T) piece numbers, 0 for padding. Returns (B, T, 4) mark scores, (B, T, 4) case scores
        and, with numbers=True, (B, T, 3) number scores."""
        valid = tokens != 0
        x = self.embed(tokens)
        mask, keep = valid[:, None, None, :], valid.to(x.dtype)
        for block in self.blocks:
            x = block(x, mask, keep)
        return (self.mark(x), self.case(x)) + ((self.number(x),) if self.number is not None else ())
