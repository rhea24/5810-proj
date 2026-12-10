"""CRNN-CTC staff recognizer."""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class ConvStage(nn.Module):
    def __init__(self, cin: int, cout: int, pool: Tuple[int, int], n_convs: int = 2, dropout: float = 0.0):
        super().__init__()
        layers = []
        c = cin
        for _ in range(n_convs):
            layers += [nn.Conv2d(c, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.1, inplace=True)]
            c = cout
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers.append(nn.MaxPool2d(pool))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class FramePositions(nn.Module):
    """Where a frame is: fixed sinusoids plus a learnt convolution over neighbouring frames."""

    def __init__(self, d: int, kernel: int = 15):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=16)
        self.d = d

    def forward(self, x):
        T = x.shape[1]
        pos = torch.arange(T, device=x.device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.d, 2, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / self.d))
        pe = torch.zeros(T, self.d, device=x.device)
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        return x + pe[None].to(x.dtype) + F.gelu(self.conv(x.transpose(1, 2))).transpose(1, 2)


class GatedSelfAttention(nn.Module):
    """Self-attention after the BiLSTM; each layer's change is scaled by a weight that starts at 0."""

    def __init__(self, d: int, layers: int, heads: int = 8, feed_forward: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.pos = FramePositions(d)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, feed_forward, dropout=dropout, batch_first=True, norm_first=True)
                                     for _ in range(layers)])
        self.gates = nn.ParameterList([nn.Parameter(torch.zeros(())) for _ in range(layers)])

    def forward(self, x, lengths):
        T = x.shape[1]
        pad = torch.arange(T, device=x.device)[None] >= lengths.to(x.device)[:, None]
        for i, layer in enumerate(self.layers):
            y = layer(self.pos(x) if i == 0 else x, src_key_padding_mask=pad)
            x = x + self.gates[i] * (y - x)
        return x


class CRNN(nn.Module):
    POOLS = ((2, 2), (2, 2), (2, 1), (2, 1))

    def __init__(self, n_sem: int, n_agn: int = 0, height: int = 128,
                 channels: Sequence[int] = (32, 64, 128, 256), d_model: int = 512,
                 rnn_hidden: int = 256, rnn_layers: int = 2, dropout: float = 0.25,
                 conv_dropout: float = 0.05, stem_convs: int = 1, attn_layers: int = 0):
        super().__init__()
        assert height % 16 == 0, "height must be divisible by 16"
        self.height = height
        self.n_sem, self.n_agn = n_sem, n_agn
        self.channels = tuple(channels)
        self.d_model, self.rnn_hidden, self.rnn_layers = d_model, rnn_hidden, rnn_layers
        self.dropout_p, self.conv_dropout = dropout, conv_dropout
        self.stem_convs = stem_convs

        stages = []
        cin = 1
        for si, (cout, pool) in enumerate(zip(channels, self.POOLS)):
            n_convs = stem_convs if si == 0 else 2
            stages.append(ConvStage(cin, cout, pool, n_convs=n_convs, dropout=conv_dropout))
            cin = cout
        self.cnn = nn.Sequential(*stages)
        self.width_div = 4
        feat_dim = channels[-1] * (height // 16)
        self.proj = nn.Sequential(nn.Linear(feat_dim, d_model), nn.LayerNorm(d_model), nn.LeakyReLU(0.1), nn.Dropout(dropout))
        # stacked single-layer BiLSTMs with explicit dropout (faster than cuDNN's fused dropout)
        self.rnns = nn.ModuleList()
        din = d_model
        for _ in range(rnn_layers):
            self.rnns.append(nn.LSTM(din, rnn_hidden, num_layers=1, bidirectional=True, batch_first=True))
            din = 2 * rnn_hidden
        self.attn_layers = attn_layers
        self.attn = GatedSelfAttention(2 * rnn_hidden, attn_layers) if attn_layers > 0 else None
        self.drop = nn.Dropout(dropout)
        self.head_sem = nn.Linear(2 * rnn_hidden, n_sem)
        self.head_agn = nn.Linear(2 * rnn_hidden, n_agn) if n_agn > 0 else None

    def config(self) -> dict:
        cfg = dict(n_sem=self.n_sem, n_agn=self.n_agn, height=self.height, channels=list(self.channels),
                   d_model=self.d_model, rnn_hidden=self.rnn_hidden, rnn_layers=self.rnn_layers,
                   dropout=self.dropout_p, conv_dropout=self.conv_dropout, stem_convs=self.stem_convs)
        if self.attn_layers:
            cfg["attn_layers"] = self.attn_layers
        return cfg

    def frame_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        return torch.div(widths, self.width_div, rounding_mode="floor").clamp(min=1)

    def forward(self, x: torch.Tensor, widths: Optional[torch.Tensor] = None):
        """Returns (sem_logits [B,T,V], agn_logits [B,T,V'] or None, frame_lengths [B])."""
        B = x.shape[0]
        f = self.cnn(x)
        _, C, Hp, T = f.shape
        f = f.permute(0, 3, 1, 2).reshape(B, T, C * Hp)
        if widths is None:
            lengths = torch.full((B,), T, dtype=torch.long, device=x.device)
        else:
            lengths = self.frame_lengths(widths).clamp(max=T)
        # sequence encoder runs in fp32 (cuDNN LSTM is faster and more stable there)
        with torch.autocast(device_type="cuda", enabled=False):
            f = self.proj(f.float())
            need_pack = bool((lengths < T).any())
            out = f
            for li, rnn in enumerate(self.rnns):
                if li > 0:
                    out = self.drop(out)
                if need_pack:
                    packed = pack_padded_sequence(out, lengths.cpu(), batch_first=True, enforce_sorted=False)
                    out, _ = rnn(packed)
                    out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
                else:
                    out, _ = rnn(out)
            if self.attn is not None:
                out = self.attn(out, lengths)
            out = self.drop(out)
            sem = self.head_sem(out)
            agn = self.head_agn(out) if self.head_agn is not None else None
        return sem, agn, lengths


@torch.no_grad()
def ctc_greedy_decode(logits: torch.Tensor, lengths: torch.Tensor, blank: int = 0):
    best = logits.argmax(-1).cpu()
    lengths = lengths.cpu()
    results = []
    for b in range(best.shape[0]):
        seq = best[b, : int(lengths[b])].tolist()
        out = []
        prev = blank
        for t in seq:
            if t != blank and t != prev:
                out.append(t)
            prev = t
        results.append(out)
    return results


@torch.no_grad()
def ctc_greedy_decode_with_conf(logits: torch.Tensor, lengths: torch.Tensor, blank: int = 0, gap_token: int = -1):
    """Per sequence (tokens, confidences, frames); with gap_token also its best probability per gap."""
    probs = logits.float().softmax(-1).cpu()
    best = probs.argmax(-1)
    lengths = lengths.cpu()
    results = []
    for b in range(best.shape[0]):
        L = int(lengths[b])
        seq = best[b, :L].tolist()
        toks, confs, frames = [], [], []
        prev = blank
        for t_idx, t in enumerate(seq):
            p = float(probs[b, t_idx, t])
            if t != blank and t != prev:
                toks.append(t); confs.append(p); frames.append(t_idx)
            elif t != blank and t == prev and toks:
                confs[-1] = max(confs[-1], p)
            prev = t
        if gap_token >= 0:
            col = probs[b, :, gap_token]
            bounds = [-1] + frames + [L]
            gaps = [float(col[a + 1: c].max()) if c > a + 1 else 0.0 for a, c in zip(bounds[:-1], bounds[1:])]
            results.append((toks, confs, frames, gaps))
        else:
            results.append((toks, confs, frames))
    return results


def ctc_beam_search(log_probs: torch.Tensor, length: int, beam: int = 8, blank: int = 0,
                    lm=None, lm_weight: float = 0.1, len_bonus: float = 0.1, topk: int = 12):
    """CTC prefix beam search for one sequence (log_probs: [T,V]), optionally with n-gram LM fusion."""
    import math
    from .ngram import BOS, EOS
    lp = log_probs[:length].detach().float().cpu().numpy()
    T, V = lp.shape
    NEG = -1e30

    def lse(a, b):
        if a <= NEG:
            return b
        if b <= NEG:
            return a
        m = max(a, b)
        return m + math.log(math.exp(a - m) + math.exp(b - m))

    def lm_score(prefix, c):
        if lm is None:
            return 0.0
        order = lm.order
        hist = ([BOS] * (order - 1) + list(prefix))[-(order - 1):] if order > 1 else []
        return lm_weight * lm.logprob(hist, c)

    # prefix: [log p ending in blank, log p ending in non-blank, lm score]
    beams = {(): [0.0, NEG, 0.0]}
    for t in range(T):
        cand = lp[t].argsort()[-min(V, topk):]
        if lp[t, blank] > NEG and blank not in cand:
            cand = list(cand) + [blank]
        nxt = {}

        def get(prefix):
            if prefix not in nxt:
                nxt[prefix] = [NEG, NEG, 0.0]
            return nxt[prefix]

        for prefix, (pb, pnb, lms) in beams.items():
            ptot = lse(pb, pnb)
            e = get(prefix)
            e[0] = lse(e[0], ptot + lp[t, blank]); e[2] = lms
            for c in cand:
                c = int(c)
                if c == blank:
                    continue
                p = lp[t, c]
                if prefix and prefix[-1] == c:
                    # same symbol: stays the same prefix (from non-blank) or extends (from blank)
                    e2 = get(prefix)
                    e2[1] = lse(e2[1], pnb + p); e2[2] = lms
                    np_ = prefix + (c,)
                    e3 = get(np_)
                    e3[1] = lse(e3[1], pb + p)
                    e3[2] = lms + lm_score(prefix, c)
                else:
                    np_ = prefix + (c,)
                    e3 = get(np_)
                    e3[1] = lse(e3[1], ptot + p)
                    e3[2] = lms + lm_score(prefix, c)
        ranked = sorted(nxt.items(), key=lambda kv: -(lse(kv[1][0], kv[1][1]) + kv[1][2] + len_bonus * len(kv[0])))
        beams = dict(ranked[:beam])

    def final(kv):
        prefix, (pb, pnb, lms) = kv
        eos = lm_weight * lm.logprob(([BOS] * (lm.order - 1) + list(prefix))[-(lm.order - 1):], EOS) if (lm is not None and lm.order > 1) else 0.0
        return lse(pb, pnb) + lms + eos + len_bonus * len(prefix)

    best = max(beams.items(), key=final)
    return list(best[0])
