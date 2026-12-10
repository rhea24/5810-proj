"""Staff-level recognition: image of one staff to semantic token sequence."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch

from omr.data.primus import resize_to_height, to_tensor
from omr.inference.postprocess import load_tie_params, rescore_ties
from omr.models.crnn import ctc_beam_search, ctc_greedy_decode_with_conf
from omr.train.train_recognizer import load_model


def read_alts_on() -> bool:
    """OMR_READ_ALTS=1: each note and rest also gets the reader's distribution over written values."""
    return os.environ.get("OMR_READ_ALTS", "0") == "1" or os.environ.get("OMR_BAR_REPAIR", "0") == "1"


def _value_maps(vocab):
    notes: Dict[str, List[int]] = {}
    rests: Dict[str, List[int]] = {}
    for i, t in enumerate(vocab.itos):
        if t.startswith("note-"):
            body = t.split("-", 1)[1].replace("_fermata", "")
            if "_" not in body:
                continue
            notes.setdefault(body.split("_", 1)[1], []).append(i)
        elif t.startswith("rest-"):
            rests.setdefault(t.split("-", 1)[1].replace("_fermata", ""), []).append(i)
    return notes, rests


PAPER_ESTIMATE_SCALE = 4


def normalize_background(img: np.ndarray, ksize: Optional[int] = None) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]
    if ksize is None:
        # ~ one staff height for single-staff images, ~1/12 of the page otherwise
        ksize = int(max(25, min(h, w) * (0.45 if min(h, w) < 400 else 0.08))) | 1
    # shrunk first: a bright speck inside a shadow would make the closing (a max filter) report white there
    scale = PAPER_ESTIMATE_SCALE if min(h, w) >= 800 else 1
    src = cv2.resize(img, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA) if scale > 1 else img
    k = max(3, ksize // scale) | 1
    bg = cv2.morphologyEx(src, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    if scale > 1:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.maximum(bg, 1).astype(np.float32)
    norm = np.clip(img.astype(np.float32) / bg * 255.0, 0, 255).astype(np.uint8)
    lo, hi = np.percentile(norm, 0.5), np.percentile(norm, 97)
    if hi - lo > 20:
        norm = np.clip((norm.astype(np.float32) - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return norm


class StaffRecognizer:
    def __init__(self, ckpt_path: str, device: Optional[str] = None, use_ema: bool = True,
                 lm_path: Optional[str] = None, lm_weight: float = 0.1, len_bonus: float = 0.1,
                 tie_rescoring=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.sem_vocab, self.agn_vocab, self.ckpt = load_model(ckpt_path, self.device, use_ema)
        self.tie_params = load_tie_params(tie_rescoring)
        self.lm = None
        self.lm_weight, self.len_bonus = lm_weight, len_bonus
        if lm_path:
            import os
            if os.path.exists(lm_path):
                from omr.models.ngram import TokenNGram
                self.lm = TokenNGram.load(lm_path)
        for m in self.model.modules():
            if isinstance(m, torch.nn.LSTM):
                m.flatten_parameters()
        self.height = self.model.height
        self.max_width = int(self.ckpt.get("args", {}).get("max_width", 2400))
        self._value_ids = None
        self._bn_source = None

    def _adapt_norm(self, alpha: float) -> None:
        if self._bn_source is None:
            self._bn_source = {}
            for name, m in self.model.named_modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    self._bn_source[name] = (m.running_mean.clone(), m.running_var.clone())

                    def hook(mod, inp, _name=name):
                        a = getattr(self, "_bn_alpha", 0.0)
                        mean0, var0 = self._bn_source[_name]
                        if a <= 0:
                            mod.running_mean.copy_(mean0); mod.running_var.copy_(var0)
                            return
                        xin = inp[0].float()
                        mean = xin.mean(dim=(0, 2, 3))
                        var = xin.var(dim=(0, 2, 3), unbiased=False)
                        mod.running_mean.copy_((1 - a) * mean0 + a * mean)
                        mod.running_var.copy_((1 - a) * var0 + a * var)
                        if getattr(self, "bn_seen", None) is not None:
                            self.bn_seen.setdefault(_name, []).append((mean.cpu(), var.cpu()))
                    m.register_forward_pre_hook(hook)
        self._bn_alpha = float(alpha)

    def prepare(self, img: np.ndarray) -> np.ndarray:
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return resize_to_height(img, self.height, self.max_width)

    @torch.no_grad()
    def recognize_batch(self, imgs: Sequence[np.ndarray], beam: int = 0) -> List[Dict]:
        if not imgs:
            return []
        prepared = [self.prepare(im) for im in imgs]
        W = max(p.shape[1] for p in prepared)
        W = ((W + 63) // 64) * 64
        x = torch.zeros(len(prepared), 1, self.height, W)
        widths = torch.zeros(len(prepared), dtype=torch.long)
        for i, p in enumerate(prepared):
            t = to_tensor(p)
            x[i, :, :, : t.shape[2]] = t
            widths[i] = t.shape[2]
        x = x.to(self.device)
        adabn = float(os.environ.get("OMR_ADABN", "0") or 0)
        if adabn > 0 or self._bn_source is not None:
            self._adapt_norm(adabn)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            sem_logits, agn_logits, lengths = self.model(x, widths.to(self.device))
        sem_logits = sem_logits.float()
        tie_id = self.sem_vocab.stoi.get("tie", -1) if (self.tie_params and beam == 0) else -1
        dec = ctc_greedy_decode_with_conf(sem_logits, lengths, gap_token=tie_id)
        alts_on = read_alts_on() or getattr(self, "want_alts", False)
        if alts_on:
            if self._value_ids is None:
                self._value_ids = _value_maps(self.sem_vocab)
            probs_all = sem_logits.softmax(-1).cpu()
        results = []
        for i, item in enumerate(dec):
            toks, confs, frames = item[0], item[1], item[2]
            gaps = item[3] if len(item) > 3 else None
            if beam > 0:
                ids = ctc_beam_search(sem_logits[i].log_softmax(-1), int(lengths[i]), beam=beam,
                                      lm=self.lm, lm_weight=self.lm_weight, len_bonus=self.len_bonus)
                if ids != toks:
                    if len(ids) == len(frames):
                        pass
                    elif frames:
                        frames = [int(round(frames[0] + (frames[-1] - frames[0]) * k / max(1, len(ids) - 1))) for k in range(len(ids))]
                    else:
                        frames = [0] * len(ids)
                    confs = [1.0] * len(ids)
                toks = ids
            scale = imgs[i].shape[1] / float(prepared[i].shape[1])  # original px per resized px
            xs = [int(f * self.model.width_div * scale) for f in frames]
            tokens = self.sem_vocab.decode(toks)
            vals = None
            if alts_on:
                vals = []
                L = int(lengths[i])
                for tok, f in zip(tokens, frames):
                    kind = "note" if tok.startswith("note-") else ("rest" if tok.startswith("rest-") else None)
                    if kind is None:
                        vals.append(None)
                        continue
                    w = probs_all[i, max(0, f - 1):min(L, f + 2)].max(0).values
                    ids = self._value_ids[0] if kind == "note" else self._value_ids[1]
                    dist = {v: float(w[idx].sum()) for v, idx in ids.items()}
                    tot = sum(dist.values()) or 1.0
                    vals.append({v: round(p / tot, 5) for v, p in dist.items() if p / tot >= 1e-4})
            if gaps is not None:
                new, idx = rescore_ties(tokens, confs, gaps, return_index=True, **self.tie_params)
                if new != tokens:
                    xs2, confs2, vals2 = [], [], []
                    for k in idx:
                        if k >= 0:
                            xs2.append(xs[k]); confs2.append(confs[k])
                            if vals is not None:
                                vals2.append(vals[k])
                        else:                      # an inserted tie sits at its left note
                            xs2.append(xs2[-1] if xs2 else 0); confs2.append(0.5)
                            if vals is not None:
                                vals2.append(None)
                    tokens, xs, confs = new, xs2, confs2
                    if vals is not None:
                        vals = vals2
            results.append({
                "tokens": tokens,
                "confidences": confs,
                "x_positions": xs,
                "min_confidence": min(confs) if confs else 1.0,
            })
            if vals is not None:
                results[-1]["value_posteriors"] = vals
        return results

    def recognize(self, img: np.ndarray, beam: int = 0) -> Dict:
        return self.recognize_batch([img], beam=beam)[0]
