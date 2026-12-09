"""Shared forward pass for Fast-DetectGPT and Binoculars.

One pass of a base model and its instruct sibling gives, for every token position t
of a text x_0..x_{L-1} (no special tokens added, truncated to `max_tokens`):

  ll[t]  = log p_instr(x_{t+1} | x_<=t)                         t = 0..L-2
  mu[t]  = sum_v p_base(v | x_<=t) * log p_instr(v | x_<=t)       t = 0..L-1
  var[t] = sum_v p_base(v | x_<=t) * log p_instr(v | x_<=t)^2 - mu[t]^2   t = 0..L-2

Role assignment follows both official defaults (falcon-7b / falcon-7b-instruct):
base = Binoculars observer = Fast-DetectGPT sampling (reference) model, and
instruct = Binoculars performer = Fast-DetectGPT scoring model. The detector scores are
computed from these arrays in `audit.scores`, so formula variants never need rescoring.

Memory: the vocabulary is about 152k, so full logits for a 512-token text are about 300 MB
in fp32 per model. We therefore run each model body to its final hidden states, then apply
the LM head over chunks of positions and compute the softmax statistics in fp32. With the
default head_fp32=False, which every recorded run used, the LM head itself runs in the model
dtype (fp16) and its logits are cast to fp32. The pilot found that an fp32 head did not
consistently reduce the fp16 drift (docs/pilot_report.md, decision log entries 16 and 19).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


class PairScorer:
    def __init__(self, base_id: str, instruct_id: str, device: str = "mps",
                 dtype: str = "float16", max_tokens: int = 512, token_budget: int = 4096,
                 pad_multiple: int = 64, vocab_chunk_tokens: int = 512,
                 base_revision: str | None = None, instruct_revision: str | None = None,
                 head_fp32: bool = False):
        self.device = torch.device(device)
        self.dtype_name = dtype
        self.max_tokens = max_tokens
        self.token_budget = token_budget
        self.pad_multiple = pad_multiple
        self.chunk = vocab_chunk_tokens
        self.head_fp32 = head_fp32

        self.tok = AutoTokenizer.from_pretrained(base_id, revision=base_revision)
        tok_i = AutoTokenizer.from_pretrained(instruct_id, revision=instruct_revision)
        probe = ["Hello world.", "The FPR of a detector’s 1% threshold, été 2026!"]
        assert self.tok.get_vocab() == tok_i.get_vocab(), "tokenizer vocabularies differ"
        for s in probe:
            assert self.tok(s, add_special_tokens=False).input_ids == \
                tok_i(s, add_special_tokens=False).input_ids, "tokenizers disagree"
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

        kw = dict(dtype=_dtype(dtype), low_cpu_mem_usage=True)
        self.base = AutoModelForCausalLM.from_pretrained(base_id, revision=base_revision, **kw).to(self.device).eval()
        self.instr = AutoModelForCausalLM.from_pretrained(instruct_id, revision=instruct_revision, **kw).to(self.device).eval()
        vb = self.base.get_output_embeddings().weight.shape[0]
        vi = self.instr.get_output_embeddings().weight.shape[0]
        assert vb == vi, f"vocab size mismatch {vb} vs {vi}"
        self.vocab = vb
        if head_fp32:
            self.w_base = self.base.get_output_embeddings().weight.float()
            self.w_instr = self.instr.get_output_embeddings().weight.float()

    # ------------------------------------------------------------------ tokenization
    def encode(self, texts: list[str]) -> tuple[list[list[int]], list[int]]:
        """Token ids truncated to max_tokens, plus the untruncated token counts."""
        enc = self.tok(list(texts), add_special_tokens=False).input_ids
        return [ids[: self.max_tokens] for ids in enc], [len(ids) for ids in enc]

    def batches(self, lengths: list[int]) -> list[list[int]]:
        """Group indices into length buckets so each forward pass uses about token_budget
        padded tokens and MPS sees a small number of distinct shapes."""
        order = np.argsort(lengths, kind="stable")
        out, cur, cur_pad = [], [], 0
        for i in order:
            padded = int(math.ceil(lengths[i] / self.pad_multiple) * self.pad_multiple)
            new_pad = max(cur_pad, padded)
            if cur and new_pad * (len(cur) + 1) > self.token_budget:
                out.append(cur)
                cur, new_pad = [], padded
            cur.append(int(i))
            cur_pad = new_pad
        if cur:
            out.append(cur)
        return out

    # ------------------------------------------------------------------ scoring
    def _head(self, which: str, h: torch.Tensor) -> torch.Tensor:
        if self.head_fp32:
            w = self.w_base if which == "base" else self.w_instr
            return h.float() @ w.T
        model = self.base if which == "base" else self.instr
        return model.get_output_embeddings()(h).float()

    @torch.inference_mode()
    def score_ids(self, ids_list: list[list[int]]) -> list[dict]:
        """Per-token arrays for a batch of token id lists (right padded)."""
        lens = [len(x) for x in ids_list]
        T = int(math.ceil(max(lens) / self.pad_multiple) * self.pad_multiple)
        B = len(ids_list)
        input_ids = torch.full((B, T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((B, T), dtype=torch.long)
        for b, ids in enumerate(ids_list):
            input_ids[b, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[b, : len(ids)] = 1
        # next-token labels, -1 where there is no next token inside the text
        labels = torch.full((B, T), -1, dtype=torch.long)
        for b, n in enumerate(lens):
            if n > 1:
                labels[b, : n - 1] = input_ids[b, 1:n]
        input_ids_d, mask_d = input_ids.to(self.device), mask.to(self.device)

        h_b = self.base.get_decoder()(input_ids=input_ids_d, attention_mask=mask_d, use_cache=False).last_hidden_state
        h_i = self.instr.get_decoder()(input_ids=input_ids_d, attention_mask=mask_d, use_cache=False).last_hidden_state
        valid = mask.bool()
        hb, hi = h_b[valid.to(self.device)], h_i[valid.to(self.device)]          # (N, H), row-major order
        lab = labels[valid].to(self.device)                                      # (N,)
        N = hb.shape[0]
        mu = torch.empty(N, dtype=torch.float32, device=self.device)
        var = torch.empty_like(mu)
        ll = torch.empty_like(mu)
        for s in range(0, N, self.chunk):
            e = min(N, s + self.chunk)
            lp_i = torch.log_softmax(self._head("instr", hi[s:e]), dim=-1)
            p_b = torch.softmax(self._head("base", hb[s:e]), dim=-1)
            m = (p_b * lp_i).sum(-1)
            mu[s:e] = m
            var[s:e] = (p_b * lp_i.square()).sum(-1) - m.square()
            ll[s:e] = lp_i.gather(-1, lab[s:e].clamp(min=0).unsqueeze(-1)).squeeze(-1)
            del lp_i, p_b
        mu, var, ll = mu.cpu().numpy(), var.cpu().numpy(), ll.cpu().numpy()
        out, start = [], 0
        for n in lens:
            sl = slice(start, start + n)
            out.append({"n_used": n, "ll": ll[sl][: n - 1].copy(), "mu": mu[sl].copy(),
                        "var": var[sl][: n - 1].copy()})
            start += n
        return out

    def score_texts(self, texts: list[str], progress=None) -> tuple[list[dict], dict]:
        ids, n_full = self.encode(texts)
        results: list[dict | None] = [None] * len(texts)
        t0 = time.time()
        for bi, idx in enumerate(self.batches([len(x) for x in ids])):
            outs = self.score_ids([ids[i] for i in idx])
            for i, o in zip(idx, outs):
                o["n_tokens"] = n_full[i]
                results[i] = o
            if progress:
                progress(bi, len(idx))
        if self.device.type == "mps":
            torch.mps.synchronize()
        stats = {"seconds": time.time() - t0, "texts": len(texts),
                 "tokens": int(sum(len(x) for x in ids))}
        return results, stats
