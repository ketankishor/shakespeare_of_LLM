# ==============================================================================
# CAPSTONE APPLICATION: INTERACTIVE LOCAL GPT-2 (124M) ENGINE IN PYTHON
# Zero Training Required — Loads Official Open-Source Pre-Trained Weights on CPU
# ==============================================================================
# How does my Capstone Application work?
# 1. I build the exact 12-layer GPT-2 neural network architecture from scratch
#    in pure PyTorch (CausalSelfAttention, GELU MLP, LayerNorm, GPT blocks).
# 2. Instead of spending days training on supercomputers, my `from_pretrained()`
#    method downloads OpenAI's open-source 124-Million-parameter GPT-2 weights
#    and copies every weight matrix directly into my custom Python classes!
# 3. Just like a standard LLM CLI, running `python local_gpt2_app.py` opens an
#    interactive terminal prompt (`You > `) where anyone can type any topic or
#    opening sentence and watch the AI stream its response live word-by-word!
# ==============================================================================

import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken


class LayerNorm(nn.Module):
    """Keeps numbers balanced inside each layer (supports optional bias)."""

    def __init__(self, ndim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """Multi-Head Self-Attention with Key-Value (KV) Cache for fast CPU streaming."""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size),
        )

    def forward(self, x, past_kv=None):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        head_size = C // self.n_head
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        # Reuse cached Keys & Values from earlier words so CPU doesn't recompute them!
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
        present_kv = (k, v)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_size))
        if T > 1:
            total_len = k.size(-2)
            mask = self.bias[:, :, total_len - T : total_len, :total_len]
            att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y), present_kv


class MLP(nn.Module):
    """The 'Thinking' Feed-Forward network inside each GPT-2 block."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    """One complete GPT-2 Transformer Block (Attention + MLP + Shortcut links)."""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, past_kv=None):
        attn_out, present_kv = self.attn(self.ln_1(x), past_kv=past_kv)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv


@dataclass
class GPTConfig:
    block_size: int = 1024   # Remembers up to 1,024 sub-word tokens at once
    vocab_size: int = 50257  # Official GPT-2 BPE vocabulary size
    n_layer: int = 12        # 12 Transformer blocks
    n_head: int = 12         # 12 Attention heads per block
    n_embd: int = 768        # 768 numbers per token vector
    bias: bool = True


class LocalGPT2(nn.Module):
    """Full 124M-Parameter GPT-2 Architecture Built from Scratch."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),  # Word Token Embeddings
                wpe=nn.Embedding(config.block_size, config.n_embd),  # Word Position Embeddings
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx, past_kvs=None):
        B, T = idx.size()
        past_len = 0 if past_kvs is None else past_kvs[0][0].size(-2)
        pos = torch.arange(past_len, past_len + T, dtype=torch.long, device=idx.device)

        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        new_kvs = []
        for i, block in enumerate(self.transformer.h):
            layer_past = None if past_kvs is None else past_kvs[i]
            x, present_kv = block(x, past_kv=layer_past)
            new_kvs.append(present_kv)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x[:, [-1], :])
        return logits, new_kvs

    @classmethod
    def from_pretrained(cls, model_type="gpt2"):
        """Loads official open-source GPT-2 weights into my scratch-built model!"""
        from transformers import GPT2LMHeadModel

        configs = {
            "gpt2":        dict(n_layer=12, n_head=12, n_embd=768),   # 124M params
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M params
        }
        print(f"[1/2] Building scratch LocalGPT2 architecture ({model_type})...")
        config = GPTConfig(**configs[model_type])
        model = cls(config)
        sd = model.state_dict()
        sd_keys = [k for k in sd.keys() if not k.endswith(".attn.bias")]

        print(f"[2/2] Loading open-source '{model_type}' weights...")
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()
        sd_keys_hf = [
            k for k in sd_hf.keys()
            if not k.endswith(".attn.masked_bias") and not k.endswith(".attn.bias")
        ]

        transposed = ["attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"]
        assert len(sd_keys_hf) == len(sd_keys), f"Key mismatch: {len(sd_keys_hf)} vs {len(sd_keys)}"

        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Ready! Loaded {total_params:.2f} Million open-weight parameters on CPU/GPU.\n")
        return model

    @torch.no_grad()
    def stream_response(
        self,
        prompt: str,
        enc,
        device: str,
        max_new_tokens: int = 180,
        temperature: float = 0.65,
        top_k: int = 25,
        repetition_penalty: float = 1.04,
    ):
        """Streams response tokens live to the terminal just like a standard LLM!"""
        input_ids = torch.tensor([enc.encode(prompt)], dtype=torch.long, device=device)
        idx = input_ids
        past_kvs = None

        print(f"\nLLM > {prompt}", end="", flush=True)
        t0 = time.time()
        generated_count = 0

        for step in range(max_new_tokens):
            idx_input = idx if past_kvs is None else idx[:, -1:]
            logits, past_kvs = self(idx_input, past_kvs=past_kvs)
            logits = logits[:, -1, :]

            # Prevent abrupt end-of-document cutoff mid-response
            logits[0, enc.eot_token] = -float("Inf")

            # Gentle sliding-window repetition penalty for natural multi-paragraph prose
            if repetition_penalty != 1.0:
                for token_id in set(idx[0, -45:].tolist()):
                    if logits[0, token_id] > 0:
                        logits[0, token_id] /= repetition_penalty
                    else:
                        logits[0, token_id] *= repetition_penalty

            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            generated_count += 1

            token_str = enc.decode([idx_next.item()])
            print(token_str, end="", flush=True)

            # Once 145 tokens are reached, finish cleanly at the next sentence-ending period!
            if step >= 145 and any(p in token_str for p in (".", "!", "?")):
                break

        dt = time.time() - t0
        print(f"\n\n[{generated_count} tokens generated on {device.upper()} in {dt:.2f}s]\n")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(12)

    model = LocalGPT2.from_pretrained("gpt2")
    model.eval()
    model.to(device)

    enc = tiktoken.get_encoding("gpt2")

    print("=" * 72)
    print("  LOCAL GPT-2 (124M) TERMINAL LLM — Built from Scratch in Python")
    print("  Type any prompt below and press Enter (type 'exit' or 'quit' to close)")
    print("=" * 72)

    while True:
        try:
            user_prompt = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nClosing Local GPT-2 session. Goodbye!")
            break

        if not user_prompt:
            continue
        if user_prompt.lower() in {"exit", "quit", "q"}:
            print("Closing Local GPT-2 session. Goodbye!")
            break

        model.stream_response(user_prompt, enc=enc, device=device)


if __name__ == "__main__":
    main()
