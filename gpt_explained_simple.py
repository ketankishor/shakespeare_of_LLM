# ==============================================================================
# CLASS 12 INFORMATICS PRACTICES PROJECT — BEGINNER-FRIENDLY COMMENTED VERSION
# Project: Building a Mini-GPT (Shakespeare Text Generator) in Python
# ==============================================================================
# What does my program do?
# 1. Reads a plain text file ('input.txt') containing Shakespeare's plays.
# 2. Converts every unique character (a-z, A-Z, punctuation) into an integer ID.
# 3. Trains a Mini-GPT neural network to play "Guess the Next Letter".
# 4. Generates brand-new Shakespeare-style dialogue one character at a time!
# ==============================================================================

import torch
import torch.nn as nn
from torch.nn import functional as F

# --- STEP 1: MY SETTINGS (HYPERPARAMETERS) ---
# Think of these as simple settings dials for how big and fast my model is:
batch_size = 16      # How many text snippets I practice on at the same time
block_size = 32      # How many past characters my model looks back at (context length)
max_iters = 5000     # Total number of practice rounds (training steps)
eval_interval = 500  # Print my mistake score (loss) every 500 steps
learning_rate = 1e-3 # How fast my model adjusts its numbers when it makes a mistake
device = 'cuda' if torch.cuda.is_available() else 'cpu' # Use GPU if available, else normal CPU
eval_iters = 200     # Number of random samples I use to check my average score
n_embd = 64          # Size of the number-list (vector) representing each character
n_head = 4           # Number of "Attention Heads" looking for clues in parallel
n_layer = 4          # Number of Transformer blocks stacked on top of each other
dropout = 0.0        # Turns off random neurons during big runs to prevent memorizing

torch.manual_seed(1337) # Fixes random numbers so I get the exact same result every run

# --- STEP 2: FILE HANDLING (CBSE CLASS 12 TEXT FILE I/O) ---
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# --- STEP 3: PYTHON SETS, LISTS & DICTIONARIES (MY TOKENIZER) ---
# Computers only understand numbers, not letters!
# First, I find all 65 unique characters in the file and number them 0 to 64.
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Dictionary 1: Letter -> Number (e.g., 'a' -> 39)
stoi = { ch:i for i,ch in enumerate(chars) }
# Dictionary 2: Number -> Letter (e.g., 39 -> 'a')
itos = { i:ch for i,ch in enumerate(chars) }

# Helper functions I wrote to convert text -> list of numbers, and list of numbers -> text
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# --- STEP 4: TRAIN & TEST SPLIT ---
# Convert the entire book into a list/tensor of integers
data = torch.tensor(encode(text), dtype=torch.long)
# I use the first 90% of the book to study (train), and hide the last 10% for testing (val)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# --- STEP 5: PICKING RANDOM PRACTICE SNIPPETS ---
def get_batch(split):
    """Picks random chunks of text X (input) and Y (the very next character to guess)."""
    chosen_data = train_data if split == 'train' else val_data
    ix = torch.randint(len(chosen_data) - block_size, (batch_size,))
    x = torch.stack([chosen_data[i : i+block_size] for i in ix])
    y = torch.stack([chosen_data[i+1 : i+block_size+1] for i in ix]) # shifted 1 letter right!
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    """Calculates my average Mistake Score (Loss) on training and test data. Lower = Better!"""
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# --- STEP 6: BUILDING BLOCKS OF GPT (PYTHON OOP CLASSES) ---

class Head(nn.Module):
    """One 'Attention Head': Lets each letter look back at earlier letters for clues."""

    def __init__(self, head_size):
        super().__init__()
        # Three simple lookup projections:
        # Query = "What clue am I looking for?"
        # Key   = "What clue do I have?"
        # Value = "Here is my information if we match!"
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Triangle mask (tril) blocks future letters so my model can NEVER cheat by peeking ahead!
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        # Match Queries with Keys to see which past letters are most helpful
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        # Hide future letters (set them to -infinity so Softmax turns them into 0%)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1) # Turn scores into percentages that add up to 100%
        wei = self.dropout(wei)
        # Gather information from past letters
        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    """Runs several Attention Heads side-by-side (e.g., one checks spelling, one checks grammar)."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedFoward(nn.Module):
    """The 'Thinking' Layer: After gathering clues from past letters, each letter processes them."""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """One full GPT Layer = Attention (Communication) + FeedForward (Thinking)."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # Notice 'x + ...' -> Shortcut connection that keeps learning smooth!
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    """My Complete Mini-GPT Model."""

    def __init__(self):
        super().__init__()
        # Table 1: Meaning of each of the 65 characters
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # Table 2: Position of each character in the sentence (1st, 2nd, 3rd...)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # Stack of Transformer Blocks
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        # Final scorer: gives 65 scores (one for each possible next character)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb     # Combine character identity + position
        x = self.blocks(x)        # Run through Attention & Thinking blocks
        x = self.ln_f(x)
        logits = self.lm_head(x)  # Predict scores for the next character

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        """Writes new text one character at a time (just like Smart Autocomplete!)."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]        # Keep only the latest 'block_size' letters
            logits, _ = self(idx_cond)             # Get predictions
            logits = logits[:, -1, :]              # Look at the prediction for the newest letter
            probs = F.softmax(logits, dim=-1)      # Convert scores into probabilities (0% to 100%)
            idx_next = torch.multinomial(probs, num_samples=1) # Pick 1 next character
            idx = torch.cat((idx, idx_next), dim=1) # Append the chosen character & repeat!
        return idx

# --- STEP 7: TRAIN MY MODEL & GENERATE SHAKESPEARE! ---
if __name__ == "__main__":
    model = GPTLanguageModel().to(device)
    print(f"Model created with {sum(p.numel() for p in model.parameters())/1e6:.2f} Million parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for step in range(max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss()
            print(f"Step {step}: Train Mistake (Loss) = {losses['train']:.4f}, Test Mistake (Loss) = {losses['val']:.4f}")

        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print("\n--- NEW SHAKESPEARE WRITTEN BY MY PYTHON MODEL ---\n")
    start_char = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(model.generate(start_char, max_new_tokens=500)[0].tolist()))
