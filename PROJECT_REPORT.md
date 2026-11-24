<div align="center">

#### CENTRAL BOARD OF SECONDARY EDUCATION (CBSE)
#### CLASS XII INFORMATICS PRACTICES PROJECT (CODE: 065)

# DAV Public School Koylanagar

---

### INFORMATICS PRACTICES INVESTIGATORY CAPSTONE • SESSION 2026–2027

# Inside Large Language Models: Building a Generative AI Engine from Scratch in Python
*From Character-Level Shakespeare Training to a Zero-Training Open-Weights GPT-2 Terminal LLM*

---

| Field | Details |
| :--- | :--- |
| **Name** | **Ketan Kishor Das** |
| **Class** | XII A |
| **Class Roll No.** | 37 |
| **Board Roll No.** | `________________________` |
| **Subject** | Informatics Practices (065) |
| **Internal Examiner** | Manish Kumar |

</div>

---

## Certificate of Authenticity

This is to certify that **Ketan Kishor Das**, a student of Class XII A (Class Roll No.: 37, Board Roll No.: `________________________`) at **DAV Public School Koylanagar**, has successfully completed the Informatics Practices project titled *“Inside Large Language Models: Building a Generative AI Engine from Scratch in Python”* during the academic year 2026–2027.

This project has been prepared in partial fulfillment of the practical examination requirements prescribed by the Central Board of Secondary Education (CBSE) for **Informatics Practices (Code: 065)**. The Python implementations, experimental analysis, and interactive local LLM application included in this report are the genuine work of the student completed under my guidance.

| Internal Examiner | External Examiner |
| :---: | :---: |
| `____________________________` | `____________________________` |
| **Manish Kumar**<br>Department of Informatics Practices | **CBSE Examiner**<br>(Signature & Date) |

---

## Acknowledgement

I would like to express my heartfelt thanks to my Informatics Practices teacher, **Mr. Manish Kumar**, for his patient guidance, clear feedback, and constant encouragement while I built this project. His support helped me see how everyday Class 12 Python concepts—like reading text files, using dictionaries and lists, writing functions, and creating classes—can be combined to build real Artificial Intelligence programs and usable desktop applications.

I am also grateful to the respected Principal of **DAV Public School Koylanagar** for providing the computer laboratory facilities and a supportive learning environment to carry out my practical work.

Finally, I thank my parents and friends for their encouragement and support throughout the completion of this project.

<div align="right">

**Ketan Kishor Das**  
Class XII A  
Class Roll No.: 37

</div>

---

## Table of Contents

| Ch. | Chapter Title | Summary |
| :---: | :--- | :--- |
| **01** | [Introduction: What Is My Project About?](#chapter-01--introduction-what-is-my-project-about) | How 'Smart Autocomplete' works, my 3-stage progression & Python concepts I used |
| **02** | [System Requirements & Project Files](#chapter-02--system-requirements--project-files) | Python 3, PyTorch, tiktoken, and running everything on a normal PC |
| **03** | [Exploring the Dataset & Converting Text to Numbers](#chapter-03--exploring-the-dataset--converting-text-to-numbers) | Readable sample of `input.txt` (Tiny Shakespeare) + `stoi` / `itos` dictionaries |
| **04** | [Splitting Data & Practice Snippets](#chapter-04--splitting-data--practice-snippets) | My 90/10 Train/Test split, Context length (`block_size`), and batches |
| **05** | [Model 1: My Simple Bigram Model (`bigram.py`)](#chapter-05--model-1-my-simple-bigram-model-bigrampy) | Predicting the next letter by looking at ONLY 1 previous letter |
| **06** | [Model 2: How GPT & Self-Attention Work](#chapter-06--model-2-how-gpt--self-attention-work) | Plain-English guide to Self-Attention, 'No Peeking Ahead', and GPT layers |
| **—** | [Training Deep-Dive: How I Trained My First Two Models from Scratch](#training-deep-dive-builds-1--2--how-i-trained-my-first-two-models-from-scratch) | 5-step Python training loop, `AdamW`, `estimate_loss()`, `lr` & Dropout (Builds 1 & 2) |
| **07** | [Shakespeare Training Results & Source Code](#chapter-07--shakespeare-training-results--source-code) | Mistake graphs, terminal outputs, `bigram.py` & `gpt.py` source code |
| **08** | [Capstone Application: Interactive Local GPT-2 Terminal LLM](#chapter-08--capstone-application-interactive-local-gpt-2-terminal-llm) | Type any prompt in the terminal (`You > `) & stream live responses on CPU |
| **09** | [Conclusion: Connecting My Work to ChatGPT & Bibliography](#chapter-09--conclusion-connecting-my-work-to-chatgpt--bibliography) | Connecting my project to ChatGPT (RLHF) + references I consulted |

---

## Chapter 01 — Introduction: What Is My Project About?

### 1.1 The Big Idea: Demystifying Generative AI in Python
Whenever I type a message on a phone, the keyboard suggests the next word automatically. Modern Large Language Models (LLMs) like GPT-3 and ChatGPT work on that exact same core principle—except instead of just memorizing a few phrases, they use a neural network architecture called a **Transformer** to predict what token comes next based on deep context!

In this Class 12 Informatics Practices project, I set out to understand how Large Language Models actually work from the inside out by writing the Python code myself from scratch—progressing all the way from a tiny toy model to an interactive **124-Million-parameter Terminal LLM** where anyone can type their own prompt and watch the AI stream its response live on a personal computer without needing any training!

### 1.2 My Three-Part Project Progression
I structured my project into three progressive Python builds so that every piece is easy to follow:
- **Build 1 — Simple Bigram Baseline (`bigram.py`):** First, I built a minimal starter model on Shakespeare's plays (`input.txt`) that ONLY looks at 1 previous character to guess the next one. Because its memory is just 1 letter long, its output looks like gibberish.
- **Build 2 — Character-Level Mini-GPT (`gpt.py`):** Next, I added Self-Attention so my program can look back across dozens or hundreds of characters at once. Watching my model train from scratch taught me how a computer learns spelling, character names, and dialogue structure.
- **Build 3 — Capstone Application: Interactive Zero-Training Local GPT-2 CLI (`local_gpt2_app.py`):** To finish with a real usable LLM application that requires zero hardcoded prompts and zero training wait time, I coded the full 12-layer GPT-2 architecture (plus a fast Key-Value memory cache) from scratch in Python and loaded official open-source 124.44-Million-parameter weights directly into my classes. Running `python local_gpt2_app.py` opens a live terminal interface (`You > `) where the user types any prompt and watches the LLM stream multi-paragraph answers word-by-word on CPU!

### 1.3 Python Concepts I Used

| Python Topic | How I Used It in My Project |
| :--- | :--- |
| **File Handling** | I used `open('input.txt', 'r', encoding='utf-8')` and `f.read()` to load text data from disk. |
| **Sets & Sorting** | I used `set(text)` to isolate unique characters and `sorted()` to order all 65 symbols. |
| **Dictionaries** | I built `stoi` and `itos` dictionaries for character mapping, plus `state_dict()` dictionary copying for open weights. |
| **Interactive CLI Input** | I used Python's `while True` `input('You > ')` loop and `print(..., flush=True)` to stream live LLM output. |
| **Data Visualization & OOP** | I tracked training/testing loss metrics over time and organized layers into clean Python classes. |

---

## Chapter 02 — System Requirements & Project Files

I designed all of my scripts to automatically detect whether a CUDA GPU is available and fall back cleanly to any standard laptop or school lab CPU.

| Component / File | Description |
| :--- | :--- |
| **Python Version** | Python 3.10 or newer |
| **Libraries Used** | `torch` (PyTorch engine), `tiktoken` (word tokenizer), `transformers` (to download open GPT-2 weights once) |
| **`input.txt`** | Plain text dataset of Shakespeare's plays (1.11 MB, 40,000 lines, 65 unique characters) |
| **`bigram.py`** | Build 1: My 1-letter memory baseline model (trains in ~6 seconds on CPU) |
| **`gpt.py` / `gpt_cpu_demo.py`** | Build 2: My Mini-GPT trained from scratch on Shakespeare (~2 mins on CPU) |
| **`local_gpt2_app.py`** | Build 3 (Capstone App): Interactive 124M GPT-2 terminal LLM — user types any prompt & gets live streaming output on CPU! |

---

## Chapter 03 — Exploring the Dataset & Converting Text to Numbers

### 3.1 What Does the Tiny Shakespeare Dataset (`input.txt`) Look Like?
For my first two builds, I trained my models on `input.txt`—a plain readable text file containing 40,000 lines (1,115,394 characters) of dramatic dialogue written by William Shakespeare.

Below is the exact opening excerpt from `input.txt` so you can see how the raw dataset looks in readable English—notice how speaker names end with a colon (`:`), followed by their spoken lines and blank lines between turns:

```text
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.

First Citizen:
Let us kill him, and we'll have corn at our own price.
Is't a verdict?

All:
No more talking on't; let it be done: away, away!

Second Citizen:
One word, good citizens.
```

I read this entire file into Python using standard UTF-8 file handling:

```python
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print("Total characters in file:", len(text))  # Prints: 1115394
```

### 3.2 Turning Letters into Numbers (My Dictionary Tokenizer)
Neural networks cannot multiply raw letters like `'A'` or `'?'`—they only process numbers. For my Shakespeare models, I built a simple character-level translator (Tokenizer) using Python sets and dictionaries:
- **Step A:** I used `set(text)` to collect every unique character appearing anywhere in `input.txt` (lowercase a–z, uppercase A–Z, spaces, newlines, punctuation). There are **65 unique characters**.
- **Step B:** I mapped each character to an integer from `0` to `64` using a Python dictionary named `stoi` (*string-to-integer*).
- **Step C:** I created a reverse dictionary named `itos` (*integer-to-string*) to convert predicted numbers back into readable letters.

```python
chars = sorted(list(set(text)))
vocab_size = len(chars)   # 65 unique characters

stoi = { ch:i for i,ch in enumerate(chars) }   # Letter -> Number
itos = { i:ch for i,ch in enumerate(chars) }   # Number -> Letter

encode = lambda s: [stoi[c] for c in s]          # Turns "hii there" into [46, 47, 47, 1, 58, 46, 43, 56, 43]
decode = lambda l: ''.join([itos[i] for i in l]) # Turns [46, 47, 47, ...] back into "hii there"
```

Later, in Chapter 8 (my Capstone GPT-2 Terminal LLM), I upgrade from this 65-character dictionary to the **50,257-word `tiktoken` tokenizer** so my interactive application can read any English prompt I type and stream full words in real time!

---

## Chapter 04 — Splitting Data & Practice Snippets

### 4.1 Keeping 10% of the Book Hidden for Fair Testing
If a student simply memorizes the exact questions from a textbook, nobody can tell if they truly understood the topic. Similarly, to verify that my Mini-GPT learns genuine language patterns rather than memorizing `input.txt`, I split my encoded numbers into two parts using Python slicing:
- **Training Data (First 90% = ~1,000,000 letters):** My model studies and learns from this portion.
- **Validation / Test Data (Last 10% = ~111,000 letters):** I keep this portion hidden during training and use it every few hundred steps to check my model's real Mistake Score on unseen text.

### 4.2 Bite-Sized Practice Chunks (`block_size` & `batch_size`)
Instead of feeding 1 million characters at once, my function `get_batch()` picks small random slices of length `block_size` (for example, 8 characters). One 8-character slice like `'First Ci'` automatically creates **8 separate practice examples** at the same time:

```text
When the input is 'F'        -> The target letter to guess is 'i'
When the input is 'Fi'       -> The target letter to guess is 'r'
When the input is 'Fir'      -> The target letter to guess is 's'
When the input is 'Firs'     -> The target letter to guess is 't'
When the input is 'First'    -> The target letter to guess is ' ' (space)
When the input is 'First '   -> The target letter to guess is 'C'
When the input is 'First C'  -> The target letter to guess is 'i'
When the input is 'First Ci' -> The target letter to guess is 't'
```

Meanwhile, `batch_size` (such as 16 or 32) simply lets my program practice on 16 or 32 independent text snippets side-by-side during every step.

---

## Chapter 05 — Model 1: My Simple Bigram Model (`bigram.py`)

### 5.1 How My Bigram Lookup Table Works
Before building a full Transformer, I wrote `bigram.py` as a simple baseline. My Bigram model is essentially a **65 × 65 score table**: there is one row for each current character, and 65 columns holding scores for what character should come next.

For instance, if the current letter is `'q'`, row `'q'` learns to give a high score to column `'u'`. However, if the current letter is `'e'`, my Bigram model cannot tell whether the word was `'th[e]'` or `'sp[e]ak'`—because it completely ignores everything older than 1 character!

### 5.2 Measuring Mistakes ('Loss') and Sampling Next Letters
To measure accuracy during training, I used **Cross-Entropy Loss**, which acts like a Mistake Score (lower is better):
- **Untrained Random Guessing (Step 0):** Starts at a high Loss score of `4.73`.
- **After 3,000 Steps with AdamW Optimizer:** Drops to `2.49`, where it hits a wall because 1 letter of context is too short to form real English words.

---

## Chapter 06 — Model 2: How GPT & Self-Attention Work

Why are `gpt.py` and my Capstone GPT-2 Terminal LLM so much smarter than `bigram.py`? Because instead of looking at only 1 token, GPT looks back across a wide context window (32 to 1,024 tokens) and lets tokens share clues with one another!

<div align="center">
  <img src="fig_6_1_gpt_flowchart.png" alt="Step-by-Step GPT Architecture Flowchart" width="680"/>
  <p><em>Figure 6.1: Step-by-step visual guide showing how my Python GPT architecture reads user input and generates new text.</em></p>
</div>

### 6.1 Plain-English Guide to 'Self-Attention'
Imagine reading the incomplete line: `'ROMEO: Where art th___'`. To predict `'ou'`, I naturally look back at earlier clues in the line. Self-Attention is how I programmed each token to ask earlier tokens for clues using three small number-lists:
- **1. Query (*'What clue am I looking for?'*):** The current token searches backward for relevant context.
- **2. Key (*'What clue do I contain?'*):** Each earlier token advertises what information and role it holds.
- **3. Value (*'Here is my information!'*):** Whenever a Query strongly matches an earlier Key, that past token passes its Value forward.

By running multiple Attention Heads side-by-side (**Multi-Head Attention**), one head can focus on spelling or word grammar while other heads track punctuation, paragraph theme, or character names!

### 6.2 The Golden Rule: 'Look Back, Never Peek Ahead!'
During training, the whole sentence is already inside the file. If letter #4 could see letter #5, the network would simply copy the answer instead of learning to predict! I prevented peeking by applying a lower-triangular mask (`tril`) that blocks all future positions:

<div align="center">
  <img src="fig_6_2_no_peeking_rule.png" alt="No Peeking Ahead Rule" width="760"/>
  <p><em>Figure 6.2: When predicting after 's', my model gathers clues from 'F', 'i', and 'r' (green), while future characters (red) remain hidden.</em></p>
</div>

### 6.3 Position Tables, Thinking Layers & Shortcut Links
- **Position Embeddings:** Because Self-Attention compares tokens without knowing their order, I add a position vector (`0, 1, 2...`) so the model knows exact word/letter order.
- **Feed-Forward 'Thinking' Layer (MLP):** After Attention gathers clues from past tokens, a 2-layer neural network lets each token process those clues.
- **Shortcut Links & LayerNorm:** Writing each block as `x = x + block(x)` and balancing numbers with `LayerNorm` keeps deep 6-layer and 12-layer Transformers stable.

---

## Training Deep-Dive (Builds 1 & 2) — How I Trained My First Two Models from Scratch

### 1. Starting from Zero Knowledge (Random Initialization)
Unlike my Capstone GPT-2 application in Build 3 (which loads pre-trained open weights), my first two builds—Build 1 (`bigram.py`) and Build 2 (`gpt.py` / `gpt_cpu_demo.py`)—begin with completely random decimal numbers inside every table and layer. Before training starts at Step 0, neither model knows a single English word, punctuation rule, or character name! If I ask either model to generate text before training, it prints random characters like `'k?Z!q$pL'` because every one of the 65 possible characters starts with roughly an equal 1-in-65 chance.

Training is the automated Python process of turning those random starting numbers into meaningful language patterns by letting the program practice millions of character predictions on `input.txt` and learn from its mistakes.

### 2. The Five-Step Training Loop in Python
Remarkably, both Build 1 (`4,225` parameters) and Build 2 (`209,729` parameters on CPU / `10.79 Million` parameters on GPU) learn using the exact same 5-line Python loop inside PyTorch:

<div align="center">
  <img src="fig_training_loop_flowchart.png" alt="5-Step Python Training Loop Flowchart" width="800"/>
  <p><em>Training Loop Flowchart: How every single step of my Python loop tests predictions, finds mistakes, and updates weights.</em></p>
</div>

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    # Step 1: Pick a random batch of input snippets (xb) and true next letters (yb)
    xb, yb = get_batch('train')

    # Step 2: Forward Pass — ask the model to guess & measure its Mistake Score (loss)
    logits, loss = model(xb, yb)

    # Step 3: Clear old correction notes from the previous step
    optimizer.zero_grad(set_to_none=True)

    # Step 4: Backward Pass — trace which weights caused the mistake
    loss.backward()

    # Step 5: Update Pass — nudge every weight slightly in the right direction!
    optimizer.step()
```

- **Step 1 — Sampling Practice Questions (`xb`, `yb`):** `get_batch('train')` grabs random text chunks from the first 90% of `input.txt`. For every letter in `xb`, the matching position in `yb` holds the true next letter written by Shakespeare.
- **Step 2 — Forward Pass & Mistake Score (Cross-Entropy Loss):** My model outputs 65 scores (`logits`) for every position. `F.cross_entropy()` compares the model's probability for the true target letter `yb`: if the model gave a tiny probability to the right answer, the Loss (Mistake Score) is high (`~4.7`); as its guesses get sharper, the Loss drops toward `1.5`.
- **Step 3 — Clearing Previous Feedback (`zero_grad`):** PyTorch accumulates feedback notes by default, so I wipe last step's notes clean before calculating fresh ones.
- **Step 4 — Tracing Blame Backward (`loss.backward`):** Known as *Backpropagation*, PyTorch automatically works backward from the final Mistake Score through every layer to figure out whether each individual number inside my model should be slightly increased or slightly decreased.
- **Step 5 — Updating the Weights (`optimizer.step` with `AdamW`):** My `AdamW` optimizer nudges all parameters by a tiny step size called the **Learning Rate (`lr`)** so the model improves smoothly without overshooting.

### 3. Checking Fairly Without Memorizing (`@torch.no_grad` & `estimate_loss`)
During training, looking at the Mistake Score on a single batch can jump up and down depending on whether that random snippet had easy words or unusual names. Even worse, a large neural network might start memorizing the 90% training text instead of learning general English rules (a problem called *Overfitting*).

To track genuine learning fairly in both Build 1 and Build 2, I wrote a helper function called `estimate_loss()` that pauses training every few hundred steps:
- **`model.eval()` and `@torch.no_grad()`:** Temporarily switches off training behaviors (like Dropout) and tells PyTorch not to record backpropagation notes—saving memory and running much faster.
- **Averaging 200 Batches on Both Splits:** Calculates the average Loss across 200 random batches from the 90% Training split AND 200 random batches from the hidden 10% Validation split, then calls `model.train()` to resume learning.

```python
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()   # Switch to testing mode
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()  # Switch back to training mode!
    return out
```

### 4. How Training Differs Between Build 1 (Bigram) and Build 2 (Mini-GPT)
Even though both builds share the same 5-step training loop, what happens inside the model during those steps—and the settings required to train them safely—are very different:

| Training Aspect | Build 1: Simple Bigram (`bigram.py`) | Build 2: Mini-GPT (`gpt_cpu_demo.py` / `gpt.py`) |
| :--- | :--- | :--- |
| **Parameters Trained** | `4,225` numbers (one 65×65 table) | `209,729` (CPU demo) / `10,788,929` (full `gpt.py`) |
| **Context Window (`block_size`)** | 8 characters (uses only last 1) | 32 characters (CPU) / 256 characters (full GPU) |
| **Batch Size (`batch_size`)** | 32 parallel chunks (256 predictions/step) | 16 (CPU) / 64 parallel chunks (16,384 predictions/step) |
| **Learning Rate (`lr`)** | `1e-2` (`0.01`) — large fast nudges | `1e-3` (CPU) / `3e-4` (`0.0003`) — gentle careful nudges |
| **Dropout Regularization** | None needed (table is too small to memorize) | `dropout = 0.2` (randomly mutes 20% links so it generalizes) |
| **Training Steps & Time** | 3,000 steps (~6 seconds on CPU) | 5,000 steps (~2 mins on CPU / ~12 mins on GPU) |
| **What It Learns by the End** | Common 2-letter pairs (`'th'`, `'qu'`, `'in'`, `': 
'`) | Words, speaker turns (`'GLOUCESTER:'`), punctuation & verse! |

### 5. Why Mini-GPT Needed Gentle Learning Rates & Dropout
- **Why a Smaller Learning Rate?** In Build 1, updating a flat lookup table is simple, so a large learning rate (`1e-2`) works immediately. In Build 2, stacking multiple Self-Attention and Feed-Forward layers means a huge nudge at Step 100 would scramble delicate patterns across all layers at once—so gentle steps (`1e-3` on CPU, `3e-4` on full GPT) let all Attention Heads coordinate smoothly.
- **Why Dropout (`0.2`) in Full Mini-GPT?** With over 10 Million parameters in full `gpt.py`, the network is big enough to memorize exact lines of Shakespeare. Adding `nn.Dropout(0.2)` randomly switches off 20% of connections on each training step, forcing my Mini-GPT to learn general spelling and dialogue rules rather than relying on any single memorized path.
- **Watching Intelligence Emerge Across Steps:** During my 5,000-step Mini-GPT run, Steps `0–500` learned spaces, vowels, and line breaks; Steps `500–2,000` learned short common words (`'the'`, `'and'`, `'you'`, `'shall'`) and uppercase speaker labels ending in colons; and Steps `2,000–5,000` refined multi-word phrases and dramatic Shakespearean rhythm!

---

## Chapter 07 — Shakespeare Training Results & Source Code

### 7.1 Comparing My Trained-from-Scratch Shakespeare Models
I executed `bigram.py` and my CPU Mini-GPT (`gpt_cpu_demo.py`) on `input.txt` and compared them with the full 6-layer `gpt.py` run:

| Model | Memory Span | Test Mistake Score | What My Output Looked Like |
| :--- | :--- | :---: | :--- |
| **Untrained Model (Step 0)** | 0 letters | `4.72` | Pure random symbols & gibberish |
| **Build 1: My Bigram (`bigram.py`)** | Only 1 letter back | `2.49` | Short fake syllables (`'MARI he avayokis...'`) |
| **Build 2A: My Mini-GPT on CPU** | 32 letters back | `1.82` | Real speaker names (`'GLOUCESTER:'`), short English words! |
| **Build 2B: My Full Mini-GPT on GPU** | 256 letters back | `1.49` | Clear play dialogues, punctuation, and poetic phrasing! |

<div align="center">
  <img src="fig_7_1_loss_curves.png" alt="Training and Validation Loss Curves" width="800"/>
  <p><em>Figure 7.1: Mistake Score (Loss) dropping during training. My Bigram model stalled at 2.49 (left), whereas my Mini-GPT dropped to 1.82 on CPU and 1.49 on GPU (right).</em></p>
</div>

<div align="center">
  <img src="fig_7_2_terminal_bigram.png" alt="Terminal Output of bigram.py" width="760"/>
  <p><em>Figure 7.2: Terminal output when I ran bigram.py (~6 seconds on CPU).</em></p>
</div>

<div align="center">
  <img src="fig_7_3_terminal_gpt_cpu.png" alt="Terminal Output of gpt_cpu_demo.py" width="760"/>
  <p><em>Figure 7.3: Terminal output when I ran my CPU Mini-GPT (gpt_cpu_demo.py), showing speaker turns like 'GLOUCESTER:' and real English words.</em></p>
</div>

### 7.2 Source Code — Build 1: Simple Bigram Model (`bigram.py`)

<details>
<summary><b>Click to expand full <code>bigram.py</code> source code</b></summary>

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 32 # how many independent sequences will we process in parallel?
block_size = 8 # what is the maximum context length for predictions?
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
# ------------

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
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

# super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):

        # idx and targets are both (B,T) tensor of integers
        logits = self.token_embedding_table(idx) # (B,T,C)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # get the predictions
            logits, loss = self(idx)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = BigramLanguageModel(vocab_size)
m = model.to(device)

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
```

</details>

*(Also available directly at [`bigram.py`](bigram.py))*

### 7.3 Source Code — Build 2: Character-Level Mini-GPT (`gpt.py`)

<details>
<summary><b>Click to expand full <code>gpt.py</code> source code</b></summary>

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 256 # what is the maximum context length for predictions?
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
# ------------

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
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

class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # input of size (batch, time-step, channels)
        # output of size (batch, time-step, head size)
        B,T,C = x.shape
        k = self.key(x)   # (B,T,hs)
        q = self.query(x) # (B,T,hs)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,hs)
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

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
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # better init, not covered in the original GPT video, but important, will cover in followup video
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = GPTLanguageModel()
m = model.to(device)
# print the number of parameters in the model
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
#open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))
```

</details>

*(Also available directly at [`gpt.py`](gpt.py) and beginner-commented [`gpt_explained_simple.py`](gpt_explained_simple.py))*

---

## Chapter 08 — Capstone Application: Interactive Local GPT-2 Terminal LLM

### 8.1 How My Interactive Personal-Computer LLM Works
Training Mini-GPT from scratch on `input.txt` showed how Transformers learn, yet a tiny model trained only on 1 MB of Shakespeare cannot respond to general modern English topics. Training a modern 124-Million-parameter LLM from scratch would normally require weeks on cloud supercomputers.

To create a real, usable desktop application that behaves just like a standard terminal LLM—with **NO hardcoded prompts** and **ZERO training required**—I built `local_gpt2_app.py`:
- **1. Built from Scratch in Python + Fast KV-Cache:** I wrote the complete 12-layer GPT-2 neural network myself in pure PyTorch classes (`LayerNorm`, `CausalSelfAttention`, `MLP` with GELU, `Block`, and `LocalGPT2`), including a **Key-Value (KV) Memory Cache** so my CPU reuses past word calculations seamlessly.
- **2. Powered by Open-Source Weights (124.44M Parameters):** In my `from_pretrained('gpt2')` method, my program loads the publicly released 124.44M-parameter GPT-2 weights directly into my custom Python classes.
- **3. Interactive `'You > '` Prompt with Live Word-by-Word Streaming:** When I run `python local_gpt2_app.py`, there are no hardcoded prompts! It opens an interactive terminal loop (`You > `) using Python's `input()` function. I can type any topic or opening paragraph, press Enter, and watch `LLM > ` stream the generated essay word-by-word directly onto the screen using `print(..., flush=True)`—until I type `exit` to close the session!

<div align="center">
  <img src="fig_8_1_capstone_open_weights.png" alt="Capstone Open Weights GPT-2 Architecture" width="800"/>
  <p><em>Figure 8.1: How my Capstone Application combines my scratch-written PyTorch classes and open-source GPT-2 weights into an interactive terminal LLM.</em></p>
</div>

### 8.2 Live Interactive Terminal Session on CPU
Below is an actual terminal session from running `python local_gpt2_app.py` on CPU, where I typed an essay prompt at the `You > ` cursor, watched the 124.44M-parameter model stream a rich multi-paragraph response live under `LLM > ` in 9.38 seconds, and then typed `exit` to close the program:

<div align="center">
  <img src="fig_8_2_terminal_local_gpt2.png" alt="Interactive Local GPT-2 Terminal Session" width="800"/>
  <p><em>Figure 8.2: Interactive terminal session of local_gpt2_app.py: typing a custom prompt at 'You > ' and receiving a live-streamed 165-token essay response under 'LLM > ' on CPU.</em></p>
</div>

### 8.3 Complete Source Code — Interactive Terminal LLM (`local_gpt2_app.py`)

<details>
<summary><b>Click to expand full <code>local_gpt2_app.py</code> source code</b></summary>

```python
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
```

</details>

*(Also available directly at [`local_gpt2_app.py`](local_gpt2_app.py))*

---

## Chapter 09 — Conclusion: Connecting My Work to ChatGPT & Bibliography

### 9.1 Summary of All Three Builds in My Project

| Program | Parameters | Vocabulary | Training Needed | Result Achieved |
| :--- | :---: | :---: | :---: | :--- |
| **Build 1: `bigram.py`** | `4,225` | 65 characters | Trained (~6s CPU) | Baseline 1-letter lookup; outputs simple syllables |
| **Build 2: `gpt.py` / CPU demo** | `0.21M – 10.8M` | 65 characters | Trained (~2m CPU) | Learns Shakespeare dialogue & roles via Self-Attention |
| **Build 3: `local_gpt2_app.py`** | **`124.44 Million`** | 50,257 sub-words | **Zero Training (Open Weights!)** | Interactive `'You > '` terminal LLM streaming responses live on CPU |

### 9.2 How My Capstone Model Connects to ChatGPT
Both my Shakespeare Mini-GPT and my interactive 124M Local GPT-2 Terminal LLM represent **Stage 1** of Large Language Model creation (*Pre-Training*)—meaning they act as intelligent document and essay completers that continue whatever prompt I type at `You > `. Turning a base GPT engine into a conversational assistant like ChatGPT simply adds **Supervised Fine-Tuning (SFT)** on Question-Answer dialogues followed by **Reinforcement Learning from Human Feedback (RLHF)**:

<div align="center">
  <img src="fig_9_1_chatgpt_pipeline.png" alt="Connecting GPT Pre-training to ChatGPT" width="800"/>
  <p><em>Figure 9.1: How Stage 1 (the GPT engine I built and ran interactively in Python) forms the foundation of modern assistants like ChatGPT.</em></p>
</div>

### 9.3 Conclusion
Completing this Informatics Practices project showed me that Large Language Models are not mysterious black boxes. Using clean Python classes, dictionaries, file handling, interactive input loops, and Self-Attention, I was able to watch a small model learn to write like Shakespeare from scratch, and then scale that exact same Python architecture up to **124.44 Million open-weight parameters** to build an interactive, live-streaming terminal LLM right on my personal computer.

### 9.4 Bibliography & References
1. Karpathy, Andrej (2023). *“Let's build GPT: from scratch, in code, spelled out.”* Neural Networks: Zero to Hero Lecture. https://youtu.be/kCc8FmEb1nY
2. Karpathy, Andrej (2023). *Google Colaboratory Notebook — Building a GPT.* https://colab.research.google.com/drive/1JMLa53HDuA-i7ZBmqV7ZnA3c_fvtXnx-
3. Karpathy, Andrej (2023). *ng-video-lecture GitHub Repository.* https://github.com/karpathy/ng-video-lecture
4. Karpathy, Andrej (2023). *nanoGPT: Open-source GPT-2 implementation & weight loading reference.* https://github.com/karpathy/nanoGPT
5. Vaswani, A., et al. (2017). *“Attention Is All You Need.”* NeurIPS, arXiv:1706.03762. https://arxiv.org/abs/1706.03762
6. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *“Language Models are Unsupervised Multitask Learners (GPT-2 Open Weights).”* OpenAI.
7. Brown, T. B., et al. (2020). *“Language Models are Few-Shot Learners (GPT-3).”* NeurIPS, arXiv:2005.14165. https://arxiv.org/abs/2005.14165
8. OpenAI (2022). *“Introducing ChatGPT.”* OpenAI Blog. https://openai.com/blog/chatgpt
