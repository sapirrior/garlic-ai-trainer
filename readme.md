# ============================================
# FILE: README.md
# ============================================
# 🧄 Garlic - Simple & Powerful PyTorch Training Library

**Garlic** is a minimalist yet powerful PyTorch library for training character-level text generation models. Built with simplicity and efficiency in mind, it's perfect for beginners and low-end devices.

## ✨ Features

- 🚀 **Easy to use** - Train models with a single command
- 💾 **Automatic metadata** - Saves model info in JSON for easy loading
- ⚙️ **Highly configurable** - Customize everything via config.json
- 🎯 **Interactive testing** - Test your model in a console loop
- 📊 **Validation tracking** - Monitor training progress
- 🧠 **Optimized architecture** - LSTM-based with gradient clipping and dropout

## 📁 Project Structure

```
Garlic/
├── config.json      # Training configuration
├── trainer.py       # Train your model
├── test.py          # Single-shot testing
├── load.py          # Interactive testing loop
├── data.txt         # Your training data
├── edith.pth        # Trained model (generated)
└── edith.json       # Model metadata (generated)
```

## 🚀 Quick Start

### 1. Installation

```bash
pip install torch
```

### 2. Prepare Your Data

Create a `data.txt` file with your training text:

```
This is my training data.
It can be anything you want to train on.
The more data, the better the model!
```

### 3. Configure Training

Edit `config.json` to customize your training:

```json
{
  "model": {
    "embed_size": 128,      // Embedding dimension
    "hidden_size": 256,     // LSTM hidden size
    "num_layers": 2,        // Number of LSTM layers
    "dropout": 0.2          // Dropout rate
  },
  "training": {
    "seq_len": 64,          // Sequence length
    "batch_size": 32,       // Batch size
    "learning_rate": 0.001, // Learning rate
    "epochs": 20,           // Number of epochs
    "gradient_clip": 5.0    // Gradient clipping value
  }
}
```

### 4. Train Your Model

```bash
python trainer.py
```

Output:
```
🚀 Garlic Trainer initialized on cuda
📖 Loading data from data.txt...
✓ Loaded 50000 characters
📚 Vocabulary size: 87
🧠 Model created with 245087 parameters
🎯 Starting training for 20 epochs...
```

### 5. Test Your Model

**Single Test:**
```bash
python test.py "Once upon a time"
```

**Interactive Mode:**
```bash
python load.py
```

This opens an interactive console where you can continuously test prompts:
```
🧄 Garlic Interactive Mode
============================================================
📦 Loading model from edith.pth...
✓ Model loaded on cuda
📊 Parameters: 245087
📅 Trained: 2026-01-20 15:30:45

💡 Type 'quit' or 'exit' to stop

🎯 Enter prompt: Hello
📝 Generated:
------------------------------------------------------------
Hello world is the best
------------------------------------------------------------
```

## 📖 Detailed Usage

### Configuration Guide

#### Model Parameters

| Parameter | Description | Recommended Range |
|-----------|-------------|-------------------|
| `embed_size` | Character embedding dimension | 64-256 |
| `hidden_size` | LSTM hidden layer size | 128-512 |
| `num_layers` | Number of LSTM layers | 1-3 |
| `dropout` | Dropout rate for regularization | 0.1-0.5 |

#### Training Parameters

| Parameter | Description | Tips |
|-----------|-------------|------|
| `seq_len` | Input sequence length | Longer = better context, more memory |
| `batch_size` | Samples per batch | Lower for low-end devices (8-32) |
| `learning_rate` | Optimizer learning rate | Start with 0.001, adjust if needed |
| `epochs` | Training iterations | More = better, but watch for overfitting |
| `gradient_clip` | Max gradient norm | Prevents exploding gradients |

### Low-End Device Settings

For devices with limited resources, use these settings in `config.json`:

```json
{
  "model": {
    "embed_size": 64,
    "hidden_size": 128,
    "num_layers": 1,
    "dropout": 0.1
  },
  "training": {
    "seq_len": 32,
    "batch_size": 8,
    "learning_rate": 0.001,
    "epochs": 15,
    "gradient_clip": 5.0
  }
}
```

### High-Performance Settings

For powerful GPUs:

```json
{
  "model": {
    "embed_size": 256,
    "hidden_size": 512,
    "num_layers": 3,
    "dropout": 0.3
  },
  "training": {
    "seq_len": 128,
    "batch_size": 64,
    "learning_rate": 0.001,
    "epochs": 50,
    "gradient_clip": 5.0
  }
}
```

## 📊 Understanding Output Files

### edith.pth
Binary file containing:
- Model weights
- Training configuration
- Vocabulary size

### edith.json
Human-readable metadata containing:
- Model architecture details
- Complete vocabulary mapping
- Training statistics
- Timestamp and parameter count

Example `edith.json`:
```json
{
  "model_architecture": {
    "type": "LSTM",
    "vocab_size": 87,
    "embed_size": 128,
    "hidden_size": 256
  },
  "vocabulary": {
    "char_to_idx": {"a": 0, "b": 1, ...},
    "idx_to_char": {"0": "a", "1": "b", ...}
  },
  "training_stats": {
    "epoch_losses": [2.4, 1.8, 1.3, ...],
    "best_val_loss": 1.15
  },
  "metadata": {
    "trained_on": "2026-01-20 15:30:45",
    "total_parameters": 245087
  }
}
```

## 🎯 Use Cases

- **Story generation** - Train on novels or stories
- **Code completion** - Train on code repositories
- **Chatbots** - Train on conversation data
- **Poetry** - Train on poems and verse
- **Any text generation** - Works with any text data!

## 🔧 Troubleshooting

**Out of memory error:**
- Reduce `batch_size` and `seq_len` in config.json
- Reduce `hidden_size` and `num_layers`

**Training too slow:**
- Increase `batch_size` if you have memory
- Reduce `seq_len` for faster processing

**Poor generation quality:**
- Increase `epochs`
- Add more training data
- Increase `hidden_size` and `num_layers`

## 📝 Examples

### Example 1: Train on Shakespeare

```bash
# Download Shakespeare text to data.txt
python trainer.py
python load.py
```

Prompt: `To be or not to be`

### Example 2: Train on Python Code

```bash
# Add Python code to data.txt
python trainer.py
python test.py "def hello_world():"
```

## 🤝 Contributing

Garlic is designed to be simple and hackable. Feel free to modify the code for your needs!

## 📄 License

MIT

---

**Made with 🧄 by the Garlic Team**