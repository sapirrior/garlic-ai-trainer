import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import os
from datetime import datetime

class TextModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(
            embed_size, 
            hidden_size, 
            num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)
    
    def forward(self, x, hidden=None):
        embedded = self.dropout(self.embedding(x))
        output, hidden = self.lstm(embedded, hidden)
        output = self.dropout(output)
        output = self.fc(output)
        return output, hidden

class TextDataset(Dataset):
    def __init__(self, text, seq_len):
        self.chars = sorted(list(set(text)))
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.chars)}
        self.seq_len = seq_len
        self.text = text
        
    def __len__(self):
        return max(0, len(self.text) - self.seq_len)
    
    def __getitem__(self, idx):
        chunk = self.text[idx:idx + self.seq_len + 1]
        input_seq = torch.tensor([self.char_to_idx[ch] for ch in chunk[:-1]])
        target_seq = torch.tensor([self.char_to_idx[ch] for ch in chunk[1:]])
        return input_seq, target_seq

class Trainer:
    def __init__(self, config_path='config.json'):
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() and 
                                   self.config['device']['use_cuda'] else 'cpu')
        print(f"🚀 Garlic Trainer initialized on {self.device}")
    
    def load_data(self):
        print(f"📖 Loading data from {self.config['data']['train_file']}...")
        with open(self.config['data']['train_file'], 'r', encoding='utf-8') as f:
            text = f.read()
        
        print(f"✓ Loaded {len(text)} characters")
        return text
    
    def prepare_datasets(self, text):
        dataset = TextDataset(text, self.config['training']['seq_len'])
        
        # Split into train and validation
        val_size = int(len(dataset) * self.config['data']['validation_split'])
        train_size = len(dataset) - val_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['device']['num_workers']
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.config['device']['num_workers']
        )
        
        return train_loader, val_loader, dataset
    
    def save_model_info(self, model, dataset, train_stats):
        model_info = {
            "model_architecture": {
                "type": "LSTM",
                "vocab_size": len(dataset.chars),
                "embed_size": self.config['model']['embed_size'],
                "hidden_size": self.config['model']['hidden_size'],
                "num_layers": self.config['model']['num_layers'],
                "dropout": self.config['model']['dropout']
            },
            "vocabulary": {
                "char_to_idx": dataset.char_to_idx,
                "idx_to_char": dataset.idx_to_char,
                "vocab_size": len(dataset.chars),
                "characters": dataset.chars
            },
            "training_config": self.config['training'],
            "training_stats": train_stats,
            "metadata": {
                "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model_file": self.config['save']['model_path'],
                "total_parameters": sum(p.numel() for p in model.parameters())
            }
        }
        
        json_path = self.config['save']['model_path'].replace('.pth', '.json').replace('.pt', '.json')
        with open(json_path, 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"💾 Model info saved to {json_path}")
        return model_info
    
    def train(self):
        # Load and prepare data
        text = self.load_data()
        train_loader, val_loader, dataset = self.prepare_datasets(text)
        
        vocab_size = len(dataset.chars)
        print(f"📚 Vocabulary size: {vocab_size}")
        
        # Initialize model
        model = TextModel(
            vocab_size,
            self.config['model']['embed_size'],
            self.config['model']['hidden_size'],
            self.config['model']['num_layers'],
            self.config['model']['dropout']
        ).to(self.device)
        
        print(f"🧠 Model created with {sum(p.numel() for p in model.parameters())} parameters")
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=self.config['training']['learning_rate'])
        
        # Training loop
        train_stats = {
            "epoch_losses": [],
            "val_losses": [],
            "best_val_loss": float('inf')
        }
        
        print(f"\n🎯 Starting training for {self.config['training']['epochs']} epochs...\n")
        
        for epoch in range(self.config['training']['epochs']):
            # Training phase
            model.train()
            total_loss = 0
            
            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs, _ = model(inputs)
                loss = criterion(outputs.view(-1, vocab_size), targets.view(-1))
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 
                    self.config['training']['gradient_clip']
                )
                
                optimizer.step()
                total_loss += loss.item()
                
                if (batch_idx + 1) % 50 == 0:
                    print(f"  Epoch [{epoch+1}/{self.config['training']['epochs']}] "
                          f"Batch [{batch_idx+1}/{len(train_loader)}] "
                          f"Loss: {loss.item():.4f}")
            
            avg_train_loss = total_loss / len(train_loader)
            
            # Validation phase
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    outputs, _ = model(inputs)
                    loss = criterion(outputs.view(-1, vocab_size), targets.view(-1))
                    val_loss += loss.item()
            
            avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
            
            train_stats["epoch_losses"].append(avg_train_loss)
            train_stats["val_losses"].append(avg_val_loss)
            
            if avg_val_loss < train_stats["best_val_loss"]:
                train_stats["best_val_loss"] = avg_val_loss
            
            print(f"✓ Epoch [{epoch+1}/{self.config['training']['epochs']}] "
                  f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}\n")
        
        # Save model
        save_dict = {
            'model_state_dict': model.state_dict(),
            'config': self.config,
            'vocab_size': vocab_size
        }
        
        torch.save(save_dict, self.config['save']['model_path'])
        print(f"✓ Model saved to {self.config['save']['model_path']}")
        
        # Save model info
        self.save_model_info(model, dataset, train_stats)
        
        print("\n🎉 Training complete!")

if __name__ == '__main__':
    trainer = Trainer()
    trainer.train()