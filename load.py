import torch
import torch.nn as nn
import json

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

def load_model_and_info(model_path):
    json_path = model_path.replace('.pth', '.json').replace('.pt', '.json')
    
    with open(json_path, 'r') as f:
        model_info = json.load(f)
    
    checkpoint = torch.load(model_path, map_location='cpu')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = TextModel(
        model_info['model_architecture']['vocab_size'],
        model_info['model_architecture']['embed_size'],
        model_info['model_architecture']['hidden_size'],
        model_info['model_architecture']['num_layers'],
        model_info['model_architecture']['dropout']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, model_info, device

def predict_next_tokens(model, model_info, prompt, num_tokens=10):
    device = next(model.parameters()).device
    
    char_to_idx = {k: int(v) for k, v in model_info['vocabulary']['char_to_idx'].items()}
    idx_to_char = {int(k): v for k, v in model_info['vocabulary']['idx_to_char'].items()}
    
    input_seq = [char_to_idx.get(ch, 0) for ch in prompt]
    input_tensor = torch.tensor(input_seq).unsqueeze(0).to(device)
    
    generated = prompt
    hidden = None
    
    with torch.no_grad():
        output, hidden = model(input_tensor, hidden)
        
        for _ in range(num_tokens):
            last_output = output[0, -1, :]
            probs = torch.softmax(last_output, dim=0)
            next_idx = torch.multinomial(probs, 1).item()
            next_char = idx_to_char.get(next_idx, '')
            generated += next_char
            
            next_input = torch.tensor([[next_idx]]).to(device)
            output, hidden = model(next_input, hidden)
    
    return generated

def interactive_mode(model_path='edith.pth'):
    print("🧄 Garlic Interactive Mode")
    print("=" * 60)
    
    # Load model
    print(f"📦 Loading model from {model_path}...")
    model, model_info, device = load_model_and_info(model_path)
    print(f"✓ Model loaded on {device}")
    print(f"📊 Parameters: {model_info['metadata']['total_parameters']}")
    print(f"📅 Trained: {model_info['metadata']['trained_on']}")
    print("\n💡 Type 'quit' or 'exit' to stop\n")
    print("=" * 60)
    
    while True:
        try:
            prompt = input("\n🎯 Enter prompt: ")
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not prompt:
                continue
            
            result = predict_next_tokens(model, model_info, prompt, num_tokens=10)
            
            print("\n📝 Generated:")
            print("-" * 60)
            print(result)
            print("-" * 60)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == '__main__':
    interactive_mode()