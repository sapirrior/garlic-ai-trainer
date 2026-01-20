import torch
import torch.nn as nn
import json
import sys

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
    # Load model info
    json_path = model_path.replace('.pth', '.json').replace('.pt', '.json')
    
    with open(json_path, 'r') as f:
        model_info = json.load(f)
    
    # Load model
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
    
    # Convert prompt to indices
    input_seq = [char_to_idx.get(ch, 0) for ch in prompt]
    input_tensor = torch.tensor(input_seq).unsqueeze(0).to(device)
    
    generated = prompt
    hidden = None
    
    with torch.no_grad():
        # Process the prompt
        output, hidden = model(input_tensor, hidden)
        
        # Generate next tokens
        for _ in range(num_tokens):
            # Get the last output
            last_output = output[0, -1, :]
            probs = torch.softmax(last_output, dim=0)
            
            # Sample from the distribution
            next_idx = torch.multinomial(probs, 1).item()
            next_char = idx_to_char.get(next_idx, '')
            
            generated += next_char
            
            # Prepare next input
            next_input = torch.tensor([[next_idx]]).to(device)
            output, hidden = model(next_input, hidden)
    
    return generated

def test_model(model_path='edith.pth', prompt=None):
    print("🧄 Garlic Model Tester\n")
    
    # Load model
    print(f"📦 Loading model from {model_path}...")
    model, model_info, device = load_model_and_info(model_path)
    print(f"✓ Model loaded on {device}")
    print(f"📊 Total parameters: {model_info['metadata']['total_parameters']}")
    print(f"📅 Trained on: {model_info['metadata']['trained_on']}\n")
    
    # Get prompt
    if prompt is None:
        prompt = input("Enter your prompt: ")
    
    # Generate
    print(f"\n🎯 Generating from prompt: '{prompt}'\n")
    result = predict_next_tokens(model, model_info, prompt, num_tokens=10)
    
    print("=" * 50)
    print("RESULT:")
    print("=" * 50)
    print(result)
    print("=" * 50)

if __name__ == '__main__':
    if len(sys.argv) > 1:
        prompt = ' '.join(sys.argv[1:])
        test_model(prompt=prompt)
    else:
        test_model()