import json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device('cpu')
evaluation_transform = transforms.Compose([transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
data_dir = Path('data')
train_dir = data_dir / 'train'
eval_dir = next((data_dir / n for n in ('test', 'eval', 'val') if (data_dir / n).is_dir()), None)
if eval_dir is None:
  raise FileNotFoundError('Could not find test/eval/val folder inside data')
train_dataset = datasets.ImageFolder(train_dir, transform=evaluation_transform)
evaluation_dataset = datasets.ImageFolder(eval_dir, transform=evaluation_transform)
print('Classes:', train_dataset.class_to_idx, '| Train:', len(train_dataset), '| Eval:', len(evaluation_dataset))
loader_generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(train_dataset, batch_size=20, shuffle=True, num_workers=0, generator=loader_generator)
evaluation_loader = DataLoader(evaluation_dataset, batch_size=20, shuffle=False, num_workers=0)
class HairModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
    self.pool = nn.MaxPool2d(kernel_size=2)
    self.hidden = nn.Linear(32 * 99 * 99, 64)
    self.output = nn.Linear(64, 1)
  def forward(self, x):
    x = self.pool(nn.functional.relu(self.conv(x)))
    x = x.flatten(start_dim=1)
    x = nn.functional.relu(self.hidden(x))
    return self.output(x)
model = HairModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)
print('Params:', sum(p.numel() for p in model.parameters()))
history = {'train_loss': [], 'train_accuracy': [], 'evaluation_loss': [], 'evaluation_accuracy': []}
for epoch in range(1, 11):
  model.train()
  tr_loss, tr_corr, tr_n = 0.0, 0, 0
  for x, y in train_loader:
    x, y = x.to(device), y.float().unsqueeze(1).to(device)
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
    bs = x.size(0)
    tr_loss += loss.item() * bs
    tr_corr += ((torch.sigmoid(logits) >= 0.5).float() == y).sum().item()
    tr_n += bs
  model.eval()
  ev_loss, ev_corr, ev_n = 0.0, 0, 0
  with torch.no_grad():
    for x, y in evaluation_loader:
      x, y = x.to(device), y.float().unsqueeze(1).to(device)
      logits = model(x)
      loss = criterion(logits, y)
      bs = x.size(0)
      ev_loss += loss.item() * bs
      ev_corr += ((torch.sigmoid(logits) >= 0.5).float() == y).sum().item()
      ev_n += bs
  history['train_loss'].append(tr_loss / tr_n)
  history['train_accuracy'].append(tr_corr / tr_n)
  history['evaluation_loss'].append(ev_loss / ev_n)
  history['evaluation_accuracy'].append(ev_corr / ev_n)
  print(f'Epoch {epoch:02d}/10 | tr_loss={tr_loss/tr_n:.4f} tr_acc={tr_corr/tr_n:.4f} | ev_loss={ev_loss/ev_n:.4f} ev_acc={ev_corr/ev_n:.4f}')
with open('history_baseline.json', 'w', encoding='utf-8') as f:
  json.dump(history, f, indent=2)
torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()}, 'baseline_checkpoint.pt')
med = float(np.median(history['train_accuracy']))
print(f'Q3 median train_accuracy: {med:.6f} (rounded: {med:.2f})')
