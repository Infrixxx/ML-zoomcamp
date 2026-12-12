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
train_transform_augmented = transforms.Compose([transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR), transforms.RandomRotation(50, interpolation=transforms.InterpolationMode.NEAREST), transforms.RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1), interpolation=transforms.InterpolationMode.BILINEAR), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
data_dir = Path('data')
train_dir = data_dir / 'train'
eval_dir = next((data_dir / n for n in ('test', 'eval', 'val') if (data_dir / n).is_dir()), None)
train_dataset = datasets.ImageFolder(train_dir, transform=evaluation_transform)
evaluation_dataset = datasets.ImageFolder(eval_dir, transform=evaluation_transform)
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
def run_phase(tag, epochs):
  h = {'train_loss': [], 'train_accuracy': [], 'evaluation_loss': [], 'evaluation_accuracy': []}
  for ep in range(1, epochs + 1):
    model.train()
    tl, tc, tn = 0.0, 0, 0
    for x, y in train_loader:
      x, y = x.to(device), y.float().unsqueeze(1).to(device)
      optimizer.zero_grad()
      out = model(x)
      loss = criterion(out, y)
      loss.backward()
      optimizer.step()
      bs = x.size(0)
      tl += loss.item() * bs
      tc += ((torch.sigmoid(out) >= 0.5).float() == y).sum().item()
      tn += bs
    model.eval()
    el, ec, en = 0.0, 0, 0
    with torch.no_grad():
      for x, y in evaluation_loader:
        x, y = x.to(device), y.float().unsqueeze(1).to(device)
        out = model(x)
        loss = criterion(out, y)
        bs = x.size(0)
        el += loss.item() * bs
        ec += ((torch.sigmoid(out) >= 0.5).float() == y).sum().item()
        en += bs
    h['train_loss'].append(tl / tn)
    h['train_accuracy'].append(tc / tn)
    h['evaluation_loss'].append(el / en)
    h['evaluation_accuracy'].append(ec / en)
    print(f'{tag} {ep:02d}/{epochs} | tr_loss={tl/tn:.4f} tr_acc={tc/tn:.4f} | ev_loss={el/en:.4f} ev_acc={ec/en:.4f}')
  return h
hist_base = run_phase('Base', 10)
with open('history_baseline.json', 'w', encoding='utf-8') as f:
  json.dump(hist_base, f, indent=2)
train_dataset.transform = train_transform_augmented
hist_aug = run_phase('Aug ', 10)
with open('history_augmented.json', 'w', encoding='utf-8') as f:
  json.dump(hist_aug, f, indent=2)
q5 = float(np.mean(hist_aug['evaluation_loss']))
print(f'Q5 mean evaluation_loss: {q5:.6f} (rounded: {q5:.3f})')
