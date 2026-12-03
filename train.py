# 台湾旅行のおすすめ地域を予測するモデルの学習
# （Colaboratoryで実行したノートブック train.ipynb と同じ内容です）

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import TensorDataset, DataLoader

# ---------- データの読み込み ----------
df = pd.read_csv('data/taiwan_travelers.csv')

# 使う列（13個）
cols = ['trip_days', 'budget_per_day', 'food_interest', 'nature_interest',
        'history_interest', 'city_interest', 'shopping_interest', 'nightlife_interest',
        'onsen_interest', 'beach_interest', 'museum_interest', 'photography_interest',
        'relaxation_interest']

# 地域名を 0〜21 の番号にする
regions = sorted(df['chosen_region'].unique())
region_to_id = {r: i for i, r in enumerate(regions)}

x = torch.tensor(df[cols].values, dtype=torch.float32)
t = torch.tensor(df['chosen_region'].map(region_to_id).values, dtype=torch.int64)

# ---------- 学習・検証・テストに分ける ----------
dataset = TensorDataset(x, t)
n_train = int(len(dataset) * 0.6)
n_val = int(len(dataset) * 0.2)
n_test = len(dataset) - n_train - n_val

pl.seed_everything(0)
train, val, test = torch.utils.data.random_split(dataset, [n_train, n_val, n_test])

batch_size = 32
train_loader = DataLoader(train, batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val, batch_size)
test_loader = DataLoader(test, batch_size)


# ---------- ネットワーク ----------
class Net(pl.LightningModule):

    def __init__(self):
        super().__init__()

        self.bn = nn.BatchNorm1d(13)
        self.fc1 = nn.Linear(13, 32)
        self.fc2 = nn.Linear(32, 22)   # 地域が22個なので出力は22

    def forward(self, x):
        h = self.bn(x)
        h = self.fc1(h)
        h = F.relu(h)
        h = self.fc2(h)
        return h

    def training_step(self, batch, batch_idx):
        x, t = batch
        y = self(x)
        loss = F.cross_entropy(y, t)   # 分類なので mse ではなく cross_entropy
        acc = (y.argmax(dim=1) == t).float().mean()
        self.log('train_loss', loss, on_step=False, on_epoch=True)
        self.log('train_acc', acc, on_step=False, on_epoch=True)
        return loss

    # 検証データに対する処理
    def validation_step(self, batch, batch_idx):
        x, t = batch
        y = self(x)
        loss = F.cross_entropy(y, t)
        acc = (y.argmax(dim=1) == t).float().mean()
        self.log('val_loss', loss, on_step=False, on_epoch=True)
        self.log('val_acc', acc, on_step=False, on_epoch=True)
        return loss

    # テストデータに対する処理
    def test_step(self, batch, batch_idx):
        x, t = batch
        y = self(x)
        loss = F.cross_entropy(y, t)
        acc = (y.argmax(dim=1) == t).float().mean()
        # 上位3つの中に正解が入っているか
        top3 = y.topk(3, dim=1).indices
        top3_acc = (top3 == t.unsqueeze(1)).any(dim=1).float().mean()
        self.log('test_loss', loss, on_step=False, on_epoch=True)
        self.log('test_acc', acc, on_step=False, on_epoch=True)
        self.log('test_top3_acc', top3_acc, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        # 最初は SGD(lr=0.01) だったが、lossがほとんど下がらなかったので Adam に変更
        # Adam(lr=0.01) だと過学習したので lr=0.001 にした
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        return optimizer


# ---------- 学習 ----------
pl.seed_everything(0)
net = Net()
trainer = pl.Trainer(max_epochs=30, logger=False, enable_checkpointing=False)
trainer.fit(net, train_loader, val_loader)

print(trainer.callback_metrics)
print(trainer.test(net, test_loader))

# ---------- 保存 ----------
torch.save(net.state_dict(), 'model.pth')
print('保存しました')
