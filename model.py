import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl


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
        loss = F.cross_entropy(y, t)   # 分類なので mse_loss ではなく cross_entropy
        acc = (y.argmax(dim=1) == t).float().mean()
        self.log('train_loss', loss, on_step=True, on_epoch=True)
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
        # SGD(lr=0.01) だと loss が下がらなかったので Adam に変更
        # Adam(lr=0.01) だと過学習したので lr=0.001 にした
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        return optimizer


# 地域名（学習のときと同じ順番）
regions = ['南投縣', '台中市', '台北市', '台南市', '台東縣', '嘉義市', '嘉義縣', '基隆市',
           '宜蘭縣', '屏東縣', '彰化縣', '新北市', '新竹市', '新竹縣', '桃園市', '澎湖縣',
           '花蓮縣', '苗栗縣', '連江縣', '金門縣', '雲林縣', '高雄市']


# 推論
def predict(x):
    net = Net()
    net.load_state_dict(torch.load('model.pt', map_location='cpu'))
    net.eval()

    x = torch.tensor([x], dtype=torch.float32)
    with torch.no_grad():
        y = net(x)
        prob = F.softmax(y, dim=1)[0]

    top3 = prob.topk(3)
    results = []
    for i in range(3):
        results.append((regions[top3.indices[i]], top3.values[i].item()))
    return results
