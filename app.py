import os
import streamlit as st
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# 学習のときと同じネットワーク
class Net(nn.Module):

    def __init__(self):
        super().__init__()

        self.bn = nn.BatchNorm1d(13)
        self.fc1 = nn.Linear(13, 32)
        self.fc2 = nn.Linear(32, 22)

    def forward(self, x):
        h = self.bn(x)
        h = self.fc1(h)
        h = F.relu(h)
        h = self.fc2(h)
        return h


# app.py があるフォルダ（どこから実行してもファイルが見つかるようにする）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# データとモデルは最初に1回だけ読み込む（毎回読み込むと遅いので）
@st.cache_resource
def load_all():
    # 地域名（学習のときと同じ順番 = 並べ替えた順）
    df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'taiwan_travelers.csv'))
    regions = sorted(df['chosen_region'].unique())

    # スポット一覧
    spots = pd.read_csv(os.path.join(BASE_DIR, 'data', 'taiwan_spots.csv'))

    # モデルの読み込み
    net = Net()
    state = torch.load(os.path.join(BASE_DIR, 'model.pth'), map_location='cpu')
    net.load_state_dict(state)
    net.eval()
    return regions, spots, net


regions, spots, net = load_all()


# ---------- 画面 ----------
st.title('台湾旅行 おすすめ地域診断')
st.write('旅行の条件と好みを入力すると、台湾のおすすめの地域を教えてくれます。')

st.sidebar.header('旅行の条件')
trip_days = st.sidebar.slider('旅行の日数', 1, 7, 4)
budget = st.sidebar.slider('1日の予算（台湾ドル）', 1000, 6000, 3000, step=500)

st.sidebar.header('興味があること（1:ない 〜 5:とてもある）')
food = st.sidebar.slider('グルメ', 1, 5, 3)
nature = st.sidebar.slider('自然', 1, 5, 3)
history = st.sidebar.slider('歴史', 1, 5, 3)
city = st.sidebar.slider('街歩き', 1, 5, 3)
shopping = st.sidebar.slider('買い物', 1, 5, 3)
nightlife = st.sidebar.slider('夜遊び・夜市', 1, 5, 3)
onsen = st.sidebar.slider('温泉', 1, 5, 3)
beach = st.sidebar.slider('海・ビーチ', 1, 5, 3)
museum = st.sidebar.slider('博物館・美術館', 1, 5, 3)
photo = st.sidebar.slider('写真', 1, 5, 3)
relax = st.sidebar.slider('のんびり', 1, 5, 3)

if st.button('診断する'):
    x = torch.tensor([[trip_days, budget, food, nature, history, city, shopping,
                       nightlife, onsen, beach, museum, photo, relax]], dtype=torch.float32)

    with torch.no_grad():
        y = net(x)
        prob = F.softmax(y, dim=1)[0]

    top3 = prob.topk(3)

    st.subheader('おすすめの地域 TOP3')
    for i in range(3):
        idx = top3.indices[i].item()
        p = top3.values[i].item()
        st.write(f'{i+1}位：**{regions[idx]}**（{p*100:.1f}%）')

    # 1位の地域のスポットを表示
    best = regions[top3.indices[0].item()]
    st.subheader(f'{best} のスポット')
    region_spots = spots[spots['region'] == best].head(5)
    for _, row in region_spots.iterrows():
        st.write(f"- [{row['spot']}]({row['display_url']})")

st.caption('※学習データは合成データ（デモ用）です。')
