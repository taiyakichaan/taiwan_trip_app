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


# 地域名（学習のときと同じ順番）
regions = ['南投縣', '台中市', '台北市', '台南市', '台東縣', '嘉義市', '嘉義縣', '基隆市',
           '宜蘭縣', '屏東縣', '彰化縣', '新北市', '新竹市', '新竹縣', '桃園市', '澎湖縣',
           '花蓮縣', '苗栗縣', '連江縣', '金門縣', '雲林縣', '高雄市']

# モデルを読み込む
net = Net()
net.load_state_dict(torch.load('model.pth', map_location='cpu'))
net.eval()

# スポットのデータ
spots = pd.read_csv('taiwan_spots.csv')


st.title('台湾旅行 おすすめ地域診断')
st.write('旅行の条件と好みを入力すると、台湾のおすすめの地域を教えてくれます。')

st.sidebar.header('旅行の条件')
days = st.sidebar.slider('旅行の日数', 1, 7, 4)
budget = st.sidebar.slider('1日の予算（台湾ドル）', 1000, 6000, 3000, step=500)

st.sidebar.header('興味があること（1〜5）')
food = st.sidebar.slider('グルメ', 1, 5, 3)
nature = st.sidebar.slider('自然', 1, 5, 3)
history = st.sidebar.slider('歴史', 1, 5, 3)
city = st.sidebar.slider('街歩き', 1, 5, 3)
shopping = st.sidebar.slider('買い物', 1, 5, 3)
nightlife = st.sidebar.slider('夜市', 1, 5, 3)
onsen = st.sidebar.slider('温泉', 1, 5, 3)
beach = st.sidebar.slider('海', 1, 5, 3)
museum = st.sidebar.slider('博物館', 1, 5, 3)
photo = st.sidebar.slider('写真', 1, 5, 3)
relax = st.sidebar.slider('のんびり', 1, 5, 3)

if st.button('診断する'):
    x = torch.tensor([[days, budget, food, nature, history, city, shopping,
                       nightlife, onsen, beach, museum, photo, relax]], dtype=torch.float32)

    with torch.no_grad():
        y = net(x)
        prob = F.softmax(y, dim=1)[0]

    top3 = prob.topk(3)

    st.subheader('おすすめの地域 TOP3')
    for i in range(3):
        name = regions[top3.indices[i]]
        p = top3.values[i] * 100
        st.write(f'{i+1}位：{name}（{p:.1f}%）')

    # 1位の地域のスポット
    best = regions[top3.indices[0]]
    st.subheader(best + ' のスポット')
    for _, row in spots[spots['region'] == best].head(5).iterrows():
        st.write(f"- [{row['spot']}]({row['url']})")
