import streamlit as st
import pandas as pd
from model import predict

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
    x = [days, budget, food, nature, history, city, shopping,
         nightlife, onsen, beach, museum, photo, relax]
    results = predict(x)

    st.subheader('おすすめの地域 TOP3')
    for i, (name, p) in enumerate(results):
        st.write(f'{i+1}位：{name}（{p*100:.1f}%）')

    # 1位の地域のスポット
    best = results[0][0]
    spots = pd.read_csv('taiwan_spots.csv')
    st.subheader(best + ' のスポット')
    for _, row in spots[spots['region'] == best].head(5).iterrows():
        st.write(f"- [{row['spot']}]({row['url']})")
