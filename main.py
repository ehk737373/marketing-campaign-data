import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_validate, StratifiedKFold
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import platform

# 페이지 설정
st.set_page_config(page_title="마케팅 캠페인 반응 고객 프로파일링", layout="wide")

st.title("🎯 마케팅 캠페인 반응 고객 프로파일링 웹앱")
st.markdown("""
이 앱은 `marketing_campaign_한글_정제본-v4.csv` (2,029명) 데이터를 기반으로 
**최종 캠페인 반응 여부(`1`: 반응, `0`: 미반응)**의 특성을 파악하고, 
**원본 데이터(불균형)**와 **1:1 언더샘플링 데이터(624명)**의 의사결정나무(`Tree`) 성능 및 핵심 조건을 비교합니다.
""")

# 데이터 로드 함수
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("marketing_campaign_한글_정제본-v4.csv")
        return df
    except FileNotFoundError:
        return None

df = load_data()

if df is None:
    st.warning("레포지토리에 `marketing_campaign_한글_정제본-v4.csv` 파일이 없습니다. 아래에서 파일을 직접 업로드해 주세요.")
    uploaded_file = st.file_uploader("CSV 파일 업로드", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.stop()

# 타겟 및 피처 분리
target_col = "최종캠페인반응여부"
if target_col not in df.columns:
    st.error(f"데이터에 '{target_col}' 열이 없습니다.")
    st.stop()

# 사이드바 설정
st.sidebar.header("⚙️ 분석 옵션")
data_mode = st.sidebar.radio(
    "분석할 데이터 선택",
    ["원본 데이터 (2,029명)", "1:1 언더샘플링 (624명)"]
)

min_samples_split = st.sidebar.slider(
    "Do not split subsets smaller than (분할 최소 샘플 수)",
    min_value=10, max_value=150, value=50, step=10
)
max_depth = st.sidebar.slider(
    "Max tree depth (트리 최대 깊이)",
    min_value=2, max_value=8, value=4, step=1
)

# 데이터 구성
if data_mode == "1:1 언더샘플링 (624명)":
    df_pos = df[df[target_col] == 1]
    df_neg = df[df[target_col] == 0].sample(n=len(df_pos), random_state=42)
    df_work = pd.concat([df_pos, df_neg], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
else:
    df_work = df.copy()

# 전처리 (범주형 변수 원-핫 인코딩)
X_raw = df_work.drop(columns=[target_col])
y = df_work[target_col].astype(int)
X = pd.get_dummies(X_raw, drop_first=False)

# 1. 데이터 요약 지표
st.subheader("1. 데이터 요약")
col1, col2, col3 = st.columns(3)
total_cnt = len(df_work)
pos_cnt = int((y == 1).sum())
pos_rate = (pos_cnt / total_cnt) * 100

col1.metric("총 인원", f"{total_cnt:,}명")
col2.metric("반응 고객 (1)", f"{pos_cnt:,}명")
col3.metric("반응률", f"{pos_rate:.1f}%")

# 2. 의사결정나무(Tree) 교차 검증 및 학습
st.subheader("2. 의사결정나무(Tree) 교차 검증 성능 (5-Fold)")

clf = DecisionTreeClassifier(
    min_samples_split=min_samples_split,
    max_depth=max_depth,
    random_state=42
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(clf, X, y, cv=cv, scoring=["roc_auc", "precision", "recall", "f1"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("AUC", f"{scores['test_roc_auc'].mean():.3f}")
m2.metric("Precision (정밀도)", f"{scores['test_precision'].mean():.3f}")
m3.metric("Recall (재현율)", f"{scores['test_recall'].mean():.3f}")
m4.metric("F1 Score", f"{scores['test_f1'].mean():.3f}")

if data_mode == "원본 데이터 (2,029명)":
    st.info("💡 원본 데이터는 반응 고객(15.4%)이 적은 불균형 데이터여서 기본 임계값(50%)에서는 Precision과 Recall이 낮게 나타납니다. **AUC(0.7점대)**를 확인하거나, 왼쪽에서 **'1:1 언더샘플링'**을 선택해 비교해 보세요.")
else:
    st.success("✅ 1:1 언더샘플링 데이터로 균형을 맞춰 **Precision과 Recall이 크게 개선**되었습니다. 단, 실제 고객 전체의 반응률 해석은 원본(15.4%) 기준을 참고하세요.")

# 3. 전체 학습 기반 핵심 규칙 및 변수 중요도
clf.fit(X, y)

st.subheader("3. 핵심 변수 중요도 (Feature Importance)")
importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
importances_nonzero = importances[importances > 0].head(10)

if not importances_nonzero.empty:
    st.bar_chart(importances_nonzero)
else:
    st.write("분할에 사용된 변수가 없습니다. 최소 샘플 수를 낮춰보세요.")

st.subheader("4. 의사결정나무 분류 규칙 (텍스트 트리)")
tree_rules = export_text(clf, feature_names=list(X.columns))
st.code(tree_rules, language="text")

st.subheader("5. 데이터 미리보기")
st.dataframe(df_work.head(20), use_container_width=True)
