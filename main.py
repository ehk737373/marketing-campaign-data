import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import cross_validate, StratifiedKFold
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import platform

# 페이지 설정
st.set_page_config(page_title="마케팅 캠페인 반응 고객 프로파일링", layout="wide")

# 한글 폰트 설정 (Streamlit Cloud 리눅스 환경의 나눔고딕 .ttf 경로 직접 로드 포함)
def set_korean_font():
    system_name = platform.system()
    if system_name == "Windows":
        plt.rc("font", family="Malgun Gothic")
    elif system_name == "Darwin":
        plt.rc("font", family="AppleGothic")
    else:
        font_paths = [
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
            "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
        ]
        font_loaded = False
        for path in font_paths:
            if os.path.exists(path):
                fm.fontManager.addfont(path)
                font_name = fm.FontProperties(fname=path).get_name()
                plt.rc("font", family=font_name)
                font_loaded = True
                break
        if not font_loaded:
            font_list = [f.name for f in fm.fontManager.ttflist if "Nanum" in f.name or "Malgun" in f.name or "Gothic" in f.name]
            if font_list:
                plt.rc("font", family=font_list[0])
            else:
                plt.rc("font", family="DejaVu Sans")
    plt.rc("axes", unicode_minus=False)

set_korean_font()

st.title("🎯 마케팅 캠페인 반응 고객 프로파일링 결과")
st.markdown("""
`marketing_campaign_한글_정제본-v4.csv` (총 2,029명) 데이터를 기반으로 
**최종 캠페인 반응 여부(`1`: 반응, `0`: 미반응)**의 핵심 특성과 **의사결정나무(Decision Tree)** 분석 결과를 한눈에 볼 수 있도록 정리한 대시보드입니다.
""")

# 데이터 로드
@st.cache_data
def load_data():
    try:
        return pd.read_csv("marketing_campaign_한글_정제본-v4.csv")
    except FileNotFoundError:
        return None

df = load_data()

if df is None:
    st.warning("레포지토리에 `marketing_campaign_한글_정제본-v4.csv` 파일이 없습니다. 아래에서 파일을 업로드해 주세요.")
    uploaded_file = st.file_uploader("CSV 파일 업로드", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.stop()

target_col = "최종캠페인반응여부"
if target_col not in df.columns:
    st.error(f"데이터에 '{target_col}' 열이 없습니다.")
    st.stop()

# 고정 파라미터 (최적 분석 기준)
MIN_SAMPLES_SPLIT = 50
MAX_DEPTH = 4

# 분석 수행 함수
@st.cache_data
def run_analysis(data_df):
    X_raw = data_df.drop(columns=[target_col])
    y = data_df[target_col].astype(int)
    X = pd.get_dummies(X_raw, drop_first=False)

    clf = DecisionTreeClassifier(
        min_samples_split=MIN_SAMPLES_SPLIT,
        max_depth=MAX_DEPTH,
        random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(clf, X, y, cv=cv, scoring=["roc_auc", "precision", "recall", "f1"])

    clf.fit(X, y)

    metrics = {
        "total": len(data_df),
        "pos": int((y == 1).sum()),
        "rate": float((y == 1).mean() * 100),
        "auc": float(scores["test_roc_auc"].mean()),
        "precision": float(scores["test_precision"].mean()),
        "recall": float(scores["test_recall"].mean()),
        "f1": float(scores["test_f1"].mean()),
    }
    return clf, X, y, metrics

# 트리 노드 내부 영문 텍스트를 한글로 변환하고 깔끔한 네모 테두리 적용
def style_tree_boxes(ax):
    for text in ax.texts:
        s = text.get_text()
        s = s.replace("samples = ", "고객수: ")
        s = s.replace("value = ", "비율(미반응, 반응): ")
        s = s.replace("class = ", "예측결과: ")
        s = s.replace("True", "예")
        s = s.replace("False", "아니오")
        text.set_text(s)
        # 글씨 전체를 감싸는 깔끔한 둥근 네모 테두리 (여백을 줄여 겹침 방지)
        text.set_bbox(dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="#4A5568",
            linewidth=1.0,
            alpha=0.95
        ))

# 1. 원본 데이터 분석 (2,029명)
clf_orig, X_orig, y_orig, m_orig = run_analysis(df)

# 2. 1:1 언더샘플링 데이터 생성 및 분석 (624명)
df_pos = df[df[target_col] == 1]
df_neg = df[df[target_col] == 0].sample(n=len(df_pos), random_state=42)
df_under = pd.concat([df_pos, df_neg], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
clf_under, X_under, y_under, m_under = run_analysis(df_under)

# 시각화 함수 (끝단 노드 간격을 넓힌 한글 의사결정나무)
def render_tree_section(title_prefix, clf, X, metrics, sample_df):
    st.subheader(f"{title_prefix} - 데이터 및 모델 성능 요약")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("총 인원", f"{metrics['total']:,}명")
    c2.metric("반응 고객 (1)", f"{metrics['pos']:,}명 ({metrics['rate']:.1f}%)")
    c3.metric("AUC", f"{metrics['auc']:.3f}")
    c4.metric("Precision / Recall", f"{metrics['precision']:.3f} / {metrics['recall']:.3f}")

    st.subheader(f"{title_prefix} - 의사결정나무 (Decision Tree)")
    # 가로 폭을 넓혀(30) 끝단(리프 노드)끼리 겹치지 않도록 간격 확보
    fig, ax = plt.subplots(figsize=(30, 11), dpi=150)
    plot_tree(
        clf,
        feature_names=list(X.columns),
        class_names=["미반응", "반응"],
        filled=True,
        rounded=True,
        proportion=True,
        fontsize=8,
        impurity=False,
        ax=ax
    )
    style_tree_boxes(ax)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.05)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader(f"{title_prefix} - 핵심 변수 중요도 (상위 10개)")
    importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    importances_nonzero = importances[importances > 0].head(10)
    if not importances_nonzero.empty:
        st.bar_chart(importances_nonzero)
    else:
        st.write("분할에 사용된 변수가 없습니다.")

    with st.expander(f"{title_prefix} - 데이터 미리보기 (상위 15행)"):
        st.dataframe(sample_df.head(15), use_container_width=True)

# 1. 한눈에 보는 성능 비교표
st.subheader("📊 원본 데이터 vs 1:1 언더샘플링 성능 비교")
compare_df = pd.DataFrame({
    "구분": ["원본 데이터 (전체)", "1:1 언더샘플링"],
    "총 인원": [f"{m_orig['total']:,}명", f"{m_under['total']:,}명"],
    "반응(1) 인원": [f"{m_orig['pos']:,}명", f"{m_under['pos']:,}명"],
    "반응률": [f"{m_orig['rate']:.1f}%", f"{m_under['rate']:.1f}%"],
    "AUC": [round(m_orig["auc"], 3), round(m_under["auc"], 3)],
    "Precision (정밀도)": [round(m_orig["precision"], 3), round(m_under["precision"], 3)],
    "Recall (재현율)": [round(m_orig["recall"], 3), round(m_under["recall"], 3)],
    "F1 Score": [round(m_orig["f1"], 3), round(m_under["f1"], 3)],
})
st.dataframe(compare_df, use_container_width=True, hide_index=True)

st.divider()

# 2. 탭으로 원본 / 언더샘플링 각각 깔끔하게 표시
tab1, tab2 = st.tabs(["📁 총 인원 분석 (원본 2,029명)", "⚖️ 1:1 언더샘플링 분석 (624명)"])

with tab1:
    render_tree_section("총 인원 (원본 2,029명)", clf_orig, X_orig, m_orig, df)

with tab2:
    render_tree_section("1:1 언더샘플링 (624명)", clf_under, X_under, m_under, df_under)
