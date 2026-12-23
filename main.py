import io
import base64
import os
import streamlit as st
import streamlit.components.v1 as components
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
        text.set_bbox(dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="#4A5568",
            linewidth=1.0,
            alpha=0.95
        ))

# 확대/축소 및 드래그 이동(Pan)이 가능한 인터랙티브 트리 뷰어
def render_zoomable_tree(fig, viewer_id, height=620):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0.2)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      * {{ box-sizing: border-box; }}
      body {{ margin: 0; font-family: sans-serif; background: #ffffff; }}
      .toolbar {{
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 8px 12px;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-bottom: none;
        border-radius: 8px 8px 0 0;
        font-size: 13px;
        color: #334155;
      }}
      .btn {{
        padding: 5px 12px;
        border: 1px solid #cbd5e1;
        background: #ffffff;
        color: #1e293b;
        border-radius: 6px;
        cursor: pointer;
        font-size: 13px;
        font-weight: 600;
      }}
      .btn:hover {{ background: #e2e8f0; }}
      .zoom-label {{ min-width: 52px; text-align: center; font-weight: 600; }}
      .hint {{ margin-left: auto; color: #64748b; font-size: 12px; }}
      .viewport {{
        width: 100%;
        height: {height - 48}px;
        overflow: hidden;
        border: 1px solid #e2e8f0;
        border-radius: 0 0 8px 8px;
        background: #ffffff;
        position: relative;
        cursor: grab;
        user-select: none;
      }}
      .viewport:active {{ cursor: grabbing; }}
      .tree-img {{
        position: absolute;
        top: 0;
        left: 0;
        transform-origin: 0 0;
        max-width: none;
        pointer-events: none;
      }}
    </style>
    </head>
    <body>
      <div class="toolbar">
        <button class="btn" onclick="zoomOut()">➖ 축소</button>
        <span class="zoom-label" id="zoomLabel-{viewer_id}">100%</span>
        <button class="btn" onclick="zoomIn()">➕ 확대</button>
        <button class="btn" onclick="resetView()">↺ 초기화</button>
        <span class="hint">마우스 휠: 확대/축소 · 드래그: 이동</span>
      </div>
      <div class="viewport" id="viewport-{viewer_id}">
        <img id="img-{viewer_id}" class="tree-img" src="data:image/png;base64,{img_b64}" alt="Decision Tree" />
      </div>
      <script>
        (function() {{
          const viewport = document.getElementById("viewport-{viewer_id}");
          const img = document.getElementById("img-{viewer_id}");
          const label = document.getElementById("zoomLabel-{viewer_id}");

          let scale = 1;
          let baseScale = 1;
          let posX = 0;
          let posY = 0;
          let isDragging = false;
          let startX = 0;
          let startY = 0;

          function updateTransform() {{
            img.style.transform = `translate(${{posX}}px, ${{posY}}px) scale(${{scale}})`;
            label.textContent = Math.round((scale / baseScale) * 100) + "%";
          }}

          window.resetView = function() {{
            const vw = viewport.clientWidth;
            const vh = viewport.clientHeight;
            const iw = img.naturalWidth || 1;
            const ih = img.naturalHeight || 1;
            baseScale = Math.min(vw / iw, vh / ih) * 0.96;
            scale = baseScale;
            posX = (vw - iw * scale) / 2;
            posY = (vh - ih * scale) / 2;
            updateTransform();
          }};

          function zoomAt(factor, cx, cy) {{
            const prevScale = scale;
            const nextScale = Math.min(Math.max(scale * factor, baseScale * 0.5), baseScale * 8);
            const ratio = nextScale / prevScale;
            posX = cx - (cx - posX) * ratio;
            posY = cy - (cy - posY) * ratio;
            scale = nextScale;
            updateTransform();
          }}

          window.zoomIn = function() {{
            zoomAt(1.25, viewport.clientWidth / 2, viewport.clientHeight / 2);
          }};
          window.zoomOut = function() {{
            zoomAt(0.8, viewport.clientWidth / 2, viewport.clientHeight / 2);
          }};

          img.onload = function() {{ resetView(); }};
          if (img.complete) {{ resetView(); }}

          viewport.addEventListener("wheel", function(e) {{
            e.preventDefault();
            const rect = viewport.getBoundingClientRect();
            const cx = e.clientX - rect.left;
            const cy = e.clientY - rect.top;
            zoomAt(e.deltaY < 0 ? 1.15 : 0.87, cx, cy);
          }}, {{ passive: false }});

          viewport.addEventListener("mousedown", function(e) {{
            isDragging = true;
            startX = e.clientX - posX;
            startY = e.clientY - posY;
          }});

          window.addEventListener("mousemove", function(e) {{
            if (!isDragging) return;
            posX = e.clientX - startX;
            posY = e.clientY - startY;
            updateTransform();
          }});

          window.addEventListener("mouseup", function() {{
            isDragging = false;
          }});
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html, height=height + 10, scrolling=False)

# 1. 원본 데이터 분석 (2,029명)
clf_orig, X_orig, y_orig, m_orig = run_analysis(df)

# 2. 1:1 언더샘플링 데이터 생성 및 분석 (624명)
df_pos = df[df[target_col] == 1]
df_neg = df[df[target_col] == 0].sample(n=len(df_pos), random_state=42)
df_under = pd.concat([df_pos, df_neg], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
clf_under, X_under, y_under, m_under = run_analysis(df_under)

# 핵심 변수 상위 3개 추출
imp_under = pd.Series(clf_under.feature_importances_, index=X_under.columns).sort_values(ascending=False)
top_features = imp_under[imp_under > 0].head(3).index.tolist()
top_features_str = ", ".join(top_features) if top_features else "주요 변수 없음"

# 시각화 함수 (확대/축소 및 드래그 이동 가능한 한글 의사결정나무)
def render_tree_section(title_prefix, clf, X, metrics, sample_df, viewer_id):
    st.subheader(f"{title_prefix} - 데이터 및 모델 성능 요약")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("총 인원", f"{metrics['total']:,}명")
    c2.metric("반응 고객 (1)", f"{metrics['pos']:,}명 ({metrics['rate']:.1f}%)")
    c3.metric("AUC", f"{metrics['auc']:.3f}")
    c4.metric("Precision / Recall", f"{metrics['precision']:.3f} / {metrics['recall']:.3f}")

    st.subheader(f"{title_prefix} - 의사결정나무 (Decision Tree)")
    fig, ax = plt.subplots(figsize=(30, 11), dpi=180)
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
    render_zoomable_tree(fig, viewer_id=viewer_id, height=620)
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
    render_tree_section("총 인원 (원본 2,029명)", clf_orig, X_orig, m_orig, df, viewer_id="orig")

with tab2:
    render_tree_section("1:1 언더샘플링 (624명)", clf_under, X_under, m_under, df_under, viewer_id="under")

st.divider()

# 3. 최종 결과 및 결론 섹션
st.header("📌 최종 분석 결과 및 결론")

st.markdown(f"""
### 1. 데이터 불균형 해소 및 모델 성능 개선
* **원본 데이터(2,029명)**는 실제 반응 고객이 **{m_orig['rate']:.1f}%({m_orig['pos']}명)**에 불과한 불균형 데이터여서, 기본 임계값(50%) 기준으로 `Precision`({m_orig['precision']:.3f})과 `Recall`({m_orig['recall']:.3f})이 낮게 나타납니다.
* **1:1 언더샘플링(624명)**을 적용해 반응/미반응 비율을 맞춘 결과, **`Precision` {m_under['precision']:.3f}, `Recall` {m_under['recall']:.3f}, `F1 Score` {m_under['f1']:.3f}**로 분류 성능이 크게 개선되었으며, `AUC` 역시 **{m_under['auc']:.3f}** 수준으로 안정적인 변별력을 보였습니다.

### 2. 이것이 나타내는 의미
* 모델이 한쪽으로 쏠려 무조건 '미반응'으로 예측하는 현상이 해소되었으며, **반응할 가능성이 높은 고객과 그렇지 않은 고객을 실제로 구분하는 패턴을 잘 학습**했음을 의미합니다.
* 1:1 언더샘플링 트리 기준으로 캠페인 반응 여부를 가르는 핵심 상위 변수는 **`{top_features_str}`** 등입니다.

### 3. 실무 활용 결론
* **타깃 선별(성능 검증):** 실제 마케팅 캠페인에서는 1:1 언더샘플링 모델이 도출한 핵심 조건(트리 규칙)을 활용해 **반응 가능성이 높은 고객군을 우선 선별**함으로써 마케팅 비용 대비 효율을 높일 수 있습니다.
* **반응률 해석 기준:** 단, 언더샘플링 데이터는 인위적으로 반응률을 50%로 맞춘 결과이므로, **실제 전체 고객 대상 예상 반응률을 보고할 때는 원본 데이터({m_orig['rate']:.1f}%) 기준**을 함께 참고해 해석해야 합니다.
""")
