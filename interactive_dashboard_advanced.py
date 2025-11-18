# interactive_dashboard_advanced.py

import io
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import r2_score, accuracy_score

# -----------------------------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="📊 Advanced Interactive Data Insights Dashboard",
    layout="wide",
    page_icon="📊",
)

# -----------------------------------------------------------------------------
# SESSION STATE INITIALIZATION
# -----------------------------------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False

if "df_original" not in st.session_state:
    st.session_state["df_original"] = None

if "df_working" not in st.session_state:
    st.session_state["df_working"] = None


# -----------------------------------------------------------------------------
# STYLING & THEME
# -----------------------------------------------------------------------------
def inject_custom_css(dark_mode: bool):
    base_bg = (
        "linear-gradient(135deg, #0f172a 0%, #020617 40%, #1f2937 100%)"
        if dark_mode
        else "linear-gradient(135deg, #ecfeff 0%, #eff6ff 40%, #e0f2fe 100%)"
    )
    card_bg = "rgba(15,23,42,0.78)" if dark_mode else "rgba(255,255,255,0.82)"
    text_color = "#e5e7eb" if dark_mode else "#0f172a"

    css = f"""
    <style>
        .stApp {{
            background: {base_bg};
            color: {text_color};
            font-family: "Inter", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        /* Hide default Streamlit menu/footer */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header {{background: transparent;}}

        /* Glassmorphism cards */
        .glass-card {{
            background: {card_bg};
            border-radius: 18px;
            padding: 1rem 1.25rem;
            box-shadow: 0 18px 45px rgba(15,23,42,0.33);
            border: 1px solid rgba(148,163,184,0.4);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            transition: transform 0.18s ease-out, box-shadow 0.18s ease-out, border-color 0.18s ease-out;
        }}
        .glass-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 25px 55px rgba(15,23,42,0.52);
            border-color: rgba(248,250,252,0.6);
        }}

        /* Section titles separator */
        .section-title {{
            font-size: 1.15rem;
            font-weight: 700;
            margin: 0.75rem 0 0.5rem 0;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }}
        .section-title span.label {{
            padding: 0.1rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: rgba(59,130,246,0.16);
            border: 1px solid rgba(59,130,246,0.35);
        }}

        /* Dataframe tweaks */
        .stDataFrame {{ border-radius: 12px; overflow: hidden; }}
        .stDataFrame [data-testid="stTable"] {{
            border-radius: 12px;
        }}

        /* Top hero banner */
        .hero-banner {{
            padding: 1.2rem 1.5rem;
            border-radius: 24px;
            background: radial-gradient(circle at 0% 0%, rgba(59,130,246,0.16) 0, transparent 45%),
                        radial-gradient(circle at 100% 0%, rgba(236,72,153,0.22) 0, transparent 45%),
                        {card_bg};
            border: 1px solid rgba(148,163,184,0.45);
            box-shadow: 0 28px 75px rgba(15,23,42,0.55);
            position: relative;
            overflow: hidden;
        }}
        .hero-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.75rem;
            padding: 0.3rem 0.8rem;
            border-radius: 999px;
            border: 1px solid rgba(148,163,184,0.7);
            background: rgba(15,23,42,0.7);
            color: #e5e7eb;
        }}
        .hero-title {{
            font-size: 1.7rem;
            font-weight: 800;
            letter-spacing: 0.02em;
        }}
        .hero-sub {{
            opacity: 0.86;
            font-size: 0.9rem;
        }}
        .hero-badge {{
            font-size: 0.8rem;
            padding: 0.4rem 0.75rem;
            border-radius: 999px;
            background: rgba(34,197,94,0.12);
            border: 1px solid rgba(74,222,128,0.7);
        }}

        /* Sidebar nav */
        section[data-testid="stSidebar"] {{
            background: rgba(15,23,42,0.96);
            border-right: 1px solid rgba(30,64,175,0.7);
        }}
        section[data-testid="stSidebar"] * {{
            color: #e5e7eb !important;
        }}

        .footer-links button {{
            width: 100%;
            border-radius: 999px !important;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------------------------
def load_file(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return None

    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    elif name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(uploaded_file)
    elif name.endswith(".json"):
        df = pd.read_json(uploaded_file)
    else:
        st.error("❌ Unsupported file format.")
        return None

    return df


# -----------------------------------------------------------------------------
# SMART INSIGHTS
# -----------------------------------------------------------------------------
def get_feature_types(df: pd.DataFrame):
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return numerical_cols, categorical_cols


def generate_top_insights(df: pd.DataFrame):
    insights = []
    rows, cols = df.shape
    insights.append(f"📌 Dataset contains **{rows:,} rows** across **{cols} features**.")

    num_cols, cat_cols = get_feature_types(df)

    if num_cols:
        # Column with highest variance
        variances = df[num_cols].var(numeric_only=True).sort_values(ascending=False)
        top_var_col = variances.index[0]
        insights.append(
            f"📈 Numerical feature **`{top_var_col}`** shows the highest variance, indicating strong spread in its values."
        )

    if cat_cols:
        # Most unique categories
        nunique = df[cat_cols].nunique().sort_values(ascending=False)
        top_cat = nunique.index[0]
        insights.append(
            f"🧬 Categorical feature **`{top_cat}`** has **{nunique.iloc[0]}** unique categories, making it rich for segmentation."
        )

    # Missing values
    missing = df.isna().sum()
    if missing.any():
        top_missing_col = missing.sort_values(ascending=False).index[0]
        missing_pct = (missing[top_missing_col] / len(df)) * 100
        insights.append(
            f"🚨 Feature **`{top_missing_col}`** has the most missing values (**{missing_pct:.1f}%** of rows), consider cleaning."
        )

    # Correlation
    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        corr_values = (
            corr.where(~np.eye(corr.shape[0], dtype=bool))
            .abs()
            .unstack()
            .dropna()
            .sort_values(ascending=False)
        )
        if len(corr_values) > 0:
            (f1, f2), val = corr_values.index[0], corr_values.iloc[0]
            insights.append(
                f"🤝 Strong linear relationship detected between **`{f1}`** and **`{f2}`** (correlation: **{val:.2f}**)."
            )

    # Potential target suggestion
    potential_target = None
    if num_cols:
        # Heuristic: choose numeric col with high variance & not obviously an ID
        candidate = [c for c in num_cols if df[c].nunique() > 10 and "id" not in c.lower()]
        if candidate:
            potential_target = candidate[0]
    elif cat_cols:
        # Choose categorical with small cardinality
        candidate = [c for c in cat_cols if 1 < df[c].nunique() <= 10]
        if candidate:
            potential_target = candidate[0]

    if potential_target:
        insights.append(
            f"🎯 Feature **`{potential_target}`** looks like a promising target for quick ML experimentation."
        )

    return insights[:5]


# -----------------------------------------------------------------------------
# VISUALIZATION
# -----------------------------------------------------------------------------
def build_plotly_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str = None,
    y_col: str = None,
    y_cols_multi=None,
    category_col: str = None,
    size_col: str = None,
    bins: int = 30,
    opacity: float = 0.8,
    color_hex: str = "#3b82f6",
):
    if y_cols_multi is None:
        y_cols_multi = []

    fig = None

    if chart_type == "Scatter":
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=category_col,
            size=size_col,
            opacity=opacity,
        )

    elif chart_type == "Line":
        if y_cols_multi:
            fig = px.line(
                df,
                x=x_col,
                y=y_cols_multi,
                opacity=opacity,
            )
        else:
            fig = px.line(df, x=x_col, y=y_col, opacity=opacity)

    elif chart_type == "Bar (Vertical)":
        fig = px.bar(
            df,
            x=x_col,
            y=y_col,
            color=category_col,
            opacity=opacity,
        )

    elif chart_type == "Bar (Horizontal)":
        fig = px.bar(
            df,
            x=y_col,
            y=x_col,
            color=category_col,
            orientation="h",
            opacity=opacity,
        )

    elif chart_type == "Pie":
        fig = px.pie(
            df,
            names=category_col if category_col else x_col,
            values=y_col,
            hole=0.0,
        )

    elif chart_type == "Donut":
        fig = px.pie(
            df,
            names=category_col if category_col else x_col,
            values=y_col,
            hole=0.55,
        )

    elif chart_type == "Histogram":
        fig = px.histogram(
            df,
            x=x_col,
            color=category_col,
            nbins=bins,
            opacity=opacity,
        )

    elif chart_type == "Box Plot":
        fig = px.box(
            df,
            x=category_col,
            y=y_col,
            points="outliers",
        )

    elif chart_type == "Violin Plot":
        fig = px.violin(
            df,
            x=category_col,
            y=y_col,
            box=True,
            points="outliers",
        )

    elif chart_type == "Area Chart":
        if y_cols_multi:
            fig = px.area(
                df,
                x=x_col,
                y=y_cols_multi,
                groupnorm=None,
            )
        else:
            fig = px.area(df, x=x_col, y=y_col, groupnorm=None)

    elif chart_type == "Pair Plot":
        num_cols, _ = get_feature_types(df)
        selected = y_cols_multi if y_cols_multi else num_cols[:4]
        fig = px.scatter_matrix(df, dimensions=selected, color=category_col)

    elif chart_type == "Bubble Chart":
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            size=size_col,
            color=category_col,
            opacity=opacity,
        )

    elif chart_type == "Heatmap":
        num_cols, _ = get_feature_types(df)
        corr = df[num_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
        )

    if fig is not None:
        fig.update_layout(
            template="plotly_dark" if st.session_state["dark_mode"] else "plotly_white",
            margin=dict(l=10, r=10, t=40, b=10),
        )
        if chart_type not in ["Heatmap", "Pair Plot", "Pie", "Donut"]:
            fig.update_traces(marker=dict(line=dict(width=0)), selector=dict(mode="markers"))
        return fig

    return None


def chart_download_button(fig, label="📥 Download chart as PNG"):
    try:
        img_bytes = fig.to_image(format="png")
        st.download_button(
            label=label,
            data=img_bytes,
            file_name="chart.png",
            mime="image/png",
            use_container_width=True,
        )
    except Exception:
        st.info("ℹ️ PNG export requires the `kaleido` package to be installed in your environment.")


# -----------------------------------------------------------------------------
# DATA CLEANING
# -----------------------------------------------------------------------------
def apply_fill_missing(df: pd.DataFrame, cols, strategy: str) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if strategy == "Mean":
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].mean())
        elif strategy == "Median":
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
        elif strategy == "Mode":
            if df[col].mode().shape[0] > 0:
                df[col] = df[col].fillna(df[col].mode()[0])
    return df


def apply_drop_missing(df: pd.DataFrame, axis: int) -> pd.DataFrame:
    return df.dropna(axis=axis)


def apply_rename_column(df: pd.DataFrame, old_name: str, new_name: str) -> pd.DataFrame:
    return df.rename(columns={old_name: new_name})


def apply_delete_columns(df: pd.DataFrame, cols) -> pd.DataFrame:
    return df.drop(columns=cols)


# -----------------------------------------------------------------------------
# ML PREVIEW
# -----------------------------------------------------------------------------
def run_regression_preview(df: pd.DataFrame, target_col: str):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X = pd.get_dummies(X, drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    score = r2_score(y_test, preds)

    result_df = pd.DataFrame({"Actual": y_test, "Predicted": preds})
    fig = px.scatter(
        result_df,
        x="Actual",
        y="Predicted",
        trendline="ols",
        title="Prediction vs Actual",
    )
    return score, fig


def run_classification_preview(df: pd.DataFrame, target_col: str):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X = pd.get_dummies(X, drop_first=True)
    if not pd.api.types.is_numeric_dtype(y):
        y = y.astype("category").cat.codes

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    score = accuracy_score(y_test, preds)

    result_df = pd.DataFrame({"Actual": y_test, "Predicted": preds})
    fig = px.scatter(
        result_df,
        x="Actual",
        y="Predicted",
        title="Prediction vs Actual",
    )
    return score, fig


# -----------------------------------------------------------------------------
# MAIN SECTIONS
# -----------------------------------------------------------------------------
def render_hero():
    with st.container():
        st.markdown(
            """
            <div class="hero-banner">
                <div style="display:flex;justify-content:space-between;gap:1.25rem;align-items:flex-start;flex-wrap:wrap;">
                    <div style="flex:1 1 280px;min-width:0;">
                        <div class="hero-pill">
                            <span>⚡ Real-time</span>
                            <span style="opacity:0.7;">Charts • Insights • ML preview</span>
                        </div>
                        <div style="margin-top:0.75rem;" class="hero-title">
                            📊 Advanced Interactive Data Insights Dashboard
                        </div>
                        <div class="hero-sub" style="margin-top:0.35rem;">
                            Drag your dataset in, explore smart insights, craft beautiful visualizations,
                            clean your data, and even run a quick ML preview — all in one premium interface.
                        </div>
                        <div style="margin-top:0.75rem;display:flex;gap:0.5rem;flex-wrap:wrap;">
                            <span class="hero-badge">🧠 Smart Insights Engine</span>
                            <span class="hero-badge">🎨 Glassmorphism UI</span>
                            <span class="hero-badge">🤖 Quick ML Preview</span>
                        </div>
                    </div>
                    <div style="flex:0 0 260px;display:flex;flex-direction:column;gap:0.65rem;align-items:flex-end;">
                        <div style="display:flex;flex-direction:column;gap:0.45rem;align-items:flex-end;">
                            <div style="font-size:0.82rem;opacity:0.8;">Project</div>
                            <div style="font-size:1.05rem;font-weight:700;">📌 Advanced Insights Studio</div>
                        </div>
                        <div style="display:flex;gap:0.5rem;">
                            <div class="glass-card" style="padding:0.6rem 0.9rem;">
                                <div style="font-size:0.75rem;opacity:0.8;">Visualization types</div>
                                <div style="font-size:1.35rem;font-weight:800;">12+</div>
                            </div>
                            <div class="glass-card" style="padding:0.6rem 0.9rem;">
                                <div style="font-size:0.75rem;opacity:0.8;">Data tools</div>
                                <div style="font-size:1.35rem;font-weight:800;">8+</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_upload_preview():
    st.markdown('<div class="section-title">📂 Upload & Preview <span class="label">Start here</span></div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload your dataset (CSV, Excel, JSON)",
        type=["csv", "xlsx", "xls", "json"],
        help="Supported formats: CSV, XLSX/XLS, JSON",
    )

    if uploaded_file is not None:
        df = load_file(uploaded_file)
        if df is not None:
            st.session_state["df_original"] = df.copy()
            st.session_state["df_working"] = df.copy()

            file_size_kb = uploaded_file.size / 1024
            rows = len(df)
            cols = df.shape[1]

            with st.container():
                st.success(
                    f"✅ File uploaded successfully! **Size:** {file_size_kb:.1f} KB · **Rows:** {rows:,} · **Columns:** {cols}"
                )

            num_cols, cat_cols = get_feature_types(df)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(
                    f'<div class="glass-card"><div style="font-size:0.8rem;opacity:0.75;">Rows</div><div style="font-size:1.35rem;font-weight:800;">{rows:,}</div></div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f'<div class="glass-card"><div style="font-size:0.8rem;opacity:0.75;">Columns</div><div style="font-size:1.35rem;font-weight:800;">{cols}</div></div>',
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    f'<div class="glass-card"><div style="font-size:0.8rem;opacity:0.75;">Numeric features</div><div style="font-size:1.35rem;font-weight:800;">{len(num_cols)}</div></div>',
                    unsafe_allow_html=True,
                )
            with c4:
                st.markdown(
                    f'<div class="glass-card"><div style="font-size:0.8rem;opacity:0.75;">Categorical features</div><div style="font-size:1.35rem;font-weight:800;">{len(cat_cols)}</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("#### 👀 Stylish Preview")

            with st.container():
                st.markdown(
                    '<div class="glass-card">',
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    df.head(50),
                    use_container_width=True,
                )
                st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.error("❌ Failed to read the file. Please check the format.")
    else:
        st.info("👆 Start by uploading a dataset to unlock all features.")


def render_smart_insights():
    st.markdown('<div class="section-title">🧠 Smart Insights <span class="label">Auto analysis</span></div>', unsafe_allow_html=True)

    df = st.session_state["df_working"]
    if df is None:
        st.warning("📁 Please upload a dataset first in the **Upload & Preview** section.")
        return

    num_cols, cat_cols = get_feature_types(df)

    c1, c2 = st.columns([1.2, 1])

    with c1:
        st.markdown("##### 📋 Feature Overview")
        with st.container():
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Numerical Features**")
                if num_cols:
                    st.markdown("- " + "\n- ".join([f"`{c}`" for c in num_cols]))
                else:
                    st.markdown("_None detected_")
            with c_right:
                st.markdown("**Categorical Features**")
                if cat_cols:
                    st.markdown("- " + "\n- ".join([f"`{c}`" for c in cat_cols]))
                else:
                    st.markdown("_None detected_")
            st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown("##### 🚨 Missing Values Snapshot")
        with st.container():
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            missing = df.isna().sum()
            missing = missing[missing > 0].sort_values(ascending=False)
            if not missing.empty:
                st.bar_chart(missing)
            else:
                st.markdown("✅ No missing values detected.")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("##### 🔎 Top 5 Data Insights")
    insights = generate_top_insights(df)
    with st.container():
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        for i, insight in enumerate(insights, start=1):
            st.markdown(f"{i}. {insight}")
        st.markdown("</div>", unsafe_allow_html=True)


def render_visualization_lab():
    st.markdown('<div class="section-title">📊 Visualization Lab <span class="label">Interactive</span></div>', unsafe_allow_html=True)

    df = st.session_state["df_working"]
    if df is None:
        st.warning("📁 Please upload a dataset first in the **Upload & Preview** section.")
        return

    num_cols, cat_cols = get_feature_types(df)

    chart_type = st.selectbox(
        "Choose chart type",
        [
            "Scatter",
            "Line",
            "Bar (Vertical)",
            "Bar (Horizontal)",
            "Pie",
            "Donut",
            "Histogram",
            "Box Plot",
            "Violin Plot",
            "Area Chart",
            "Pair Plot",
            "Bubble Chart",
            "Heatmap",
        ],
    )

    with st.expander("🎨 Styling & Advanced Controls", expanded=False):
        color_hex = st.color_picker("Primary color", value="#3b82f6")
        opacity = st.slider("Opacity", min_value=0.1, max_value=1.0, value=0.85, step=0.05)
        bins = 30
        if chart_type == "Histogram":
            bins = st.slider("Number of bins", min_value=5, max_value=100, value=30, step=5)

    x_col = y_col = size_col = category_col = None
    y_cols_multi = []

    # Inputs based on chart type
    if chart_type in ["Scatter", "Line", "Bar (Vertical)", "Bar (Horizontal)", "Area Chart", "Bubble Chart"]:
        if num_cols:
            x_col = st.selectbox("X-axis", options=num_cols, index=0)
        if num_cols:
            y_col = st.selectbox("Y-axis", options=num_cols, index=min(1, len(num_cols) - 1))
        if chart_type in ["Line", "Area Chart"]:
            y_cols_multi = st.multiselect("Additional Y columns (optional)", options=[c for c in num_cols if c != y_col])

    if chart_type in ["Scatter", "Bar (Vertical)", "Bar (Horizontal)", "Histogram", "Box Plot", "Violin Plot", "Area Chart", "Pair Plot", "Bubble Chart"]:
        if cat_cols:
            category_col = st.selectbox("Category / Grouping (optional)", options=["(None)"] + cat_cols)
            if category_col == "(None)":
                category_col = None

    if chart_type in ["Pie", "Donut"]:
        pie_cat = st.selectbox("Category column", options=cat_cols if cat_cols else df.columns.tolist())
        category_col = pie_cat
        value_cols = [c for c in num_cols if c != pie_cat]
        y_col = st.selectbox("Value column (optional, defaults to count)", options=["(Count)"] + value_cols)
        if y_col == "(Count)":
            y_col = None

    if chart_type in ["Histogram"]:
        num_for_hist = num_cols if num_cols else df.columns.tolist()
        x_col = st.selectbox("Column for histogram", options=num_for_hist)

    if chart_type in ["Box Plot", "Violin Plot"]:
        if cat_cols and num_cols:
            category_col = st.selectbox("Categorical axis", options=cat_cols)
            y_col = st.selectbox("Numeric axis", options=num_cols)
        else:
            st.warning("Need at least one numeric and one categorical column for this chart.")
            return

    if chart_type in ["Pair Plot"]:
        if len(num_cols) < 2:
            st.warning("Need at least two numeric features for a pair plot.")
            return
        y_cols_multi = st.multiselect(
            "Choose numeric features for the matrix",
            options=num_cols,
            default=num_cols[:4],
        )

    if chart_type in ["Bubble Chart"]:
        if len(num_cols) >= 3:
            size_col = st.selectbox("Size (bubble scale)", options=[c for c in num_cols if c not in [x_col, y_col]], index=0)
        else:
            st.warning("Need at least 3 numeric features for a bubble chart.")
            return

    if chart_type == "Heatmap":
        if len(num_cols) < 2:
            st.warning("Need at least two numeric features to compute a correlation heatmap.")
            return

    generate = st.button("🚀 Generate Chart", use_container_width=True)

    if generate:
        with st.spinner("Rendering your visualization..."):
            fig = build_plotly_chart(
                df,
                chart_type=chart_type,
                x_col=x_col,
                y_col=y_col,
                y_cols_multi=y_cols_multi,
                category_col=category_col,
                size_col=size_col,
                bins=bins,
                opacity=opacity,
                color_hex=color_hex,
            )

        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
            chart_download_button(fig)
        else:
            st.error("❌ Could not generate the selected chart. Please check your inputs.")


def render_data_cleaning():
    st.markdown('<div class="section-title">🧹 Data Cleaning Toolbox <span class="label">Transform</span></div>', unsafe_allow_html=True)

    df = st.session_state["df_working"]
    if df is None:
        st.warning("📁 Please upload a dataset first in the **Upload & Preview** section.")
        return

    num_cols, _ = get_feature_types(df)

    action = st.selectbox(
        "Choose cleaning operation",
        [
            "Fill missing values",
            "Drop rows with missing values",
            "Drop columns with missing values",
            "Rename a column",
            "Delete specific columns",
        ],
    )

    updated_df = None

    if action == "Fill missing values":
        cols = st.multiselect("Columns to fill", options=df.columns.tolist())
        strategy = st.radio("Filling strategy", ["Mean", "Median", "Mode"], horizontal=True)
        if st.button("Apply filling", use_container_width=True):
            with st.spinner("Applying fill strategy..."):
                updated_df = apply_fill_missing(df, cols, strategy)

    elif action == "Drop rows with missing values":
        if st.button("Drop rows with any missing values", use_container_width=True):
            with st.spinner("Dropping rows..."):
                updated_df = apply_drop_missing(df, axis=0)

    elif action == "Drop columns with missing values":
        if st.button("Drop columns with any missing values", use_container_width=True):
            with st.spinner("Dropping columns..."):
                updated_df = apply_drop_missing(df, axis=1)

    elif action == "Rename a column":
        old_name = st.selectbox("Column to rename", options=df.columns.tolist())
        new_name = st.text_input("New column name")
        if st.button("Rename column", use_container_width=True):
            if new_name.strip():
                updated_df = apply_rename_column(df, old_name, new_name)
            else:
                st.warning("Please provide a valid new column name.")

    elif action == "Delete specific columns":
        cols = st.multiselect("Columns to delete", options=df.columns.tolist())
        if st.button("Delete selected columns", use_container_width=True):
            if cols:
                updated_df = apply_delete_columns(df, cols)
            else:
                st.warning("Please select at least one column to delete.")

    if updated_df is not None:
        st.session_state["df_working"] = updated_df
        st.success("✅ Data cleaning operation applied successfully.")
        st.dataframe(updated_df.head(25), use_container_width=True)


def render_ml_preview():
    st.markdown('<div class="section-title">🤖 ML Preview (Optional) <span class="label">Quick models</span></div>', unsafe_allow_html=True)

    df = st.session_state["df_working"]
    if df is None:
        st.warning("📁 Please upload a dataset first in the **Upload & Preview** section.")
        return

    target_col = st.selectbox("Select target column", options=df.columns.tolist())

    problem_type = st.radio(
        "Problem type",
        ["Regression (numeric target)", "Classification (categorical target)"],
        horizontal=False,
    )

    run = st.button("🚀 Run quick ML preview", use_container_width=True)

    if run:
        progress = st.progress(0)
        with st.spinner("Training a quick baseline model..."):
            try:
                if "Regression" in problem_type:
                    if not pd.api.types.is_numeric_dtype(df[target_col]):
                        st.error("Target column must be numeric for regression.")
                        return
                    progress.progress(35)
                    score, fig = run_regression_preview(df, target_col)
                    progress.progress(100)
                    st.success(f"✅ R² score: **{score:.3f}**")
                    st.plotly_chart(fig, use_container_width=True)
                    chart_download_button(fig, label="📥 Download Prediction vs Actual")

                else:
                    progress.progress(35)
                    score, fig = run_classification_preview(df, target_col)
                    progress.progress(100)
                    st.success(f"✅ Accuracy: **{score:.3f}**")
                    st.plotly_chart(fig, use_container_width=True)
                    chart_download_button(fig, label="📥 Download Prediction vs Actual")

            except Exception as e:
                st.error(f"❌ ML preview failed: {e}")


def render_export_download():
    st.markdown('<div class="section-title">📤 Export & Download <span class="label">Takeaway</span></div>', unsafe_allow_html=True)

    df = st.session_state["df_working"]
    if df is None:
        st.warning("📁 Please upload and modify a dataset before exporting.")
        return

    st.markdown("#### 💾 Export Modified Dataset")

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download CSV",
        data=csv_data,
        file_name="modified_dataset.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown("#### 👀 Final Snapshot")
    st.dataframe(df.head(50), use_container_width=True)


def render_footer():
    st.markdown("---")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(
            "📝 **Developed by Faiz Inamdar — Data Analyst & Developer**  \n"
            "_Built with Streamlit + Plotly for modern, interactive analytics._"
        )
    with c2:
        st.markdown('<div class="footer-links">', unsafe_allow_html=True)
        st.button("View GitHub", use_container_width=True)
        st.button("View LinkedIn", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)


def render_footer():
    st.markdown("---")
    c1, c2 = st.columns([2, 1])
    
    with c1:
        st.markdown(
            "📝 **Developed by Faiz Inamdar — Data Analyst & Developer**  \n"
            "_Built with Streamlit + Plotly for modern, interactive analytics._"
        )
    
    with c2:
        st.markdown(
            """
            <div style="display:flex; flex-direction:column; gap:10px;">
                <a href="https://github.com/Faiz7786" target="_blank">
                    <button style="
                        width:100%;
                        padding:10px;
                        border-radius:12px;
                        background:#1f2937;
                        border:1px solid #4b5563;
                        color:#f3f4f6;
                        font-weight:600;
                        cursor:pointer;
                    ">View GitHub</button>
                </a>
                <a href="https://www.linkedin.com/in/faizinamdar786/" target="_blank">
                    <button style="
                        width:100%;
                        padding:10px;
                        border-radius:12px;
                        background:#1f2937;
                        border:1px solid #4b5563;
                        color:#f3f4f6;
                        font-weight:600;
                        cursor:pointer;
                    ">View LinkedIn</button>
                </a>
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown("### 🧭 Navigation")
        page = st.radio(
            "Go to",
            [
                "🏠 Upload & Preview",
                "💡 Smart Insights",
                "📊 Visualization Lab",
                "🧹 Data Cleaning",
                "🤖 ML Preview",
                "📤 Export & Download",
            ],
        )

        st.markdown("---")
        st.markdown("### 🎨 Display")
        dark = st.toggle("🌗 Dark mode", value=st.session_state["dark_mode"])
        st.session_state["dark_mode"] = dark

        st.markdown("---")
        st.markdown("#### ℹ️ Tips")
        st.caption(
            "- Upload your file on **Upload & Preview** first.\n"
            "- Use **Smart Insights** for a quick overview.\n"
            "- Build charts in **Visualization Lab** and export them.\n"
            "- Clean data in **Data Cleaning Toolbox**.\n"
            "- Try **ML Preview** for a baseline model."
        )

        return page


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    inject_custom_css(st.session_state["dark_mode"])
    render_hero()
    page = render_sidebar()

    if page == "🏠 Upload & Preview":
        render_upload_preview()
    elif page == "💡 Smart Insights":
        render_smart_insights()
    elif page == "📊 Visualization Lab":
        render_visualization_lab()
    elif page == "🧹 Data Cleaning":
        render_data_cleaning()
    elif page == "🤖 ML Preview":
        render_ml_preview()
    elif page == "📤 Export & Download":
        render_export_download()

    render_footer()


if __name__ == "__main__":
    main()



# place this command in terminal to run the app
# streamlit run interactive_dashboard_advanced.py
