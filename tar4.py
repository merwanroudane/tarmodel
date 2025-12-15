

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import minimize
import warnings

warnings.filterwarnings('ignore')

# ============================================
# Page Configuration | إعدادات الصفحة
# ============================================
st.set_page_config(
    page_title="دليل نماذج TAR | اللاخطية في الاقتصاد القياسي",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# Custom CSS for Beautiful Design (RTL Support)
# ============================================
st.markdown("""
<style>
    /* Main background and font */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8ec 100%);
        direction: rtl; /* اتجاه النص من اليمين لليسار */
        text-align: right;
    }

    /* Headers */
    h1 {
        color: #1e3a5f !important;
        font-family: 'Tajawal', 'Segoe UI', sans-serif !important;
        border-bottom: 3px solid #3498db;
        padding-bottom: 10px;
        text-align: right;
    }

    h2 {
        color: #2c5282 !important;
        font-family: 'Tajawal', 'Segoe UI', sans-serif !important;
        border-right: 4px solid #3498db; /* Changed to right for RTL */
        padding-right: 15px;
        margin-top: 30px !important;
        text-align: right;
    }

    h3, h4, h5, p, span, div {
        color: #2d3748 !important;
        font-family: 'Tajawal', 'Segoe UI', sans-serif !important;
        text-align: right;
    }

    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, #e8f4fd 0%, #d1e9f6 100%);
        border-right: 5px solid #3498db; /* Changed to right for RTL */
        padding: 20px;
        border-radius: 10px 0 0 10px;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        text-align: right;
    }

    .warning-box {
        background: linear-gradient(135deg, #fef3cd 0%, #fce8b2 100%);
        border-right: 5px solid #f39c12;
        padding: 20px;
        border-radius: 10px 0 0 10px;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        text-align: right;
    }

    .success-box {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border-right: 5px solid #28a745;
        padding: 20px;
        border-radius: 10px 0 0 10px;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        text-align: right;
    }

    .danger-box {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-right: 5px solid #dc3545;
        padding: 20px;
        border-radius: 10px 0 0 10px;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        text-align: right;
    }

    .definition-box {
        background: linear-gradient(135deg, #e2d5f1 0%, #d4c4e9 100%);
        border-right: 5px solid #8e44ad;
        padding: 20px;
        border-radius: 10px 0 0 10px;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        text-align: right;
    }

    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #1e3a5f 0%, #2c5282 100%);
    }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: #e8f4fd !important;
        border-radius: 10px !important;
        text-align: right;
    }

    /* Metric cards */
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        text-align: center;
        margin: 10px 0;
    }

    /* Code blocks */
    .stCodeBlock {
        border-radius: 10px !important;
        direction: ltr; /* Code always LTR */
        text-align: left;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        direction: rtl;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #e8f4fd;
        border-radius: 10px 10px 0 0;
        padding: 10px 20px;
        font-family: 'Tajawal', sans-serif;
    }

    .stTabs [aria-selected="true"] {
        background-color: #3498db !important;
        color: white !important;
    }

    /* LaTeX correction for RTL */
    .katex {
        direction: ltr;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


# ============================================
# Helper Functions for Simulations
# ============================================

def simulate_tar(n, phi1, phi2, threshold, sigma=1.0, seed=42):
    """Simulate a basic TAR(1) model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]

    for t in range(1, n):
        if y[t - 1] > threshold:
            y[t] = phi1 * y[t - 1] + eps[t]
        else:
            y[t] = phi2 * y[t - 1] + eps[t]
    return y, eps


def simulate_setar(n, intercept1, phi1, intercept2, phi2, threshold, sigma=1.0, seed=42):
    """Simulate a SETAR model with intercepts"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]

    for t in range(1, n):
        if y[t - 1] > threshold:
            y[t] = intercept1 + phi1 * y[t - 1] + eps[t]
        else:
            y[t] = intercept2 + phi2 * y[t - 1] + eps[t]
    return y, eps


def simulate_mtar(n, phi1, phi2, sigma=1.0, seed=42):
    """Simulate M-TAR (Momentum TAR) model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]

    for t in range(1, n):
        delta_y = y[t - 1] - y[t - 2] if t > 1 else 0
        if delta_y > 0:
            y[t] = phi1 * y[t - 1] + eps[t]
        else:
            y[t] = phi2 * y[t - 1] + eps[t]
    return y, eps


def simulate_lstar(n, alpha0, alpha1, beta0, beta1, gamma, c, sigma=1.0, seed=42):
    """Simulate LSTAR model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]

    for t in range(1, n):
        theta = 1 / (1 + np.exp(-gamma * (y[t - 1] - c)))
        y[t] = alpha0 + alpha1 * y[t - 1] + theta * (beta0 + beta1 * y[t - 1]) + eps[t]
    return y, eps


def simulate_estar(n, alpha0, alpha1, beta0, beta1, gamma, c, sigma=1.0, seed=42):
    """Simulate ESTAR model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]

    for t in range(1, n):
        theta = 1 - np.exp(-gamma * (y[t - 1] - c) ** 2)
        y[t] = alpha0 + alpha1 * y[t - 1] + theta * (beta0 + beta1 * y[t - 1]) + eps[t]
    return y, eps


def simulate_gar(n, alpha1, alpha3, sigma=1.0, seed=42):
    """Simulate GAR (Generalized Autoregressive) model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]

    for t in range(1, n):
        y[t] = alpha1 * y[t - 1] + alpha3 * y[t - 1] ** 3 + eps[t]
    return y, eps


def simulate_bilinear(n, alpha1, c1, sigma=1.0, seed=42):
    """Simulate Bilinear model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]

    for t in range(1, n):
        y[t] = alpha1 * y[t - 1] + c1 * y[t - 1] * eps[t - 1] + eps[t]
    return y, eps


def mcleod_li_test(residuals, lags=12):
    """McLeod-Li test for nonlinearity"""
    n = len(residuals)
    squared_resid = residuals ** 2

    # Calculate autocorrelations of squared residuals
    autocorrs = []
    for k in range(1, lags + 1):
        if k < n:
            corr = np.corrcoef(squared_resid[k:], squared_resid[:-k])[0, 1]
            autocorrs.append(corr if not np.isnan(corr) else 0)
        else:
            autocorrs.append(0)

    # Ljung-Box Q statistic
    Q = n * (n + 2) * sum([(r ** 2) / (n - i - 1) for i, r in enumerate(autocorrs)])
    p_value = 1 - stats.chi2.cdf(Q, lags)

    return Q, p_value, autocorrs


def reset_test(y, fitted, powers=[2, 3, 4]):
    """RESET test for nonlinearity"""
    n = len(y)
    residuals = y - fitted

    # Create matrix with powered fitted values
    X = np.column_stack([np.ones(n), fitted] + [fitted ** p for p in powers])

    # Regress residuals on powered fitted values
    try:
        coeffs, residual_ss, rank, s = np.linalg.lstsq(X, residuals, rcond=None)
        y_mean = np.mean(residuals)
        ss_total = np.sum((residuals - y_mean) ** 2)
        r_squared = 1 - residual_ss[0] / ss_total if len(residual_ss) > 0 else 0

        # F-statistic
        k = len(powers)
        f_stat = (r_squared / k) / ((1 - r_squared) / (n - len(powers) - 2))
        p_value = 1 - stats.f.cdf(f_stat, k, n - len(powers) - 2)

        return f_stat, p_value, r_squared
    except:
        return np.nan, np.nan, np.nan


def estimate_tar_threshold(y, delay=1, trim=0.15):
    """Estimate TAR threshold using grid search (Chan 1993 method)"""
    n = len(y)
    y_dep = y[delay:]  # y_t
    y_lag = y[:-delay]  # y_{t-d}

    y_sorted = np.sort(y_lag)

    n_lag = len(y_lag)
    lower_idx = int(trim * n_lag)
    upper_idx = int((1 - trim) * n_lag)

    potential_thresholds = y_sorted[lower_idx:upper_idx]

    best_ssr = np.inf
    best_threshold = None
    ssr_values = []

    for tau in potential_thresholds:
        I = (y_lag > tau)
        y_regime1 = y_dep[I]
        x_regime1 = y_lag[I]
        y_regime2 = y_dep[~I]
        x_regime2 = y_lag[~I]

        ssr = 0
        if len(y_regime1) > 2 and len(y_regime2) > 2:
            X1 = np.column_stack([np.ones(len(x_regime1)), x_regime1])
            try:
                beta1 = np.linalg.lstsq(X1, y_regime1, rcond=None)[0]
                ssr += np.sum((y_regime1 - X1 @ beta1) ** 2)
            except:
                ssr += np.sum((y_regime1 - np.mean(y_regime1)) ** 2)

            X2 = np.column_stack([np.ones(len(x_regime2)), x_regime2])
            try:
                beta2 = np.linalg.lstsq(X2, y_regime2, rcond=None)[0]
                ssr += np.sum((y_regime2 - X2 @ beta2) ** 2)
            except:
                ssr += np.sum((y_regime2 - np.mean(y_regime2)) ** 2)

            ssr_values.append((tau, ssr))

            if ssr < best_ssr:
                best_ssr = ssr
                best_threshold = tau

    return best_threshold, ssr_values


# ============================================
# Sidebar Navigation
# ============================================
st.sidebar.markdown("""
<div style="text-align: center; padding: 20px;">
    <h2 style="color: #3498db; border: none; text-align: center;">📊 دليل نماذج TAR</h2>
    <p style="color: #666;">اللاخطية في الاقتصاد القياسي</p>
    <p style="color: #1e3a5f; font-weight: bold; margin-top: 10px;">إعداد: الدكتور مروان رودان</p>
</div>
""", unsafe_allow_html=True)

sections = [
    "🏠 مقدمة",
    "📖 نماذج خطية مقابل لاخطية",
    "🔧 امتدادات لاخطية بسيطة",
    "🧪 اختبار اللاخطية",
    "⚠️ مشكلة ديفيز (Davies)",
    "📈 نماذج العتبة (TAR)",
    "🔄 امتدادات نماذج TAR",
    "🌊 نماذج الانتقال السلس (STAR)",
    "📊 طرق التقدير",
    "💻 محاكي تفاعلي",
    "📚 المراجع والمصادر"
]

selected_section = st.sidebar.radio("انتقل إلى:", sections)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div class="info-box" style="font-size: 12px; text-align: right;">
    <strong>🎓 دليل تعليمي</strong><br>
    يوفر هذا التطبيق تغطية شاملة لنماذج السلاسل الزمنية اللاخطية للباحثين والطلاب.
</div>
""", unsafe_allow_html=True)

# ============================================
# SECTION: Introduction
# ============================================
if selected_section == "🏠 مقدمة":
    st.title("📊 الدليل الشامل لنماذج الانحدار الذاتي للعتبة (TAR)")
    st.markdown("### *مرجع كامل للباحثين والطلاب*")
    st.markdown("#### **تم إعداد هذا العمل بواسطة: الدكتور مروان رودان**")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        <div class="info-box">
            <h4>🎯 مرحبًا بك في دليل نماذج TAR</h4>
            <p>يغطي هذا الدليل الشامل <strong>نماذج الانحدار الذاتي للعتبة (Threshold Autoregressive Models - TAR)</strong> 
            وتقنيات السلاسل الزمنية اللاخطية ذات الصلة. تشير النظرية الاقتصادية إلى أن العديد من المتغيرات الهامة 
            في السلاسل الزمنية تظهر سلوكًا غير خطي.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("## ما الذي ستتعلمه؟")

        topics = {
            "📖 خطي مقابل لاخطي": "فهم سبب أهمية النماذج اللاخطية",
            "🔧 امتدادات بسيطة": "نماذج GAR و Bilinear كلبنات بناء",
            "🧪 الاختبار": "اختبارات McLeod-Li و RESET و LM للاخطية",
            "⚠️ مشكلة ديفيز": "المعلمات المزعجة غير المحددة (Unidentified nuisance parameters)",
            "📈 نماذج TAR": "إطار عمل الانحدار الذاتي للعتبة الأساسي",
            "🔄 الامتدادات": "SETAR و M-TAR والأنظمة المتعددة",
            "🌊 نماذج STAR": "بدائل الانتقال السلس",
            "📊 التقدير": "تقنيات التنفيذ العملي"
        }

        for topic, desc in topics.items():
            st.markdown(f"**{topic}**: {desc}")

    with col2:
        st.markdown("""
        <div class="success-box">
            <h4>🔑 الميزات الرئيسية</h4>
            <ul>
                <li>الأسس الرياضية</li>
                <li>محاكاة تفاعلية</li>
                <li>تفسيرات مرئية</li>
                <li>أمثلة عملية</li>
                <li>أكواد برمجية للتطبيق</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="definition-box">
            <h4>📝 المتطلبات الأساسية</h4>
            <ul>
                <li>الإحصاء الأساسي</li>
                <li>الانحدار الخطي</li>
                <li>نماذج ARMA</li>
                <li>مبادئ التفاضل والتكامل</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Overview diagram
    st.markdown("## 🗺️ خريطة النماذج اللاخطية")

    fig = go.Figure()

    # Create a hierarchical visualization
    fig.add_trace(go.Scatter(
        x=[2, 1, 3, 0.5, 1.5, 2.5, 3.5, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75],
        y=[4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
        mode='markers+text',
        marker=dict(size=[60, 50, 50, 40, 40, 40, 40, 30, 30, 30, 30, 30, 30, 30, 30],
                    color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22',
                           '#3498db', '#3498db', '#e74c3c', '#e74c3c', '#2ecc71', '#2ecc71', '#9b59b6', '#9b59b6']),
        text=['نماذج<br>لاخطية', 'نماذج<br>العتبة', 'انتقال<br>سلس',
              'GAR', 'Bilinear', 'STAR', 'ماركوف<br>سويتشنج',
              'TAR', 'SETAR', 'M-TAR', 'Band-TAR', 'LSTAR', 'ESTAR', 'MS-AR', 'MS-VAR'],
        textposition='middle center',
        textfont=dict(size=10, color='white'),
        hoverinfo='text'
    ))

    # Add connecting lines
    lines_x = [[2, 1], [2, 3], [1, 0.5], [1, 1.5], [3, 2.5], [3, 3.5],
               [0.5, 0.25], [0.5, 0.75], [1.5, 1.25], [1.5, 1.75],
               [2.5, 2.25], [2.5, 2.75], [3.5, 3.25], [3.5, 3.75]]
    lines_y = [[4, 3], [4, 3], [3, 2], [3, 2], [3, 2], [3, 2],
               [2, 1], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1]]

    for lx, ly in zip(lines_x, lines_y):
        fig.add_trace(go.Scatter(x=lx, y=ly, mode='lines',
                                 line=dict(color='gray', width=2), showlegend=False))

    fig.update_layout(
        title="تصنيف نماذج السلاسل الزمنية اللاخطية",
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=500,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )

    st.plotly_chart(fig, use_container_width=True)

# ============================================
# SECTION: Linear vs Nonlinear Models
# ============================================
elif selected_section == "📖 نماذج خطية مقابل لاخطية":
    st.title("📖 التعديل الخطي مقابل اللاخطي")

    st.markdown("""
    <div class="info-box">
        <h4>🎯 لماذا ندرس النماذج اللاخطية؟</h4>
        <p>تشير النظرية الاقتصادية إلى أن العديد من المتغيرات الهامة في السلاسل الزمنية تظهر <strong>سلوكًا غير خطي (Nonlinear behavior)</strong>. 
        على سبيل المثال، تظهر الأجور جمودًا في الانخفاض (downward rigidity)، وتكون فترات الركود في دورة الأعمال أكثر حدة من فترات التعافي.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## فهم التعديل الخطي (Linear Adjustment)")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### النموذج الخطي AR(1)")
        st.latex(r"y_t = a_1 y_{t-1} + \varepsilon_t \quad \text{where } |a_1| < 1")

        st.markdown("""
        **الخصائص الرئيسية للنماذج الخطية:**
        - **التحجيم التناسب (Proportional scaling)**: إذا ضربت القيمة الأولية في λ، فإن التسلسل بأكمله يتضاعف بمقدار λ.
        - **التعديل المتماثل (Symmetric adjustment)**: التعديل فوق وتحت المتوسط متطابق.
        - **الاستمرارية الثابتة (Constant persistence)**: معامل الانحدار الذاتي ثابت عند $a_1$.
        """)

        st.markdown("""
        <div class="definition-box">
            <h4>📝 تعريف الخطية</h4>
            <p>يكون النموذج <strong>خطيًا</strong> إذا كان ضرب الشرط الأولي في عدد ثابت λ 
            يؤدي إلى ضرب التسلسل الناتج بنفس العدد الثابت λ.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Interactive demonstration
        st.markdown("### محاكاة تفاعلية للنموذج الخطي AR(1)")
        a1 = st.slider("معامل الانحدار الذاتي (a₁)", 0.1, 0.95, 0.7, 0.05)
        y0 = st.slider("القيمة الأولية (y₀)", 0.5, 3.0, 1.0, 0.1)

        # Generate sequence
        T = 20
        y_linear = np.zeros(T)
        y_linear[0] = y0
        for t in range(1, T):
            y_linear[t] = a1 * y_linear[t - 1]

        # Also show scaled version
        y_scaled = 2 * y_linear

        fig = go.Figure()
        fig.add_trace(go.Scatter(y=y_linear, mode='lines+markers',
                                 name=f'y₀ = {y0}', line=dict(color='#3498db', width=3)))
        fig.add_trace(go.Scatter(y=y_scaled, mode='lines+markers',
                                 name=f'y₀ = {2 * y0} (2× تحجيم)', line=dict(color='#e74c3c', width=3)))
        fig.update_layout(title="تضاؤل خطي: تحجيم تناسبي",
                          xaxis_title="الزمن (t)", yaxis_title="y_t",
                          template="plotly_white", height=400)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("## الحاجة إلى النماذج اللاخطية")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### أمثلة واقعية على اللاخطية

        1. **معدل البطالة**: يرتفع بشكل حاد أثناء الركود ولكنه ينخفض ببطء أثناء التوسع.

        2. **فروق أسعار الفائدة**: قد تتصرف بشكل مختلف عندما تكون أعلى مقابل أدنى من توازن طويل الأجل.

        3. **أسعار الصرف**: تكاليف المعاملات تخلق "نطاقًا من عدم الفعل" (band of inaction) حيث لا تحدث المراجحة.

        4. **أسعار البنزين**: زيادات الأسعار أكثر حدة من الانخفاضات.

        5. **عوائد الأسهم**: تجميع التقلبات (Volatility clustering) واستجابات غير متماثلة للأخبار الجيدة مقابل السيئة.
        """)

    with col2:
        st.markdown("""
        <div class="warning-box">
            <h4>⚠️ اعتبار هام</h4>
            <p>يمكن أن يكون اعتماد <strong>توصيف غير خطي خاطئ</strong> أكثر إشكالية 
            من مجرد تجاهل اللاخطية تمامًا. يمكن للنموذج الخطي دائمًا أن يخدم كتقريب محلي.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="success-box">
            <h4>✅ متى نستخدم النماذج اللاخطية؟</h4>
            <ul>
                <li>النظرية الاقتصادية تشير إلى سلوك يعتمد على النظام (regime-dependent).</li>
                <li>الاختبارات الإحصائية ترفض الخطية.</li>
                <li>الفحص البصري يظهر أنماطًا غير متماثلة.</li>
                <li>أداء التنبؤ يتحسن.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## مخططات الطور (Phase Diagrams): تصور التعديل اللاخطي")

    st.latex(r"\text{Phase Diagram: } y_t = f(y_{t-1})")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### اللوحة (أ): تعديل منكسر (TAR)")

        # TAR phase diagram
        y_range = np.linspace(-2, 2, 100)

        a1_tar = st.slider("معامل النظام العلوي", 0.1, 0.9, 0.3, 0.1, key="a1_tar")
        a2_tar = st.slider("معامل النظام السفلي", 0.1, 0.9, 0.7, 0.1, key="a2_tar")

        y_next_positive = a1_tar * y_range[y_range >= 0]
        y_next_negative = a2_tar * y_range[y_range < 0]

        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=y_range[y_range >= 0], y=y_next_positive,
                                  mode='lines', name=f'y_{"{t-1}"} > 0: a₁={a1_tar}',
                                  line=dict(color='#3498db', width=3)))
        fig1.add_trace(go.Scatter(x=y_range[y_range < 0], y=y_next_negative,
                                  mode='lines', name=f'y_{"{t-1}"} ≤ 0: a₂={a2_tar}',
                                  line=dict(color='#e74c3c', width=3)))
        fig1.add_trace(go.Scatter(x=y_range, y=y_range, mode='lines',
                                  name='خط 45 درجة', line=dict(color='gray', dash='dash')))
        fig1.add_vline(x=0, line_dash="dot", line_color="green")
        fig1.update_layout(title="مخطط الطور TAR (منكسر)",
                           xaxis_title="y_{t-1}", yaxis_title="E[y_t]",
                           template="plotly_white", height=400)
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.markdown("### اللوحة (ب): تعديل سلس (جاذبية)")

        gamma_smooth = st.slider("معامل النعومة (γ)", 0.5, 3.0, 1.0, 0.1)

        # Smooth nonlinear adjustment
        y_smooth = 0.5 * y_range - 0.1 * y_range * np.abs(y_range) ** gamma_smooth

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=y_range, y=y_smooth,
                                  mode='lines', name='تعديل لاخطي',
                                  line=dict(color='#9b59b6', width=3)))
        fig2.add_trace(go.Scatter(x=y_range, y=0.5 * y_range, mode='lines',
                                  name='تقريب خطي', line=dict(color='gray', dash='dash')))
        fig2.add_trace(go.Scatter(x=y_range, y=y_range, mode='lines',
                                  name='خط 45 درجة', line=dict(color='gray', dash='dot')))
        fig2.update_layout(title="تعديل لاخطي سلس",
                           xaxis_title="y_{t-1}", yaxis_title="E[y_t]",
                           template="plotly_white", height=400)
        st.plotly_chart(fig2, use_container_width=True)

# ============================================
# SECTION: Simple Nonlinear Extensions
# ============================================
elif selected_section == "🔧 امتدادات لاخطية بسيطة":
    st.title("🔧 امتدادات بسيطة لنموذج ARMA")

    st.markdown("""
    <div class="info-box">
        <h4>🎯 لبنات بناء للنماذج اللاخطية</h4>
        <p>قبل الغوص في نماذج العتبة، دعونا نستكشف امتدادات لاخطية أبسط تشكل الأساس لمواصفات أكثر تعقيدًا.</p>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(["📐 نموذج NLAR", "🔷 نموذج GAR", "📊 نموذج Bilinear", "🧮 مقارنة"])

    with tabs[0]:
        st.markdown("## نموذج الانحدار الذاتي اللاخطي (NLAR)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### الصيغة الرياضية")
            st.latex(r"y_t = f(y_{t-1}) + \varepsilon_t")

            st.markdown("يمكن إعادة صياغتها كـ:")
            st.latex(r"y_t = a_1(y_{t-1}) \cdot y_{t-1} + \varepsilon_t")

            st.markdown("""
            <div class="definition-box">
                <h4>📝 فكرة رئيسية</h4>
                <p>معامل الانحدار الذاتي $a_1$ هو الآن <strong>دالة</strong> في القيمة المبطأة $y_{t-1}$. 
                هذا يخلق ديناميكيات تعتمد على الحالة (state-dependent).</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            **نموذج NLAR(p) العام:**
            """)
            st.latex(r"y_t = f(y_{t-1}, y_{t-2}, \ldots, y_{t-p}) + \varepsilon_t")

        with col2:
            st.markdown("### التفسير البصري")

            # Example of time-varying coefficient
            y_vals = np.linspace(-3, 3, 100)

            # Different functional forms for a_1(y_{t-1})
            a1_constant = 0.7 * np.ones_like(y_vals)  # Linear case
            a1_decreasing = 0.9 - 0.1 * np.abs(y_vals)  # Gravitational attraction
            a1_increasing = 0.5 + 0.1 * np.abs(y_vals)  # Anti-gravitational

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=y_vals, y=a1_constant, mode='lines',
                                     name='خطي: a₁ = 0.7', line=dict(dash='dash')))
            fig.add_trace(go.Scatter(x=y_vals, y=a1_decreasing, mode='lines',
                                     name='جاذبية (Gravitational)', line=dict(color='#3498db', width=3)))
            fig.add_trace(go.Scatter(x=y_vals, y=a1_increasing, mode='lines',
                                     name='عكس الجاذبية', line=dict(color='#e74c3c', width=3)))
            fig.update_layout(title="معامل AR يعتمد على الحالة",
                              xaxis_title="y_{t-1}", yaxis_title="a₁(y_{t-1})",
                              template="plotly_white", height=350)
            st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        st.markdown("## نموذج الانحدار الذاتي المعمم (GAR)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### تقريب متسلسلة تايلور")
            st.markdown("""
            بما أن $f(y_{t-1}, y_{t-2})$ غير معروفة، نستخدم **تقريب متسلسلة تايلور**:
            """)

            st.latex(
                r"""y_t = a_0 + a_1 y_{t-1} + a_2 y_{t-2} + a_{12} y_{t-1} y_{t-2} + a_{11} y_{t-1}^2 + a_{22} y_{t-2}^2""")
            st.latex(
                r"""+ a_{112} y_{t-1}^2 y_{t-2} + a_{122} y_{t-1} y_{t-2}^2 + a_{111} y_{t-1}^3 + a_{222} y_{t-2}^3 + \varepsilon_t""")

            st.markdown("""
            <div class="success-box">
                <h4>✅ مزايا GAR</h4>
                <ul>
                    <li>يمكنه تقريب العديد من الأشكال الوظيفية.</li>
                    <li>سهل التقدير باستخدام المربعات الصغرى العادية (OLS).</li>
                    <li>اختبار متداخل: إذا كانت جميع $a_{ijkl} = 0$، فالنموذج خطي.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ العيوب</h4>
                <ul>
                    <li>من المحتمل أن يكون مفرط المعلمات (overparameterized).</li>
                    <li>المتغيرات المستقلة مرتبطة ارتباطًا عاليًا (مثلاً، $y_{t-1}^2$ و $y_{t-1}^4$).</li>
                    <li>استخدم AIC/SBC لتقليص النموذج.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("### محاكاة GAR")

            alpha1_gar = st.slider("المعامل الخطي (α₁)", 0.3, 0.9, 0.7, 0.05, key="gar_a1")
            alpha3_gar = st.slider("المعامل التكعيبي (α₃)", -0.2, 0.0, -0.06, 0.01, key="gar_a3")
            n_gar = st.slider("حجم العينة", 100, 500, 200, 50, key="gar_n")

            y_gar, _ = simulate_gar(n_gar, alpha1_gar, alpha3_gar, seed=42)

            fig = go.Figure()
            fig.add_trace(go.Scatter(y=y_gar, mode='lines', name='عملية GAR',
                                     line=dict(color='#2ecc71', width=2)))
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            fig.update_layout(title=f"نموذج GAR: y_t = {alpha1_gar}y_{{t-1}} + {alpha3_gar}y_{{t-1}}³ + ε_t",
                              xaxis_title="الزمن", yaxis_title="y_t",
                              template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                f"**التفسير:** المعامل على $y_{{t-1}}$ هو فعليًا "
                f"$[{alpha1_gar:.2f} + {alpha3_gar:.2f} \\cdot y_{{{{t-1}}}}^2]$، والذي يتغير مع القيمة المربعة."
            )

    with tabs[2]:
        st.markdown("## نموذج ثنائي الخطية (Bilinear - BL)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### مواصفات النموذج")
            st.latex(
                r"y_t = \alpha_0 + \alpha_1 y_{t-1} + \beta_1 \varepsilon_{t-1} + c_1 \varepsilon_{t-1} y_{t-1} + \varepsilon_t")

            st.markdown("يمكن إعادة كتابته كـ:")
            st.latex(r"y_t = \alpha_0 + (\alpha_1 + c_1 \varepsilon_{t-1}) y_{t-1} + \varepsilon_t")

            st.markdown("""
            <div class="definition-box">
                <h4>📝 معلمات عشوائية</h4>
                <p>معامل الانحدار الذاتي هو $(\alpha_1 + c_1 \varepsilon_{t-1})$، 
                وهو <strong>متغير عشوائي</strong> بمتوسط $\alpha_1$.</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### ثنائي الخطية العام BL(p, q, r, s):")
            st.latex(
                r"y_t = \alpha_0 + \sum_{i=1}^{p} \alpha_i y_{t-i} + \varepsilon_t + \sum_{i=1}^{q} \beta_i \varepsilon_{t-i} + \sum_{i=1}^{r} \sum_{j=1}^{s} c_{ij} y_{t-i} \varepsilon_{t-j}")

        with col2:
            st.markdown("### محاكاة Bilinear")

            alpha1_bl = st.slider("معامل AR (α₁)", 0.3, 0.9, 0.7, 0.05, key="bl_a1")
            c1_bl = st.slider("معامل Bilinear (c₁)", -0.5, 0.0, -0.3, 0.05, key="bl_c1")
            n_bl = st.slider("حجم العينة", 100, 500, 200, 50, key="bl_n")

            y_bl, _ = simulate_bilinear(n_bl, alpha1_bl, c1_bl, seed=42)

            fig = go.Figure()
            fig.add_trace(go.Scatter(y=y_bl, mode='lines', name='عملية Bilinear',
                                     line=dict(color='#9b59b6', width=2)))
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            fig.update_layout(title=f"نموذج BL: y_t = {alpha1_bl}y_{{t-1}} + {c1_bl}y_{{t-1}}ε_{{t-1}} + ε_t",
                              xaxis_title="الزمن", yaxis_title="y_t",
                              template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ ملاحظة التقدير</h4>
                <p>لا يمكن استخدام OLS مباشرة لأن حدود $\varepsilon_{t-j}$ غير مرصودة. 
                استخدم <strong>طريقة الإمكان الأعظم (Maximum Likelihood Estimation)</strong> بدلاً من ذلك.</p>
            </div>
            """, unsafe_allow_html=True)

    with tabs[3]:
        st.markdown("## مقارنة النماذج: Rothman (1998)")

        st.markdown("""
        قارن روثمان (1998) النماذج اللاخطية لمعدل البطالة في الولايات المتحدة (1948Q1-1979Q4):
        """)

        comparison_data = {
            "النموذج": ["AR", "GAR", "BL", "TAR"],
            "المواصفات": [
                "u_t = 1.563u_{t-1} - 0.670u_{t-2} + ε_t",
                "u_t = 1.500u_{t-1} - 0.553u_{t-2} - 0.745u³_{t-2} + ε_t",
                "u_t = 1.910u_{t-1} - 0.690u_{t-2} - 0.585u_{t-1}ε_{t-3} + ε_t",
                "نموذج بنظامين مع عتبة"
            ],
            "نسبة التباين": ["1.000", "0.969", "0.962", "0.942"],
            "الميزة الرئيسية": [
                "نموذج خطي أساسي",
                "معامل AR(2) متغير عبر الزمن",
                "استمرارية تعتمد على الصدمة",
                "ديناميكيات تعتمد على النظام"
            ]
        }

        df = pd.DataFrame(comparison_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("""
        <div class="info-box">
            <h4>📊 نتيجة رئيسية</h4>
            <p>جميع النماذج اللاخطية تحسن من مواصفات AR الخطي. 
            يتمتع <strong>نموذج TAR</strong> بأقل نسبة تباين، مما يشير إلى أفضل ملاءمة، 
            ولكن التحسن متواضع.</p>
        </div>
        """, unsafe_allow_html=True)

# ============================================
# SECTION: Testing for Nonlinearity
# ============================================
elif selected_section == "🧪 اختبار اللاخطية":
    st.title("🧪 اختبار اللاخطية")

    st.markdown("""
    <div class="info-box">
        <h4>🎯 لماذا نختبر اللاخطية؟</h4>
        <p>يمكن للاختبار المسبق للاخطية أن يحميك من <strong>الإفراط في التوافق (overfitting)</strong> مع البيانات. 
        لا توجد مجموعة اختبارات يمكنها تحديد الشكل الدقيق للاخطية، لكنها يمكن أن تقترح ما إذا كانت 
        النمذجة اللاخطية مبررة.</p>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(["📊 اختبار McLeod-Li", "🔄 اختبار RESET", "🧮 اختبارات LM", "⚙️ اختبار تفاعلي"])

    with tabs[0]:
        st.markdown("## اختبار McLeod-Li")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### المفهوم")
            st.markdown("""
            قد تفشل دالة الارتباط الذاتي (ACF) للسلسلة في اكتشاف العلاقات اللاخطية. تأمل:
            """)
            st.latex(r"y_t = \varepsilon_{t-1}^2 + \varepsilon_t")

            st.markdown("""
            **حقيقة مفاجئة:** جميع الارتباطات الذاتية لـ $y_t$ تساوي صفرًا، ومع ذلك $y_t$ يعتمد على $y_{t-1}$!
            """)

            st.markdown("""
            <div class="definition-box">
                <h4>📝 فكرة رئيسية</h4>
                <p>غياب الارتباط ≠ الاستقلال. نحتاج إلى فحص ACF لـ 
                <strong>البواقي المربعة (squared residuals)</strong> لاكتشاف الأنماط اللاخطية.</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### إجراء الاختبار")
            st.markdown(r"""
            1. قدر أفضل نموذج خطي ملائم، واحصل على البواقي $\hat{e}_t$.
            2. احسب الارتباطات الذاتية لـ $\hat{e}_t^2$.
            3. استخدم إحصائية Ljung-Box Q:
            """)
            st.latex(r"Q = T(T+2) \sum_{i=1}^{n} \frac{\rho_i^2}{T-i}")
            st.markdown(r"حيث $\rho_i$ هو الارتباط الذاتي للبواقي المربعة عند الفجوة $i$.")

        with col2:
            st.markdown("### صيغة الانحدار البديلة")
            st.latex(r"\hat{e}_t^2 = \alpha_0 + \alpha_1 \hat{e}_{t-1}^2 + \cdots + \alpha_n \hat{e}_{t-n}^2 + v_t")

            st.markdown(r"إحصائية الاختبار: $TR^2 \sim \chi^2_n$ تحت $H_0$")

            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ ملاحظات هامة</h4>
                <ul>
                    <li>هذا هو اختبار LM الدقيق لأخطاء ARCH.</li>
                    <li>لديه قوة لاكتشاف أشكال مختلفة من اللاخطية.</li>
                    <li>لا يخبرك بالشكل المحدد للاخطية.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            # Example: Chaotic process
            st.markdown("### مثال: كشف الفوضى (Chaos)")
            st.markdown("تأمل العملية الفوضوية:")
            st.latex(r"y_t = 4y_{t-1}(1 - y_{t-1})")
            st.markdown("""
            - ACF لـ $y_t$: جميع الارتباطات صغيرة.
            - ACF لـ $y_t^2$: ارتباطات كبيرة!
            """)

    with tabs[1]:
        st.markdown("## اختبار RESET (Regression Error Specification Test)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### الإجراء")
            st.markdown(r"""
            **الخطوة 1:** تقدير أفضل نموذج خطي ملائم.
            - الحصول على البواقي $e_t$ والقيم المقدرة $\hat{y}_t$.

            **الخطوة 2:** تقدير انحدار مساعد:
            """)
            st.latex(
                r"e_t = z_t'\gamma + \alpha_2 \hat{y}_t^2 + \alpha_3 \hat{y}_t^3 + \cdots + \alpha_H \hat{y}_t^H + v_t")

            st.markdown(r"""
            حيث $z_t$ يحتوي على المتغيرات المستقلة الأصلية.

            **الخطوة 3:** اختبار $H_0: \alpha_2 = \alpha_3 = \cdots = \alpha_H = 0$.
            - استخدم اختبار F.
            - ارفض الخطية إذا تجاوزت F القيمة الحرجة.
            """)

        with col2:
            st.markdown("""
            <div class="success-box">
                <h4>✅ المزايا</h4>
                <ul>
                    <li>سهل التنفيذ.</li>
                    <li>لا يتطلب الكثير من المعلمات.</li>
                    <li>قوة معقولة لبعض اللاخطيات.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="danger-box">
                <h4>❌ القيود</h4>
                <ul>
                    <li>يستخدم قوى صحيحة للقيم المقدرة.</li>
                    <li>قوة قليلة لاكتشاف النماذج <strong>غير المتماثلة</strong>.</li>
                    <li>غير فعال لنوع لاخطية TAR.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    with tabs[2]:
        st.markdown("## اختبارات مضاعف لاغرانج (LM)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### إجراء LM العام")
            st.markdown(r"""
            **الخطوة 1:** تقدير الجزء الخطي، والحصول على البواقي $e_t$.

            **الخطوة 2:** الحصول على المشتقات الجزئية $\partial f / \partial \alpha$ 
            المحسوبة تحت $H_0$ (الخطية).

            **الخطوة 3:** انحدار $e_t$ على هذه المشتقات الجزئية.

            **الخطوة 4:** $TR^2 \sim \chi^2_k$ حيث $k$ = عدد المتغيرات المستقلة.
            """)

            st.markdown("### مثال: اختبار GAR")
            st.markdown(
                r"النموذج: $y_t = \alpha_0 + \alpha_1 y_{t-1} + \alpha_2 y_{t-2} + \alpha_3 y_{t-1} y_{t-2} + \varepsilon_t$")

            st.markdown("الانحدار المساعد:")
            st.latex(r"e_t = a_0 + a_1 y_{t-1} + a_2 y_{t-2} + a_3 y_{t-1} y_{t-2} + v_t")

        with col2:
            st.markdown("### مثال: اختبار Bilinear")
            st.markdown(
                r"النموذج: $y_t = \alpha_0 + \alpha_1 y_{t-1} + \alpha_2 y_{t-2} + \alpha_3 \varepsilon_{t-1} y_{t-2} + \varepsilon_t$")

            st.markdown("الانحدار المساعد:")
            st.latex(r"e_t = a_0 + a_1 y_{t-1} + a_2 y_{t-2} + a_3 \hat{\varepsilon}_{t-1} y_{t-2} + v_t")

            st.markdown("""
            <div class="info-box">
                <h4>📊 مقارنة اختبارات LM</h4>
                <p>بما أن $\varepsilon_{t-1}$ مرتبط ارتباطًا عاليًا بـ $y_{t-1}$، 
                فإن اختبارات GAR و BL غالبًا ما تعطي <strong>نتائج متشابهة</strong>.</p>
                <ul>
                    <li>كلاهما يقبل ← من المحتمل خطي.</li>
                    <li>كلاهما يرفض ← من المحتمل لاخطي.</li>
                    <li>قيم p مختلفة ← قارن لاختيار الشكل.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    with tabs[3]:
        st.markdown("## اختبار اللاخطية التفاعلي")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("### توليد البيانات")

            dgp_type = st.selectbox("عملية توليد البيانات",
                                    ["Linear AR(1)", "GAR", "Bilinear", "TAR", "LSTAR"])

            n_test = st.slider("حجم العينة", 100, 500, 200, 50)
            seed_test = st.number_input("بذرة عشوائية", 1, 1000, 42)

            if dgp_type == "Linear AR(1)":
                y_test = 0.7 * np.random.randn(n_test)
                for t in range(1, n_test):
                    y_test[t] = 0.7 * y_test[t - 1] + np.random.randn()
            elif dgp_type == "GAR":
                y_test, _ = simulate_gar(n_test, 0.7, -0.06, seed=seed_test)
            elif dgp_type == "Bilinear":
                y_test, _ = simulate_bilinear(n_test, 0.7, -0.3, seed=seed_test)
            elif dgp_type == "TAR":
                y_test, _ = simulate_tar(n_test, 0.3, 0.7, 0, seed=seed_test)
            else:  # LSTAR
                y_test, _ = simulate_lstar(n_test, 1, 0.9, -3, -1.7, 10, 0, seed=seed_test)

        with col2:
            # Plot the series
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=y_test, mode='lines', name='السلسلة',
                                     line=dict(color='#3498db', width=2)))
            fig.update_layout(title=f"تم توليد سلسلة {dgp_type}",
                              xaxis_title="الزمن", yaxis_title="y_t",
                              template="plotly_white", height=300)
            st.plotly_chart(fig, use_container_width=True)

        # Perform tests
        st.markdown("### نتائج الاختبار")

        # Fit linear model
        X = np.column_stack([np.ones(len(y_test) - 1), y_test[:-1]])
        y = y_test[1:]
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        fitted = X @ beta
        residuals = y - fitted

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### اختبار McLeod-Li")
            Q, p_val, autocorrs = mcleod_li_test(residuals, lags=12)

            st.metric("إحصائية Q", f"{Q:.2f}")
            st.metric("قيمة p", f"{p_val:.4f}")

            if p_val < 0.05:
                st.markdown('<div class="danger-box">❌ رفض الخطية (α=0.05)</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="success-box">✅ لا يمكن رفض الخطية</div>',
                            unsafe_allow_html=True)

        with col2:
            st.markdown("#### اختبار RESET")
            f_stat, p_val_reset, r2 = reset_test(y, fitted)

            st.metric("إحصائية F", f"{f_stat:.2f}" if not np.isnan(f_stat) else "N/A")
            st.metric("قيمة p", f"{p_val_reset:.4f}" if not np.isnan(p_val_reset) else "N/A")

            if not np.isnan(p_val_reset) and p_val_reset < 0.05:
                st.markdown('<div class="danger-box">❌ رفض الخطية (α=0.05)</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="success-box">✅ لا يمكن رفض الخطية</div>',
                            unsafe_allow_html=True)

        with col3:
            st.markdown("#### ACF للبواقي المربعة")

            fig = go.Figure()
            fig.add_trace(go.Bar(x=list(range(1, 13)), y=autocorrs,
                                 marker_color='#3498db'))
            fig.add_hline(y=1.96 / np.sqrt(len(residuals)), line_dash="dash", line_color="red")
            fig.add_hline(y=-1.96 / np.sqrt(len(residuals)), line_dash="dash", line_color="red")
            fig.update_layout(title="ACF لـ ε²", xaxis_title="الفجوة (Lag)", yaxis_title="الارتباط",
                              template="plotly_white", height=250)
            st.plotly_chart(fig, use_container_width=True)

# ============================================
# SECTION: The Davies Problem
# ============================================
elif selected_section == "⚠️ مشكلة ديفيز (Davies)":
    st.title("⚠️ مشكلة ديفيز: المعلمات المزعجة غير المحددة")

    st.markdown("""
    <div class="danger-box">
        <h4>🚨 مشكلة حرجة في اختبار اللاخطية</h4>
        <p>تنشأ <strong>مشكلة ديفيز (Davies Problem)</strong> (أو "مشكلة المعلمة المزعجة غير المحددة") عندما 
        تكون معلمة أو أكثر من معلمات النموذج <strong>غير محددة (not identified) تحت الفرضية الصفرية</strong>. 
        هذا يجعل اختبارات t أو F أو χ² القياسية غير صالحة!</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## فهم المشكلة")

    tabs = st.tabs(["📖 الشرح", "🔢 أمثلة", "🛠️ الحلول", "📐 تفاصيل رياضية"])

    with tabs[0]:
        st.markdown("### ما هي المعلمة المزعجة غير المحددة؟")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(r"""
            تكون المعلمة **غير محددة** عندما لا يمكن تحديد قيمتها من البيانات، 
            عادةً لأنها لا تؤثر على دالة الإمكان (Likelihood function) تحت ظروف معينة.

            **تحدث مشكلة ديفيز عندما:**
            1. نريد اختبار فرضية صفرية $H_0$.
            2. تحت $H_0$، تكون بعض المعلمات $\theta$ غير محددة.
            3. تحت $H_1$، تكون $\theta$ محددة وذات صلة.

            هذا يخلق **توزيعًا غير قياسي** لإحصائيات الاختبار!
            """)

            st.markdown("""
            <div class="definition-box">
                <h4>📝 تعريف رسمي</h4>
                <p>تحت $H_0: \alpha = 0$، تكون دالة الإمكان <strong>ثابتة (invariant)</strong> 
                تجاه قيمة $\theta$. لذلك، يمكن لـ $\theta$ أن تأخذ أي قيمة، مما يجعلها غير محددة.</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("### الحدس البصري")

            # Create visualization of the problem
            theta_vals = np.linspace(0, 10, 100)

            # Under H0: likelihood is flat in theta
            likelihood_h0 = np.ones_like(theta_vals) * 0.5

            # Under H1: likelihood depends on theta
            likelihood_h1 = 0.3 + 0.4 * np.exp(-0.5 * (theta_vals - 5) ** 2)

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=theta_vals, y=likelihood_h0, mode='lines',
                                     name='تحت H₀ (θ غير محددة)',
                                     line=dict(color='#e74c3c', width=3)))
            fig.add_trace(go.Scatter(x=theta_vals, y=likelihood_h1, mode='lines',
                                     name='تحت H₁ (θ محددة)',
                                     line=dict(color='#3498db', width=3)))
            fig.update_layout(title="دالة الإمكان والتحديد",
                              xaxis_title="θ (معلمة مزعجة)",
                              yaxis_title="الإمكان (Likelihood)",
                              template="plotly_white", height=350)
            st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        st.markdown("### أمثلة على مشكلة ديفيز")

        examples = st.expander("📌 مثال 1: الانحدار اللاخطي", expanded=True)
        with examples:
            st.markdown(r"**النموذج:** $y_t = \alpha_0 + \alpha_1 x_t^{\alpha_2} + \varepsilon_t$")
            st.markdown(r"""
            **الاختبار:** $H_0: \alpha_2 = 0$

            **المشكلة:** تحت $H_0$، يصبح النموذج:
            """)
            st.latex(r"y_t = \alpha_0 + \alpha_1 \cdot 1 + \varepsilon_t = (\alpha_0 + \alpha_1) + \varepsilon_t")
            st.markdown(r"""
            القيم الفردية لـ $\alpha_0$ و $\alpha_1$ **غير محددة** - فقط مجموعهما يهم!

            بالمثل، اختبار $H_0: \alpha_1 = 0$ يجعل $\alpha_2$ غير محددة.
            """)

        examples2 = st.expander("📌 مثال 2: نموذج الكسر الداخلي (Endogenous Break)")
        with examples2:
            st.markdown(r"**النموذج:** $y_t = \alpha_0 + \alpha_1 y_{t-1} + \alpha_2 D_t + \varepsilon_t$")
            st.markdown(r"حيث $D_t = 1$ إذا $t \geq t^*$ و 0 خلاف ذلك.")
            st.markdown(r"""
            **الاختبار:** $H_0: \alpha_2 = 0$ (لا يوجد كسر هيكلي).

            **المشكلة:** تحت $H_0$، تاريخ الكسر $t^*$ يكون **غير محدد**!
            - إذا كانت $\alpha_2 = 0$، يختزل النموذج إلى AR(1) بسيط.
            - $t^*$ يمكن أن يأخذ أي قيمة لأن $D_t$ ليس له تأثير.
            """)

        examples3 = st.expander("📌 مثال 3: نموذج LSTAR (الأكثر أهمية!)")
        with examples3:
            st.markdown("**النموذج:**")
            st.latex(
                r"y_t = \alpha_0 + \alpha_1 y_{t-1} + [\beta_0 + \beta_1 y_{t-1}] \cdot \frac{1}{1 + \exp(-\gamma(y_{t-1} - c))} + \varepsilon_t")
            st.markdown(r"""
            **اختبار الخطية:** $H_0: \gamma = 0$ أو $H_0: \beta_1 = 0$.

            **المشكلة:** 
            - إذا $\gamma = 0$: يصبح النموذج $y_t = \gamma_0 + \gamma_1 y_{t-1} + \varepsilon_t$
              حيث $\gamma_0 = \alpha_0 + \beta_0/2$ و $\gamma_1 = \alpha_1 + \beta_1/2$.
            - القيم الفردية لـ $\alpha_0, \alpha_1, \beta_0, \beta_1, c$ **جميعها غير محددة**!

            - إذا $\beta_1 = 0$: كل من $\gamma$ و $c$ غير محددة لأن دالة الانتقال ليس لها تأثير.
            """)

    with tabs[2]:
        st.markdown("### حلول لمشكلة ديفيز")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 1. اختبارات القيمة العظمى (Sup Tests)")
            st.markdown(r"""
            **الفكرة:** إيجاد القيم الحرجة باستخدام قيمة $\theta$ التي تجعل من 
            **الأصعب** رفض $H_0$.
            """)

            st.latex(r"\text{Sup-LR} = \sup_{\theta \in \Theta} LR(\theta)")

            st.markdown(r"""
            <div class="info-box">
                <h4>إجراء مونت كارلو</h4>
                <ol>
                    <li>توليد بيانات تحت $H_0$.</li>
                    <li>تقدير أفضل نموذج لاخطي ملائم.</li>
                    <li>حساب إحصائية الاختبار للفرضية الصفرية.</li>
                    <li>تكرار ذلك عدة مرات للحصول على التوزيع.</li>
                    <li>استخدام النسب المئوية كقيم حرجة.</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ عيب</h4>
                <p>اختبارات Sup تكون <strong>محافظة (conservative)</strong> بقيم حرجة كبيرة، 
                مما ينتج عنه <strong>قوة منخفضة (low power)</strong>.</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("#### 2. تقريب متسلسلة تايلور")
            st.markdown(r"""
            **نهج Teräsvirta لنماذج STAR:**

            استبدال دالة الانتقال اللاخطية بتوسع متسلسلة تايلور حول $\gamma = 0$، 
            مما يزيل المعلمة غير المحددة.
            """)

            st.latex(r"\theta \approx \theta(0) + \theta'(0)h + \theta''(0)h^2/2 + \theta'''(0)h^3/6")

            st.markdown("""
            يحول هذا الاختبار إلى شكل LM قياسي بمعلمات محددة.
            """)

            st.markdown("#### 3. طريقة Hansen's Bootstrap")
            st.markdown(r"""
            **لنماذج TAR:**
            1. البحث عن أفضل عتبة $\tau$.
            2. حساب إحصائية F للخطية.
            3. استخدام Bootstrap للقيم الحرجة مع مراعاة البحث عن العتبة.

            توفر هذه الطريقة استدلالًا **صالحًا مقاربًا (asymptotically valid)** حتى مع 
            المعلمات المزعجة غير المحددة.
            """)

    with tabs[3]:
        st.markdown("### الإطار الرياضي")

        st.markdown("#### اختبار نسبة الإمكان (LR) مع معلمات غير محددة")

        st.markdown(r"اعتبر نموذجًا بمعلمتين مع لوغاريتم دالة الإمكان $\ell(\alpha_1, \alpha_2)$:")

        st.latex(r"\ell_a(\alpha_1, \alpha_2) = \max_{\alpha_1, \alpha_2} \ell(\alpha_1, \alpha_2)")

        st.markdown(r"تحت $H_0: \alpha_1 = \bar{\alpha}_1$:")
        st.latex(r"\ell_n(\bar{\alpha}_1, \alpha_2) = \max_{\alpha_2} \ell(\bar{\alpha}_1, \alpha_2)")

        st.markdown("إحصائية LR هي:")
        st.latex(r"r = 2[\ell_a(\alpha_1, \alpha_2) - \ell_n(\bar{\alpha}_1, \alpha_2)]")

        st.markdown(r"""
        <div class="danger-box">
            <h4>🚨 المشكلة</h4>
            <p>إذا كانت $\alpha_2$ غير محددة تحت $H_0$ (أي، $\partial \ell_n / \partial \alpha_2 = 0$ 
            لجميع $\alpha_2$)، فإن:</p>
        </div>
        """, unsafe_allow_html=True)

        st.latex(r"r = 2[\ell_a(\alpha_1, \alpha_2) - \ell_n(\bar{\alpha}_1)]")

        st.markdown(r"""
        حتى لو كانت $H_0$ صحيحة، لا يوجد سبب للاعتقاد بأن $\ell_a = \ell_n$ لأننا 
        نقارن نماذج بأعداد مختلفة من المعلمات الحرة!

        توزيع $r$ **غير معروف** ويعتمد على $\alpha_2$ غير المحددة.
        """)

        st.markdown("#### حد ديفيز (Davies Bound - 1987)")
        st.latex(
            r"P(\sup_\theta T(\theta) > c) \leq P(\chi^2_k > c) + V \cdot c^{(k-1)/2} \cdot e^{-c/2} / \Gamma(k/2) \cdot 2^{(k-1)/2}")

        st.markdown(r"""
        حيث $V$ يقيس "خشونة" $T(\theta)$ كدالة في $\theta$.
        يمكن استخدام هذا الحد لبناء اختبارات محافظة.
        """)

# ============================================
# SECTION: TAR Models
# ============================================
elif selected_section == "📈 نماذج العتبة (TAR)":
    st.title("📈 نماذج الانحدار الذاتي للعتبة (TAR)")

    st.markdown("""
    <div class="success-box">
        <h4>🎯 النموذج الأساسي</h4>
        <p>تسمح نماذج TAR لسلوك السلسلة الزمنية بأن <strong>يعتمد على حالة (نظام) 
        النظام</strong>. على عكس نماذج الانتقال السلس، فإن تبديل النظام يكون <strong>مفاجئًا (abrupt)</strong>.</p>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(["📖 النموذج الأساسي", "📊 التقدير", "🔍 البحث عن العتبة", "📈 أمثلة"])

    with tabs[0]:
        st.markdown("## نموذج TAR الأساسي")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### نظامان TAR(1)")
            st.latex(r"""y_t = \begin{cases} 
            a_1 y_{t-1} + \varepsilon_{1t} & \text{if } y_{t-1} > \tau \\
            a_2 y_{t-1} + \varepsilon_{2t} & \text{if } y_{t-1} \leq \tau
            \end{cases}""")

            st.markdown(r"""
            **المكونات الرئيسية:**
            - $\tau$: قيمة **العتبة (Threshold)** التي تفصل بين الأنظمة.
            - $a_1, a_2$: معاملات AR الخاصة بكل نظام.
            - $\varepsilon_{1t}, \varepsilon_{2t}$: حدود الخطأ الخاصة بكل نظام.
            """)

            st.markdown("### صيغة المؤشر المكافئة")
            st.latex(r"y_t = a_1 I_t y_{t-1} + a_2 (1-I_t) y_{t-1} + \varepsilon_t")
            st.markdown(r"حيث $I_t = 1$ إذا $y_{t-1} > \tau$ و $I_t = 0$ خلاف ذلك.")

        with col2:
            st.markdown("### نموذج TAR الأكثر عمومية")
            st.latex(r"""y_t = I_t \left[\alpha_{10} + \sum_{i=1}^{p} \alpha_{1i} y_{t-i}\right] 
            + (1-I_t) \left[\alpha_{20} + \sum_{i=1}^{r} \alpha_{2i} y_{t-i}\right] + \varepsilon_t""")

            st.markdown(r"""
            **الميزات:**
            - قواطع مختلفة ($\alpha_{10}$ مقابل $\alpha_{20}$).
            - درجات إبطاء مختلفة ($p$ مقابل $r$).
            - يمكن أن يكون لها تباينات خطأ مختلفة.

            **شرط الاستقرار:** $|a_1| < 1$ و $|a_2| < 1$.
            """)

        st.markdown("---")
        st.markdown("### محاكاة تفاعلية لـ TAR")

        col1, col2, col3 = st.columns(3)

        with col1:
            phi1_tar = st.slider("النظام العلوي φ₁", 0.1, 0.95, 0.3, 0.05, key="tar_phi1")
        with col2:
            phi2_tar = st.slider("النظام السفلي φ₂", 0.1, 0.95, 0.7, 0.05, key="tar_phi2")
        with col3:
            tau_tar = st.slider("العتبة τ", -1.0, 1.0, 0.0, 0.1, key="tar_tau")

        col1, col2 = st.columns([2, 1])

        with col1:
            y_tar, _ = simulate_tar(300, phi1_tar, phi2_tar, tau_tar, seed=42)

            fig = make_subplots(rows=1, cols=2, subplot_titles=("سلسلة TAR الزمنية", "توزيع الأنظمة"))

            # Color by regime
            colors = ['#3498db' if y_tar[t - 1] > tau_tar else '#e74c3c'
                      for t in range(1, len(y_tar))]

            fig.add_trace(go.Scatter(y=y_tar, mode='lines', name='سلسلة TAR',
                                     line=dict(color='#2c3e50', width=1)), row=1, col=1)
            fig.add_hline(y=tau_tar, line_dash="dash", line_color="green", row=1, col=1,
                          annotation_text="τ")

            # Regime distribution
            regime1 = y_tar[:-1][y_tar[:-1] > tau_tar]
            regime2 = y_tar[:-1][y_tar[:-1] <= tau_tar]

            fig.add_trace(go.Histogram(x=regime1, name='نظام علوي',
                                       marker_color='#3498db', opacity=0.7), row=1, col=2)
            fig.add_trace(go.Histogram(x=regime2, name='نظام سفلي',
                                       marker_color='#e74c3c', opacity=0.7), row=1, col=2)

            fig.update_layout(template="plotly_white", height=400, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            n_upper = len(y_tar[y_tar > tau_tar])
            n_lower = len(y_tar) - n_upper

            st.markdown("### إحصائيات النظام")
            st.metric("النظام العلوي (y > τ)", f"{n_upper} مشاهدة ({100 * n_upper / len(y_tar):.1f}%)")
            st.metric("النظام السفلي (y ≤ τ)", f"{n_lower} مشاهدة ({100 * n_lower / len(y_tar):.1f}%)")
            st.metric("نسبة الاستمرارية", f"{phi2_tar / phi1_tar:.2f}")

    with tabs[1]:
        st.markdown("## تقدير نماذج TAR")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### عندما تكون العتبة τ معروفة")
            st.markdown("""
            **الخطوة 1:** إنشاء متغير المؤشر.
            """)
            st.latex(r"I_t = \begin{cases} 1 & \text{if } y_{t-1} > \tau \\ 0 & \text{otherwise} \end{cases}")

            st.markdown("""
            **الخطوة 2:** إنشاء متغيرات خاصة بالنظام.
            """)
            st.latex(r"y_{t-1}^+ = I_t \cdot y_{t-1}")
            st.latex(r"y_{t-1}^- = (1-I_t) \cdot y_{t-1}")

            st.markdown("""
            **الخطوة 3:** التقدير بواسطة OLS.
            """)
            st.latex(r"y_t = a_1 y_{t-1}^+ + a_2 y_{t-1}^- + \varepsilon_t")

        with col2:
            st.markdown("### مثال على بناء البيانات")

            example_data = {
                "t": [1, 2, 3, 4, 5, 6, 7],
                "y_t": [0.5, 0.3, -0.2, 0.0, -0.5, 0.4, 0.6],
                "y(t-1)": ["-", "0.5", "0.3", "-0.2", "0.0", "-0.5", "0.4"],
                "I_t (τ=0)": ["-", "1", "1", "0", "0", "0", "1"],
                "I_t·y(t-1)": ["-", "0.5", "0.3", "0.0", "0.0", "0.0", "0.4"],
                "(1-I_t)·y(t-1)": ["-", "0.0", "0.0", "-0.2", "0.0", "-0.5", "0.0"]
            }

            st.dataframe(pd.DataFrame(example_data), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("### التقدير الخاص بالنظام")

        st.markdown("""
        إذا اختلفت تباينات الخطأ عبر الأنظمة، قم بتقدير كل نظام بشكل منفصل:
        """)

        col1, col2 = st.columns(2)

        with col1:
            st.latex(r"\text{Regime 1 (}y_{t-1} > \tau\text{):}")
            st.latex(r"y_t = \alpha_{10} + \alpha_{11} y_{t-1} + \cdots + \varepsilon_{1t}")

        with col2:
            st.latex(r"\text{Regime 2 (}y_{t-1} \leq \tau\text{):}")
            st.latex(r"y_t = \alpha_{20} + \alpha_{21} y_{t-1} + \cdots + \varepsilon_{2t}")

    with tabs[2]:
        st.markdown("## إيجاد العتبة: طريقة تشان (Chan's Method)")

        st.markdown("""
        <div class="info-box">
            <h4>🔍 البحث الشبكي لـ τ</h4>
            <p>عندما تكون العتبة <strong>غير معروفة</strong>، أظهر تشان (1993) كيفية الحصول على تقدير 
            <strong>فائق الاتساق (super-consistent)</strong> لـ τ باستخدام البحث الشبكي.</p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### الإجراء")
            st.markdown("""
            **الخطوة 1:** فرز متغير العتبة من الأقل إلى الأعلى.

            **الخطوة 2:** استبعاد أعلى وأدنى 15% (التقليم - trimming).
            - يضمن وجود عدد كافٍ من المشاهدات في كل نظام.
            - يمنع العتبات المتطرفة.

            **الخطوة 3:** لكل عتبة محتملة في الـ 70% الوسطى:
            - تقدير نموذج TAR.
            - حساب مجموع مربعات البواقي (SSR).

            **الخطوة 4:** اختيار τ التي تقلل SSR.
            """)

            st.markdown("""
            <div class="success-box">
                <h4>✅ الخصائص</h4>
                <ul>
                    <li>فائق الاتساق: يتقارب بمعدل T.</li>
                    <li>قوي تجاه خطأ التوصيف.</li>
                    <li>يعمل مع عتبات متعددة.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("### بحث تفاعلي عن العتبة")

            # Generate TAR data
            true_tau = 0.0
            y_search, _ = simulate_tar(200, 0.3, 0.7, true_tau, seed=42)

            # Perform threshold search
            est_tau, ssr_vals = estimate_tar_threshold(y_search, delay=1, trim=0.15)

            if ssr_vals:
                taus = [x[0] for x in ssr_vals]
                ssrs = [x[1] for x in ssr_vals]

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=taus, y=ssrs, mode='lines+markers',
                                         marker=dict(size=4), line=dict(color='#3498db')))
                fig.add_vline(x=true_tau, line_dash="dash", line_color="green",
                              annotation_text="τ الحقيقية")
                if est_tau is not None:
                    fig.add_vline(x=est_tau, line_dash="dash", line_color="red",
                                  annotation_text="τ المقدرة")

                fig.update_layout(title="SSR مقابل العتبات المحتملة",
                                  xaxis_title="العتبة (τ)", yaxis_title="مجموع مربعات البواقي (SSR)",
                                  template="plotly_white", height=350)
                st.plotly_chart(fig, use_container_width=True)

                st.markdown(f"**العتبة الحقيقية:** {true_tau}")
                st.markdown(f"**العتبة المقدرة:** {est_tau:.3f}" if est_tau else "تعذر التقدير")

    with tabs[3]:
        st.markdown("## أمثلة من العالم الحقيقي")

        examples_tab = st.tabs(["📊 معدل البطالة", "💰 أسعار الفائدة", "🐷 مخزون رأس المال"])

        with examples_tab[0]:
            st.markdown("### معدل البطالة في الولايات المتحدة (Rothman 1998)")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown(r"**نظام البطالة المرتفعة** ($u_{t-1} \geq 0.062$):")
                st.latex(r"u_t = 0.053 + 1.349 u_{t-1} - 0.665 u_{t-2} + \varepsilon_{1t}")

                st.markdown(r"**نظام البطالة المنخفضة** ($u_{t-1} < 0.062$):")
                st.latex(r"u_t = 1.646 u_{t-1} - 0.733 u_{t-2} + \varepsilon_{2t}")

            with col2:
                st.markdown("""
                <div class="info-box">
                    <h4>📊 نتيجة رئيسية</h4>
                    <p>البطالة <strong>أكثر استمرارية</strong> في نظام البطالة المرتفعة. 
                    الصدمات التي تزيد البطالة لا تتلاشى بسرعة.</p>
                </div>
                """, unsafe_allow_html=True)

        with examples_tab[1]:
            st.markdown("### قاعدة تايلور للسياسة النقدية")

            st.latex(r"i_t = \alpha_0 + \alpha \pi_t + \beta y_t + \gamma_1 i_{t-1} + \varepsilon_t")

            st.markdown("**انحدار العتبة مع التضخم:**")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown(r"**تضخم مرتفع** ($\pi_{t-2} \geq 3.527$):")
                st.latex(r"i_t = 1.383 + 1.055\pi_t + 0.472 y_t + 0.374 i_{t-1}")

            with col2:
                st.markdown(r"**تضخم منخفض** ($\pi_{t-2} < 3.527$):")
                st.latex(r"i_t = -0.440 + 0.227\pi_t + 0.305 y_t + 0.967 i_{t-1}")

            st.markdown("""
            <div class="success-box">
                <h4>✅ التفسير</h4>
                <p>الاحتياطي الفيدرالي <strong>أكثر نشاطًا في السياسة</strong> في نظام التضخم المرتفع:</p>
                <ul>
                    <li>معاملات أكبر على التضخم وفجوة الناتج.</li>
                    <li>تنعيم أقل لأسعار الفائدة (معامل أصغر على المعدل المبطأ).</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with examples_tab[2]:
            st.markdown("### مخزون رأس المال في قطاع الخنازير (Boetel et al. 2007)")

            st.markdown("**نموذج بثلاثة أنظمة:**")
            st.latex(r"K_t - K_{t-1} = 4569 + 6360 I_{1t} + 6352 I_{2t} + 452 p_{H,t-1} - 2684 p_{F,t-1} + \cdots")

            st.markdown(r"""
            حيث:
            - $I_{1t} = 1$ إذا $p_{H,t-1} > \tau_{high} = 1.1185$
            - $I_{2t} = -1$ إذا $p_{H,t-1} < \tau_{low} = 1.1105$

            **ثلاثة أنظمة:**
            1. **نظام مرتفع**: القاطع = 10,929
            2. **نظام بطيء**: القاطع = 4,569
            3. **نظام منخفض**: القاطع = 8
            """)

# ============================================
# SECTION: Extensions of TAR
# ============================================
elif selected_section == "🔄 امتدادات نماذج TAR":
    st.title("🔄 امتدادات نموذج TAR")

    st.markdown("""
    <div class="info-box">
        <h4>🎯 ما بعد TAR الأساسي</h4>
        <p>تم تمديد نموذج TAR الأساسي في العديد من الاتجاهات لالتقاط أنواع مختلفة من الديناميكيات اللاخطية.</p>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(["📊 SETAR", "🔄 M-TAR", "📈 أنظمة متعددة", "🧪 اختبار TAR"])

    with tabs[0]:
        st.markdown("## TAR ذاتي الإثارة (SETAR)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### التعريف")
            st.latex(r"""y_t = \begin{cases}
            \phi_{1,0} + \phi_{1,1}y_{t-1} + \cdots + \phi_{1,p_1}y_{t-p_1} + \sigma_1 \varepsilon_t & \text{if } y_{t-d} \leq r_1 \\
            \phi_{2,0} + \phi_{2,1}y_{t-1} + \cdots + \phi_{2,p_2}y_{t-p_2} + \sigma_2 \varepsilon_t & \text{if } r_1 < y_{t-d} \leq r_2 \\
            \vdots & \\
            \phi_{k+1,0} + \cdots + \sigma_{k+1} \varepsilon_t & \text{if } y_{t-d} > r_k
            \end{cases}""")

            st.markdown(r"""
            **الميزات الرئيسية:**
            - **ذاتي الإثارة (Self-exciting)**: متغير العتبة هو قيمة مبطأة لـ $y_t$.
            - **معامل التأخير** $d$: يحدد أي فجوة زمنية تسبب التبديل.
            - يمكن أن يكون لها اختلاف في:
              - درجات الإبطاء ($p_1, p_2, \ldots$).
              - القواطع.
              - تباينات الخطأ.
            """)

        with col2:
            st.markdown("### اختيار معامل التأخير")
            st.markdown(r"""
            **الطرق:**
            1. **البحث الشبكي**: جرب $d = 1, 2, 3, \ldots, p$.
            2. اختر $d$ بأقل SSR.
            3. أو استخدم AIC/SBC إذا كانت أطوال الفجوات تعتمد على $d$.

            **الممارسة القياسية:**
            - ابدأ بـ $d = 1$ (الأكثر شيوعًا).
            - اختبر البدائل إذا وجدت أسباب نظرية.
            """)

            st.markdown("### محاكاة SETAR")

            d_param = st.slider("معامل التأخير (d)", 1, 3, 1)

            y_setar, _ = simulate_setar(300, 1.0, 0.3, -0.5, 0.7, 0.0, seed=42)

            fig = go.Figure()
            fig.add_trace(go.Scatter(y=y_setar, mode='lines', line=dict(color='#3498db', width=1.5)))
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            fig.update_layout(title="عملية SETAR", xaxis_title="الزمن", yaxis_title="y_t",
                              template="plotly_white", height=300)
            st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        st.markdown("## Momentum-TAR (M-TAR)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### التعريف")
            st.markdown(r"""
            بدلاً من استخدام المستوى $y_{t-d}$ كمتغير للعتبة، يستخدم M-TAR **التغير** $\Delta y_{t-1}$:
            """)

            st.latex(r"""I_t = \begin{cases} 
            1 & \text{if } \Delta y_{t-1} > 0 \\
            0 & \text{if } \Delta y_{t-1} \leq 0
            \end{cases}""")

            st.markdown("""
            **التفسير:**
            - يسمح باستمرارية مختلفة عندما تكون السلسلة **متزايدة** مقابل **متناقصة**.
            - يلتقط تأثيرات **الزخم (Momentum)**.
            - مفيد لاختبار التعديل غير المتماثل.
            """)

            st.markdown("""
            <div class="definition-box">
                <h4>📝 متى نستخدم M-TAR</h4>
                <p>استخدم M-TAR عندما تعتقد أن التعديل يعتمد على <strong>اتجاه</strong> التغيير 
                بدلاً من <strong>مستوى</strong> السلسلة.</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("### محاكاة M-TAR")

            phi1_mtar = st.slider("نظام الصعود φ₁", 0.1, 0.9, 0.3, 0.05, key="mtar1")
            phi2_mtar = st.slider("نظام الهبوط φ₂", 0.1, 0.9, 0.7, 0.05, key="mtar2")

            y_mtar, _ = simulate_mtar(300, phi1_mtar, phi2_mtar, seed=42)

            fig = go.Figure()

            # Color by regime (rising vs falling)
            colors = []
            for t in range(2, len(y_mtar)):
                if y_mtar[t - 1] - y_mtar[t - 2] > 0:
                    colors.append('#3498db')  # Rising
                else:
                    colors.append('#e74c3c')  # Falling

            fig.add_trace(go.Scatter(y=y_mtar[2:], mode='markers+lines',
                                     marker=dict(color=colors, size=4),
                                     line=dict(color='gray', width=1)))
            fig.update_layout(title="M-TAR: الأزرق = صعود، الأحمر = هبوط",
                              xaxis_title="الزمن", yaxis_title="y_t",
                              template="plotly_white", height=350)
            st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:
        st.markdown("## نماذج الأنظمة المتعددة")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Band-TAR (تكاليف المعاملات)")
            st.markdown("""
            لأسعار الصرف أو فروق أسعار الفائدة مع **تكاليف المعاملات**:
            """)

            st.latex(r"""s_t = \begin{cases}
            \bar{s} + a_1(s_{t-1} - \bar{s}) + \varepsilon_t & \text{if } s_{t-1} > \bar{s} + c \\
            s_{t-1} + \varepsilon_t & \text{if } \bar{s} - c < s_{t-1} \leq \bar{s} + c \\
            \bar{s} + a_2(s_{t-1} - \bar{s}) + \varepsilon_t & \text{if } s_{t-1} \leq \bar{s} - c
            \end{cases}""")

            st.markdown("""
            **التفسير:**
            - داخل النطاق: سير عشوائي (لا توجد مراجحة مربحة).
            - خارج النطاق: عودة للمتوسط.
            - $c$ = تكلفة المعاملة.
            """)

        with col2:
            st.markdown("### اكتشاف عتبات متعددة")
            st.markdown("""
            **الطريقة الرسومية:**
            1. فرز العتبات المحتملة.
            2. رسم SSR مقابل قيمة العتبة.
            3. ابحث عن **قيعان متعددة**.

            كل قاع يشير إلى عتبة محتملة!
            """)

            # Simulated multiple threshold example
            fig = go.Figure()
            x_range = np.linspace(-2, 2, 100)
            ssr_multi = 2 - 0.3 * np.exp(-2 * (x_range + 1) ** 2) - 0.5 * np.exp(-3 * (x_range - 0.5) ** 2)

            fig.add_trace(go.Scatter(x=x_range, y=ssr_multi, mode='lines',
                                     line=dict(color='#3498db', width=3)))
            fig.add_vline(x=-1, line_dash="dash", line_color="red", annotation_text="τ₁")
            fig.add_vline(x=0.5, line_dash="dash", line_color="red", annotation_text="τ₂")
            fig.update_layout(title="SSR مع عتبتين",
                              xaxis_title="العتبة المحتملة", yaxis_title="SSR",
                              template="plotly_white", height=300)
            st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        st.markdown("## اختبار سلوك TAR")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### التحدي")
            st.markdown(r"""
            اختبارات F القياسية **غير صالحة** لنماذج TAR بسبب:
            1. يتم البحث عن العتبة $\tau$ عبر العديد من القيم.
            2. تحت $H_0$ (الخطية)، تكون $\tau$ غير محددة (مشكلة ديفيز!).

            **الحل:** Hansen's (1997) bootstrap.
            """)

            st.markdown("### إجراء Hansen's Bootstrap")
            st.markdown(r"""
            1. تقدير النموذج الخطي تحت $H_0$.
            2. تقدير أفضل نموذج TAR، وحساب إحصائية F.
            3. توليد عينات bootstrap تحت $H_0$.
            4. لكل عينة bootstrap:
               - ابحث عن أفضل عتبة.
               - احسب إحصائية F.
            5. قارن F العينة بتوزيع Bootstrap.
            """)

        with col2:
            st.markdown("### إحصائيات الاختبار")

            st.latex(r"F = \frac{(SSR_r - SSR_u)/n}{SSR_u/(T-2n)}")

            st.markdown("""
            حيث:
            - $SSR_r$ = مجموع مربعات البواقي من النموذج الخطي (المقيد).
            - $SSR_u$ = مجموع مربعات البواقي من نموذج TAR (غير المقيد).
            - $n$ = عدد المعلمات في النموذج الخطي.
            - قارن بـ **القيم الحرجة للـ bootstrap**، وليس جداول F!
            """)

            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ ملاحظة حرجة</h4>
                <p><strong>لا يمكنك</strong> استخدام قيم جداول F الحرجة القياسية! 
                البحث عن العتبة المثلى يضخم إحصائية الاختبار.</p>
            </div>
            """, unsafe_allow_html=True)

# ============================================
# SECTION: STAR Models
# ============================================
elif selected_section == "🌊 نماذج الانتقال السلس (STAR)":
    st.title("🌊 نماذج الانحدار الذاتي للانتقال السلس (STAR)")

    st.markdown("""
    <div class="info-box">
        <h4>🎯 الانتقال السلس مقابل المفاجئ</h4>
        <p>على عكس نماذج TAR ذات التبديلات المفاجئة في النظام، تسمح نماذج STAR بـ 
        <strong>انتقالات تدريجية</strong> بين الأنظمة.</p>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(["📖 نموذج LSTAR", "📈 نموذج ESTAR", "🔬 الاختبار المسبق", "💻 المحاكاة"])

    with tabs[0]:
        st.markdown("## LSTAR اللوجستي (Logistic STAR)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### مواصفات النموذج")
            st.latex(r"y_t = \alpha_0 + \alpha_1 y_{t-1} + \cdots + \alpha_p y_{t-p}")
            st.latex(r"+ \theta[\beta_0 + \beta_1 y_{t-1} + \cdots + \beta_p y_{t-p}] + \varepsilon_t")

            st.markdown("### دالة الانتقال اللوجستية")
            st.latex(r"\theta = \frac{1}{1 + \exp(-\gamma(y_{t-1} - c))}")

            st.markdown(r"""
            **المعلمات:**
            - $\gamma > 0$: معلمة **النعومة (Smoothness)** (سرعة الانتقال).
            - $c$: معلمة **المركزية (Centrality)** (موقع الانتقال).

            **سلوك النظام:**
            - عندما $y_{t-1} \to -\infty$: $\theta \to 0$ (نظام أدنى).
            - عندما $y_{t-1} \to +\infty$: $\theta \to 1$ (نظام أعلى).
            """)

        with col2:
            st.markdown("### تصور دالة الانتقال")

            gamma_vals = st.multiselect("اختر قيم γ", [0.5, 1, 2, 5, 10], default=[1, 5])
            c_val = st.slider("المركزية (c)", -2.0, 2.0, 0.0, 0.1)

            y_range = np.linspace(-5, 5, 200)

            fig = go.Figure()
            colors = px.colors.qualitative.Set1

            for i, gamma in enumerate(gamma_vals):
                theta = 1 / (1 + np.exp(-gamma * (y_range - c_val)))
                fig.add_trace(go.Scatter(x=y_range, y=theta, mode='lines',
                                         name=f'γ = {gamma}',
                                         line=dict(width=3, color=colors[i % len(colors)])))

            fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
            fig.add_vline(x=c_val, line_dash="dash", line_color="gray")
            fig.update_layout(title="دالة انتقال LSTAR",
                              xaxis_title="y_{t-1}", yaxis_title="θ",
                              template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(r"""
            <div class="definition-box">
                <h4>📝 فكرة رئيسية</h4>
                <p>عندما $\gamma \to \infty$، LSTAR → TAR (انتقال مفاجئ).<br>
                عندما $\gamma \to 0$، LSTAR → Linear AR.</p>
            </div>
            """, unsafe_allow_html=True)

    with tabs[1]:
        st.markdown("## ESTAR الأسي (Exponential STAR)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### دالة الانتقال")
            st.latex(r"\theta = 1 - \exp(-\gamma(y_{t-1} - c)^2), \quad \gamma > 0")

            st.markdown(r"""
            **الفرق الرئيسي عن LSTAR:**
            - يحتوي على **حد مربع**: $(y_{t-1} - c)^2$.
            - **متماثل** حول $y_{t-1} = c$.
            - $\theta \to 0$ عندما $y_{t-1} \to c$.
            - $\theta \to 1$ عندما $y_{t-1} \to \pm\infty$.
            """)

            st.markdown("""
            <div class="success-box">
                <h4>✅ متى نستخدم ESTAR</h4>
                <ul>
                    <li>تتغير الديناميكيات عند <strong>القيم المتطرفة</strong> (سواء إيجابية أو سلبية).</li>
                    <li>تكاليف المعاملات تخلق نطاقات متماثلة.</li>
                    <li>جاذبية من نوع الجاذبية الأرضية.</li>
                    <li>تعديل سعر الصرف الحقيقي (PPP).</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("### تصور انتقال ESTAR")

            gamma_estar = st.multiselect("اختر قيم γ (ESTAR)", [0.5, 1, 2, 5], default=[1, 2])
            c_estar = st.slider("المركزية (c)", -2.0, 2.0, 0.0, 0.1, key="c_estar")

            fig = go.Figure()

            for i, gamma in enumerate(gamma_estar):
                theta = 1 - np.exp(-gamma * (y_range - c_estar) ** 2)
                fig.add_trace(go.Scatter(x=y_range, y=theta, mode='lines',
                                         name=f'γ = {gamma}',
                                         line=dict(width=3, color=colors[i % len(colors)])))

            fig.add_vline(x=c_estar, line_dash="dash", line_color="gray")
            fig.update_layout(title="دالة انتقال ESTAR (شكل U)",
                              xaxis_title="y_{t-1}", yaxis_title="θ",
                              template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:
        st.markdown("## اختبار Teräsvirta المسبق لـ STAR")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### المشكلة")
            st.markdown(r"""
            لا يمكن اختبار $H_0: \gamma = 0$ مباشرة لأن:
            - إذا $\gamma = 0$، فإن $\beta_0, \beta_1, \ldots, c$ تكون **غير محددة**.
            - هذه هي **مشكلة ديفيز**!
            """)

            st.markdown("### حل Teräsvirta")
            st.markdown(r"""
            استبدل $\theta$ بـ **تقريب متسلسلة تايلور** حول $\gamma = 0$:
            """)

            st.latex(r"\theta \approx \frac{h}{4} - \frac{h^3}{48}")

            st.markdown(r"حيث $h = \gamma(y_{t-d} - c)$.")

            st.markdown("هذا يؤدي إلى الانحدار المساعد:")
            st.latex(r"e_t = a_0 + \sum_{i=1}^{p} a_i y_{t-i} + \sum_{i=1}^{p} a_{1i} y_{t-i} y_{t-d}")
            st.latex(r"+ \sum_{i=1}^{p} a_{2i} y_{t-i} y_{t-d}^2 + \sum_{i=1}^{p} a_{3i} y_{t-i} y_{t-d}^3 + v_t")

        with col2:
            st.markdown("### إجراء الاختبار")
            st.markdown(r"""
            **الخطوة 1:** تقدير AR(p) خطي، والحصول على البواقي $e_t$.

            **الخطوة 2:** تقدير الانحدار المساعد.

            **الخطوة 3:** اختبار $H_0$: جميع $a_{ij} = 0$ (اختبار F بـ $3p$ درجات حرية).
            - رفض ← وجود سلوك STAR.

            **الخطوة 4:** إذا كان غير خطي، اختبر LSTAR مقابل ESTAR:
            - اختبار $H_1: a_{31} = a_{32} = \cdots = a_{3p} = 0$.
            - **رفض** ← LSTAR.
            - **قبول** ← ESTAR.
            """)

            st.markdown("""
            <div class="info-box">
                <h4>📊 تحسين Lin-Teräsvirta</h4>
                <p>إذا كانت النتائج غامضة، احسب قيم p لـ:</p>
                <ul>
                    <li>$H_1$: الحدود التكعيبية = 0</li>
                    <li>$H_2$: الحدود التربيعية = 0 (معطى $H_1$)</li>
                    <li>$H_3$: الحدود الخطية والتكعيبية = 0</li>
                </ul>
                <p>أقل قيمة p في $H_2$ ← ESTAR؛ وإلا ← LSTAR.</p>
            </div>
            """, unsafe_allow_html=True)

    with tabs[3]:
        st.markdown("## محاكاة STAR التفاعلية")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("### معلمات النموذج")

            star_type = st.radio("نوع النموذج", ["LSTAR", "ESTAR"])

            alpha0 = st.number_input("α₀ (القاطع الأساسي)", -2.0, 2.0, 1.0, 0.1)
            alpha1 = st.slider("α₁ (AR الأساسي)", 0.1, 0.95, 0.9, 0.05)
            beta0 = st.number_input("β₀ (قاطع تحول النظام)", -5.0, 5.0, -3.0, 0.5)
            beta1 = st.slider("β₁ (AR تحول النظام)", -2.0, 0.0, -1.7, 0.1)
            gamma_sim = st.slider("γ (النعومة)", 0.1, 20.0, 10.0, 0.5)
            c_sim = st.slider("c (المركزية)", -2.0, 2.0, 0.0, 0.1)
            n_sim = st.slider("حجم العينة", 100, 500, 250, 50)

        with col2:
            if star_type == "LSTAR":
                y_star, _ = simulate_lstar(n_sim, alpha0, alpha1, beta0, beta1,
                                           gamma_sim, c_sim, seed=42)
            else:
                y_star, _ = simulate_estar(n_sim, alpha0, alpha1, beta0, beta1,
                                           gamma_sim, c_sim, seed=42)

            fig = make_subplots(rows=2, cols=1,
                                subplot_titles=(f"سلسلة {star_type} الزمنية", "مخطط الطور"))

            fig.add_trace(go.Scatter(y=y_star, mode='lines', name='y_t',
                                     line=dict(color='#3498db', width=1.5)), row=1, col=1)
            fig.add_hline(y=c_sim, line_dash="dash", line_color="red", row=1, col=1)

            # Phase diagram
            fig.add_trace(go.Scatter(x=y_star[:-1], y=y_star[1:], mode='markers',
                                     marker=dict(size=4, color='#3498db', opacity=0.5),
                                     name='(y_{t-1}, y_t)'), row=2, col=1)

            # Add 45-degree line
            y_min, y_max = min(y_star), max(y_star)
            fig.add_trace(go.Scatter(x=[y_min, y_max], y=[y_min, y_max], mode='lines',
                                     line=dict(dash='dash', color='gray'), name='خط 45°'),
                          row=2, col=1)

            fig.update_layout(height=600, template="plotly_white", showlegend=True)
            st.plotly_chart(fig, use_container_width=True)

            # Summary statistics
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("المتوسط", f"{np.mean(y_star):.3f}")
            with col_b:
                st.metric("الانحراف المعياري", f"{np.std(y_star):.3f}")
            with col_c:
                st.metric("معامل AR(1)", f"{np.corrcoef(y_star[:-1], y_star[1:])[0, 1]:.3f}")

# ============================================
# SECTION: Estimation Methods
# ============================================
elif selected_section == "📊 طرق التقدير":
    st.title("📊 طرق التقدير للنماذج اللاخطية")

    st.markdown("""
    <div class="info-box">
        <h4>🎯 التنفيذ العملي</h4>
        <p>يغطي هذا القسم الجوانب العملية لتقدير نماذج السلاسل الزمنية اللاخطية.</p>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(["📐 طرق OLS", "🔧 NLLS", "📈 MLE", "🎯 أفضل الممارسات"])

    with tabs[0]:
        st.markdown("## التقدير المعتمد على OLS")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### نماذج TAR (عتبة معروفة)")
            st.markdown("""
            **الخطوة 1:** إنشاء متغير المؤشر ومتغيرات التفاعل.
            """)

            st.code("""
# تطبيق Python
import numpy as np

def estimate_tar_ols(y, tau, p=1):
    n = len(y)

    # Create lagged values
    Y = y[p:]
    X_lags = np.column_stack([y[p-i-1:n-i-1] for i in range(p)])

    # Create indicator
    I = (X_lags[:, 0] > tau).astype(float)

    # Create regime-specific variables
    X_regime1 = I[:, np.newaxis] * X_lags
    X_regime2 = (1 - I[:, np.newaxis]) * X_lags

    # Add intercepts
    X = np.column_stack([I, X_regime1, 1-I, X_regime2])

    # OLS estimation
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]

    return beta
            """, language="python")

        with col2:
            st.markdown("### نماذج GAR")
            st.markdown("""
            تشكيل حدود كثيرة الحدود والتقدير باستخدام OLS:
            """)

            st.code("""
def estimate_gar(y, max_power=3):
    n = len(y)
    Y = y[1:]

    # Create polynomial terms
    X = [np.ones(n-1)]
    for p in range(1, max_power + 1):
        X.append(y[:-1]**p)

    X = np.column_stack(X)
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]

    return beta
            """, language="python")

            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ تحذير التعدد الخطي</h4>
                <p>حدود كثيرات الحدود (مثلاً، $y^2$ و $y^4$) مرتبطة ارتباطًا عاليًا. 
                استخدم AIC/SBC لاختيار النموذج بدلاً من اختبارات t الفردية.</p>
            </div>
            """, unsafe_allow_html=True)

    with tabs[1]:
        st.markdown("## المربعات الصغرى غير الخطية (NLLS)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### لنماذج STAR")
            st.markdown("""
            تتطلب نماذج STAR استخدام NLLS لأن المعلمات تظهر بشكل غير خطي:
            """)

            st.latex(r"\min_{\alpha, \beta, \gamma, c} \sum_{t=1}^{T} \varepsilon_t^2")

            st.code("""
from scipy.optimize import minimize

def lstar_residuals(params, y):
    alpha0, alpha1, beta0, beta1, gamma, c = params
    n = len(y)
    resid = np.zeros(n-1)

    for t in range(1, n):
        theta = 1 / (1 + np.exp(-gamma * (y[t-1] - c)))
        y_hat = alpha0 + alpha1*y[t-1] + theta*(beta0 + beta1*y[t-1])
        resid[t-1] = y[t] - y_hat

    return np.sum(resid**2)

# Initial values are CRUCIAL!
init_params = [0, 0.5, 0, -0.5, 1, 0]
result = minimize(lstar_residuals, init_params, args=(y,))
            """, language="python")

        with col2:
            st.markdown("### نصائح لتقارب NLLS")

            st.markdown(r"""
            <div class="success-box">
                <h4>✅ قيم أولية جيدة</h4>
                <ul>
                    <li>ابدأ بتقديرات النموذج الخطي لـ $\alpha_0, \alpha_1$.</li>
                    <li>استخدم قيمًا صغيرة لـ $\gamma$ (مثلاً، 1-5).</li>
                    <li>اضبط $c$ بالقرب من متوسط $y$.</li>
                    <li>استخدم البحث الشبكي لـ $\gamma$ إذا استمرت المشاكل.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(r"""
            <div class="warning-box">
                <h4>⚠️ مشكلات شائعة</h4>
                <ul>
                    <li>الحدود الدنيا المحلية المتعددة (Local minima).</li>
                    <li>قيمة $\gamma$ كبيرة جدًا ← مشاكل رقمية.</li>
                    <li>سطح إمكان مسطح.</li>
                    <li>قد تكون إحصائيات T غير موثوقة.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### حيلة Teräsvirta لإعادة القياس")
            st.markdown("""
            المعايرة للمساعدة في التقارب:
            """)
            st.latex(r"\theta = \frac{1}{1 + \exp(-\gamma(y_{t-1} - c)/\sigma_y)}")

    with tabs[2]:
        st.markdown("## تقدير الإمكان الأعظم (MLE)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### لوغاريتم الإمكان لـ TAR")
            st.markdown("""
            بافتراض أخطاء طبيعية بتباينات خاصة بالنظام:
            """)

            st.latex(
                r"\ell = -\frac{T}{2}\ln(2\pi) - \frac{1}{2}\sum_{t=1}^{T} \ln(\sigma_{I_t}^2) - \frac{1}{2}\sum_{t=1}^{T} \frac{\varepsilon_t^2}{\sigma_{I_t}^2}")

            st.markdown("### لنماذج Bilinear")
            st.markdown(r"""
            MLE مطلوب لأن حدود $\varepsilon_{t-j}$ غير مرصودة:
            """)

            st.latex(r"y_t = \alpha_0 + \alpha_1 y_{t-1} + c_1 y_{t-1} \varepsilon_{t-1} + \varepsilon_t")

            st.markdown(r"""
            استخدم إجراءً تكراريًا:
            1. احصل على تقديرات أولية بافتراض $\varepsilon_{t-1} = 0$.
            2. احسب $\hat{\varepsilon}_{t-1}$ من النموذج المقدر.
            3. أعد التقدير باستخدام $\hat{\varepsilon}_{t-1}$ المحدثة.
            4. كرر حتى التقارب.
            """)

        with col2:
            st.markdown("### اختيار النموذج")

            st.markdown("**معيار أكايكي للمعلومات (AIC):**")
            st.latex(r"AIC = -2\ell + 2k")

            st.markdown("**معيار شوارتز بايز (SBC/BIC):**")
            st.latex(r"SBC = -2\ell + k \ln(T)")

            st.markdown("""
            <div class="info-box">
                <h4>📊 أيهما تستخدم؟</h4>
                <ul>
                    <li><strong>AIC</strong>: أفضل للتنبؤ.</li>
                    <li><strong>SBC</strong>: أكثر بخلًا (parsimonious)، موصى به للنماذج اللاخطية.</li>
                    <li>SBC يعاقب التعقيد بشكل أكبر.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="danger-box">
                <h4>❌ لا تنسَ</h4>
                <p>عند مقارنة AIC/SBC لنماذج TAR، يجب عليك حساب 
                <strong>العتبة المقدرة</strong> كمعلمة إضافية!</p>
            </div>
            """, unsafe_allow_html=True)

    with tabs[3]:
        st.markdown("## أفضل الممارسات للنمذجة اللاخطية")

        st.markdown("""
        <div class="success-box">
            <h4>✅ سير العمل الموصى به</h4>
        </div>
        """, unsafe_allow_html=True)

        workflow = {
            "الخطوة": [1, 2, 3, 4, 5, 6],
            "الإجراء": [
                "ارسم بياناتك",
                "قدر أفضل نموذج خطي",
                "اختبر اللاخطية",
                "اختر الشكل اللاخطي",
                "التقدير والتحقق",
                "تحقق من استجابات النبض"
            ],
            "التفاصيل": [
                "الفحص البصري للكسور، والقيم المتطرفة، وعدم التماثل",
                "استخدم Box-Jenkins؛ تأكد من جودة البواقي",
                "اختبارات McLeod-Li, RESET, LM",
                "استخدم النظرية؛ قارن المواصفات",
                "جميع المعلمات معنوية؛ SBC للاختيار",
                "دوال الاستجابة المعممة للنماذج اللاخطية"
            ],
            "المزالق التي يجب تجنبها": [
                "تجاهل الكسور الهيكلية الواضحة",
                "نموذج خطي مفرط المعلمات",
                "الاعتماد على اختبار واحد",
                "شكل لاخطي خاطئ أسوأ من الخطي",
                "اختبارات t القياسية قد تكون غير صالحة",
                "استجابات النبض تعتمد على الحالة في النماذج اللاخطية"
            ]
        }

        st.dataframe(pd.DataFrame(workflow), use_container_width=True, hide_index=True)

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ أخطاء شائعة</h4>
                <ul>
                    <li>استخدام جداول F القياسية لاختبارات TAR.</li>
                    <li>تجاهل مشكلة ديفيز.</li>
                    <li>عدم استخدام bootstrap للقيم الحرجة.</li>
                    <li>الإفراط في التوافق مع أنظمة كثيرة جدًا.</li>
                    <li>عدم التحقق من الأداء خارج العينة.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="info-box">
                <h4>📊 فحوصات تشخيصية</h4>
                <ul>
                    <li>الارتباط الذاتي للبواقي (جميع الفجوات).</li>
                    <li>طبيعية البواقي.</li>
                    <li>تشخيصات خاصة بالنظام.</li>
                    <li>استقرار المعلمات المتكرر.</li>
                    <li>تنبؤ خارج العينة.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

# ============================================
# SECTION: Interactive Simulator
# ============================================
elif selected_section == "💻 محاكي تفاعلي":
    st.title("💻 محاكي النماذج اللاخطية التفاعلي")

    st.markdown("""
    <div class="info-box">
        <h4>🎮 تعلم بالممارسة</h4>
        <p>جرب نماذج لاخطية مختلفة لتطوير حدسك حول سلوكها.</p>
    </div>
    """, unsafe_allow_html=True)

    # Model selection
    model_type = st.selectbox("اختر نوع النموذج",
                              ["TAR (Threshold AR)", "SETAR (Self-Exciting TAR)",
                               "M-TAR (Momentum TAR)", "LSTAR", "ESTAR",
                               "GAR (Generalized AR)", "Bilinear"])

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### معلمات النموذج")

        n_obs = st.slider("عدد المشاهدات", 100, 1000, 300, 50)
        seed = st.number_input("بذرة عشوائية", 1, 10000, 42)
        sigma = st.slider("انحراف معياري للخطأ", 0.5, 3.0, 1.0, 0.1)

        if model_type == "TAR (Threshold AR)":
            phi1 = st.slider("φ₁ (نظام علوي)", 0.0, 0.95, 0.3, 0.05)
            phi2 = st.slider("φ₂ (نظام سفلي)", 0.0, 0.95, 0.7, 0.05)
            tau = st.slider("العتبة τ", -2.0, 2.0, 0.0, 0.1)
            y_sim, eps_sim = simulate_tar(n_obs, phi1, phi2, tau, sigma, seed)
            model_eq = f"TAR: φ₁={phi1}, φ₂={phi2}, τ={tau}"

        elif model_type == "SETAR (Self-Exciting TAR)":
            int1 = st.slider("القاطع (علوي)", -2.0, 2.0, 1.0, 0.1)
            phi1 = st.slider("φ₁ (نظام علوي)", 0.0, 0.95, 0.3, 0.05)
            int2 = st.slider("القاطع (سفلي)", -2.0, 2.0, -0.5, 0.1)
            phi2 = st.slider("φ₂ (نظام سفلي)", 0.0, 0.95, 0.7, 0.05)
            tau = st.slider("العتبة τ", -2.0, 2.0, 0.0, 0.1)
            y_sim, eps_sim = simulate_setar(n_obs, int1, phi1, int2, phi2, tau, sigma, seed)
            model_eq = f"SETAR with intercepts"

        elif model_type == "M-TAR (Momentum TAR)":
            phi1 = st.slider("φ₁ (صعود)", 0.0, 0.95, 0.3, 0.05)
            phi2 = st.slider("φ₂ (هبوط)", 0.0, 0.95, 0.7, 0.05)
            y_sim, eps_sim = simulate_mtar(n_obs, phi1, phi2, sigma, seed)
            model_eq = f"M-TAR: φ₁={phi1}, φ₂={phi2}"

        elif model_type == "LSTAR":
            alpha0 = st.number_input("α₀", -3.0, 3.0, 1.0, 0.1)
            alpha1 = st.slider("α₁", 0.0, 0.99, 0.9, 0.01)
            beta0 = st.number_input("β₀", -5.0, 5.0, -3.0, 0.1)
            beta1 = st.slider("β₁", -2.0, 0.0, -1.7, 0.1)
            gamma = st.slider("γ (النعومة)", 0.1, 30.0, 10.0, 0.5)
            c = st.slider("c (المركزية)", -3.0, 3.0, 0.0, 0.1)
            y_sim, eps_sim = simulate_lstar(n_obs, alpha0, alpha1, beta0, beta1, gamma, c, sigma, seed)
            model_eq = f"LSTAR: γ={gamma}, c={c}"

        elif model_type == "ESTAR":
            alpha0 = st.number_input("α₀", -3.0, 3.0, 0.0, 0.1, key="estar_a0")
            alpha1 = st.slider("α₁", 0.0, 0.99, 0.8, 0.01, key="estar_a1")
            beta0 = st.number_input("β₀", -5.0, 5.0, 0.0, 0.1, key="estar_b0")
            beta1 = st.slider("β₁", -1.0, 0.0, -0.3, 0.05, key="estar_b1")
            gamma = st.slider("γ (النعومة)", 0.1, 5.0, 1.0, 0.1, key="estar_g")
            c = st.slider("c (المركزية)", -3.0, 3.0, 0.0, 0.1, key="estar_c")
            y_sim, eps_sim = simulate_estar(n_obs, alpha0, alpha1, beta0, beta1, gamma, c, sigma, seed)
            model_eq = f"ESTAR: γ={gamma}, c={c}"

        elif model_type == "GAR (Generalized AR)":
            alpha1 = st.slider("α₁ (خطي)", 0.0, 0.95, 0.7, 0.05, key="gar_a1_sim")
            alpha3 = st.slider("α₃ (تكعيبي)", -0.3, 0.0, -0.06, 0.01, key="gar_a3_sim")
            y_sim, eps_sim = simulate_gar(n_obs, alpha1, alpha3, sigma, seed)
            model_eq = f"GAR: α₁={alpha1}, α₃={alpha3}"

        else:  # Bilinear
            alpha1 = st.slider("α₁", 0.0, 0.95, 0.7, 0.05, key="bl_a1_sim")
            c1 = st.slider("c₁ (bilinear)", -0.6, 0.0, -0.3, 0.05, key="bl_c1_sim")
            y_sim, eps_sim = simulate_bilinear(n_obs, alpha1, c1, sigma, seed)
            model_eq = f"Bilinear: α₁={alpha1}, c₁={c1}"

    with col2:
        # Create comprehensive visualization
        fig = make_subplots(rows=2, cols=2,
                            subplot_titles=("السلسلة الزمنية", "الهستوجرام",
                                            "دالة الارتباط الذاتي (ACF)", "مخطط الطور"),
                            horizontal_spacing=0.1, vertical_spacing=0.15)

        # Time series
        fig.add_trace(go.Scatter(y=y_sim, mode='lines', name='y_t',
                                 line=dict(color='#3498db', width=1)), row=1, col=1)

        # Histogram
        fig.add_trace(go.Histogram(x=y_sim, nbinsx=40, name='التوزيع',
                                   marker_color='#3498db'), row=1, col=2)

        # ACF
        acf_vals = [np.corrcoef(y_sim[i:], y_sim[:-i])[0, 1] if i > 0 else 1.0
                    for i in range(20)]
        fig.add_trace(go.Bar(x=list(range(20)), y=acf_vals, name='ACF',
                             marker_color='#3498db'), row=2, col=1)
        fig.add_hline(y=1.96 / np.sqrt(len(y_sim)), line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=-1.96 / np.sqrt(len(y_sim)), line_dash="dash", line_color="red", row=2, col=1)

        # Phase diagram
        fig.add_trace(go.Scatter(x=y_sim[:-1], y=y_sim[1:], mode='markers',
                                 marker=dict(size=3, color='#3498db', opacity=0.5),
                                 name='الطور'), row=2, col=2)
        # 45-degree line
        y_min, y_max = min(y_sim), max(y_sim)
        fig.add_trace(go.Scatter(x=[y_min, y_max], y=[y_min, y_max],
                                 mode='lines', line=dict(dash='dash', color='gray'),
                                 name='45°'), row=2, col=2)

        fig.update_layout(height=600, showlegend=False, template="plotly_white",
                          title_text=model_eq)
        st.plotly_chart(fig, use_container_width=True)

    # Statistics summary
    st.markdown("### ملخص الإحصائيات")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("المتوسط", f"{np.mean(y_sim):.3f}")
    with col2:
        st.metric("الانحراف المعياري", f"{np.std(y_sim):.3f}")
    with col3:
        st.metric("الالتواء", f"{stats.skew(y_sim):.3f}")
    with col4:
        st.metric("التفرطح", f"{stats.kurtosis(y_sim):.3f}")
    with col5:
        st.metric("AR(1)", f"{np.corrcoef(y_sim[:-1], y_sim[1:])[0, 1]:.3f}")

    # Nonlinearity test
    st.markdown("### اختبار لاخطية سريع")

    X = np.column_stack([np.ones(len(y_sim) - 1), y_sim[:-1]])
    y = y_sim[1:]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fitted = X @ beta
    residuals = y - fitted

    Q, p_val, _ = mcleod_li_test(residuals, lags=12)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("McLeod-Li Q(12)", f"{Q:.2f}")
    with col2:
        if p_val < 0.05:
            st.metric("قيمة p", f"{p_val:.4f}", delta="لاخطي!", delta_color="normal")
        else:
            st.metric("قيمة p", f"{p_val:.4f}", delta="خطي", delta_color="off")

# ============================================
# SECTION: References & Resources
# ============================================
elif selected_section == "📚 المراجع والمصادر":
    st.title("📚 المراجع والمصادر")

    st.markdown("""
    <div class="info-box">
        <h4>📖 قراءة أساسية</h4>
        <p>يعتمد هذا الدليل على الفصل السابع من كتاب <strong>Applied Econometric Time Series</strong> 
        بواسطة Walter Enders، بالإضافة إلى الأوراق البحثية الأساسية في المجال.</p>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(["📕 مراجع رئيسية", "🔬 أوراق منهجية", "💻 برمجيات", "📝 مصطلحات"])

    with tabs[0]:
        st.markdown("## الكتب والمراجع الرئيسية")

        references = {
            "المرجع": [
                "Enders, W. (2015)",
                "Tong, H. (1990)",
                "Tong, H. & Lim, K.S. (1980)",
                "Hansen, B.E. (1997)",
                "Hansen, B.E. (2000)",
                "Teräsvirta, T. (1994)",
                "Davies, R.B. (1987)"
            ],
            "العنوان": [
                "Applied Econometric Time Series (4th ed.)",
                "Non-Linear Time Series: A Dynamical System Approach",
                "Threshold Autoregression, Limit Cycles and Cyclical Data",
                "Inference in TAR Models",
                "Sample Splitting and Threshold Estimation",
                "Specification, Estimation, and Evaluation of STAR Models",
                "Hypothesis Testing When a Nuisance Parameter is Present Only Under Alternative"
            ],
            "النشر": [
                "Wiley",
                "Oxford University Press",
                "JRSS-B, 42, 245-292",
                "Studies in Nonlinear Dynamics & Econometrics",
                "Econometrica, 68, 575-603",
                "JASA, 89, 208-218",
                "Biometrika, 74, 33-43"
            ]
        }

        st.dataframe(pd.DataFrame(references), use_container_width=True, hide_index=True)

    with tabs[1]:
        st.markdown("## أوراق منهجية هامة")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### نماذج TAR/SETAR")
            st.markdown("""
            - **Chan, K.S. (1993)**: "Consistency and Limiting Distribution of the Least Squares Estimator of a Threshold Autoregressive Model"
            - **Rothman, P. (1998)**: "Forecasting Asymmetric Unemployment Rates"
            - **Potter, S. (1995)**: "A Nonlinear Approach to US GNP"
            - **Balke, N.S. & Fomby, T.B. (1997)**: "Threshold Cointegration"
            """)

            st.markdown("### نماذج STAR")
            st.markdown("""
            - **Granger, C.W.J. & Teräsvirta, T. (1993)**: "Modelling Nonlinear Economic Relationships"
            - **Luukkonen, R. et al. (1988)**: "Testing Linearity Against STAR Models"
            - **Lin, C.F.J. & Teräsvirta, T. (1994)**: "Testing the Constancy of Regression Parameters Against Continuous Change"
            """)

        with col2:
            st.markdown("### الاختبار والاستدلال")
            st.markdown("""
            - **Andrews, D.W.K. (1993)**: "Tests for Parameter Instability and Structural Change"
            - **Andrews, D.W.K. & Ploberger, W. (1994)**: "Optimal Tests When a Nuisance Parameter is Present Only Under the Alternative"
            - **Bai, J. & Perron, P. (1998)**: "Estimating and Testing Linear Models with Multiple Structural Changes"
            """)

            st.markdown("### جذور الوحدة والتكامل المشترك")
            st.markdown("""
            - **Enders, W. & Granger, C.W.J. (1998)**: "Unit-Root Tests and Asymmetric Adjustment with an Example Using the Term Structure"
            - **Caner, M. & Hansen, B.E. (2001)**: "Threshold Autoregression with a Unit Root"
            """)

    with tabs[2]:
        st.markdown("## موارد البرمجيات")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### حزم Python")
            st.code("""
# statsmodels - Basic time series
import statsmodels.api as sm

# arch - GARCH and related models
from arch import arch_model

# Specialized packages
# pip install tsDyn  # TAR models
# pip install pyTARModel  # Threshold models
            """, language="python")

            st.markdown("### حزم R")
            st.code("""
# TAR/SETAR models
library(tsDyn)
setar(y, m=2, thDelay=1)

# STAR models
library(tsDyn)
lstar(y, m=2, d=1)

# Testing
library(tseries)
bds.test(residuals)
            """, language="r")

        with col2:
            st.markdown("### أوامر Stata")
            st.code("""
* Threshold regression
threshold depvar indepvars, th(varname)

* Bayesian TAR
bayesmh y L.y, likelihood(normal({var})) ///
    prior({y:L.y}, normal(0,1))
            """, language="stata")

            st.markdown("### MATLAB")
            st.code("""
% Econometrics Toolbox
tsVAR  % Threshold-switching models

% Custom estimation
function [params] = estimate_tar(y, tau)
    % Grid search implementation
end
            """, language="matlab")

    with tabs[3]:
        st.markdown("## مسرد المصطلحات")

        glossary = {
            "المصطلح (إنجليزي)": [
                "TAR", "SETAR", "M-TAR", "STAR", "LSTAR", "ESTAR",
                "Threshold", "Regime", "Delay Parameter",
                "Davies Problem", "Nuisance Parameter", "Super-consistency",
                "Trimming", "Phase Diagram", "Attractor"
            ],
            "المصطلح (عربي)": [
                "نموذج الانحدار الذاتي للعتبة",
                "العتبة الذاتية الإثارة",
                "عتبة الزخم",
                "الانتقال السلس",
                "النموذج اللوجستي",
                "النموذج الأسي",
                "قيمة العتبة",
                "النظام / الحالة",
                "معامل التأخير",
                "مشكلة ديفيز",
                "المعامل المزعج",
                "التقارب الفائق",
                "القص / التشذيب",
                "مخطط الطور",
                "الجاذب"
            ],
            "التعريف": [
                "تبديل النظام بناءً على متغير العتبة",
                "متغير العتبة هو الفجوة الزمنية لنفس المتغير",
                "النظام يعتمد على اتجاه التغيير",
                "انتقالات تدريجية بين الأنظمة",
                "دالة انتقال على شكل S",
                "دالة انتقال على شكل U",
                "القيمة التي تفصل بين الأنظمة (τ)",
                "حالة النظام مع ديناميكيات مميزة",
                "فجوة متغير العتبة (d)",
                "معلمة غير محددة تحت الفرضية الصفرية",
                "معلمة غير ذات صلة بالاختبار ولكن تؤثر على التوزيع",
                "معدل تقارب أسرع من √T",
                "استبعاد القيم المتطرفة من البحث عن العتبة",
                "رسم y_t مقابل y_{t-1}",
                "قيمة التوازن طويل الأجل"
            ]
        }

        st.dataframe(pd.DataFrame(glossary), use_container_width=True, hide_index=True)

# ============================================
# Footer
# ============================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 20px;">
    <p>📊 <strong>دليل نماذج TAR</strong> | اللاخطية في الاقتصاد القياسي</p>
    <p>تم إعداد هذا التطبيق بواسطة <strong>الدكتور مروان رودان</strong></p>
    <p>استنادًا إلى الفصل 7 من كتاب Enders (2015) Applied Econometric Time Series</p>
</div>
""", unsafe_allow_html=True)