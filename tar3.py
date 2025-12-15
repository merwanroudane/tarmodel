"""
Comprehensive Guide to Threshold Autoregressive (TAR) Models
and Nonlinearity Testing in Econometrics
Author: Research Guide for Econometricians
"""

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
# Page Configuration
# ============================================
st.set_page_config(
    page_title="TAR Models Guide | Nonlinearity in Econometrics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# Custom CSS for Beautiful Design
# ============================================
st.markdown("""
<style>
    /* Main background and font */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8ec 100%);
    }
    
    /* Headers */
    h1 {
        color: #1e3a5f !important;
        font-family: 'Georgia', serif !important;
        border-bottom: 3px solid #3498db;
        padding-bottom: 10px;
    }
    
    h2 {
        color: #2c5282 !important;
        font-family: 'Georgia', serif !important;
        border-left: 4px solid #3498db;
        padding-left: 15px;
        margin-top: 30px !important;
    }
    
    h3 {
        color: #2d3748 !important;
        font-family: 'Georgia', serif !important;
    }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, #e8f4fd 0%, #d1e9f6 100%);
        border-left: 5px solid #3498db;
        padding: 20px;
        border-radius: 0 10px 10px 0;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fef3cd 0%, #fce8b2 100%);
        border-left: 5px solid #f39c12;
        padding: 20px;
        border-radius: 0 10px 10px 0;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .success-box {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border-left: 5px solid #28a745;
        padding: 20px;
        border-radius: 0 10px 10px 0;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .danger-box {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-left: 5px solid #dc3545;
        padding: 20px;
        border-radius: 0 10px 10px 0;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .definition-box {
        background: linear-gradient(135deg, #e2d5f1 0%, #d4c4e9 100%);
        border-left: 5px solid #8e44ad;
        padding: 20px;
        border-radius: 0 10px 10px 0;
        margin: 15px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #1e3a5f 0%, #2c5282 100%);
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #e8f4fd !important;
        border-radius: 10px !important;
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
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #e8f4fd;
        border-radius: 10px 10px 0 0;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #3498db !important;
        color: white !important;
    }
    
    /* Arabic text support */
    .arabic-text {
        direction: rtl;
        text-align: right;
        font-family: 'Arial', sans-serif;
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
        if y[t-1] > threshold:
            y[t] = phi1 * y[t-1] + eps[t]
        else:
            y[t] = phi2 * y[t-1] + eps[t]
    return y, eps

def simulate_setar(n, intercept1, phi1, intercept2, phi2, threshold, sigma=1.0, seed=42):
    """Simulate a SETAR model with intercepts"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]
    
    for t in range(1, n):
        if y[t-1] > threshold:
            y[t] = intercept1 + phi1 * y[t-1] + eps[t]
        else:
            y[t] = intercept2 + phi2 * y[t-1] + eps[t]
    return y, eps

def simulate_mtar(n, phi1, phi2, sigma=1.0, seed=42):
    """Simulate M-TAR (Momentum TAR) model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]
    
    for t in range(1, n):
        delta_y = y[t-1] - y[t-2] if t > 1 else 0
        if delta_y > 0:
            y[t] = phi1 * y[t-1] + eps[t]
        else:
            y[t] = phi2 * y[t-1] + eps[t]
    return y, eps

def simulate_lstar(n, alpha0, alpha1, beta0, beta1, gamma, c, sigma=1.0, seed=42):
    """Simulate LSTAR model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]
    
    for t in range(1, n):
        theta = 1 / (1 + np.exp(-gamma * (y[t-1] - c)))
        y[t] = alpha0 + alpha1 * y[t-1] + theta * (beta0 + beta1 * y[t-1]) + eps[t]
    return y, eps

def simulate_estar(n, alpha0, alpha1, beta0, beta1, gamma, c, sigma=1.0, seed=42):
    """Simulate ESTAR model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]
    
    for t in range(1, n):
        theta = 1 - np.exp(-gamma * (y[t-1] - c)**2)
        y[t] = alpha0 + alpha1 * y[t-1] + theta * (beta0 + beta1 * y[t-1]) + eps[t]
    return y, eps

def simulate_gar(n, alpha1, alpha3, sigma=1.0, seed=42):
    """Simulate GAR (Generalized Autoregressive) model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]
    
    for t in range(1, n):
        y[t] = alpha1 * y[t-1] + alpha3 * y[t-1]**3 + eps[t]
    return y, eps

def simulate_bilinear(n, alpha1, c1, sigma=1.0, seed=42):
    """Simulate Bilinear model"""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, sigma, n)
    y[0] = eps[0]
    
    for t in range(1, n):
        y[t] = alpha1 * y[t-1] + c1 * y[t-1] * eps[t-1] + eps[t]
    return y, eps

def mcleod_li_test(residuals, lags=12):
    """McLeod-Li test for nonlinearity"""
    n = len(residuals)
    squared_resid = residuals**2
    
    # Calculate autocorrelations of squared residuals
    autocorrs = []
    for k in range(1, lags + 1):
        if k < n:
            corr = np.corrcoef(squared_resid[k:], squared_resid[:-k])[0, 1]
            autocorrs.append(corr if not np.isnan(corr) else 0)
        else:
            autocorrs.append(0)
    
    # Ljung-Box Q statistic
    Q = n * (n + 2) * sum([(r**2) / (n - i - 1) for i, r in enumerate(autocorrs)])
    p_value = 1 - stats.chi2.cdf(Q, lags)
    
    return Q, p_value, autocorrs

def reset_test(y, fitted, powers=[2, 3, 4]):
    """RESET test for nonlinearity"""
    n = len(y)
    residuals = y - fitted
    
    # Create matrix with powered fitted values
    X = np.column_stack([np.ones(n), fitted] + [fitted**p for p in powers])
    
    # Regress residuals on powered fitted values
    try:
        coeffs, residual_ss, rank, s = np.linalg.lstsq(X, residuals, rcond=None)
        y_mean = np.mean(residuals)
        ss_total = np.sum((residuals - y_mean)**2)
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
    
    # For TAR(1) with delay d: y_t = phi * y_{t-d} + e_t
    # Dependent variable: y[delay:]  (length: n - delay)
    # Regressor: y[:-delay]          (length: n - delay)
    y_dep = y[delay:]      # y_t
    y_lag = y[:-delay]     # y_{t-d}
    
    # Sort the threshold variable for grid search
    y_sorted = np.sort(y_lag)
    
    # Trim endpoints to ensure sufficient obs in each regime
    n_lag = len(y_lag)
    lower_idx = int(trim * n_lag)
    upper_idx = int((1 - trim) * n_lag)
    
    potential_thresholds = y_sorted[lower_idx:upper_idx]
    
    best_ssr = np.inf
    best_threshold = None
    ssr_values = []
    
    for tau in potential_thresholds:
        # Create indicator: I = 1 if y_{t-d} > tau
        I = (y_lag > tau)
        
        # Regime 1: y_{t-d} > tau (upper regime)
        y_regime1 = y_dep[I]
        x_regime1 = y_lag[I]
        
        # Regime 2: y_{t-d} <= tau (lower regime)
        y_regime2 = y_dep[~I]
        x_regime2 = y_lag[~I]
        
        ssr = 0
        # Need at least 3 obs per regime for OLS
        if len(y_regime1) > 2 and len(y_regime2) > 2:
            # OLS for regime 1
            X1 = np.column_stack([np.ones(len(x_regime1)), x_regime1])
            try:
                beta1 = np.linalg.lstsq(X1, y_regime1, rcond=None)[0]
                ssr += np.sum((y_regime1 - X1 @ beta1)**2)
            except:
                ssr += np.sum((y_regime1 - np.mean(y_regime1))**2)
            
            # OLS for regime 2
            X2 = np.column_stack([np.ones(len(x_regime2)), x_regime2])
            try:
                beta2 = np.linalg.lstsq(X2, y_regime2, rcond=None)[0]
                ssr += np.sum((y_regime2 - X2 @ beta2)**2)
            except:
                ssr += np.sum((y_regime2 - np.mean(y_regime2))**2)
            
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
    <h2 style="color: #3498db;">📊 TAR Models Guide</h2>
    <p style="color: #666;">Nonlinearity in Econometrics</p>
</div>
""", unsafe_allow_html=True)

sections = [
    "🏠 Introduction",
    "📖 Linear vs Nonlinear Models",
    "🔧 Simple Nonlinear Extensions",
    "🧪 Testing for Nonlinearity",
    "⚠️ The Davies Problem",
    "📈 TAR Models",
    "🔄 Extensions of TAR",
    "🌊 STAR Models",
    "📊 Estimation Methods",
    "💻 Interactive Simulator",
    "📚 References & Resources"
]

selected_section = st.sidebar.radio("Navigate to:", sections)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div class="info-box" style="font-size: 12px;">
    <strong>🎓 Educational Guide</strong><br>
    This application provides comprehensive coverage of nonlinear time series models for researchers and students.
</div>
""", unsafe_allow_html=True)

# ============================================
# SECTION: Introduction
# ============================================
if selected_section == "🏠 Introduction":
    st.title("📊 Comprehensive Guide to Threshold Autoregressive Models")
    st.markdown("### *A Complete Reference for Researchers and Students*")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="info-box">
            <h4>🎯 Welcome to the TAR Models Guide</h4>
            <p>This comprehensive guide covers <strong>Threshold Autoregressive (TAR) models</strong> and 
            related nonlinear time series techniques. Economic theory suggests that many important 
            time-series variables exhibit nonlinear behavior.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("## What You'll Learn")
        
        topics = {
            "📖 Linear vs Nonlinear": "Understanding why nonlinear models matter",
            "🔧 Simple Extensions": "GAR and Bilinear models as building blocks",
            "🧪 Testing": "McLeod-Li, RESET, and LM tests for nonlinearity",
            "⚠️ Davies Problem": "Unidentified nuisance parameters",
            "📈 TAR Models": "Core threshold autoregressive framework",
            "🔄 Extensions": "SETAR, M-TAR, and multiple regimes",
            "🌊 STAR Models": "Smooth transition alternatives",
            "📊 Estimation": "Practical implementation techniques"
        }
        
        for topic, desc in topics.items():
            st.markdown(f"**{topic}**: {desc}")
    
    with col2:
        st.markdown("""
        <div class="success-box">
            <h4>🔑 Key Features</h4>
            <ul>
                <li>Mathematical foundations</li>
                <li>Interactive simulations</li>
                <li>Visual explanations</li>
                <li>Practical examples</li>
                <li>Code implementations</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="definition-box">
            <h4>📝 Prerequisites</h4>
            <ul>
                <li>Basic statistics</li>
                <li>Linear regression</li>
                <li>ARMA models</li>
                <li>Basic calculus</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Overview diagram
    st.markdown("## 🗺️ Roadmap of Nonlinear Models")
    
    fig = go.Figure()
    
    # Create a hierarchical visualization
    fig.add_trace(go.Scatter(
        x=[2, 1, 3, 0.5, 1.5, 2.5, 3.5, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75],
        y=[4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
        mode='markers+text',
        marker=dict(size=[60, 50, 50, 40, 40, 40, 40, 30, 30, 30, 30, 30, 30, 30, 30],
                   color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22',
                         '#3498db', '#3498db', '#e74c3c', '#e74c3c', '#2ecc71', '#2ecc71', '#9b59b6', '#9b59b6']),
        text=['Nonlinear<br>Models', 'Threshold<br>Models', 'Smooth<br>Transition', 
              'GAR', 'Bilinear', 'STAR', 'Markov<br>Switching',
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
        title="Taxonomy of Nonlinear Time Series Models",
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
elif selected_section == "📖 Linear vs Nonlinear Models":
    st.title("📖 Linear vs Nonlinear Adjustment")
    
    st.markdown("""
    <div class="info-box">
        <h4>🎯 Why Study Nonlinear Models?</h4>
        <p>Economic theory suggests that many important time-series variables exhibit <strong>nonlinear behavior</strong>. 
        For example, wages display downward rigidity, and business cycle downturns are sharper than recoveries.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("## Understanding Linear Adjustment")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### The Linear AR(1) Model")
        st.latex(r"y_t = a_1 y_{t-1} + \varepsilon_t \quad \text{where } |a_1| < 1")
        
        st.markdown("""
        **Key Properties of Linear Models:**
        - **Proportional scaling**: If you multiply the initial value by λ, the entire sequence scales by λ
        - **Symmetric adjustment**: Adjustment above and below the mean is identical
        - **Constant persistence**: The autoregressive coefficient is fixed at $a_1$
        """)
        
        st.markdown("""
        <div class="definition-box">
            <h4>📝 Linearity Definition</h4>
            <p>A model is <strong>linear</strong> if multiplying the initial condition by a scalar λ 
            results in the sequence being multiplied by the same scalar λ.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Interactive demonstration
        st.markdown("### Interactive Linear AR(1)")
        a1 = st.slider("Autoregressive coefficient (a₁)", 0.1, 0.95, 0.7, 0.05)
        y0 = st.slider("Initial value (y₀)", 0.5, 3.0, 1.0, 0.1)
        
        # Generate sequence
        T = 20
        y_linear = np.zeros(T)
        y_linear[0] = y0
        for t in range(1, T):
            y_linear[t] = a1 * y_linear[t-1]
        
        # Also show scaled version
        y_scaled = 2 * y_linear
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=y_linear, mode='lines+markers', 
                                name=f'y₀ = {y0}', line=dict(color='#3498db', width=3)))
        fig.add_trace(go.Scatter(y=y_scaled, mode='lines+markers', 
                                name=f'y₀ = {2*y0} (2× scaled)', line=dict(color='#e74c3c', width=3)))
        fig.update_layout(title="Linear Decay: Proportional Scaling",
                         xaxis_title="Time (t)", yaxis_title="y_t",
                         template="plotly_white", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.markdown("## The Need for Nonlinear Models")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Real-World Examples of Nonlinearity
        
        1. **Unemployment Rate**: Increases sharply during recessions but decreases slowly during expansions
        
        2. **Interest Rate Spreads**: May behave differently when above vs. below the long-run equilibrium
        
        3. **Exchange Rates**: Transaction costs create a "band of inaction" where arbitrage doesn't occur
        
        4. **Gasoline Prices**: Price increases are sharper than decreases
        
        5. **Stock Returns**: Volatility clustering and asymmetric responses to good vs. bad news
        """)
    
    with col2:
        st.markdown("""
        <div class="warning-box">
            <h4>⚠️ Important Consideration</h4>
            <p>Adopting an <strong>incorrect nonlinear specification</strong> can be more problematic 
            than simply ignoring the nonlinearity altogether. A linear model can always serve as a 
            local approximation.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="success-box">
            <h4>✅ When to Use Nonlinear Models</h4>
            <ul>
                <li>Economic theory suggests regime-dependent behavior</li>
                <li>Statistical tests reject linearity</li>
                <li>Visual inspection shows asymmetric patterns</li>
                <li>Forecast performance improves</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("## Phase Diagrams: Visualizing Nonlinear Adjustment")
    
    st.latex(r"\text{Phase Diagram: } y_t = f(y_{t-1})")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Panel (a): Kinked Adjustment (TAR)")
        
        # TAR phase diagram
        y_range = np.linspace(-2, 2, 100)
        
        a1_tar = st.slider("Upper regime coefficient", 0.1, 0.9, 0.3, 0.1, key="a1_tar")
        a2_tar = st.slider("Lower regime coefficient", 0.1, 0.9, 0.7, 0.1, key="a2_tar")
        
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
                                 name='45° line', line=dict(color='gray', dash='dash')))
        fig1.add_vline(x=0, line_dash="dot", line_color="green")
        fig1.update_layout(title="TAR Phase Diagram (Kinked)",
                          xaxis_title="y_{t-1}", yaxis_title="E[y_t]",
                          template="plotly_white", height=400)
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        st.markdown("### Panel (b): Smooth Adjustment (Gravitational)")
        
        gamma_smooth = st.slider("Smoothness parameter (γ)", 0.5, 3.0, 1.0, 0.1)
        
        # Smooth nonlinear adjustment
        y_smooth = 0.5 * y_range - 0.1 * y_range * np.abs(y_range)**gamma_smooth
        
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=y_range, y=y_smooth,
                                 mode='lines', name='Nonlinear adjustment',
                                 line=dict(color='#9b59b6', width=3)))
        fig2.add_trace(go.Scatter(x=y_range, y=0.5*y_range, mode='lines',
                                 name='Linear approximation', line=dict(color='gray', dash='dash')))
        fig2.add_trace(go.Scatter(x=y_range, y=y_range, mode='lines',
                                 name='45° line', line=dict(color='gray', dash='dot')))
        fig2.update_layout(title="Smooth Nonlinear Adjustment",
                          xaxis_title="y_{t-1}", yaxis_title="E[y_t]",
                          template="plotly_white", height=400)
        st.plotly_chart(fig2, use_container_width=True)

# ============================================
# SECTION: Simple Nonlinear Extensions
# ============================================
elif selected_section == "🔧 Simple Nonlinear Extensions":
    st.title("🔧 Simple Extensions of the ARMA Model")
    
    st.markdown("""
    <div class="info-box">
        <h4>🎯 Building Blocks for Nonlinear Models</h4>
        <p>Before diving into threshold models, let's explore simpler nonlinear extensions that form 
        the foundation for more complex specifications.</p>
    </div>
    """, unsafe_allow_html=True)
    
    tabs = st.tabs(["📐 NLAR Model", "🔷 GAR Model", "📊 Bilinear Model", "🧮 Comparison"])
    
    with tabs[0]:
        st.markdown("## The Nonlinear Autoregressive (NLAR) Model")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Mathematical Form")
            st.latex(r"y_t = f(y_{t-1}) + \varepsilon_t")
            
            st.markdown("This can be reparameterized as:")
            st.latex(r"y_t = a_1(y_{t-1}) \cdot y_{t-1} + \varepsilon_t")
            
            st.markdown("""
            <div class="definition-box">
                <h4>📝 Key Insight</h4>
                <p>The autoregressive coefficient $a_1$ is now a <strong>function</strong> of the 
                lagged value $y_{t-1}$. This creates state-dependent dynamics.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            **General NLAR(p) model:**
            """)
            st.latex(r"y_t = f(y_{t-1}, y_{t-2}, \ldots, y_{t-p}) + \varepsilon_t")
        
        with col2:
            st.markdown("### Visual Interpretation")
            
            # Example of time-varying coefficient
            y_vals = np.linspace(-3, 3, 100)
            
            # Different functional forms for a_1(y_{t-1})
            a1_constant = 0.7 * np.ones_like(y_vals)  # Linear case
            a1_decreasing = 0.9 - 0.1 * np.abs(y_vals)  # Gravitational attraction
            a1_increasing = 0.5 + 0.1 * np.abs(y_vals)  # Anti-gravitational
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=y_vals, y=a1_constant, mode='lines',
                                    name='Linear: a₁ = 0.7', line=dict(dash='dash')))
            fig.add_trace(go.Scatter(x=y_vals, y=a1_decreasing, mode='lines',
                                    name='Gravitational', line=dict(color='#3498db', width=3)))
            fig.add_trace(go.Scatter(x=y_vals, y=a1_increasing, mode='lines',
                                    name='Anti-gravitational', line=dict(color='#e74c3c', width=3)))
            fig.update_layout(title="State-Dependent AR Coefficient",
                             xaxis_title="y_{t-1}", yaxis_title="a₁(y_{t-1})",
                             template="plotly_white", height=350)
            st.plotly_chart(fig, use_container_width=True)
    
    with tabs[1]:
        st.markdown("## The Generalized Autoregressive (GAR) Model")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Taylor Series Approximation")
            st.markdown("""
            Since $f(y_{t-1}, y_{t-2})$ is unknown, we use a **Taylor series approximation**:
            """)
            
            st.latex(r"""y_t = a_0 + a_1 y_{t-1} + a_2 y_{t-2} + a_{12} y_{t-1} y_{t-2} + a_{11} y_{t-1}^2 + a_{22} y_{t-2}^2""")
            st.latex(r"""+ a_{112} y_{t-1}^2 y_{t-2} + a_{122} y_{t-1} y_{t-2}^2 + a_{111} y_{t-1}^3 + a_{222} y_{t-2}^3 + \varepsilon_t""")
            
            st.markdown("""
            <div class="success-box">
                <h4>✅ Advantages of GAR</h4>
                <ul>
                    <li>Can approximate many functional forms</li>
                    <li>Easy to estimate with OLS</li>
                    <li>Nested test: if all $a_{ijkl} = 0$, model is linear</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Disadvantages</h4>
                <ul>
                    <li>Likely to be overparameterized</li>
                    <li>Regressors are highly correlated (e.g., $y_{t-1}^2$ and $y_{t-1}^4$)</li>
                    <li>Use AIC/SBC to pare down</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### GAR Simulation")
            
            alpha1_gar = st.slider("Linear coefficient (α₁)", 0.3, 0.9, 0.7, 0.05, key="gar_a1")
            alpha3_gar = st.slider("Cubic coefficient (α₃)", -0.2, 0.0, -0.06, 0.01, key="gar_a3")
            n_gar = st.slider("Sample size", 100, 500, 200, 50, key="gar_n")
            
            y_gar, _ = simulate_gar(n_gar, alpha1_gar, alpha3_gar, seed=42)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=y_gar, mode='lines', name='GAR Process',
                                    line=dict(color='#2ecc71', width=2)))
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            fig.update_layout(title=f"GAR Model: y_t = {alpha1_gar}y_{{t-1}} + {alpha3_gar}y_{{t-1}}³ + ε_t",
                             xaxis_title="Time", yaxis_title="y_t",
                             template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(
            f"**Interpretation:** The coefficient on $y_{{t-1}}$ is effectively "
            f"$[{alpha1_gar:.2f} + {alpha3_gar:.2f} \\cdot y_{{{{t-1}}}}^2]$, which varies with the squared value."
            )
    
    with tabs[2]:
        st.markdown("## The Bilinear (BL) Model")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Model Specification")
            st.latex(r"y_t = \alpha_0 + \alpha_1 y_{t-1} + \beta_1 \varepsilon_{t-1} + c_1 \varepsilon_{t-1} y_{t-1} + \varepsilon_t")
            
            st.markdown("This can be rewritten as:")
            st.latex(r"y_t = \alpha_0 + (\alpha_1 + c_1 \varepsilon_{t-1}) y_{t-1} + \varepsilon_t")
            
            st.markdown("""
            <div class="definition-box">
                <h4>📝 Stochastic Parameters</h4>
                <p>The autoregressive coefficient is $(\alpha_1 + c_1 \varepsilon_{t-1})$, 
                which is a <strong>random variable</strong> with mean $\alpha_1$.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### General Bilinear BL(p, q, r, s):")
            st.latex(r"y_t = \alpha_0 + \sum_{i=1}^{p} \alpha_i y_{t-i} + \varepsilon_t + \sum_{i=1}^{q} \beta_i \varepsilon_{t-i} + \sum_{i=1}^{r} \sum_{j=1}^{s} c_{ij} y_{t-i} \varepsilon_{t-j}")
        
        with col2:
            st.markdown("### Bilinear Simulation")
            
            alpha1_bl = st.slider("AR coefficient (α₁)", 0.3, 0.9, 0.7, 0.05, key="bl_a1")
            c1_bl = st.slider("Bilinear coefficient (c₁)", -0.5, 0.0, -0.3, 0.05, key="bl_c1")
            n_bl = st.slider("Sample size", 100, 500, 200, 50, key="bl_n")
            
            y_bl, _ = simulate_bilinear(n_bl, alpha1_bl, c1_bl, seed=42)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=y_bl, mode='lines', name='Bilinear Process',
                                    line=dict(color='#9b59b6', width=2)))
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            fig.update_layout(title=f"BL Model: y_t = {alpha1_bl}y_{{t-1}} + {c1_bl}y_{{t-1}}ε_{{t-1}} + ε_t",
                             xaxis_title="Time", yaxis_title="y_t",
                             template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Estimation Note</h4>
                <p>Cannot use OLS directly since $\varepsilon_{t-j}$ terms are unobserved. 
                Use <strong>Maximum Likelihood Estimation</strong> instead.</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tabs[3]:
        st.markdown("## Model Comparison: Rothman (1998)")
        
        st.markdown("""
        Rothman (1998) compared nonlinear models of U.S. unemployment rate (1948Q1-1979Q4):
        """)
        
        comparison_data = {
            "Model": ["AR", "GAR", "BL", "TAR"],
            "Specification": [
                "u_t = 1.563u_{t-1} - 0.670u_{t-2} + ε_t",
                "u_t = 1.500u_{t-1} - 0.553u_{t-2} - 0.745u³_{t-2} + ε_t",
                "u_t = 1.910u_{t-1} - 0.690u_{t-2} - 0.585u_{t-1}ε_{t-3} + ε_t",
                "Two-regime model with threshold"
            ],
            "Variance Ratio": ["1.000", "0.969", "0.962", "0.942"],
            "Key Feature": [
                "Baseline linear model",
                "Time-varying AR(2) coefficient",
                "Shock-dependent persistence",
                "Regime-dependent dynamics"
            ]
        }
        
        df = pd.DataFrame(comparison_data)
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        st.markdown("""
        <div class="info-box">
            <h4>📊 Key Finding</h4>
            <p>All nonlinear models improve upon the linear AR specification. 
            The <strong>TAR model</strong> has the lowest variance ratio, indicating best fit, 
            but the improvement is modest.</p>
        </div>
        """, unsafe_allow_html=True)

# ============================================
# SECTION: Testing for Nonlinearity
# ============================================
elif selected_section == "🧪 Testing for Nonlinearity":
    st.title("🧪 Testing for Nonlinearity")
    
    st.markdown("""
    <div class="info-box">
        <h4>🎯 Why Test for Nonlinearity?</h4>
        <p>Pretesting for nonlinearity can protect you from <strong>overfitting</strong> the data. 
        No set of tests can pin down the exact form of nonlinearity, but they can suggest whether 
        nonlinear modeling is warranted.</p>
    </div>
    """, unsafe_allow_html=True)
    
    tabs = st.tabs(["📊 McLeod-Li Test", "🔄 RESET Test", "🧮 LM Tests", "⚙️ Interactive Testing"])
    
    with tabs[0]:
        st.markdown("## The McLeod-Li Test")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Concept")
            st.markdown("""
            The ACF of a series may fail to detect nonlinear relationships. Consider:
            """)
            st.latex(r"y_t = \varepsilon_{t-1}^2 + \varepsilon_t")
            
            st.markdown("""
            **Surprising fact:** All autocorrelations of $y_t$ are zero, yet $y_t$ depends on $y_{t-1}$!
            """)
            
            st.markdown("""
            <div class="definition-box">
                <h4>📝 Key Insight</h4>
                <p>Lack of correlation ≠ Independence. We need to examine the ACF of 
                <strong>squared residuals</strong> to detect nonlinear patterns.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### Test Procedure")
            st.markdown(r"""
            1. Estimate best-fitting linear model, get residuals $\hat{e}_t$
            2. Compute autocorrelations of $\hat{e}_t^2$
            3. Use Ljung-Box Q-statistic:
            """)
            st.latex(r"Q = T(T+2) \sum_{i=1}^{n} \frac{\rho_i^2}{T-i}")
            st.markdown(r"where $\rho_i$ is the autocorrelation of squared residuals at lag $i$")
        
        with col2:
            st.markdown("### Alternative Regression Form")
            st.latex(r"\hat{e}_t^2 = \alpha_0 + \alpha_1 \hat{e}_{t-1}^2 + \cdots + \alpha_n \hat{e}_{t-n}^2 + v_t")
            
            st.markdown(r"Test statistic: $TR^2 \sim \chi^2_n$ under $H_0$")
            
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Important Notes</h4>
                <ul>
                    <li>This is the exact LM test for ARCH errors</li>
                    <li>Has power to detect various forms of nonlinearity</li>
                    <li>Does NOT tell you the specific form of nonlinearity</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            # Example: Chaotic process
            st.markdown("### Example: Chaos Detection")
            st.markdown("Consider the chaotic process:")
            st.latex(r"y_t = 4y_{t-1}(1 - y_{t-1})")
            st.markdown("""
            - ACF of $y_t$: All correlations small
            - ACF of $y_t^2$: Large correlations!
            """)
    
    with tabs[1]:
        st.markdown("## RESET (Regression Error Specification Test)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Procedure")
            st.markdown(r"""
            **STEP 1:** Estimate best-fitting linear model
            - Get residuals $e_t$ and fitted values $\hat{y}_t$
            
            **STEP 2:** Estimate auxiliary regression:
            """)
            st.latex(r"e_t = z_t'\gamma + \alpha_2 \hat{y}_t^2 + \alpha_3 \hat{y}_t^3 + \cdots + \alpha_H \hat{y}_t^H + v_t")
            
            st.markdown(r"""
            where $z_t$ contains original regressors
            
            **STEP 3:** Test $H_0: \alpha_2 = \alpha_3 = \cdots = \alpha_H = 0$
            - Use F-test
            - Reject linearity if F exceeds critical value
            """)
        
        with col2:
            st.markdown("""
            <div class="success-box">
                <h4>✅ Advantages</h4>
                <ul>
                    <li>Easy to implement</li>
                    <li>Does not require many parameters</li>
                    <li>Reasonable power for some nonlinearities</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="danger-box">
                <h4>❌ Limitations</h4>
                <ul>
                    <li>Uses integer powers of fitted values</li>
                    <li>Little power to detect <strong>asymmetric</strong> models</li>
                    <li>Not effective for TAR-type nonlinearity</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    with tabs[2]:
        st.markdown("## Lagrange Multiplier (LM) Tests")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### General LM Procedure")
            st.markdown(r"""
            **STEP 1:** Estimate linear portion, get residuals $e_t$
            
            **STEP 2:** Obtain partial derivatives $\partial f / \partial \alpha$ 
            evaluated under $H_0$ (linearity)
            
            **STEP 3:** Regress $e_t$ on these partial derivatives
            
            **STEP 4:** $TR^2 \sim \chi^2_k$ where $k$ = number of regressors
            """)
            
            st.markdown("### Example: Testing for GAR")
            st.markdown(r"Model: $y_t = \alpha_0 + \alpha_1 y_{t-1} + \alpha_2 y_{t-2} + \alpha_3 y_{t-1} y_{t-2} + \varepsilon_t$")
            
            st.markdown("Auxiliary regression:")
            st.latex(r"e_t = a_0 + a_1 y_{t-1} + a_2 y_{t-2} + a_3 y_{t-1} y_{t-2} + v_t")
        
        with col2:
            st.markdown("### Example: Testing for Bilinear")
            st.markdown(r"Model: $y_t = \alpha_0 + \alpha_1 y_{t-1} + \alpha_2 y_{t-2} + \alpha_3 \varepsilon_{t-1} y_{t-2} + \varepsilon_t$")
            
            st.markdown("Auxiliary regression:")
            st.latex(r"e_t = a_0 + a_1 y_{t-1} + a_2 y_{t-2} + a_3 \hat{\varepsilon}_{t-1} y_{t-2} + v_t")
            
            st.markdown("""
            <div class="info-box">
                <h4>📊 Comparing LM Tests</h4>
                <p>Since $\varepsilon_{t-1}$ is highly correlated with $y_{t-1}$, 
                the GAR and BL tests often give <strong>similar results</strong>.</p>
                <ul>
                    <li>Both accept → Likely linear</li>
                    <li>Both reject → Likely nonlinear</li>
                    <li>Different p-values → Compare to select form</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    with tabs[3]:
        st.markdown("## Interactive Nonlinearity Testing")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("### Generate Data")
            
            dgp_type = st.selectbox("Data Generating Process", 
                                   ["Linear AR(1)", "GAR", "Bilinear", "TAR", "LSTAR"])
            
            n_test = st.slider("Sample size", 100, 500, 200, 50)
            seed_test = st.number_input("Random seed", 1, 1000, 42)
            
            if dgp_type == "Linear AR(1)":
                y_test = 0.7 * np.random.randn(n_test)
                for t in range(1, n_test):
                    y_test[t] = 0.7 * y_test[t-1] + np.random.randn()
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
            fig.add_trace(go.Scatter(y=y_test, mode='lines', name='Series',
                                    line=dict(color='#3498db', width=2)))
            fig.update_layout(title=f"Generated {dgp_type} Series",
                             xaxis_title="Time", yaxis_title="y_t",
                             template="plotly_white", height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        # Perform tests
        st.markdown("### Test Results")
        
        # Fit linear model
        X = np.column_stack([np.ones(len(y_test)-1), y_test[:-1]])
        y = y_test[1:]
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        fitted = X @ beta
        residuals = y - fitted
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### McLeod-Li Test")
            Q, p_val, autocorrs = mcleod_li_test(residuals, lags=12)
            
            st.metric("Q-statistic", f"{Q:.2f}")
            st.metric("p-value", f"{p_val:.4f}")
            
            if p_val < 0.05:
                st.markdown('<div class="danger-box">❌ Reject linearity (α=0.05)</div>', 
                           unsafe_allow_html=True)
            else:
                st.markdown('<div class="success-box">✅ Cannot reject linearity</div>', 
                           unsafe_allow_html=True)
        
        with col2:
            st.markdown("#### RESET Test")
            f_stat, p_val_reset, r2 = reset_test(y, fitted)
            
            st.metric("F-statistic", f"{f_stat:.2f}" if not np.isnan(f_stat) else "N/A")
            st.metric("p-value", f"{p_val_reset:.4f}" if not np.isnan(p_val_reset) else "N/A")
            
            if not np.isnan(p_val_reset) and p_val_reset < 0.05:
                st.markdown('<div class="danger-box">❌ Reject linearity (α=0.05)</div>', 
                           unsafe_allow_html=True)
            else:
                st.markdown('<div class="success-box">✅ Cannot reject linearity</div>', 
                           unsafe_allow_html=True)
        
        with col3:
            st.markdown("#### ACF of Squared Residuals")
            
            fig = go.Figure()
            fig.add_trace(go.Bar(x=list(range(1, 13)), y=autocorrs,
                                marker_color='#3498db'))
            fig.add_hline(y=1.96/np.sqrt(len(residuals)), line_dash="dash", line_color="red")
            fig.add_hline(y=-1.96/np.sqrt(len(residuals)), line_dash="dash", line_color="red")
            fig.update_layout(title="ACF of ε²", xaxis_title="Lag", yaxis_title="Correlation",
                             template="plotly_white", height=250)
            st.plotly_chart(fig, use_container_width=True)

# ============================================
# SECTION: The Davies Problem
# ============================================
elif selected_section == "⚠️ The Davies Problem":
    st.title("⚠️ The Davies Problem: Unidentified Nuisance Parameters")
    
    st.markdown("""
    <div class="danger-box">
        <h4>🚨 Critical Issue in Nonlinear Testing</h4>
        <p>The <strong>Davies Problem</strong> (or "unidentified nuisance parameter problem") arises when 
        one or more parameters of the model are <strong>not identified under the null hypothesis</strong>. 
        This makes standard t-tests, F-tests, or χ²-tests invalid!</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("## Understanding the Problem")
    
    tabs = st.tabs(["📖 Explanation", "🔢 Examples", "🛠️ Solutions", "📐 Mathematical Details"])
    
    with tabs[0]:
        st.markdown("### What is an Unidentified Nuisance Parameter?")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(r"""
            A parameter is **unidentified** when its value cannot be determined from the data, 
            typically because it doesn't affect the likelihood function under certain conditions.
            
            **The Davies Problem occurs when:**
            1. We want to test a null hypothesis $H_0$
            2. Under $H_0$, some parameter $\theta$ is unidentified
            3. Under $H_1$, $\theta$ is identified and relevant
            
            This creates a **non-standard distribution** for test statistics!
            """)
            
            st.markdown("""
            <div class="definition-box">
                <h4>📝 Formal Definition</h4>
                <p>Under $H_0: \alpha = 0$, the likelihood function is <strong>invariant</strong> 
                to the value of $\theta$. Therefore, $\theta$ can take any value, making it unidentified.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### Visual Intuition")
            
            # Create visualization of the problem
            theta_vals = np.linspace(0, 10, 100)
            
            # Under H0: likelihood is flat in theta
            likelihood_h0 = np.ones_like(theta_vals) * 0.5
            
            # Under H1: likelihood depends on theta
            likelihood_h1 = 0.3 + 0.4 * np.exp(-0.5 * (theta_vals - 5)**2)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=theta_vals, y=likelihood_h0, mode='lines',
                                    name='Under H₀ (θ unidentified)',
                                    line=dict(color='#e74c3c', width=3)))
            fig.add_trace(go.Scatter(x=theta_vals, y=likelihood_h1, mode='lines',
                                    name='Under H₁ (θ identified)',
                                    line=dict(color='#3498db', width=3)))
            fig.update_layout(title="Likelihood Function and Identification",
                             xaxis_title="θ (nuisance parameter)",
                             yaxis_title="Likelihood",
                             template="plotly_white", height=350)
            st.plotly_chart(fig, use_container_width=True)
    
    with tabs[1]:
        st.markdown("### Examples of the Davies Problem")
        
        examples = st.expander("📌 Example 1: Nonlinear Regression", expanded=True)
        with examples:
            st.markdown(r"**Model:** $y_t = \alpha_0 + \alpha_1 x_t^{\alpha_2} + \varepsilon_t$")
            st.markdown(r"""
            **Testing:** $H_0: \alpha_2 = 0$
            
            **Problem:** Under $H_0$, the model becomes:
            """)
            st.latex(r"y_t = \alpha_0 + \alpha_1 \cdot 1 + \varepsilon_t = (\alpha_0 + \alpha_1) + \varepsilon_t")
            st.markdown(r"""
            The individual values of $\alpha_0$ and $\alpha_1$ are **unidentified** - only their sum matters!
            
            Similarly, testing $H_0: \alpha_1 = 0$ makes $\alpha_2$ unidentified.
            """)
        
        examples2 = st.expander("📌 Example 2: Endogenous Break Model")
        with examples2:
            st.markdown(r"**Model:** $y_t = \alpha_0 + \alpha_1 y_{t-1} + \alpha_2 D_t + \varepsilon_t$")
            st.markdown(r"where $D_t = 1$ if $t \geq t^*$ and 0 otherwise")
            st.markdown(r"""
            **Testing:** $H_0: \alpha_2 = 0$ (no structural break)
            
            **Problem:** Under $H_0$, the break date $t^*$ is **unidentified**!
            - If $\alpha_2 = 0$, the model reduces to simple AR(1)
            - $t^*$ can take any value since $D_t$ has no effect
            """)
        
        examples3 = st.expander("📌 Example 3: LSTAR Model (Most Important!)")
        with examples3:
            st.markdown("**Model:**")
            st.latex(r"y_t = \alpha_0 + \alpha_1 y_{t-1} + [\beta_0 + \beta_1 y_{t-1}] \cdot \frac{1}{1 + \exp(-\gamma(y_{t-1} - c))} + \varepsilon_t")
            st.markdown(r"""
            **Testing for linearity:** $H_0: \gamma = 0$ or $H_0: \beta_1 = 0$
            
            **Problem:** 
            - If $\gamma = 0$: The model becomes $y_t = \gamma_0 + \gamma_1 y_{t-1} + \varepsilon_t$
              where $\gamma_0 = \alpha_0 + \beta_0/2$ and $\gamma_1 = \alpha_1 + \beta_1/2$
            - The individual values of $\alpha_0, \alpha_1, \beta_0, \beta_1, c$ are **all unidentified**!
            
            - If $\beta_1 = 0$: Both $\gamma$ and $c$ are unidentified since the transition function has no effect.
            """)
    
    with tabs[2]:
        st.markdown("### Solutions to the Davies Problem")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 1. Supremum (Sup) Tests")
            st.markdown(r"""
            **Idea:** Find critical values using the value of $\theta$ that makes it 
            **most difficult** to reject $H_0$.
            """)
            
            st.latex(r"\text{Sup-LR} = \sup_{\theta \in \Theta} LR(\theta)")
            
            st.markdown(r"""
            <div class="info-box">
                <h4>Monte Carlo Procedure</h4>
                <ol>
                    <li>Generate data under $H_0$</li>
                    <li>Estimate best-fitting nonlinear model</li>
                    <li>Compute test statistic for the null</li>
                    <li>Repeat many times to get distribution</li>
                    <li>Use percentiles as critical values</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Drawback</h4>
                <p>Sup tests are <strong>conservative</strong> with large critical values, 
                resulting in <strong>low power</strong>.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("#### 2. Taylor Series Approximation")
            st.markdown(r"""
            **Teräsvirta's Approach for STAR Models:**
            
            Replace the nonlinear transition function with its Taylor series expansion 
            around $\gamma = 0$, eliminating the unidentified parameter.
            """)
            
            st.latex(r"\theta \approx \theta(0) + \theta'(0)h + \theta''(0)h^2/2 + \theta'''(0)h^3/6")
            
            st.markdown("""
            This converts the test to standard LM form with identified parameters.
            """)
            
            st.markdown("#### 3. Hansen's Bootstrap")
            st.markdown(r"""
            **For TAR Models:**
            1. Search for best-fitting threshold $\tau$
            2. Compute F-statistic for linearity
            3. Bootstrap critical values accounting for threshold search
            
            This method provides **asymptotically valid** inference even with 
            unidentified nuisance parameters.
            """)
    
    with tabs[3]:
        st.markdown("### Mathematical Framework")
        
        st.markdown("#### Likelihood Ratio Test with Unidentified Parameters")
        
        st.markdown(r"Consider a 2-parameter model with log-likelihood $\ell(\alpha_1, \alpha_2)$:")
        
        st.latex(r"\ell_a(\alpha_1, \alpha_2) = \max_{\alpha_1, \alpha_2} \ell(\alpha_1, \alpha_2)")
        
        st.markdown(r"Under $H_0: \alpha_1 = \bar{\alpha}_1$:")
        st.latex(r"\ell_n(\bar{\alpha}_1, \alpha_2) = \max_{\alpha_2} \ell(\bar{\alpha}_1, \alpha_2)")
        
        st.markdown("The LR statistic is:")
        st.latex(r"r = 2[\ell_a(\alpha_1, \alpha_2) - \ell_n(\bar{\alpha}_1, \alpha_2)]")
        
        st.markdown(r"""
        <div class="danger-box">
            <h4>🚨 The Problem</h4>
            <p>If $\alpha_2$ is unidentified under $H_0$ (i.e., $\partial \ell_n / \partial \alpha_2 = 0$ 
            for all $\alpha_2$), then:</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.latex(r"r = 2[\ell_a(\alpha_1, \alpha_2) - \ell_n(\bar{\alpha}_1)]")
        
        st.markdown(r"""
        Even if $H_0$ is true, there's no reason to believe $\ell_a = \ell_n$ because 
        we're comparing models with different numbers of free parameters!
        
        The distribution of $r$ is **unknown** and depends on the unidentified $\alpha_2$.
        """)
        
        st.markdown("#### Davies (1987) Bound")
        st.latex(r"P(\sup_\theta T(\theta) > c) \leq P(\chi^2_k > c) + V \cdot c^{(k-1)/2} \cdot e^{-c/2} / \Gamma(k/2) \cdot 2^{(k-1)/2}")
        
        st.markdown(r"""
        where $V$ measures the "roughness" of $T(\theta)$ as a function of $\theta$.
        This bound can be used to construct conservative tests.
        """)

# ============================================
# SECTION: TAR Models
# ============================================
elif selected_section == "📈 TAR Models":
    st.title("📈 Threshold Autoregressive (TAR) Models")
    
    st.markdown("""
    <div class="success-box">
        <h4>🎯 The Core Model</h4>
        <p>TAR models allow the behavior of a time series to <strong>depend on the state (regime) 
        of the system</strong>. Unlike smooth transition models, regime switching is <strong>abrupt</strong>.</p>
    </div>
    """, unsafe_allow_html=True)
    
    tabs = st.tabs(["📖 Basic Model", "📊 Estimation", "🔍 Threshold Search", "📈 Examples"])
    
    with tabs[0]:
        st.markdown("## The Basic TAR Model")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Two-Regime TAR(1)")
            st.latex(r"""y_t = \begin{cases} 
            a_1 y_{t-1} + \varepsilon_{1t} & \text{if } y_{t-1} > \tau \\
            a_2 y_{t-1} + \varepsilon_{2t} & \text{if } y_{t-1} \leq \tau
            \end{cases}""")
            
            st.markdown(r"""
            **Key Components:**
            - $\tau$: **Threshold** value separating regimes
            - $a_1, a_2$: Regime-specific AR coefficients
            - $\varepsilon_{1t}, \varepsilon_{2t}$: Regime-specific error terms
            """)
            
            st.markdown("### Equivalent Indicator Form")
            st.latex(r"y_t = a_1 I_t y_{t-1} + a_2 (1-I_t) y_{t-1} + \varepsilon_t")
            st.markdown(r"where $I_t = 1$ if $y_{t-1} > \tau$ and $I_t = 0$ otherwise")
        
        with col2:
            st.markdown("### More General TAR Model")
            st.latex(r"""y_t = I_t \left[\alpha_{10} + \sum_{i=1}^{p} \alpha_{1i} y_{t-i}\right] 
            + (1-I_t) \left[\alpha_{20} + \sum_{i=1}^{r} \alpha_{2i} y_{t-i}\right] + \varepsilon_t""")
            
            st.markdown(r"""
            **Features:**
            - Different intercepts ($\alpha_{10}$ vs $\alpha_{20}$)
            - Different lag orders ($p$ vs $r$)
            - Can have different error variances
            
            **Stationarity condition:** $|a_1| < 1$ and $|a_2| < 1$
            """)
        
        st.markdown("---")
        st.markdown("### Interactive TAR Simulation")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            phi1_tar = st.slider("Upper regime φ₁", 0.1, 0.95, 0.3, 0.05, key="tar_phi1")
        with col2:
            phi2_tar = st.slider("Lower regime φ₂", 0.1, 0.95, 0.7, 0.05, key="tar_phi2")
        with col3:
            tau_tar = st.slider("Threshold τ", -1.0, 1.0, 0.0, 0.1, key="tar_tau")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            y_tar, _ = simulate_tar(300, phi1_tar, phi2_tar, tau_tar, seed=42)
            
            fig = make_subplots(rows=1, cols=2, subplot_titles=("TAR Time Series", "Regime Distribution"))
            
            # Color by regime
            colors = ['#3498db' if y_tar[t-1] > tau_tar else '#e74c3c' 
                     for t in range(1, len(y_tar))]
            
            fig.add_trace(go.Scatter(y=y_tar, mode='lines', name='TAR Series',
                                    line=dict(color='#2c3e50', width=1)), row=1, col=1)
            fig.add_hline(y=tau_tar, line_dash="dash", line_color="green", row=1, col=1,
                         annotation_text="τ")
            
            # Regime distribution
            regime1 = y_tar[:-1][y_tar[:-1] > tau_tar]
            regime2 = y_tar[:-1][y_tar[:-1] <= tau_tar]
            
            fig.add_trace(go.Histogram(x=regime1, name='Upper Regime', 
                                      marker_color='#3498db', opacity=0.7), row=1, col=2)
            fig.add_trace(go.Histogram(x=regime2, name='Lower Regime',
                                      marker_color='#e74c3c', opacity=0.7), row=1, col=2)
            
            fig.update_layout(template="plotly_white", height=400, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            n_upper = len(y_tar[y_tar > tau_tar])
            n_lower = len(y_tar) - n_upper
            
            st.markdown("### Regime Statistics")
            st.metric("Upper Regime (y > τ)", f"{n_upper} obs ({100*n_upper/len(y_tar):.1f}%)")
            st.metric("Lower Regime (y ≤ τ)", f"{n_lower} obs ({100*n_lower/len(y_tar):.1f}%)")
            st.metric("Persistence Ratio", f"{phi2_tar/phi1_tar:.2f}")
    
    with tabs[1]:
        st.markdown("## Estimation of TAR Models")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### When Threshold τ is Known")
            st.markdown("""
            **Step 1:** Create indicator variable
            """)
            st.latex(r"I_t = \begin{cases} 1 & \text{if } y_{t-1} > \tau \\ 0 & \text{otherwise} \end{cases}")
            
            st.markdown("""
            **Step 2:** Create regime-specific variables
            """)
            st.latex(r"y_{t-1}^+ = I_t \cdot y_{t-1}")
            st.latex(r"y_{t-1}^- = (1-I_t) \cdot y_{t-1}")
            
            st.markdown("""
            **Step 3:** Estimate by OLS
            """)
            st.latex(r"y_t = a_1 y_{t-1}^+ + a_2 y_{t-1}^- + \varepsilon_t")
        
        with col2:
            st.markdown("### Example Data Construction")
            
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
        st.markdown("### Regime-Specific Estimation")
        
        st.markdown("""
        If error variances differ across regimes, estimate each regime separately:
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.latex(r"\text{Regime 1 (}y_{t-1} > \tau\text{):}")
            st.latex(r"y_t = \alpha_{10} + \alpha_{11} y_{t-1} + \cdots + \varepsilon_{1t}")
        
        with col2:
            st.latex(r"\text{Regime 2 (}y_{t-1} \leq \tau\text{):}")
            st.latex(r"y_t = \alpha_{20} + \alpha_{21} y_{t-1} + \cdots + \varepsilon_{2t}")
    
    with tabs[2]:
        st.markdown("## Finding the Threshold: Chan's Method")
        
        st.markdown("""
        <div class="info-box">
            <h4>🔍 Grid Search for τ</h4>
            <p>When the threshold is <strong>unknown</strong>, Chan (1993) showed how to obtain a 
            <strong>super-consistent</strong> estimate of τ using a grid search.</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Procedure")
            st.markdown("""
            **Step 1:** Sort threshold variable from lowest to highest
            
            **Step 2:** Exclude highest and lowest 15% (trimming)
            - Ensures sufficient observations in each regime
            - Prevents extreme thresholds
            
            **Step 3:** For each potential threshold in the middle 70%:
            - Estimate TAR model
            - Calculate sum of squared residuals (SSR)
            
            **Step 4:** Select τ that minimizes SSR
            """)
            
            st.markdown("""
            <div class="success-box">
                <h4>✅ Properties</h4>
                <ul>
                    <li>Super-consistent: converges at rate T</li>
                    <li>Robust to misspecification</li>
                    <li>Works for multiple thresholds</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### Interactive Threshold Search")
            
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
                             annotation_text="True τ")
                if est_tau is not None:
                    fig.add_vline(x=est_tau, line_dash="dash", line_color="red",
                                 annotation_text="Estimated τ")
                
                fig.update_layout(title="SSR vs Potential Thresholds",
                                 xaxis_title="Threshold (τ)", yaxis_title="Sum of Squared Residuals",
                                 template="plotly_white", height=350)
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown(f"**True threshold:** {true_tau}")
                st.markdown(f"**Estimated threshold:** {est_tau:.3f}" if est_tau else "Could not estimate")
    
    with tabs[3]:
        st.markdown("## Real-World Examples")
        
        examples_tab = st.tabs(["📊 Unemployment Rate", "💰 Interest Rates", "🐷 Capital Stock"])
        
        with examples_tab[0]:
            st.markdown("### U.S. Unemployment Rate (Rothman 1998)")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(r"**High-unemployment regime** ($u_{t-1} \geq 0.062$):")
                st.latex(r"u_t = 0.053 + 1.349 u_{t-1} - 0.665 u_{t-2} + \varepsilon_{1t}")
                
                st.markdown(r"**Low-unemployment regime** ($u_{t-1} < 0.062$):")
                st.latex(r"u_t = 1.646 u_{t-1} - 0.733 u_{t-2} + \varepsilon_{2t}")
            
            with col2:
                st.markdown("""
                <div class="info-box">
                    <h4>📊 Key Finding</h4>
                    <p>Unemployment is <strong>more persistent</strong> in the high-unemployment 
                    regime. Shocks that increase unemployment do not decay to zero as quickly.</p>
                </div>
                """, unsafe_allow_html=True)
        
        with examples_tab[1]:
            st.markdown("### Taylor Rule for Monetary Policy")
            
            st.latex(r"i_t = \alpha_0 + \alpha \pi_t + \beta y_t + \gamma_1 i_{t-1} + \varepsilon_t")
            
            st.markdown("**Threshold regression with inflation:**")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(r"**High inflation** ($\pi_{t-2} \geq 3.527$):")
                st.latex(r"i_t = 1.383 + 1.055\pi_t + 0.472 y_t + 0.374 i_{t-1}")
            
            with col2:
                st.markdown(r"**Low inflation** ($\pi_{t-2} < 3.527$):")
                st.latex(r"i_t = -0.440 + 0.227\pi_t + 0.305 y_t + 0.967 i_{t-1}")
            
            st.markdown("""
            <div class="success-box">
                <h4>✅ Interpretation</h4>
                <p>The Fed is <strong>more policy-active</strong> in the high-inflation regime:</p>
                <ul>
                    <li>Larger coefficients on inflation and output gap</li>
                    <li>Less interest rate smoothing (smaller coefficient on lagged rate)</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with examples_tab[2]:
            st.markdown("### Capital Stock in Pork Sector (Boetel et al. 2007)")
            
            st.markdown("**Three-regime model:**")
            st.latex(r"K_t - K_{t-1} = 4569 + 6360 I_{1t} + 6352 I_{2t} + 452 p_{H,t-1} - 2684 p_{F,t-1} + \cdots")
            
            st.markdown(r"""
            where:
            - $I_{1t} = 1$ if $p_{H,t-1} > \tau_{high} = 1.1185$
            - $I_{2t} = -1$ if $p_{H,t-1} < \tau_{low} = 1.1105$
            
            **Three regimes:**
            1. **High regime**: Intercept = 10,929
            2. **Sluggish regime**: Intercept = 4,569
            3. **Low regime**: Intercept = 8
            """)

# ============================================
# SECTION: Extensions of TAR
# ============================================
elif selected_section == "🔄 Extensions of TAR":
    st.title("🔄 Extensions of the TAR Model")
    
    st.markdown("""
    <div class="info-box">
        <h4>🎯 Beyond Basic TAR</h4>
        <p>The basic TAR model has been extended in many directions to capture different 
        types of nonlinear dynamics.</p>
    </div>
    """, unsafe_allow_html=True)
    
    tabs = st.tabs(["📊 SETAR", "🔄 M-TAR", "📈 Multiple Regimes", "🧪 Testing TAR"])
    
    with tabs[0]:
        st.markdown("## Self-Exciting TAR (SETAR)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Definition")
            st.latex(r"""y_t = \begin{cases}
            \phi_{1,0} + \phi_{1,1}y_{t-1} + \cdots + \phi_{1,p_1}y_{t-p_1} + \sigma_1 \varepsilon_t & \text{if } y_{t-d} \leq r_1 \\
            \phi_{2,0} + \phi_{2,1}y_{t-1} + \cdots + \phi_{2,p_2}y_{t-p_2} + \sigma_2 \varepsilon_t & \text{if } r_1 < y_{t-d} \leq r_2 \\
            \vdots & \\
            \phi_{k+1,0} + \cdots + \sigma_{k+1} \varepsilon_t & \text{if } y_{t-d} > r_k
            \end{cases}""")
            
            st.markdown(r"""
            **Key features:**
            - **Self-exciting**: Threshold variable is a lag of $y_t$
            - **Delay parameter** $d$: Determines which lag triggers switching
            - Can have different:
              - Lag orders ($p_1, p_2, \ldots$)
              - Intercepts
              - Error variances
            """)
        
        with col2:
            st.markdown("### Selecting the Delay Parameter")
            st.markdown(r"""
            **Methods:**
            1. **Grid search**: Try $d = 1, 2, 3, \ldots, p$
            2. Select $d$ with smallest SSR
            3. Or use AIC/SBC if lag lengths depend on $d$
            
            **Standard practice:**
            - Start with $d = 1$ (most common)
            - Test alternatives if theoretical reasons exist
            """)
            
            st.markdown("### SETAR Simulation")
            
            d_param = st.slider("Delay parameter (d)", 1, 3, 1)
            
            y_setar, _ = simulate_setar(300, 1.0, 0.3, -0.5, 0.7, 0.0, seed=42)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=y_setar, mode='lines', line=dict(color='#3498db', width=1.5)))
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            fig.update_layout(title="SETAR Process", xaxis_title="Time", yaxis_title="y_t",
                             template="plotly_white", height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    with tabs[1]:
        st.markdown("## Momentum-TAR (M-TAR)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Definition")
            st.markdown(r"""
            Instead of using the level $y_{t-d}$ as threshold variable, 
            M-TAR uses the **change** $\Delta y_{t-1}$:
            """)
            
            st.latex(r"""I_t = \begin{cases} 
            1 & \text{if } \Delta y_{t-1} > 0 \\
            0 & \text{if } \Delta y_{t-1} \leq 0
            \end{cases}""")
            
            st.markdown("""
            **Interpretation:**
            - Allows different persistence when series is **increasing** vs **decreasing**
            - Captures **momentum** effects
            - Useful for testing asymmetric adjustment
            """)
            
            st.markdown("""
            <div class="definition-box">
                <h4>📝 When to Use M-TAR</h4>
                <p>Use M-TAR when you believe adjustment depends on the <strong>direction</strong> 
                of change rather than the <strong>level</strong> of the series.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### M-TAR Simulation")
            
            phi1_mtar = st.slider("Rising regime φ₁", 0.1, 0.9, 0.3, 0.05, key="mtar1")
            phi2_mtar = st.slider("Falling regime φ₂", 0.1, 0.9, 0.7, 0.05, key="mtar2")
            
            y_mtar, _ = simulate_mtar(300, phi1_mtar, phi2_mtar, seed=42)
            
            fig = go.Figure()
            
            # Color by regime (rising vs falling)
            colors = []
            for t in range(2, len(y_mtar)):
                if y_mtar[t-1] - y_mtar[t-2] > 0:
                    colors.append('#3498db')  # Rising
                else:
                    colors.append('#e74c3c')  # Falling
            
            fig.add_trace(go.Scatter(y=y_mtar[2:], mode='markers+lines',
                                    marker=dict(color=colors, size=4),
                                    line=dict(color='gray', width=1)))
            fig.update_layout(title="M-TAR: Blue = Rising, Red = Falling",
                             xaxis_title="Time", yaxis_title="y_t",
                             template="plotly_white", height=350)
            st.plotly_chart(fig, use_container_width=True)
    
    with tabs[2]:
        st.markdown("## Multiple Regime Models")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Band-TAR (Transaction Costs)")
            st.markdown("""
            For exchange rates or interest rate spreads with **transaction costs**:
            """)
            
            st.latex(r"""s_t = \begin{cases}
            \bar{s} + a_1(s_{t-1} - \bar{s}) + \varepsilon_t & \text{if } s_{t-1} > \bar{s} + c \\
            s_{t-1} + \varepsilon_t & \text{if } \bar{s} - c < s_{t-1} \leq \bar{s} + c \\
            \bar{s} + a_2(s_{t-1} - \bar{s}) + \varepsilon_t & \text{if } s_{t-1} \leq \bar{s} - c
            \end{cases}""")
            
            st.markdown("""
            **Interpretation:**
            - Inside the band: Random walk (no arbitrage profitable)
            - Outside the band: Mean reversion
            - $c$ = transaction cost
            """)
        
        with col2:
            st.markdown("### Detecting Multiple Thresholds")
            st.markdown("""
            **Graphical method:**
            1. Sort potential thresholds
            2. Plot SSR vs threshold value
            3. Look for **multiple troughs**
            
            Each trough indicates a potential threshold!
            """)
            
            # Simulated multiple threshold example
            fig = go.Figure()
            x_range = np.linspace(-2, 2, 100)
            ssr_multi = 2 - 0.3*np.exp(-2*(x_range+1)**2) - 0.5*np.exp(-3*(x_range-0.5)**2)
            
            fig.add_trace(go.Scatter(x=x_range, y=ssr_multi, mode='lines',
                                    line=dict(color='#3498db', width=3)))
            fig.add_vline(x=-1, line_dash="dash", line_color="red", annotation_text="τ₁")
            fig.add_vline(x=0.5, line_dash="dash", line_color="red", annotation_text="τ₂")
            fig.update_layout(title="SSR with Two Thresholds",
                             xaxis_title="Potential Threshold", yaxis_title="SSR",
                             template="plotly_white", height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    with tabs[3]:
        st.markdown("## Testing for TAR Behavior")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### The Challenge")
            st.markdown(r"""
            Standard F-tests are **invalid** for TAR models because:
            1. Threshold $\tau$ is searched over many values
            2. Under $H_0$ (linearity), $\tau$ is unidentified (Davies Problem!)
            
            **Solution:** Hansen's (1997) bootstrap
            """)
            
            st.markdown("### Hansen's Bootstrap Procedure")
            st.markdown(r"""
            1. Estimate linear model under $H_0$
            2. Estimate best TAR model, compute F-statistic
            3. Generate bootstrap samples under $H_0$
            4. For each bootstrap:
               - Search for best threshold
               - Compute F-statistic
            5. Compare sample F to bootstrap distribution
            """)
        
        with col2:
            st.markdown("### Test Statistics")
            
            st.latex(r"F = \frac{(SSR_r - SSR_u)/n}{SSR_u/(T-2n)}")
            
            st.markdown("""
            where:
            - $SSR_r$ = residual SS from linear (restricted) model
            - $SSR_u$ = residual SS from TAR (unrestricted) model
            - $n$ = number of parameters in linear model
            - Compare to **bootstrap critical values**, not F-tables!
            """)
            
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Critical Note</h4>
                <p>You <strong>cannot</strong> use standard F-table critical values! 
                The search for the optimal threshold inflates the test statistic.</p>
            </div>
            """, unsafe_allow_html=True)

# ============================================
# SECTION: STAR Models
# ============================================
elif selected_section == "🌊 STAR Models":
    st.title("🌊 Smooth Transition Autoregressive (STAR) Models")
    
    st.markdown("""
    <div class="info-box">
        <h4>🎯 Smooth vs Abrupt Transitions</h4>
        <p>Unlike TAR models with abrupt regime switches, STAR models allow 
        <strong>gradual transitions</strong> between regimes.</p>
    </div>
    """, unsafe_allow_html=True)
    
    tabs = st.tabs(["📖 LSTAR Model", "📈 ESTAR Model", "🔬 Pretesting", "💻 Simulation"])
    
    with tabs[0]:
        st.markdown("## Logistic STAR (LSTAR)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Model Specification")
            st.latex(r"y_t = \alpha_0 + \alpha_1 y_{t-1} + \cdots + \alpha_p y_{t-p}")
            st.latex(r"+ \theta[\beta_0 + \beta_1 y_{t-1} + \cdots + \beta_p y_{t-p}] + \varepsilon_t")
            
            st.markdown("### Logistic Transition Function")
            st.latex(r"\theta = \frac{1}{1 + \exp(-\gamma(y_{t-1} - c))}")
            
            st.markdown(r"""
            **Parameters:**
            - $\gamma > 0$: **Smoothness** parameter (speed of transition)
            - $c$: **Centrality** parameter (location of transition)
            
            **Regime behavior:**
            - As $y_{t-1} \to -\infty$: $\theta \to 0$ (lower regime)
            - As $y_{t-1} \to +\infty$: $\theta \to 1$ (upper regime)
            """)
        
        with col2:
            st.markdown("### Transition Function Visualization")
            
            gamma_vals = st.multiselect("Select γ values", [0.5, 1, 2, 5, 10], default=[1, 5])
            c_val = st.slider("Centrality (c)", -2.0, 2.0, 0.0, 0.1)
            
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
            fig.update_layout(title="LSTAR Transition Function",
                             xaxis_title="y_{t-1}", yaxis_title="θ",
                             template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(r"""
            <div class="definition-box">
                <h4>📝 Key Insight</h4>
                <p>As $\gamma \to \infty$, LSTAR → TAR (abrupt transition).<br>
                As $\gamma \to 0$, LSTAR → Linear AR.</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tabs[1]:
        st.markdown("## Exponential STAR (ESTAR)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Transition Function")
            st.latex(r"\theta = 1 - \exp(-\gamma(y_{t-1} - c)^2), \quad \gamma > 0")
            
            st.markdown(r"""
            **Key difference from LSTAR:**
            - Contains **squared term**: $(y_{t-1} - c)^2$
            - **Symmetric** around $y_{t-1} = c$
            - $\theta \to 0$ as $y_{t-1} \to c$
            - $\theta \to 1$ as $y_{t-1} \to \pm\infty$
            """)
            
            st.markdown("""
            <div class="success-box">
                <h4>✅ When to Use ESTAR</h4>
                <ul>
                    <li>Dynamics change at <strong>extreme values</strong> (both positive and negative)</li>
                    <li>Transaction costs create symmetric bands</li>
                    <li>Gravitational-type attraction</li>
                    <li>Real exchange rate adjustment (PPP)</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### ESTAR Transition Visualization")
            
            gamma_estar = st.multiselect("Select γ values (ESTAR)", [0.5, 1, 2, 5], default=[1, 2])
            c_estar = st.slider("Centrality (c)", -2.0, 2.0, 0.0, 0.1, key="c_estar")
            
            fig = go.Figure()
            
            for i, gamma in enumerate(gamma_estar):
                theta = 1 - np.exp(-gamma * (y_range - c_estar)**2)
                fig.add_trace(go.Scatter(x=y_range, y=theta, mode='lines',
                                        name=f'γ = {gamma}',
                                        line=dict(width=3, color=colors[i % len(colors)])))
            
            fig.add_vline(x=c_estar, line_dash="dash", line_color="gray")
            fig.update_layout(title="ESTAR Transition Function (U-shape)",
                             xaxis_title="y_{t-1}", yaxis_title="θ",
                             template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with tabs[2]:
        st.markdown("## Teräsvirta's Pretest for STAR")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### The Problem")
            st.markdown(r"""
            Cannot directly test $H_0: \gamma = 0$ because:
            - If $\gamma = 0$, then $\beta_0, \beta_1, \ldots, c$ are **unidentified**
            - This is the **Davies Problem**!
            """)
            
            st.markdown("### Teräsvirta's Solution")
            st.markdown(r"""
            Replace $\theta$ with its **Taylor series approximation** around $\gamma = 0$:
            """)
            
            st.latex(r"\theta \approx \frac{h}{4} - \frac{h^3}{48}")
            
            st.markdown(r"where $h = \gamma(y_{t-d} - c)$")
            
            st.markdown("This leads to the auxiliary regression:")
            st.latex(r"e_t = a_0 + \sum_{i=1}^{p} a_i y_{t-i} + \sum_{i=1}^{p} a_{1i} y_{t-i} y_{t-d}")
            st.latex(r"+ \sum_{i=1}^{p} a_{2i} y_{t-i} y_{t-d}^2 + \sum_{i=1}^{p} a_{3i} y_{t-i} y_{t-d}^3 + v_t")
        
        with col2:
            st.markdown("### Testing Procedure")
            st.markdown(r"""
            **STEP 1:** Estimate linear AR(p), get residuals $e_t$
            
            **STEP 2:** Estimate auxiliary regression
            
            **STEP 3:** Test $H_0$: all $a_{ij} = 0$ (F-test with $3p$ d.f.)
            - Reject → STAR behavior present
            
            **STEP 4:** If nonlinear, test LSTAR vs ESTAR:
            - Test $H_1: a_{31} = a_{32} = \cdots = a_{3p} = 0$
            - **Reject** → LSTAR
            - **Accept** → ESTAR
            """)
            
            st.markdown("""
            <div class="info-box">
                <h4>📊 Lin-Teräsvirta Refinement</h4>
                <p>If results are ambiguous, compute p-values for:</p>
                <ul>
                    <li>$H_1$: cubic terms = 0</li>
                    <li>$H_2$: quadratic terms = 0 (given $H_1$)</li>
                    <li>$H_3$: linear and cubic terms = 0</li>
                </ul>
                <p>Smallest p-value on $H_2$ → ESTAR; else → LSTAR</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tabs[3]:
        st.markdown("## Interactive STAR Simulation")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("### Model Parameters")
            
            star_type = st.radio("Model type", ["LSTAR", "ESTAR"])
            
            alpha0 = st.number_input("α₀ (base intercept)", -2.0, 2.0, 1.0, 0.1)
            alpha1 = st.slider("α₁ (base AR)", 0.1, 0.95, 0.9, 0.05)
            beta0 = st.number_input("β₀ (regime shift intercept)", -5.0, 5.0, -3.0, 0.5)
            beta1 = st.slider("β₁ (regime shift AR)", -2.0, 0.0, -1.7, 0.1)
            gamma_sim = st.slider("γ (smoothness)", 0.1, 20.0, 10.0, 0.5)
            c_sim = st.slider("c (centrality)", -2.0, 2.0, 0.0, 0.1)
            n_sim = st.slider("Sample size", 100, 500, 250, 50)
        
        with col2:
            if star_type == "LSTAR":
                y_star, _ = simulate_lstar(n_sim, alpha0, alpha1, beta0, beta1, 
                                          gamma_sim, c_sim, seed=42)
            else:
                y_star, _ = simulate_estar(n_sim, alpha0, alpha1, beta0, beta1, 
                                          gamma_sim, c_sim, seed=42)
            
            fig = make_subplots(rows=2, cols=1, 
                               subplot_titles=(f"{star_type} Time Series", "Phase Diagram"))
            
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
                                    line=dict(dash='dash', color='gray'), name='45° line'), 
                         row=2, col=1)
            
            fig.update_layout(height=600, template="plotly_white", showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
            
            # Summary statistics
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Mean", f"{np.mean(y_star):.3f}")
            with col_b:
                st.metric("Std Dev", f"{np.std(y_star):.3f}")
            with col_c:
                st.metric("AR(1) coef", f"{np.corrcoef(y_star[:-1], y_star[1:])[0,1]:.3f}")

# ============================================
# SECTION: Estimation Methods
# ============================================
elif selected_section == "📊 Estimation Methods":
    st.title("📊 Estimation Methods for Nonlinear Models")
    
    st.markdown("""
    <div class="info-box">
        <h4>🎯 Practical Implementation</h4>
        <p>This section covers the practical aspects of estimating nonlinear time series models.</p>
    </div>
    """, unsafe_allow_html=True)
    
    tabs = st.tabs(["📐 OLS Methods", "🔧 NLLS", "📈 MLE", "🎯 Best Practices"])
    
    with tabs[0]:
        st.markdown("## OLS-Based Estimation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### TAR Models (Known Threshold)")
            st.markdown("""
            **Step 1:** Create indicator and interaction variables
            """)
            
            st.code("""
# Python implementation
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
            st.markdown("### GAR Models")
            st.markdown("""
            Form polynomial terms and estimate with OLS:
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
                <h4>⚠️ Multicollinearity Warning</h4>
                <p>Polynomial terms (e.g., $y^2$ and $y^4$) are highly correlated. 
                Use AIC/SBC for model selection rather than individual t-tests.</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tabs[1]:
        st.markdown("## Nonlinear Least Squares (NLLS)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### For STAR Models")
            st.markdown("""
            STAR models require NLLS because parameters appear nonlinearly:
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
            st.markdown("### Tips for NLLS Convergence")
            
            st.markdown(r"""
            <div class="success-box">
                <h4>✅ Good Initial Values</h4>
                <ul>
                    <li>Start with linear model estimates for $\alpha_0, \alpha_1$</li>
                    <li>Use small values for $\gamma$ (e.g., 1-5)</li>
                    <li>Set $c$ near the mean of $y$</li>
                    <li>Use grid search for $\gamma$ if problems persist</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(r"""
            <div class="warning-box">
                <h4>⚠️ Common Issues</h4>
                <ul>
                    <li>Multiple local minima</li>
                    <li>Very large $\gamma$ → numerical problems</li>
                    <li>Flat likelihood surface</li>
                    <li>T-statistics may be unreliable</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### Teräsvirta's Rescaling Trick")
            st.markdown("""
            Standardize to aid convergence:
            """)
            st.latex(r"\theta = \frac{1}{1 + \exp(-\gamma(y_{t-1} - c)/\sigma_y)}")
    
    with tabs[2]:
        st.markdown("## Maximum Likelihood Estimation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Log-Likelihood for TAR")
            st.markdown("""
            Assuming normal errors with regime-specific variances:
            """)
            
            st.latex(r"\ell = -\frac{T}{2}\ln(2\pi) - \frac{1}{2}\sum_{t=1}^{T} \ln(\sigma_{I_t}^2) - \frac{1}{2}\sum_{t=1}^{T} \frac{\varepsilon_t^2}{\sigma_{I_t}^2}")
            
            st.markdown("### For Bilinear Models")
            st.markdown(r"""
            MLE is required since $\varepsilon_{t-j}$ terms are unobserved:
            """)
            
            st.latex(r"y_t = \alpha_0 + \alpha_1 y_{t-1} + c_1 y_{t-1} \varepsilon_{t-1} + \varepsilon_t")
            
            st.markdown(r"""
            Use iterative procedure:
            1. Get initial estimates assuming $\varepsilon_{t-1} = 0$
            2. Compute $\hat{\varepsilon}_{t-1}$ from fitted model
            3. Re-estimate with updated $\hat{\varepsilon}_{t-1}$
            4. Iterate until convergence
            """)
        
        with col2:
            st.markdown("### Model Selection")
            
            st.markdown("**Akaike Information Criterion (AIC):**")
            st.latex(r"AIC = -2\ell + 2k")
            
            st.markdown("**Schwarz Bayesian Criterion (SBC/BIC):**")
            st.latex(r"SBC = -2\ell + k \ln(T)")
            
            st.markdown("""
            <div class="info-box">
                <h4>📊 Which to Use?</h4>
                <ul>
                    <li><strong>AIC</strong>: Better for prediction</li>
                    <li><strong>SBC</strong>: More parsimonious, recommended for nonlinear models</li>
                    <li>SBC penalizes complexity more heavily</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="danger-box">
                <h4>❌ Don't Forget</h4>
                <p>When comparing AIC/SBC for TAR models, you must account for the 
                <strong>estimated threshold</strong> as an additional parameter!</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tabs[3]:
        st.markdown("## Best Practices for Nonlinear Modeling")
        
        st.markdown("""
        <div class="success-box">
            <h4>✅ Recommended Workflow</h4>
        </div>
        """, unsafe_allow_html=True)
        
        workflow = {
            "Step": [1, 2, 3, 4, 5, 6],
            "Action": [
                "Plot your data",
                "Fit best linear model",
                "Test for nonlinearity",
                "Select nonlinear form",
                "Estimate and validate",
                "Check impulse responses"
            ],
            "Details": [
                "Visual inspection for breaks, outliers, asymmetries",
                "Use Box-Jenkins; ensure good residuals",
                "McLeod-Li, RESET, LM tests",
                "Use theory; compare specifications",
                "All coefficients significant; SBC for selection",
                "Generalized IRFs for nonlinear models"
            ],
            "Pitfalls to Avoid": [
                "Ignoring obvious structural breaks",
                "Over-parameterized linear model",
                "Relying on single test",
                "Wrong nonlinear form worse than linear",
                "Standard t-tests may be invalid",
                "IRFs are state-dependent in nonlinear models"
            ]
        }
        
        st.dataframe(pd.DataFrame(workflow), use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Common Mistakes</h4>
                <ul>
                    <li>Using standard F-tables for TAR tests</li>
                    <li>Ignoring Davies Problem</li>
                    <li>Not bootstrapping critical values</li>
                    <li>Overfitting with too many regimes</li>
                    <li>Not checking out-of-sample performance</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="info-box">
                <h4>📊 Diagnostic Checks</h4>
                <ul>
                    <li>Residual autocorrelation (all lags)</li>
                    <li>Residual normality</li>
                    <li>Regime-specific diagnostics</li>
                    <li>Recursive parameter stability</li>
                    <li>Out-of-sample forecasting</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

# ============================================
# SECTION: Interactive Simulator
# ============================================
elif selected_section == "💻 Interactive Simulator":
    st.title("💻 Interactive Nonlinear Model Simulator")
    
    st.markdown("""
    <div class="info-box">
        <h4>🎮 Hands-On Learning</h4>
        <p>Experiment with different nonlinear models to develop intuition about their behavior.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model selection
    model_type = st.selectbox("Select Model Type", 
                             ["TAR (Threshold AR)", "SETAR (Self-Exciting TAR)", 
                              "M-TAR (Momentum TAR)", "LSTAR", "ESTAR", 
                              "GAR (Generalized AR)", "Bilinear"])
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### Model Parameters")
        
        n_obs = st.slider("Number of observations", 100, 1000, 300, 50)
        seed = st.number_input("Random seed", 1, 10000, 42)
        sigma = st.slider("Error standard deviation", 0.5, 3.0, 1.0, 0.1)
        
        if model_type == "TAR (Threshold AR)":
            phi1 = st.slider("φ₁ (upper regime)", 0.0, 0.95, 0.3, 0.05)
            phi2 = st.slider("φ₂ (lower regime)", 0.0, 0.95, 0.7, 0.05)
            tau = st.slider("Threshold τ", -2.0, 2.0, 0.0, 0.1)
            y_sim, eps_sim = simulate_tar(n_obs, phi1, phi2, tau, sigma, seed)
            model_eq = f"TAR: φ₁={phi1}, φ₂={phi2}, τ={tau}"
            
        elif model_type == "SETAR (Self-Exciting TAR)":
            int1 = st.slider("Intercept (upper)", -2.0, 2.0, 1.0, 0.1)
            phi1 = st.slider("φ₁ (upper regime)", 0.0, 0.95, 0.3, 0.05)
            int2 = st.slider("Intercept (lower)", -2.0, 2.0, -0.5, 0.1)
            phi2 = st.slider("φ₂ (lower regime)", 0.0, 0.95, 0.7, 0.05)
            tau = st.slider("Threshold τ", -2.0, 2.0, 0.0, 0.1)
            y_sim, eps_sim = simulate_setar(n_obs, int1, phi1, int2, phi2, tau, sigma, seed)
            model_eq = f"SETAR with intercepts"
            
        elif model_type == "M-TAR (Momentum TAR)":
            phi1 = st.slider("φ₁ (rising)", 0.0, 0.95, 0.3, 0.05)
            phi2 = st.slider("φ₂ (falling)", 0.0, 0.95, 0.7, 0.05)
            y_sim, eps_sim = simulate_mtar(n_obs, phi1, phi2, sigma, seed)
            model_eq = f"M-TAR: φ₁={phi1}, φ₂={phi2}"
            
        elif model_type == "LSTAR":
            alpha0 = st.number_input("α₀", -3.0, 3.0, 1.0, 0.1)
            alpha1 = st.slider("α₁", 0.0, 0.99, 0.9, 0.01)
            beta0 = st.number_input("β₀", -5.0, 5.0, -3.0, 0.1)
            beta1 = st.slider("β₁", -2.0, 0.0, -1.7, 0.1)
            gamma = st.slider("γ (smoothness)", 0.1, 30.0, 10.0, 0.5)
            c = st.slider("c (centrality)", -3.0, 3.0, 0.0, 0.1)
            y_sim, eps_sim = simulate_lstar(n_obs, alpha0, alpha1, beta0, beta1, gamma, c, sigma, seed)
            model_eq = f"LSTAR: γ={gamma}, c={c}"
            
        elif model_type == "ESTAR":
            alpha0 = st.number_input("α₀", -3.0, 3.0, 0.0, 0.1, key="estar_a0")
            alpha1 = st.slider("α₁", 0.0, 0.99, 0.8, 0.01, key="estar_a1")
            beta0 = st.number_input("β₀", -5.0, 5.0, 0.0, 0.1, key="estar_b0")
            beta1 = st.slider("β₁", -1.0, 0.0, -0.3, 0.05, key="estar_b1")
            gamma = st.slider("γ (smoothness)", 0.1, 5.0, 1.0, 0.1, key="estar_g")
            c = st.slider("c (centrality)", -3.0, 3.0, 0.0, 0.1, key="estar_c")
            y_sim, eps_sim = simulate_estar(n_obs, alpha0, alpha1, beta0, beta1, gamma, c, sigma, seed)
            model_eq = f"ESTAR: γ={gamma}, c={c}"
            
        elif model_type == "GAR (Generalized AR)":
            alpha1 = st.slider("α₁ (linear)", 0.0, 0.95, 0.7, 0.05, key="gar_a1_sim")
            alpha3 = st.slider("α₃ (cubic)", -0.3, 0.0, -0.06, 0.01, key="gar_a3_sim")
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
                          subplot_titles=("Time Series", "Histogram",
                                         "ACF", "Phase Diagram"),
                          horizontal_spacing=0.1, vertical_spacing=0.15)
        
        # Time series
        fig.add_trace(go.Scatter(y=y_sim, mode='lines', name='y_t',
                                line=dict(color='#3498db', width=1)), row=1, col=1)
        
        # Histogram
        fig.add_trace(go.Histogram(x=y_sim, nbinsx=40, name='Distribution',
                                  marker_color='#3498db'), row=1, col=2)
        
        # ACF
        acf_vals = [np.corrcoef(y_sim[i:], y_sim[:-i])[0, 1] if i > 0 else 1.0 
                   for i in range(20)]
        fig.add_trace(go.Bar(x=list(range(20)), y=acf_vals, name='ACF',
                            marker_color='#3498db'), row=2, col=1)
        fig.add_hline(y=1.96/np.sqrt(len(y_sim)), line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=-1.96/np.sqrt(len(y_sim)), line_dash="dash", line_color="red", row=2, col=1)
        
        # Phase diagram
        fig.add_trace(go.Scatter(x=y_sim[:-1], y=y_sim[1:], mode='markers',
                                marker=dict(size=3, color='#3498db', opacity=0.5),
                                name='Phase'), row=2, col=2)
        # 45-degree line
        y_min, y_max = min(y_sim), max(y_sim)
        fig.add_trace(go.Scatter(x=[y_min, y_max], y=[y_min, y_max],
                                mode='lines', line=dict(dash='dash', color='gray'),
                                name='45°'), row=2, col=2)
        
        fig.update_layout(height=600, showlegend=False, template="plotly_white",
                         title_text=model_eq)
        st.plotly_chart(fig, use_container_width=True)
    
    # Statistics summary
    st.markdown("### Summary Statistics")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Mean", f"{np.mean(y_sim):.3f}")
    with col2:
        st.metric("Std Dev", f"{np.std(y_sim):.3f}")
    with col3:
        st.metric("Skewness", f"{stats.skew(y_sim):.3f}")
    with col4:
        st.metric("Kurtosis", f"{stats.kurtosis(y_sim):.3f}")
    with col5:
        st.metric("AR(1)", f"{np.corrcoef(y_sim[:-1], y_sim[1:])[0,1]:.3f}")
    
    # Nonlinearity test
    st.markdown("### Quick Nonlinearity Test")
    
    X = np.column_stack([np.ones(len(y_sim)-1), y_sim[:-1]])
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
            st.metric("p-value", f"{p_val:.4f}", delta="Nonlinear!", delta_color="normal")
        else:
            st.metric("p-value", f"{p_val:.4f}", delta="Linear", delta_color="off")

# ============================================
# SECTION: References & Resources
# ============================================
elif selected_section == "📚 References & Resources":
    st.title("📚 References & Resources")
    
    st.markdown("""
    <div class="info-box">
        <h4>📖 Essential Reading</h4>
        <p>This guide is based on Chapter 7 of <strong>Applied Econometric Time Series</strong> 
        by Walter Enders, along with seminal papers in the field.</p>
    </div>
    """, unsafe_allow_html=True)
    
    tabs = st.tabs(["📕 Key References", "🔬 Methodological Papers", "💻 Software", "📝 Glossary"])
    
    with tabs[0]:
        st.markdown("## Key Textbooks and References")
        
        references = {
            "Reference": [
                "Enders, W. (2015)",
                "Tong, H. (1990)",
                "Tong, H. & Lim, K.S. (1980)",
                "Hansen, B.E. (1997)",
                "Hansen, B.E. (2000)",
                "Teräsvirta, T. (1994)",
                "Davies, R.B. (1987)"
            ],
            "Title": [
                "Applied Econometric Time Series (4th ed.)",
                "Non-Linear Time Series: A Dynamical System Approach",
                "Threshold Autoregression, Limit Cycles and Cyclical Data",
                "Inference in TAR Models",
                "Sample Splitting and Threshold Estimation",
                "Specification, Estimation, and Evaluation of STAR Models",
                "Hypothesis Testing When a Nuisance Parameter is Present Only Under Alternative"
            ],
            "Publication": [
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
        st.markdown("## Important Methodological Papers")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### TAR/SETAR Models")
            st.markdown("""
            - **Chan, K.S. (1993)**: "Consistency and Limiting Distribution of the Least Squares Estimator of a Threshold Autoregressive Model"
            - **Rothman, P. (1998)**: "Forecasting Asymmetric Unemployment Rates"
            - **Potter, S. (1995)**: "A Nonlinear Approach to US GNP"
            - **Balke, N.S. & Fomby, T.B. (1997)**: "Threshold Cointegration"
            """)
            
            st.markdown("### STAR Models")
            st.markdown("""
            - **Granger, C.W.J. & Teräsvirta, T. (1993)**: "Modelling Nonlinear Economic Relationships"
            - **Luukkonen, R. et al. (1988)**: "Testing Linearity Against STAR Models"
            - **Lin, C.F.J. & Teräsvirta, T. (1994)**: "Testing the Constancy of Regression Parameters Against Continuous Change"
            """)
        
        with col2:
            st.markdown("### Testing & Inference")
            st.markdown("""
            - **Andrews, D.W.K. (1993)**: "Tests for Parameter Instability and Structural Change"
            - **Andrews, D.W.K. & Ploberger, W. (1994)**: "Optimal Tests When a Nuisance Parameter is Present Only Under the Alternative"
            - **Bai, J. & Perron, P. (1998)**: "Estimating and Testing Linear Models with Multiple Structural Changes"
            """)
            
            st.markdown("### Unit Roots & Cointegration")
            st.markdown("""
            - **Enders, W. & Granger, C.W.J. (1998)**: "Unit-Root Tests and Asymmetric Adjustment with an Example Using the Term Structure"
            - **Caner, M. & Hansen, B.E. (2001)**: "Threshold Autoregression with a Unit Root"
            """)
    
    with tabs[2]:
        st.markdown("## Software Resources")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Python Packages")
            st.code("""
# statsmodels - Basic time series
import statsmodels.api as sm

# arch - GARCH and related models
from arch import arch_model

# Specialized packages
# pip install tsDyn  # TAR models
# pip install pyTARModel  # Threshold models
            """, language="python")
            
            st.markdown("### R Packages")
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
            st.markdown("### Stata Commands")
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
        st.markdown("## Glossary of Terms")
        
        glossary = {
            "Term": [
                "TAR", "SETAR", "M-TAR", "STAR", "LSTAR", "ESTAR",
                "Threshold", "Regime", "Delay Parameter",
                "Davies Problem", "Nuisance Parameter", "Super-consistency",
                "Trimming", "Phase Diagram", "Attractor"
            ],
            "Definition": [
                "Threshold Autoregressive model - regime switching based on threshold variable",
                "Self-Exciting TAR - threshold variable is own lag",
                "Momentum TAR - regime depends on direction of change",
                "Smooth Transition AR - gradual regime transitions",
                "Logistic STAR - S-shaped transition function",
                "Exponential STAR - U-shaped transition function",
                "Value separating regimes (τ)",
                "State or phase of the system with distinct dynamics",
                "Lag of threshold variable (d)",
                "Parameter unidentified under null hypothesis",
                "Parameter irrelevant to test but affecting distribution",
                "Convergence rate faster than √T",
                "Excluding extreme values from threshold search",
                "Plot of y_t vs y_{t-1}",
                "Long-run equilibrium value"
            ],
            "Arabic / العربية": [
                "نموذج العتبة الانحدار الذاتي",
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
            ]
        }
        
        st.dataframe(pd.DataFrame(glossary), use_container_width=True, hide_index=True)

# ============================================
# Footer
# ============================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 20px;">
    <p>📊 <strong>TAR Models Guide</strong> | Nonlinearity in Econometrics</p>
    <p>Based on Enders (2015) Applied Econometric Time Series, Chapter 7</p>
    <p>Created for researchers and students in econometrics</p>
</div>
""", unsafe_allow_html=True)
