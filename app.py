"""
European Power System Time Series Analysis Dashboard
===================================================

A comprehensive Streamlit dashboard for analyzing European power system time
series data (OPSD). Includes stationarity testing, seasonal decomposition,
ARIMA/SARIMA modeling, exponential smoothing, regression analysis, and
forecasting capabilities.

Author: Applied Time Series Analysis Assignment
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import io
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')

# Time series analysis imports
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.api import OLS, add_constant
from statsmodels.tsa.ar_model import AutoReg
import statsmodels.api as sm

# Auto ARIMA
try:
    from pmdarima import auto_arima
    PMDARIMA_AVAILABLE = True
except ImportError:
    PMDARIMA_AVAILABLE = False
    st.warning("pmdarima not available. ARIMA auto-selection will use manual grid search.")

# Page configuration
st.set_page_config(
    page_title="European Power System Time Series Analysis Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #3498db;
        padding-bottom: 0.5rem;
    }
    .metric-container {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3498db;
    }
</style>
""", unsafe_allow_html=True)

OPSD_URL = "https://data.open-power-system-data.org/time_series/2019-06-05/time_series_60min_singleindex.csv"
LOCAL_OPSD_FILENAME = "time_series_60min_singleindex.csv"

def ensure_local_opsd_file(force_download: bool = False):
    """Download OPSD CSV locally with streaming to reduce repeated network costs."""
    if os.path.exists(LOCAL_OPSD_FILENAME) and not force_download:
        return True
    try:
        with st.spinner("Downloading OPSD dataset locally (this is large, one-time)..."):
            resp = requests.get(OPSD_URL, stream=True, timeout=60)
            resp.raise_for_status()
            total = int(resp.headers.get('content-length', 0))
            bytes_downloaded = 0
            progress = st.progress(0)
            with open(LOCAL_OPSD_FILENAME, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        bytes_downloaded += len(chunk)
                        if total > 0:
                            progress.progress(min(1.0, bytes_downloaded / total))
            progress.progress(1.0)
        return True
    except Exception as e:
        st.error(f"Failed to download OPSD data: {e}")
        return False

@st.cache_data(show_spinner=False)
def load_opsd_data(selected_column: str, subset_option: str, resample_rule: str):
    """
    Load OPSD time series data from URL, parse datetime, select one column, handle NaNs,
    and optionally resample to daily/monthly.
    Returns DataFrame with index as datetime and a single column named 'value'.
    """
    # Prefer local file to avoid repeated large downloads
    # Read selectively to reduce memory use. Try local usecols first, then URL (direct/chunked).
    usecols = ["utc_timestamp", selected_column]
    df = None
    # Attempt 1: local file
    try:
        if os.path.exists(LOCAL_OPSD_FILENAME):
            df = pd.read_csv(
                LOCAL_OPSD_FILENAME,
                usecols=usecols,
                parse_dates=["utc_timestamp"],
                infer_datetime_format=True,
                low_memory=True
            )
            st.info("Loaded OPSD data from local file.")
    except Exception:
        df = None
    # Attempt 2: direct URL
    if df is None:
        try:
            df = pd.read_csv(
                OPSD_URL,
                usecols=usecols,
                parse_dates=["utc_timestamp"],
                infer_datetime_format=True,
                low_memory=True
            )
        except Exception as e1:
            # Attempt 3: chunked URL
            try:
                chunks = pd.read_csv(
                    OPSD_URL,
                    usecols=usecols,
                    parse_dates=["utc_timestamp"],
                    infer_datetime_format=True,
                    chunksize=250_000,
                    low_memory=True
                )
                df = pd.concat(chunks, ignore_index=True)
            except Exception as e2:
                st.error(f"Failed to load OPSD data from URL: {e1}")
                st.error(f"Chunked read error: {e2}")
                st.info("Use the sidebar to download the dataset locally and retry.")
                return None

    # Keep only timestamp and the selected column if present
    if selected_column not in df.columns:
        st.error(f"Column '{selected_column}' not found in OPSD dataset.")
        return None

    df = df[["utc_timestamp", selected_column]].rename(columns={selected_column: "value"})
    df = df.set_index("utc_timestamp").sort_index()

    # Subset options
    if subset_option == "2018-2020":
        df = df.loc[(df.index >= "2018-01-01") & (df.index <= "2020-12-31")]
    elif subset_option == "2019-2020":
        df = df.loc[(df.index >= "2019-01-01") & (df.index <= "2020-12-31")]

    # Handle missing values: forward fill then interpolate if needed
    df["value"] = df["value"].astype(float)
    df["value"] = df["value"].ffill().bfill()

    # Optional resampling (also regularizes index)
    if resample_rule:
        agg = "mean"
        df = df.resample(resample_rule).agg({"value": agg})
        # Set/ensure fixed frequency and fill gaps if any
        try:
            df = df.asfreq(resample_rule)
        except Exception:
            pass
        df["value"] = df["value"].ffill().bfill()

    return df

def test_stationarity(series, title='Time Series'):
    """
    Test stationarity using ADF and KPSS tests.
    Returns results as a dictionary.
    """
    series_clean = series.dropna()
    # Guard against empty or too-short series
    if len(series_clean) < 10:
        return {
            'adf': {
                'statistic': np.nan,
                'p_value': np.nan,
                'critical_values': {},
                'is_stationary': None
            },
            'kpss': {
                'statistic': np.nan,
                'p_value': np.nan,
                'critical_values': {},
                'is_stationary': None
            }
        }

    # ADF Test
    adf_result = adfuller(series_clean)
    
    # KPSS Test
    kpss_result = kpss(series_clean, regression='c')
    
    return {
        'adf': {
            'statistic': adf_result[0],
            'p_value': adf_result[1],
            'critical_values': adf_result[4],
            'is_stationary': adf_result[1] < 0.05
        },
        'kpss': {
            'statistic': kpss_result[0],
            'p_value': kpss_result[1],
            'critical_values': kpss_result[3],
            'is_stationary': kpss_result[1] > 0.05
        }
    }

def plot_acf_pacf(series, lags=40):
    """
    Create ACF and PACF plots.
    """
    acf_values = acf(series.dropna(), nlags=lags, fft=False)
    pacf_values = pacf(series.dropna(), nlags=lags)
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Autocorrelation Function (ACF)', 'Partial Autocorrelation Function (PACF)'),
        vertical_spacing=0.1
    )
    
    # ACF plot
    fig.add_trace(
        go.Bar(x=list(range(len(acf_values))), y=acf_values, name='ACF'),
        row=1, col=1
    )
    
    # PACF plot
    fig.add_trace(
        go.Bar(x=list(range(len(pacf_values))), y=pacf_values, name='PACF'),
        row=2, col=1
    )
    
    # Add confidence intervals
    n = len(series.dropna())
    conf_int = 1.96 / np.sqrt(n)
    
    for i in range(2):
        fig.add_hline(y=conf_int, line_dash="dash", line_color="red", row=i+1, col=1)
        fig.add_hline(y=-conf_int, line_dash="dash", line_color="red", row=i+1, col=1)
    
    fig.update_layout(height=600, showlegend=False)
    fig.update_xaxes(title_text="Lag", row=2, col=1)
    fig.update_yaxes(title_text="ACF", row=1, col=1)
    fig.update_yaxes(title_text="PACF", row=2, col=1)
    
    return fig

def fit_arima_model(series, order=None, auto_select=True):
    """
    Fit ARIMA model with automatic order selection or manual specification.
    """
    try:
        if auto_select and PMDARIMA_AVAILABLE:
            model = auto_arima(series.dropna(), 
                             start_p=0, start_q=0,
                             max_p=5, max_q=5,
                             seasonal=False,
                             stepwise=True,
                             suppress_warnings=True,
                             error_action='ignore')
            order = model.order
            fitted_model = model
        else:
            if order is None:
                # Simple grid search for best order
                best_aic = np.inf
                best_order = (1, 1, 1)
                fitted_model = None
                
                for p in range(3):
                    for d in range(2):
                        for q in range(3):
                            try:
                                model = ARIMA(series.dropna(), order=(p, d, q))
                                temp_fitted = model.fit()
                                if temp_fitted.aic < best_aic:
                                    best_aic = temp_fitted.aic
                                    best_order = (p, d, q)
                                    fitted_model = temp_fitted
                            except:
                                continue
                order = best_order
            else:
                model = ARIMA(series.dropna(), order=order)
                fitted_model = model.fit()
        
        return fitted_model, order
        
    except Exception as e:
        st.error(f"ARIMA model fitting failed: {e}")
        return None, None

def fit_sarima_model(series, order=(1,1,1), seasonal_order=(1,1,1,132)):
    """
    Fit SARIMA model with specified orders.
    """
    try:
        model = SARIMAX(series.dropna(), 
                       order=order, 
                       seasonal_order=seasonal_order,
                       enforce_stationarity=False,
                       enforce_invertibility=False)
        fitted_model = model.fit(disp=False)
        return fitted_model
    except Exception as e:
        st.error(f"SARIMA model fitting failed: {e}")
        return None

def fit_exponential_smoothing(series, trend=None, seasonal=None, seasonal_periods=132):
    """
    Fit exponential smoothing models.
    """
    models = {}
    
    try:
        # Simple Exponential Smoothing
        models['Simple'] = ExponentialSmoothing(series.dropna()).fit()
    except:
        models['Simple'] = None
    
    try:
        # Holt's Linear
        models['Holt'] = ExponentialSmoothing(series.dropna(), trend='add').fit()
    except:
        models['Holt'] = None
    
    try:
        # Holt-Winters Additive
        models['Holt-Winters Additive'] = ExponentialSmoothing(
            series.dropna(), 
            trend='add', 
            seasonal='add', 
            seasonal_periods=seasonal_periods
        ).fit()
    except:
        models['Holt-Winters Additive'] = None
    
    try:
        # Holt-Winters Multiplicative
        models['Holt-Winters Multiplicative'] = ExponentialSmoothing(
            series.dropna(), 
            trend='add', 
            seasonal='mul', 
            seasonal_periods=seasonal_periods
        ).fit()
    except:
        models['Holt-Winters Multiplicative'] = None
    
    return models

def fit_regression_models(series):
    """
    Fit linear trend and autoregressive regression models.
    """
    models = {}
    series_clean = series.dropna()
    
    # Linear trend regression
    try:
        X = np.arange(len(series_clean)).reshape(-1, 1)
        X = add_constant(X)
        linear_model = OLS(series_clean.values, X).fit()
        models['Linear Trend'] = linear_model
    except:
        models['Linear Trend'] = None
    
    # Autoregressive models
    for p in [1, 2, 3]:
        try:
            ar_model = AutoReg(series_clean, lags=p).fit()
            models[f'AR({p})'] = ar_model
        except:
            models[f'AR({p})'] = None
    
    return models

def generate_forecasts(models, series, forecast_horizon=24):
    """
    Generate forecasts for all fitted models with best-effort confidence intervals.
    Supports statsmodels (ARIMA/SARIMA/Holt-Winters/AutoReg/OLS) and pmdarima.
    """
    forecasts = {}
    series_clean = series.dropna()

    def get_residuals_safely(m):
        # Try common residual attributes/methods
        cand = None
        for attr in ['resid', 'residuals']:
            if hasattr(m, attr):
                cand = getattr(m, attr)
                break
        if callable(cand):
            try:
                return pd.Series(cand())
            except Exception:
                pass
        if cand is not None:
            try:
                return pd.Series(cand)
            except Exception:
                pass
        # Fallback from fittedvalues
        fv = None
        if hasattr(m, 'fittedvalues'):
            fv_attr = getattr(m, 'fittedvalues')
            fv = fv_attr() if callable(fv_attr) else fv_attr
        if fv is not None:
            try:
                idx = series_clean.index[-len(fv):]
                return pd.Series(series_clean.loc[idx].values - np.asarray(fv), index=idx)
            except Exception:
                pass
        return pd.Series([])

    for model_name, model in models.items():
        if model is None:
            continue

        try:
            conf_int = None
            forecast = None

            # pmdarima models
            if 'pmdarima' in type(model).__module__:
                try:
                    forecast, conf = model.predict(n_periods=forecast_horizon, return_conf_int=True)
                    forecast = pd.Series(forecast)
                    conf_int = pd.DataFrame(conf, columns=['lower', 'upper'])
                except Exception:
                    forecast = pd.Series(model.predict(n_periods=forecast_horizon))
            # statsmodels SARIMAX/ARIMA results
            elif hasattr(model, 'get_forecast'):
                fc_res = model.get_forecast(steps=forecast_horizon)
                forecast = fc_res.predicted_mean
                try:
                    conf_int = fc_res.conf_int()
                except Exception:
                    conf_int = None
            # Holt-Winters / AutoReg / others with forecast()
            elif hasattr(model, 'forecast'):
                # statsmodels exposes forecast(steps) on many results classes
                forecast = pd.Series(model.forecast(steps=forecast_horizon))
            # Results that only have predict()
            elif hasattr(model, 'predict'):
                # Handle OLS linear trend by extending design matrix
                if isinstance(model, sm.regression.linear_model.RegressionResultsWrapper):
                    n = len(series_clean)
                    X_future = add_constant(np.arange(n, n + forecast_horizon).reshape(-1, 1))
                    forecast = pd.Series(model.predict(X_future))
                else:
                    # Generic predict by index position
                    start = len(series_clean)
                    end = start + forecast_horizon - 1
                    forecast = pd.Series(model.predict(start=start, end=end))

            # Build approximate CI if not available
            if conf_int is None and forecast is not None:
                residuals = get_residuals_safely(model)
                std_error = float(np.nanstd(residuals)) if len(residuals) else float(np.nanstd(series_clean - series_clean.shift(1)))
                conf_int = pd.DataFrame({
                    'lower': np.asarray(forecast) - 1.96 * std_error,
                    'upper': np.asarray(forecast) + 1.96 * std_error
                })

            if forecast is not None:
                forecasts[model_name] = {
                    'forecast': forecast,
                    'conf_int': conf_int
                }
        except Exception as e:
            st.warning(f"Forecast generation failed for {model_name}: {e}")
            continue

    return forecasts

def main():
    """
    Main Streamlit application.
    """
    # Header
    st.markdown('<h1 class="main-header">⚡ European Power System Time Series Analysis Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Series selection
    st.sidebar.subheader("Series Selection")
    default_series = "DE_load_actual_entsoe_transparency"
    series_input = st.sidebar.text_input("Time series column", value=default_series,
                                         help="Enter a column name from OPSD, e.g., DE_load_actual_entsoe_transparency")

    # Resampling
    resample = st.sidebar.selectbox("Resample Frequency", ["Hourly (H)", "Daily (D)", "Monthly (MS)"], index=0)
    resample_rule = {"Hourly (H)":"H", "Daily (D)":"D", "Monthly (MS)":"MS"}[resample]

    # Data subset selection
    data_subset = st.sidebar.selectbox(
        "Select Data Subset",
        ["Full", "2018-2020", "2019-2020"]
    )
    
    # Model selection
    st.sidebar.subheader("📊 Models to Fit")
    fit_arima = st.sidebar.checkbox("ARIMA", value=True)
    fit_sarima = st.sidebar.checkbox("SARIMA", value=True)
    fit_exponential = st.sidebar.checkbox("Exponential Smoothing", value=True)
    fit_regression = st.sidebar.checkbox("Regression Models", value=True)
    
    # Forecast horizon (based on frequency)
    if resample_rule == "H":
        forecast_horizon = st.sidebar.slider("Forecast Horizon (hours)", 24, 168, 72)
    elif resample_rule == "D":
        forecast_horizon = st.sidebar.slider("Forecast Horizon (days)", 7, 60, 28)
    else:
        forecast_horizon = st.sidebar.slider("Forecast Horizon (months)", 3, 24, 12)
    
    # Seasonal period for decomposition (adjustable)
    if resample_rule == "H":
        seasonal_period = st.sidebar.slider("Seasonal Period (hours)", 24, 8760, 24, help="Try 24 (daily), 168 (weekly), 8760 (yearly)")
    elif resample_rule == "D":
        seasonal_period = st.sidebar.slider("Seasonal Period (days)", 7, 400, 7, help="Try 7 (weekly) or ~365 (yearly)")
    else:
        seasonal_period = st.sidebar.slider("Seasonal Period (months)", 6, 24, 12, help="Try 12 for yearly seasonality")
    
    # Load data
    # Optional: user-triggered local download
    st.sidebar.subheader("Data File")
    force_dl = st.sidebar.button("Download OPSD dataset locally (one-time)")
    if force_dl or not os.path.exists(LOCAL_OPSD_FILENAME):
        ok = ensure_local_opsd_file(force_download=force_dl)
        if not ok:
            st.warning("Proceeding without local file; network fetch may be slow.")

    with st.spinner("Loading OPSD time series data..."):
        df = load_opsd_data(series_input, data_subset, resample_rule)
    
    if df is None:
        st.error("Failed to load data. Please check your internet connection or provide the data file.")
        return
    
    # df already subset in loader
    
    # Main content
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Data Overview", 
        "🔍 Stationarity & Decomposition", 
        "📊 ACF/PACF Analysis",
        "🤖 Models & Fits",
        "🔮 Forecasts",
        "📋 Additional Analytics"
    ])
    
    with tab1:
        st.markdown('<h2 class="section-header">Data Overview</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Raw time series plot
            fig = px.line(df, x=df.index, y='value', 
                         title=f'Time Series: {series_input}',
                         labels={'value': 'Value', 'index': 'Timestamp'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Summary statistics
            st.subheader("Summary Statistics")
            summary_stats = df['value'].describe()
            for stat, value in summary_stats.items():
                st.metric(stat.title(), f"{value:.2f}")
            
            st.subheader("Data Info")
            st.write(f"**Total observations:** {len(df)}")
            st.write(f"**Date range:** {df.index.min()} to {df.index.max()}")
            st.write(f"**Missing values:** {df['value'].isna().sum()}")
        
        # Data table
        st.subheader("Sample Data")
        st.dataframe(df.head(10))
    
    with tab2:
        st.markdown('<h2 class="section-header">Stationarity & Decomposition</h2>', unsafe_allow_html=True)
        
        # Stationarity tests
        st.subheader("Stationarity Tests")
        stationarity_results = test_stationarity(df['value'])
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Augmented Dickey-Fuller Test**")
            adf = stationarity_results['adf']
            st.write(f"Test Statistic: {adf['statistic']:.4f}")
            st.write(f"P-value: {adf['p_value']:.4f}")
            st.write(f"Stationary: {'Yes' if adf['is_stationary'] else 'No'}")
        
        with col2:
            st.markdown("**KPSS Test**")
            kpss = stationarity_results['kpss']
            st.write(f"Test Statistic: {kpss['statistic']:.4f}")
            st.write(f"P-value: {kpss['p_value']:.4f}")
            st.write(f"Stationary: {'Yes' if kpss['is_stationary'] else 'No'}")
        
        # Seasonal decomposition
        st.subheader("Seasonal Decomposition")
        
        decomposition_type = st.radio("Decomposition Type", ["Additive", "Multiplicative"])
        
        try:
            decomposition = seasonal_decompose(
                df['value'].dropna(), 
                model=decomposition_type.lower(),
                period=seasonal_period
            )
            
            # Create subplots for decomposition
            fig = make_subplots(
                rows=4, cols=1,
                subplot_titles=['Original', 'Trend', 'Seasonal', 'Residual'],
                vertical_spacing=0.05
            )
            
            # Original series
            fig.add_trace(
                go.Scatter(x=decomposition.observed.index, y=decomposition.observed, 
                          name='Original', line=dict(color='blue')),
                row=1, col=1
            )
            
            # Trend
            fig.add_trace(
                go.Scatter(x=decomposition.trend.index, y=decomposition.trend, 
                          name='Trend', line=dict(color='red')),
                row=2, col=1
            )
            
            # Seasonal
            fig.add_trace(
                go.Scatter(x=decomposition.seasonal.index, y=decomposition.seasonal, 
                          name='Seasonal', line=dict(color='green')),
                row=3, col=1
            )
            
            # Residual
            fig.add_trace(
                go.Scatter(x=decomposition.resid.index, y=decomposition.resid, 
                          name='Residual', line=dict(color='orange')),
                row=4, col=1
            )
            
            fig.update_layout(height=800, showlegend=False)
            fig.update_xaxes(title_text="Date", row=4, col=1)
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Decomposition failed: {e}")
        
        # Seasonal index
        st.subheader("Seasonal Index")
        try:
            if resample_rule == "H":
                seasonal_index = df.groupby(df.index.hour)['value'].mean()
                xlab, title_si = 'Hour of Day', 'Average Value by Hour of Day'
            elif resample_rule == "D":
                seasonal_index = df.groupby(df.index.dayofweek)['value'].mean()
                xlab, title_si = 'Day of Week (0=Mon)', 'Average Value by Day of Week'
            else:
                seasonal_index = df.groupby(df.index.month)['value'].mean()
                xlab, title_si = 'Month', 'Average Value by Month'

            fig = px.bar(x=seasonal_index.index, y=seasonal_index.values,
                        title=title_si,
                        labels={'x': xlab, 'y': 'Average'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Seasonal index calculation failed: {e}")
    
    with tab3:
        st.markdown('<h2 class="section-header">ACF/PACF Analysis</h2>', unsafe_allow_html=True)
        
        lags = st.slider("Number of lags to display", 10, 100, 40)
        
        try:
            acf_pacf_fig = plot_acf_pacf(df['value'], lags)
            st.plotly_chart(acf_pacf_fig, use_container_width=True)
        except Exception as e:
            st.error(f"ACF/PACF analysis failed: {e}")
    
    with tab4:
        st.markdown('<h2 class="section-header">Models & Fits</h2>', unsafe_allow_html=True)
        
        # Fit models based on selection
        models = {}
        
        if fit_arima:
            with st.spinner("Fitting ARIMA model..."):
                arima_model, arima_order = fit_arima_model(df['value'])
                if arima_model is not None:
                    models['ARIMA'] = arima_model
                    st.success(f"ARIMA model fitted with order {arima_order}")
        
        if fit_sarima:
            with st.spinner("Fitting SARIMA model..."):
                # Set seasonal order based on selected seasonal_period
                sarima_model = fit_sarima_model(df['value'], seasonal_order=(1,1,1, seasonal_period))
                if sarima_model is not None:
                    models['SARIMA'] = sarima_model
                    st.success("SARIMA model fitted")
        
        if fit_exponential:
            with st.spinner("Fitting exponential smoothing models..."):
                exp_models = fit_exponential_smoothing(df['value'], seasonal_periods=seasonal_period)
                models.update(exp_models)
                st.success("Exponential smoothing models fitted")
        
        if fit_regression:
            with st.spinner("Fitting regression models..."):
                reg_models = fit_regression_models(df['value'])
                models.update(reg_models)
                st.success("Regression models fitted")
        
        # Display model results
        for model_name, model in models.items():
            if model is None:
                continue
                
            with st.expander(f"📊 {model_name} Model"):
                try:
                    # Model summary
                    st.subheader("Model Summary")
                    if hasattr(model, 'summary'):
                        st.text(str(model.summary()))
                    else:
                        st.write(f"Model: {model_name}")
                        if hasattr(model, 'aic'):
                            st.write(f"AIC: {model.aic:.2f}")
                        if hasattr(model, 'bic'):
                            st.write(f"BIC: {model.bic:.2f}")
                    
                    # Fitted values plot
                    st.subheader("Model Fit")
                    try:
                        def to_sized_series(values, index_ref):
                            vals = values() if callable(values) else values
                            arr = np.asarray(vals)
                            idx = index_ref[-len(arr):]
                            return pd.Series(arr, index=idx)

                        fitted_values = None

                        # pmdarima model
                        if 'pmdarima' in type(model).__module__:
                            try:
                                fv = model.predict_in_sample()
                                fitted_values = to_sized_series(fv, df.index)
                            except Exception:
                                fitted_values = None
                        
                        # statsmodels results with fittedvalues
                        if fitted_values is None and hasattr(model, 'fittedvalues'):
                            fv_attr = getattr(model, 'fittedvalues')
                            fitted_values = to_sized_series(fv_attr, df.index)

                        # generic predict fallback
                        if fitted_values is None and hasattr(model, 'predict'):
                            try:
                                pred = model.predict()
                                fitted_values = to_sized_series(pred, df.index)
                            except Exception:
                                fitted_values = None
                        
                        if fitted_values is None:
                            raise RuntimeError("Could not obtain in-sample fitted values")
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=df.index, y=df['value'],
                            name='Actual', line=dict(color='blue')
                        ))
                        fig.add_trace(go.Scatter(
                            x=fitted_values.index, y=fitted_values,
                            name='Fitted', line=dict(color='red')
                        ))
                        fig.update_layout(
                            title=f'{model_name} Model Fit',
                            xaxis_title='Date',
                            yaxis_title='Sunspot Number',
                            height=400
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.warning(f"Could not plot fitted values: {e}")
                    
                    # Residuals analysis
                    st.subheader("Residuals Analysis")
                    try:
                        residuals = None
                        if hasattr(model, 'resid'):
                            residuals = getattr(model, 'resid')
                        elif hasattr(model, 'residuals'):
                            residuals = getattr(model, 'residuals')
                        if residuals is not None:
                            residuals = residuals() if callable(residuals) else residuals
                            residuals = pd.Series(np.asarray(residuals), index=fitted_values.index)
                        else:
                            # derive residuals from actual - fitted
                            residuals = (df['value'].loc[fitted_values.index] - fitted_values)
                        
                        # Residuals plot
                        fig = make_subplots(
                            rows=2, cols=2,
                            subplot_titles=['Residuals vs Time', 'Residuals Histogram', 
                                          'Q-Q Plot', 'ACF of Residuals'],
                            vertical_spacing=0.1
                        )
                        
                        # Residuals vs time
                        fig.add_trace(
                            go.Scatter(x=residuals.index, y=residuals, mode='lines',
                                     name='Residuals', line=dict(color='blue')),
                            row=1, col=1
                        )
                        
                        # Histogram
                        fig.add_trace(
                            go.Histogram(x=residuals, name='Residuals', nbinsx=30),
                            row=1, col=2
                        )
                        
                        # Q-Q plot
                        from scipy import stats
                        qq_data = stats.probplot(residuals.dropna(), dist="norm")
                        fig.add_trace(
                            go.Scatter(x=qq_data[0][0], y=qq_data[0][1], mode='markers',
                                     name='Q-Q Plot'),
                            row=2, col=1
                        )
                        
                        # ACF of residuals
                        acf_resid = acf(residuals.dropna(), nlags=20, fft=False)
                        fig.add_trace(
                            go.Bar(x=list(range(len(acf_resid))), y=acf_resid,
                                 name='ACF Residuals'),
                            row=2, col=2
                        )
                        
                        fig.update_layout(height=600, showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Ljung-Box test
                        try:
                            lb_stat, lb_pvalue = acorr_ljungbox(residuals.dropna(), lags=10, return_df=False)
                            st.write(f"Ljung-Box test p-value: {lb_pvalue[-1]:.4f}")
                            st.write(f"Residuals are {'not ' if lb_pvalue[-1] < 0.05 else ''}white noise")
                        except:
                            pass
                            
                    except Exception as e:
                        st.warning(f"Residuals analysis failed: {e}")
                
                except Exception as e:
                    st.error(f"Error displaying {model_name} results: {e}")
    
    with tab5:
        st.markdown('<h2 class="section-header">Forecasts</h2>', unsafe_allow_html=True)
        
        if models:
            with st.spinner("Generating forecasts..."):
                forecasts = generate_forecasts(models, df['value'], forecast_horizon)
            
            if forecasts:
                # Multi-model forecast comparison
                st.subheader("Multi-Model Forecast Comparison")
                
                fig = go.Figure()
                
                # Add actual data
                fig.add_trace(go.Scatter(
                    x=df.index, y=df['value'],
                    name='Actual', line=dict(color='blue', width=2)
                ))
                
                # Add forecasts
                colors = ['red', 'green', 'orange', 'purple', 'brown', 'pink']
                for i, (model_name, forecast_data) in enumerate(forecasts.items()):
                    color = colors[i % len(colors)]
                    
                    # Forecast values
                    # Forecast index based on resample frequency
                    if resample_rule == "H":
                        start = df.index[-1] + pd.DateOffset(hours=1)
                        freq = "H"
                    elif resample_rule == "D":
                        start = df.index[-1] + pd.DateOffset(days=1)
                        freq = "D"
                    else:
                        start = df.index[-1] + pd.DateOffset(months=1)
                        freq = "MS"
                    forecast_dates = pd.date_range(start=start, periods=len(forecast_data['forecast']), freq=freq)
                    
                    fig.add_trace(go.Scatter(
                        x=forecast_dates, y=forecast_data['forecast'],
                        name=f'{model_name} Forecast',
                        line=dict(color=color, dash='dash')
                    ))
                    
                    # Confidence intervals
                    if 'conf_int' in forecast_data:
                        conf_int = forecast_data['conf_int']
                        # Check if conf_int has the expected column names
                        if hasattr(conf_int, 'columns'):
                            upper_col = 'upper' if 'upper' in conf_int.columns else conf_int.columns[1] if len(conf_int.columns) > 1 else None
                            lower_col = 'lower' if 'lower' in conf_int.columns else conf_int.columns[0] if len(conf_int.columns) > 0 else None
                        else:
                            upper_col = 'upper' if 'upper' in conf_int else None
                            lower_col = 'lower' if 'lower' in conf_int else None
                        
                        if upper_col and lower_col:
                            fig.add_trace(go.Scatter(
                                x=forecast_dates, y=conf_int[upper_col],
                                fill=None, mode='lines',
                                line=dict(color=color, width=0),
                                showlegend=False
                            ))
                            fig.add_trace(go.Scatter(
                                x=forecast_dates, y=conf_int[lower_col],
                                fill='tonexty', mode='lines',
                                line=dict(color=color, width=0),
                                name=f'{model_name} 95% CI',
                                opacity=0.3
                            ))
                
                fig.update_layout(
                    title='Sunspot Number Forecasts',
                    xaxis_title='Date',
                    yaxis_title='Sunspot Number',
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Individual model forecasts
                st.subheader("Individual Model Forecasts")
                
                for model_name, forecast_data in forecasts.items():
                    with st.expander(f"🔮 {model_name} Forecast Details"):
                        forecast_df = pd.DataFrame({
                            'Date': forecast_dates,
                            'Forecast': forecast_data['forecast']
                        })
                        
                        if 'conf_int' in forecast_data:
                            conf_int = forecast_data['conf_int']
                            if hasattr(conf_int, 'columns'):
                                lower_col = 'lower' if 'lower' in conf_int.columns else conf_int.columns[0] if len(conf_int.columns) > 0 else None
                                upper_col = 'upper' if 'upper' in conf_int.columns else conf_int.columns[1] if len(conf_int.columns) > 1 else None
                            else:
                                lower_col = 'lower' if 'lower' in conf_int else None
                                upper_col = 'upper' if 'upper' in conf_int else None
                            
                            if lower_col and upper_col:
                                forecast_df['Lower_CI'] = conf_int[lower_col]
                                forecast_df['Upper_CI'] = conf_int[upper_col]
                        
                        st.dataframe(forecast_df)
            else:
                st.warning("No forecasts could be generated for the selected models.")
        else:
            st.info("Please select and fit models in the 'Models & Fits' tab first.")
    
    with tab6:
        st.markdown('<h2 class="section-header">Additional Analytics</h2>', unsafe_allow_html=True)
        
        # Rolling statistics
        st.subheader("Rolling Statistics")
        
        # Choose a reasonable default window across frequencies
        if resample_rule == "H":
            window = st.slider("Rolling window (hours)", 24, 720, 168)
        elif resample_rule == "D":
            window = st.slider("Rolling window (days)", 7, 180, 30)
        else:
            window = st.slider("Rolling window (months)", 6, 120, 12)
        
        rolling_mean = df['value'].rolling(window=window).mean()
        rolling_std = df['value'].rolling(window=window).std()
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=[f'Rolling Mean ({window})', f'Rolling Standard Deviation ({window})'],
            vertical_spacing=0.1
        )
        
        fig.add_trace(
            go.Scatter(x=df.index, y=rolling_mean, name='Rolling Mean'),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=df.index, y=rolling_std, name='Rolling Std'),
            row=2, col=1
        )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Variance tests
        st.subheader("Variance Tests")
        
        # Split data into two periods and test for variance equality
        mid_point = len(df) // 2
        period1 = df['value'].iloc[:mid_point]
        period2 = df['value'].iloc[mid_point:]
        
        from scipy.stats import levene, bartlett
        
        try:
            levene_stat, levene_p = levene(period1.dropna(), period2.dropna())
            bartlett_stat, bartlett_p = bartlett(period1.dropna(), period2.dropna())
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Levene Test (Equal Variances)**")
                st.write(f"Statistic: {levene_stat:.4f}")
                st.write(f"P-value: {levene_p:.4f}")
                st.write(f"Equal variances: {'Yes' if levene_p > 0.05 else 'No'}")
            
            with col2:
                st.write("**Bartlett Test (Equal Variances)**")
                st.write(f"Statistic: {bartlett_stat:.4f}")
                st.write(f"P-value: {bartlett_p:.4f}")
                st.write(f"Equal variances: {'Yes' if bartlett_p > 0.05 else 'No'}")
        except Exception as e:
            st.warning(f"Variance tests failed: {e}")
        
        # Load-specific extra: Hour-of-day profile (only for hourly data)
        st.subheader("Daily Profile (Hourly)")
        if resample_rule == "H":
            try:
                hourly_profile = df.groupby(df.index.hour)["value"].mean()
                fig = px.bar(x=hourly_profile.index, y=hourly_profile.values,
                             title="Average Hourly Profile", labels={"x":"Hour","y":"Average"})
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Hourly profile failed: {e}")

if __name__ == "__main__":
    main()
