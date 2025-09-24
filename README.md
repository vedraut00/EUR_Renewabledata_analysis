# Sunspot Time Series Analysis Dashboard

A comprehensive Streamlit dashboard for analyzing monthly sunspot data from the Solar Influences Data Analysis Center (SIDC). This project covers all major topics in Applied Time Series Analysis including stationarity testing, seasonal decomposition, ARIMA/SARIMA modeling, exponential smoothing, regression analysis, and forecasting.

## Features

### 📊 Data Analysis
- **Data Loading**: Automatic download from SIDC website or local file support
- **Data Preprocessing**: DateTime indexing, missing value handling, data subsetting
- **Exploratory Analysis**: Summary statistics, time series visualization

### 🔍 Statistical Analysis
- **Stationarity Testing**: ADF and KPSS tests with results interpretation
- **Seasonal Decomposition**: Additive and multiplicative decomposition with adjustable periods
- **ACF/PACF Analysis**: Interactive autocorrelation and partial autocorrelation plots
- **Seasonal Indices**: Monthly average sunspot number analysis

### 🤖 Time Series Models
- **ARIMA Models**: Automatic order selection using pmdarima or manual specification
- **SARIMA Models**: Seasonal ARIMA with 11-year solar cycle consideration
- **Exponential Smoothing**: Simple, Holt's Linear, and Holt-Winters (additive/multiplicative)
- **Regression Models**: Linear trend and autoregressive (AR) models

### 🔮 Forecasting
- **Multi-Model Forecasting**: Compare forecasts from all fitted models
- **Confidence Intervals**: 95% confidence intervals for all forecasts
- **Interactive Visualization**: Zoomable and pannable forecast plots

### 📈 Additional Analytics
- **Rolling Statistics**: Moving averages and standard deviations
- **Variance Tests**: Levene and Bartlett tests for variance equality
- **Solar Cycle Analysis**: Peak and trough detection, cycle length statistics

## Installation

1. Clone or download this repository
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

2. Open your web browser and navigate to the URL shown in the terminal (typically `http://localhost:8501`)

3. Use the sidebar to configure:
   - Data subset selection (full dataset or recent periods)
   - Model types to fit (ARIMA, SARIMA, exponential smoothing, regression)
   - Forecast horizon (6-60 months)
   - Seasonal period for decomposition

4. Navigate through the tabs to explore different aspects of the analysis:
   - **Data Overview**: Raw data visualization and summary statistics
   - **Stationarity & Decomposition**: Statistical tests and seasonal analysis
   - **ACF/PACF Analysis**: Autocorrelation analysis for model identification
   - **Models & Fits**: Model fitting, diagnostics, and residual analysis
   - **Forecasts**: Multi-model forecasting with confidence intervals
   - **Additional Analytics**: Rolling statistics and solar cycle analysis

## Data Source

The sunspot data is automatically downloaded from:
https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.txt

The dataset contains monthly sunspot numbers from 1749 to present, with columns:
- `year`: Year
- `month`: Month (1-12)
- `decimal_year`: Decimal year
- `sunspot_number`: Monthly sunspot number
- `std_dev`: Standard deviation
- `n_obs`: Number of observations
- `provisional`: Provisional flag

## Technical Details

### Libraries Used
- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Plotly**: Interactive visualizations
- **Statsmodels**: Statistical modeling and time series analysis
- **pmdarima**: Automatic ARIMA model selection
- **SciPy**: Scientific computing and statistical tests
- **Requests**: HTTP library for data downloading

### Model Specifications
- **ARIMA**: Automatic order selection (0-5 for p, d, q)
- **SARIMA**: Seasonal order (1,1,1) with 132-month seasonal period (11-year cycle)
- **Exponential Smoothing**: Multiple variants with automatic parameter estimation
- **Regression**: Linear trend and AR(1), AR(2), AR(3) models

### Statistical Tests
- **ADF Test**: Augmented Dickey-Fuller test for stationarity
- **KPSS Test**: Kwiatkowski-Phillips-Schmidt-Shin test for stationarity
- **Ljung-Box Test**: Test for residual autocorrelation
- **Levene/Bartlett Tests**: Tests for variance equality

## Educational Value

This dashboard is designed for educational purposes and demonstrates:
- Complete time series analysis workflow
- Model selection and validation techniques
- Statistical testing and interpretation
- Interactive data visualization
- Professional dashboard development

## Troubleshooting

1. **Data Loading Issues**: If automatic download fails, save the data file as `sunspots_monthly.txt` in the project directory
2. **Model Convergence**: Some models may fail to converge with certain data subsets; try different time periods
3. **Memory Issues**: For very large datasets, use the data subset options in the sidebar
4. **Missing Dependencies**: Ensure all packages in `requirements.txt` are installed

## License

This project is created for educational purposes as part of an Applied Time Series Analysis assignment.
