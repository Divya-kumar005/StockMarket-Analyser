import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import weibull_min, lognorm, norm
import seaborn as sns
from matplotlib.gridspec import GridSpec
import streamlit as st
from io import BytesIO

class WeibullStockAnalyzer:
    def __init__(self, data_path=None, dataframe=None):
        if dataframe is not None:
            self.data = dataframe
        elif data_path is not None:
            self.data = pd.read_csv(data_path)
        else:
            raise ValueError("Either data_path or dataframe must be provided")
        
        # Clean up scientific notation in numeric columns
        for col in self.data.select_dtypes(include=[np.number]).columns:
            try:
                if self.data[col].dtype == 'float64' or self.data[col].dtype == 'int64':
                    self.data[col] = pd.to_numeric(self.data[col], errors='coerce')
            except:
                pass
        
        # Convert Date column to datetime if present
        if 'Date' in self.data.columns:
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            self.data['Year'] = self.data['Date'].dt.year
            
        # Calculate daily returns if Close column exists
        if 'Close' in self.data.columns:
            self.data['Daily_Return'] = self.data['Close'].pct_change()
        
        # Clean up data
        self.prepare_data()
    
    def prepare_data(self):
        """Prepare and clean the data for analysis."""
        self.data = self.data.dropna()
        
        if 'Close' in self.data.columns:
            self.data['Log_Return'] = np.log(self.data['Close'] / self.data['Close'].shift(1))
            self.data['Abs_Log_Return'] = np.abs(self.data['Log_Return'])
        
        if 'Close' in self.data.columns and 'Open' in self.data.columns:
            self.data['Price_Change'] = np.abs(self.data['Close'] - self.data['Open'])
            self.data['Price_Change_Pct'] = self.data['Price_Change'] / self.data['Open'] * 100
    
    def fit_weibull_to_returns(self, return_type='Abs_Log_Return'):
        """Fit Weibull distribution to the specified return type."""
        if return_type not in self.data.columns:
            raise ValueError(f"{return_type} not found in data")
        
        data_for_fit = self.data[return_type].dropna()
        data_for_fit = data_for_fit[data_for_fit > 0]
        
        shape, loc, scale = stats.weibull_min.fit(data_for_fit, floc=0)
        
        return shape, scale
    
    def calculate_risk_metrics(self, shape, scale, confidence=0.95):
        """Calculate various risk metrics based on Weibull distribution parameters."""
        var = stats.weibull_min.ppf(confidence, shape, scale=scale)
        
        def expected_shortfall(confidence, shape, scale):
            var_value = stats.weibull_min.ppf(confidence, shape, scale=scale)
            es = scale * np.exp(np.log(1-confidence)/shape) * (1 + 1/shape)
            return es
        
        es = expected_shortfall(confidence, shape, scale)
        median = stats.weibull_min.median(shape, scale=scale)
        
        if shape > 1:
            mode = scale * ((shape - 1) / shape) ** (1 / shape)
        else:
            mode = 0
        
        mean = stats.weibull_min.mean(shape, scale=scale)
        variance = stats.weibull_min.var(shape, scale=scale)
        cv = np.sqrt(variance) / mean if mean > 0 else np.nan
        
        return {
            'shape': shape,
            'scale': scale, 
            'var': var,
            'expected_shortfall': es,
            'median': median,
            'mode': mode,
            'mean': mean,
            'variance': variance,
            'cv': cv
        }
    
    def plot_weibull_fit(self, return_type='Abs_Log_Return', bins=50):
        """Plot the histogram of returns and the fitted Weibull PDF."""
        if return_type not in self.data.columns:
            raise ValueError(f"{return_type} not found in data")
        
        data_for_plot = self.data[return_type].dropna()
        data_for_plot = data_for_plot[data_for_plot > 0]
        shape, scale = self.fit_weibull_to_returns(return_type)
        
        fig = plt.figure(figsize=(15, 10))
        gs = GridSpec(2, 1, height_ratios=[2, 1])
        
        ax1 = fig.add_subplot(gs[0])
        hist, bins, _ = ax1.hist(data_for_plot, bins=bins, density=True, alpha=0.6, 
                                color='skyblue', label=f'{return_type} Histogram')
        
        x = np.linspace(0, data_for_plot.max(), 1000)
        pdf = stats.weibull_min.pdf(x, shape, scale=scale)
        ax1.plot(x, pdf, 'r-', linewidth=2, label=f'Weibull PDF (shape={shape:.4f}, scale={scale:.4f})')
        
        ax1.set_title(f'Weibull Distribution Fit to {return_type}', fontsize=14)
        ax1.set_xlabel(return_type, fontsize=12)
        ax1.set_ylabel('Density', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(gs[1])
        theoretical_quantiles = np.linspace(0.01, 0.99, len(data_for_plot))
        theoretical_values = stats.weibull_min.ppf(theoretical_quantiles, shape, scale=scale)
        observed_values = np.sort(data_for_plot.values)
        
        ax2.scatter(theoretical_values, observed_values, alpha=0.6)
        min_val = min(theoretical_values.min(), observed_values.min())
        max_val = max(theoretical_values.max(), observed_values.max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--')
        
        ax2.set_title('Q-Q Plot', fontsize=14)
        ax2.set_xlabel('Theoretical Quantiles', fontsize=12)
        ax2.set_ylabel('Sample Quantiles', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_price_volatility(self):
        """Plot the stock price and volatility over time."""
        if 'Date' not in self.data.columns or 'Close' not in self.data.columns:
            raise ValueError("Data must contain 'Date' and 'Close' columns")
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        ax1.plot(self.data['Date'], self.data['Close'], color='blue')
        ax1.set_title('Stock Price', fontsize=14)
        ax1.set_ylabel('Close Price', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        self.data['Rolling_Volatility'] = self.data['Log_Return'].rolling(window=20).std() * np.sqrt(252)
        ax2.plot(self.data['Date'], self.data['Rolling_Volatility'], color='red')
        ax2.set_title('Historical Volatility (20-day window, annualized)', fontsize=14)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('Volatility', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def calculate_weibull_volatility(self, window=20):
        """Calculate volatility using Weibull parameters over a rolling window."""
        result = []
        
        for i in range(window, len(self.data)):
            window_data = self.data.iloc[i-window:i]
            try:
                returns = window_data['Abs_Log_Return'].dropna()
                returns = returns[returns > 0]
                
                if len(returns) > 10:
                    shape, scale = self.fit_weibull_to_returns(return_type='Abs_Log_Return')
                    weibull_vol = scale * np.sqrt(252)
                    
                    result.append({
                        'Date': self.data.iloc[i]['Date'],
                        'Weibull_Volatility': weibull_vol,
                        'Shape': shape,
                        'Scale': scale
                    })
            except:
                continue
        
        return pd.DataFrame(result)
    
    def plot_drawdowns(self):
        """Plot the drawdowns of the stock."""
        if 'Close' not in self.data.columns:
            raise ValueError("Data must contain 'Close' column")
        
        self.data['Peak'] = self.data['Close'].cummax()
        self.data['Drawdown'] = (self.data['Close'] / self.data['Peak'] - 1) * 100
        
        fig, ax = plt.subplots(figsize=(15, 6))
        ax.fill_between(self.data['Date'], self.data['Drawdown'], 0, color='red', alpha=0.3)
        ax.plot(self.data['Date'], self.data['Drawdown'], color='red', alpha=0.5)
        
        ax.set_title('Stock Drawdowns', fontsize=14)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Drawdown (%)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=self.data['Drawdown'].min() * 1.1, top=1)
        
        plt.tight_layout()
        return fig
    
    def analyze_return_distribution(self, return_type='Daily_Return'):
        """Compare the empirical return distribution to normal and Weibull distributions."""
        if return_type not in self.data.columns:
            raise ValueError(f"{return_type} not found in data")
        
        returns = self.data[return_type].dropna()
        fig, axs = plt.subplots(2, 2, figsize=(15, 12))
        
        sns.histplot(returns, kde=True, ax=axs[0, 0], color='skyblue')
        axs[0, 0].set_title(f'Distribution of {return_type}', fontsize=12)
        
        stats.probplot(returns, dist="norm", plot=axs[0, 1])
        axs[0, 1].set_title('Q-Q Plot (Normal)', fontsize=12)
        
        axs[1, 0].plot(self.data['Date'], returns, color='blue', alpha=0.6)
        axs[1, 0].set_title(f'{return_type} Over Time', fontsize=12)
        axs[1, 0].set_xlabel('Date', fontsize=10)
        axs[1, 0].set_ylabel(return_type, fontsize=10)
        
        pd.plotting.autocorrelation_plot(returns, ax=axs[1, 1])
        axs[1, 1].set_title('Autocorrelation of Returns', fontsize=12)
        
        plt.tight_layout()
        
        stats_dict = {
            'Mean': returns.mean(),
            'Median': returns.median(),
            'Std Dev': returns.std(),
            'Skewness': stats.skew(returns),
            'Kurtosis': stats.kurtosis(returns),
            'Jarque-Bera': stats.jarque_bera(returns)[0],
            'JB p-value': stats.jarque_bera(returns)[1]
        }
        
        if all(returns >= 0) or return_type.startswith('Abs_'):
            data_for_weibull = returns[returns > 0]
            if len(data_for_weibull) > 10:
                shape, loc, scale = stats.weibull_min.fit(data_for_weibull, floc=0)
                stats_dict['Weibull Shape'] = shape
                stats_dict['Weibull Scale'] = scale
        
        return fig, pd.Series(stats_dict)
    
    def compare_distributions(self, year=None):
        """Compare Weibull, Lognormal and Normal distributions for returns."""
        if year is None:
            returns = self.data['Daily_Return'].dropna()
        else:
            returns = self.data[self.data['Year'] == year]['Daily_Return'].dropna()
        
        if len(returns) < 2:
            return None, None, None
        
        # Fit distributions
        weib_params = weibull_min.fit(returns - returns.min() + 0.00001)
        log_params = lognorm.fit(returns[returns > 0], floc=0) if len(returns[returns > 0]) > 0 else None
        norm_params = norm.fit(returns)
        
        # Generate PDFs
        x = np.linspace(returns.min(), returns.max(), 100)
        weib_pdf = weibull_min.pdf(x - returns.min() + 0.00001, *weib_params)
        log_pdf = lognorm.pdf(x, *log_params) if log_params else None
        norm_pdf = norm.pdf(x, *norm_params)
        
        # Create comparison plot
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(returns, kde=False, bins=30, stat="density", color="lightgray", label="Returns Histogram")
        ax.plot(x, weib_pdf, 'r-', label='Weibull Fit')
        if log_pdf is not None:
            ax.plot(x, log_pdf, 'g-', label='Lognormal Fit')
        ax.plot(x, norm_pdf, 'b-', label='Normal Fit')
        ax.set_title("Return Distribution Fit")
        ax.set_xlabel("Return")
        ax.legend()
        
        # Calculate fit statistics
        def calc_log_likelihood(pdf_func, data):
            pdf_vals = pdf_func(data)
            pdf_vals = np.where(pdf_vals == 0, 1e-10, pdf_vals)
            return np.sum(np.log(pdf_vals))
        
        def aic(ll, k):
            return 2 * k - 2 * ll
        
        weib_ll = calc_log_likelihood(lambda d: weibull_min.pdf(d - returns.min() + 0.00001, *weib_params), returns)
        log_ll = calc_log_likelihood(lambda d: lognorm.pdf(d, *log_params), returns[returns > 0]) if log_params else None
        norm_ll = calc_log_likelihood(lambda d: norm.pdf(d, *norm_params), returns)
        
        comparison = {
            "Distribution": ["Weibull", "Lognormal", "Normal"],
            "Log-Likelihood": [weib_ll, log_ll if log_ll else None, norm_ll],
            "AIC": [
                aic(weib_ll, len(weib_params)),
                aic(log_ll, len(log_params)) if log_ll else None,
                aic(norm_ll, 2)
            ]
        }
        
        return fig, pd.DataFrame(comparison), (weib_params, log_params, norm_params)
    
    def simulate_future_returns(self, weib_params, days=252):
        """Simulate future returns using Weibull distribution."""
        simulated_returns = weibull_min.rvs(*weib_params, size=days)
        return simulated_returns
    
    def run_full_analysis(self):
        """Run a comprehensive analysis and return a summary of results."""
        results = {}
        results['basic_stats'] = self.data['Close'].describe()
        
        try:
            shape, scale = self.fit_weibull_to_returns('Abs_Log_Return')
            results['weibull_params'] = {'shape': shape, 'scale': scale}
            results['risk_metrics'] = self.calculate_risk_metrics(shape, scale, confidence=0.95)
        except:
            results['weibull_params'] = None
            results['risk_metrics'] = None
        
        return results

def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(
        page_title="Advanced Weibull Stock Analyzer", 
        layout="wide", 
        page_icon="📈"
    )
    
    st.title("📈 Advanced Weibull Stock Analyzer")
    st.markdown("""
    This app analyzes stock price data using the Weibull distribution to model return volatility 
    and calculate risk metrics like Value at Risk (VaR) and Expected Shortfall.
    """)
    
    with st.sidebar:
        st.header("ℹ️ About This App")
        st.markdown("""
        - **Weibull Distribution** is used for modeling return distributions due to its flexibility.
        - It can capture skewness and tail behavior better than the Normal distribution.
        - This app fits **Weibull, Lognormal, and Normal** to your stock return data and compares them.
        - Simulates future return distribution based on best fit.
        """)
    
    st.sidebar.header("Upload Data")
    uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            
            # Initialize analyzer
            analyzer = WeibullStockAnalyzer(dataframe=data)
            
            st.sidebar.success("Data loaded successfully!")
            
            # Show raw data
            if st.sidebar.checkbox("Show raw data"):
                st.subheader("Raw Data")
                st.write(data.head())
            
            # Analysis options
            st.sidebar.header("Analysis Options")
            analysis_type = st.sidebar.selectbox(
                "Select Analysis Type",
                ["Full Analysis", "Weibull Fit", "Price & Volatility", 
                 "Drawdowns", "Return Distribution", "Distribution Comparison", "Future Simulation"]
            )
            
            if analysis_type == "Full Analysis":
                st.header("Comprehensive Stock Analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Basic Statistics")
                    basic_stats = analyzer.data['Close'].describe()
                    st.dataframe(basic_stats)
                
                with col2:
                    st.subheader("Weibull Analysis")
                    try:
                        shape, scale = analyzer.fit_weibull_to_returns('Abs_Log_Return')
                        metrics = analyzer.calculate_risk_metrics(shape, scale)
                        
                        st.write(f"**Shape Parameter:** {shape:.4f}")
                        st.write(f"**Scale Parameter:** {scale:.4f}")
                        st.write(f"**95% Value at Risk:** {metrics['var']:.4f}")
                        st.write(f"**Expected Shortfall:** {metrics['expected_shortfall']:.4f}")
                        st.write(f"**Mean:** {metrics['mean']:.4f}")
                        st.write(f"**Volatility (CV):** {metrics['cv']:.4f}")
                    except Exception as e:
                        st.error(f"Could not perform Weibull analysis: {str(e)}")
                
                st.subheader("Visualizations")
                
                fig1 = analyzer.plot_weibull_fit('Abs_Log_Return')
                st.pyplot(fig1)
                
                fig2 = analyzer.plot_price_volatility()
                st.pyplot(fig2)
                
                fig3 = analyzer.plot_drawdowns()
                st.pyplot(fig3)
            
            elif analysis_type == "Weibull Fit":
                st.header("Weibull Distribution Fit")
                
                return_type = st.selectbox(
                    "Select Return Type",
                    ['Abs_Log_Return', 'Daily_Return', 'Log_Return', 'Price_Change_Pct'],
                    index=0
                )
                
                bins = st.slider("Number of bins", 20, 100, 50)
                
                try:
                    fig = analyzer.plot_weibull_fit(return_type, bins)
                    st.pyplot(fig)
                    
                    shape, scale = analyzer.fit_weibull_to_returns(return_type)
                    metrics = analyzer.calculate_risk_metrics(shape, scale)
                    
                    st.subheader("Weibull Parameters")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Shape Parameter", f"{shape:.4f}")
                        st.metric("Scale Parameter", f"{scale:.4f}")
                        st.metric("Mean", f"{metrics['mean']:.4f}")
                    
                    with col2:
                        st.metric("95% Value at Risk", f"{metrics['var']:.4f}")
                        st.metric("Expected Shortfall", f"{metrics['expected_shortfall']:.4f}")
                        st.metric("Volatility (CV)", f"{metrics['cv']:.4f}")
                    
                except Exception as e:
                    st.error(f"Error in Weibull fitting: {str(e)}")
            
            elif analysis_type == "Price & Volatility":
                st.header("Price and Volatility Analysis")
                
                fig = analyzer.plot_price_volatility()
                st.pyplot(fig)
                
                st.subheader("Weibull Volatility Over Time")
                window = st.slider("Rolling window size", 10, 60, 20)
                
                try:
                    vol_df = analyzer.calculate_weibull_volatility(window)
                    
                    fig, ax = plt.subplots(figsize=(15, 5))
                    ax.plot(vol_df['Date'], vol_df['Weibull_Volatility'], color='green')
                    ax.set_title(f'Weibull Volatility Estimate ({window}-day window, annualized)')
                    ax.set_xlabel('Date')
                    ax.set_ylabel('Volatility')
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
                    
                    st.write("Recent Volatility Estimates:")
                    st.dataframe(vol_df.tail(10))
                except Exception as e:
                    st.error(f"Could not calculate Weibull volatility: {str(e)}")
            
            elif analysis_type == "Drawdowns":
                st.header("Drawdown Analysis")
                
                fig = analyzer.plot_drawdowns()
                st.pyplot(fig)
                
                max_drawdown = analyzer.data['Drawdown'].min()
                st.metric("Maximum Drawdown", f"{max_drawdown:.2f}%")
            
            elif analysis_type == "Return Distribution":
                st.header("Return Distribution Analysis")
                
                return_type = st.selectbox(
                    "Select Return Type",
                    ['Daily_Return', 'Log_Return', 'Abs_Log_Return', 'Price_Change_Pct'],
                    index=0
                )
                
                fig, stats = analyzer.analyze_return_distribution(return_type)
                st.pyplot(fig)
                
                st.subheader("Statistical Properties")
                st.dataframe(stats)
            
            elif analysis_type == "Distribution Comparison":
                st.header("Distribution Comparison Analysis")
                
                if 'Year' not in analyzer.data.columns:
                    st.warning("No year column found in data. Using all data for comparison.")
                    year = None
                else:
                    year = st.selectbox(
                        "Select Year to Analyze",
                        sorted(analyzer.data['Year'].unique()),
                        index=len(analyzer.data['Year'].unique())-1
                    )
                
                fig, comparison_df, params = analyzer.compare_distributions(year)
                if fig is not None:
                    st.pyplot(fig)
                    st.subheader("Fit Metrics Comparison")
                    st.dataframe(comparison_df)
                else:
                    st.warning("Not enough data to perform comparison.")
            
            elif analysis_type == "Future Simulation":
                st.header("Future Return Simulation")
                
                # First get the Weibull parameters
                try:
                    fig, comparison_df, params = analyzer.compare_distributions()
                    weib_params, _, _ = params
                    
                    days = st.slider("Number of days to simulate", 10, 500, 252)
                    future_year = st.number_input("Enter future year for labeling", 
                                                min_value=analyzer.data['Date'].dt.year.max() + 1, 
                                                step=1)
                    
                    simulated_returns = analyzer.simulate_future_returns(weib_params, days)
                    
                    st.write(f"**Simulated Returns for {future_year}:**")
                    st.write(f"📉 Min: {simulated_returns.min():.4f} | 📈 Max: {simulated_returns.max():.4f} | 📊 Mean: {simulated_returns.mean():.4f}")
                    
                    fig_sim, ax_sim = plt.subplots(figsize=(10, 6))
                    ax_sim.hist(simulated_returns, bins=30, color='orange', edgecolor='black')
                    ax_sim.set_title(f"Simulated Daily Returns for {future_year}")
                    ax_sim.set_xlabel("Simulated Return")
                    st.pyplot(fig_sim)
                    
                except Exception as e:
                    st.error(f"Could not perform simulation: {str(e)}")
            
            # Download results
            st.sidebar.header("Export Results")
            if st.sidebar.button("Generate Report"):
                try:
                    # Create a simple text report
                    report = ["Weibull Stock Analysis Report", "="*30, ""]
                    
                    # Basic stats
                    report.append("Basic Statistics:")
                    report.append(str(analyzer.data['Close'].describe()))
                    report.append("")
                    
                    # Weibull params
                    try:
                        shape, scale = analyzer.fit_weibull_to_returns('Abs_Log_Return')
                        metrics = analyzer.calculate_risk_metrics(shape, scale)
                        
                        report.append("Weibull Parameters:")
                        report.append(f"Shape: {shape:.4f}")
                        report.append(f"Scale: {scale:.4f}")
                        report.append("")
                        
                        report.append("Risk Metrics:")
                        report.append(f"95% Value at Risk: {metrics['var']:.4f}")
                        report.append(f"Expected Shortfall: {metrics['expected_shortfall']:.4f}")
                        report.append(f"Mean: {metrics['mean']:.4f}")
                        report.append(f"Volatility (CV): {metrics['cv']:.4f}")
                    except:
                        report.append("Could not calculate Weibull parameters")
                    
                    # Convert to bytes for download
                    report_text = "\n".join(report)
                    report_bytes = BytesIO(report_text.encode())
                    
                    st.sidebar.download_button(
                        label="Download Report",
                        data=report_bytes,
                        file_name="weibull_analysis_report.txt",
                        mime="text/plain"
                    )
                except Exception as e:
                    st.sidebar.error(f"Error generating report: {str(e)}")
        
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
    else:
        st.info("Please upload a CSV file to begin analysis")
        st.markdown("""
        ### Expected Data Format
        Your CSV file should contain at least the following columns:
        - `Date`: Date of observation (YYYY-MM-DD format)
        - `Open`: Opening price
        - `Close`: Closing price
        
        Other optional columns that will be used if available:
        - `High`: Highest price during the period
        - `Low`: Lowest price during the period
        - `Volume`: Trading volume
        """)

if __name__ == "__main__":
    main()
