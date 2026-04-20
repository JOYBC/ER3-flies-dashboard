import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from scipy import stats
import io
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="ER3 Flies Trading Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1e3c72, #2a5298);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding-bottom: 20px;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .zscore-positive {
        color: #00c853;
        font-weight: bold;
    }
    .zscore-negative {
        color: #ff1744;
        font-weight: bold;
    }
    .zscore-neutral {
        color: #ffc107;
        font-weight: bold;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a237e 0%, #283593 100%);
    }
    section[data-testid="stSidebar"] > div {
        background: linear-gradient(180deg, #1a237e 0%, #283593 100%);
    }
</style>
""", unsafe_allow_html=True)

# Function to generate sample data matching the Excel structure
def generate_sample_data(days=250):
    """Generate sample ER3 flies data matching the provided Excel structure"""
    np.random.seed(42)
    
    dates = pd.date_range(start='2023-03-28', periods=days, freq='B')
    
    # Base values for each fly (from the data provided)
    fly_means = [0.65, 0.08, 0.04, -0.04, -0.05, -0.06, -0.01, -0.02, 0.0, -0.02, 0.01, -0.01]
    fly_vols = [0.15, 0.04, 0.03, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.02, 0.01]
    
    # Generate correlated random walks
    base_random = np.random.randn(days, 12)
    
    # Create correlation structure - flies are correlated with decay
    corr_matrix = np.zeros((12, 12))
    for i in range(12):
        for j in range(12):
            corr_matrix[i, j] = np.exp(-0.3 * abs(i - j))
    
    # Apply correlation
    L = np.linalg.cholesky(corr_matrix)
    correlated_random = base_random @ L.T
    
    # Generate fly values
    fly_data = np.zeros((days, 12))
    for i in range(12):
        fly_data[:, i] = fly_means[i] + np.cumsum(correlated_random[:, i] * fly_vols[i] * 0.1)
    
    # Clip to reasonable ranges
    fly_data = np.clip(fly_data, -0.5, 1.5)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        **{f'{n} Fly': fly_data[:, i] for i, n in enumerate(
            ['1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th', '9th', '10th', '11th', '12th']
        )}
    })
    
    return df

# Function to calculate rolling statistics with 20-day window
def calculate_rolling_stats(df, window=20):
    """Calculate rolling mean, std, z-score, ATR for each fly"""
    fly_cols = [col for col in df.columns if 'Fly' in col and col not in ['1st Fly_20MA']]
    
    stats_dict = {}
    
    for col in fly_cols:
        fly_name = col.replace(' Fly', '')
        
        # Rolling statistics
        rolling_mean = df[col].rolling(window=window).mean()
        rolling_std = df[col].rolling(window=window).std()
        
        # Z-Score
        z_score = (df[col] - rolling_mean) / rolling_std
        
        # ATR (Average True Range) - simplified
        high_low = df[col].diff().abs()
        atr = high_low.rolling(window=window).mean()
        
        # Standard deviation bands
        stats_dict[f'{fly_name}_mean'] = rolling_mean
        stats_dict[f'{fly_name}_neg2_sd'] = rolling_mean - 2 * rolling_std
        stats_dict[f'{fly_name}_neg1_sd'] = rolling_mean - 1 * rolling_std
        stats_dict[f'{fly_name}_pos1_sd'] = rolling_mean + 1 * rolling_std
        stats_dict[f'{fly_name}_pos2_sd'] = rolling_mean + 2 * rolling_std
        stats_dict[f'{fly_name}_z_score'] = z_score
        stats_dict[f'{fly_name}_atr'] = atr
        stats_dict[f'{fly_name}_raw'] = df[col]
    
    stats_df = pd.DataFrame(stats_dict, index=df.index)
    stats_df['Date'] = df['Date']
    
    return stats_df

# Function to calculate R-squared for each fly vs 1st fly
def calculate_r_squared(df, window=20):
    """Calculate rolling R-squared of each fly against 1st fly"""
    fly_cols = [col for col in df.columns if 'Fly' in col]
    r_squared = {}
    
    for col in fly_cols[1:]:  # Skip 1st fly
        fly_name = col.replace(' Fly', '')
        rsq_list = []
        
        for i in range(len(df)):
            if i < window:
                rsq_list.append(np.nan)
            else:
                x = df['1st Fly'].iloc[i-window:i]
                y = df[col].iloc[i-window:i]
                
                # Remove NaN values
                mask = ~(np.isnan(x) | np.isnan(y))
                x_clean = x[mask]
                y_clean = y[mask]
                
                if len(x_clean) > 2:
                    slope, intercept, r_value, p_value, std_err = stats.linregress(x_clean, y_clean)
                    rsq_list.append(r_value**2)
                else:
                    rsq_list.append(np.nan)
        
        r_squared[f'{fly_name}'] = rsq_list
    
    rsq_df = pd.DataFrame(r_squared, index=df.index)
    rsq_df['Date'] = df['Date']
    
    return rsq_df

# Function to calculate correlation matrix
def calculate_correlation(df, window=20):
    """Calculate rolling and static correlation matrices"""
    fly_cols = [col for col in df.columns if 'Fly' in col]
    
    # Static correlation
    static_corr = df[fly_cols].corr()
    
    # Rename columns for cleaner display
    static_corr.columns = [col.replace(' Fly', '') for col in static_corr.columns]
    static_corr.index = [idx.replace(' Fly', '') for idx in static_corr.index]
    
    return static_corr

# Function to detect mean reversion signals
def detect_mean_reversion(stats_df, fly_name):
    """Detect mean reversion signals based on Z-score"""
    z_col = f'{fly_name}_z_score'
    raw_col = f'{fly_name}_raw'
    mean_col = f'{fly_name}_mean'
    
    if z_col not in stats_df.columns:
        return pd.DataFrame()
    
    signals = pd.DataFrame({
        'Date': stats_df['Date'],
        'Raw_Value': stats_df[raw_col],
        'Mean': stats_df[mean_col],
        'Z_Score': stats_df[z_col]
    })
    
    # Define signals
    signals['Signal'] = 'Neutral'
    signals.loc[signals['Z_Score'] > 2, 'Signal'] = 'Overbought'
    signals.loc[signals['Z_Score'] > 1.5, 'Signal'] = 'Slightly Overbought'
    signals.loc[signals['Z_Score'] < -2, 'Signal'] = 'Oversold'
    signals.loc[signals['Z_Score'] < -1.5, 'Signal'] = 'Slightly Oversold'
    
    # Mean reversion opportunity
    signals['Reversion_Opportunity'] = 'None'
    signals.loc[(signals['Z_Score'] > 1.5) & (signals['Z_Score'].shift(1) > signals['Z_Score']), 'Reversion_Opportunity'] = 'Short Opportunity'
    signals.loc[(signals['Z_Score'] < -1.5) & (signals['Z_Score'].shift(1) < signals['Z_Score']), 'Reversion_Opportunity'] = 'Long Opportunity'
    
    return signals

# Main application
def main():
    st.markdown('<h1 class="main-header">ER3 Flies Trading Dashboard</h1>', unsafe_allow_html=True)
    
    # Data loading section
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # File upload option
        uploaded_file = st.file_uploader(
            "Upload Excel File (Data_ER3.xlsx)",
            type=['xlsx'],
            help="Upload your ER3 data Excel file"
        )
        
        st.divider()
        
        # Parameters
        st.subheader("Parameters")
        ma_window = st.slider("Moving Average Window", min_value=5, max_value=60, value=20, step=5)
        z_threshold = st.slider("Z-Score Threshold", min_value=1.0, max_value=3.0, value=2.0, step=0.25)
        
        st.divider()
        
        # Fly selection
        st.subheader("Fly Selection")
        all_flies = ['1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th', '9th', '10th', '11th', '12th']
        selected_flies = st.multiselect(
            "Select Flies to Display",
            all_flies,
            default=['1st', '2nd', '3rd', '4th', '5th', '6th']
        )
        
        primary_fly = st.selectbox(
            "Primary Fly (for detailed view)",
            all_flies,
            index=0
        )
        
        st.divider()
        
        # Date range
        st.subheader("Date Range")
        
        # Load data first to set date range
        if uploaded_file:
            try:
                df = pd.read_excel(uploaded_file, sheet_name='Data_ER3')
                # Parse the complex Excel structure
                df = parse_excel_data(df)
            except Exception as e:
                st.error(f"Error reading file: {e}")
                df = generate_sample_data()
        else:
            df = generate_sample_data()
        
        min_date = df['Date'].min().date()
        max_date = df['Date'].max().date()
        
        date_range = st.date_input(
            "Select Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )
        
        st.divider()
        
        # View options
        st.subheader("View Options")
        show_bands = st.checkbox("Show Std Dev Bands", value=True)
        show_signals = st.checkbox("Show Mean Reversion Signals", value=True)
        show_20ma = st.checkbox("Show 20-Day MA", value=True)
    
    # Filter data by date range
    if len(date_range) == 2:
        start_date = pd.to_datetime(date_range[0])
        end_date = pd.to_datetime(date_range[1])
        df_filtered = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)].copy()
    else:
        df_filtered = df.copy()
    
    # Calculate statistics
    stats_df = calculate_rolling_stats(df_filtered, window=ma_window)
    rsq_df = calculate_r_squared(df_filtered, window=ma_window)
    corr_matrix = calculate_correlation(df_filtered)
    
    # Get latest values for metrics
    latest_idx = stats_df.index[-1]
    
    # Top metrics row
    st.markdown("## 📈 Key Metrics Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Primary fly Z-score
    primary_z = stats_df[f'{primary_fly}_z_score'].iloc[-1]
    z_class = "zscore-positive" if primary_z > 0 else ("zscore-negative" if primary_z < 0 else "zscore-neutral")
    
    with col1:
        st.metric(
            f"{primary_fly} Fly Z-Score",
            f"{primary_z:.2f}",
            delta=f"{primary_z - stats_df[f'{primary_fly}_z_score'].iloc[-2]:.2f}" if len(stats_df) > 1 else None
        )
    
    # Average Z-score of selected flies
    avg_z = np.nanmean([stats_df[f'{fly}_z_score'].iloc[-1] for fly in selected_flies])
    with col2:
        st.metric(
            "Avg Z-Score (Selected)",
            f"{avg_z:.2f}",
            delta="Above mean" if avg_z > 0 else "Below mean"
        )
    
    # Correlation with 1st fly
    if primary_fly != '1st':
        corr_val = corr_matrix.loc['1st', primary_fly]
        with col3:
            st.metric(
                f"Corr ({primary_fly} vs 1st)",
                f"{corr_val:.3f}",
                delta="Strong" if abs(corr_val) > 0.7 else "Moderate" if abs(corr_val) > 0.4 else "Weak"
            )
    else:
        with col3:
            st.metric("Corr (1st vs 1st)", "1.000", delta="Self")
    
    # R-squared value
    if primary_fly != '1st' and primary_fly in rsq_df.columns:
        rsq_val = rsq_df[primary_fly].iloc[-1]
        with col4:
            st.metric(
                f"R² ({primary_fly} vs 1st)",
                f"{rsq_val:.3f}",
                delta=f"{(rsq_val*100):.1f}% explained"
            )
    else:
        with col4:
            st.metric("R² (1st vs 1st)", "1.000", delta="100% explained")
    
    st.divider()
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Z-Score Comparison",
        "📈 Mean Reversion",
        "🔗 Correlation Matrix",
        "📉 R-Squared Analysis",
        "📋 Data Table"
    ])
    
    # Tab 1: Z-Score Comparison
    with tab1:
        st.markdown(f"### Z-Score Comparison ({ma_window}-Day Rolling Window)")
        
        # Z-Score time series plot
        fig_zscore = go.Figure()
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', 
                  '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9',
                  '#F0B27A', '#AED6F1']
        
        for i, fly in enumerate(selected_flies):
            z_col = f'{fly}_z_score'
            if z_col in stats_df.columns:
                fig_zscore.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[z_col],
                    mode='lines',
                    name=f'{fly} Fly',
                    line=dict(color=colors[i % len(colors)], width=2)
                ))
        
        # Add threshold lines
        fig_zscore.add_hline(y=z_threshold, line_dash="dash", line_color="red", 
                            annotation_text=f"+{z_threshold} σ", annotation_position="top left")
        fig_zscore.add_hline(y=-z_threshold, line_dash="dash", line_color="green",
                            annotation_text=f"-{z_threshold} σ", annotation_position="bottom left")
        fig_zscore.add_hline(y=0, line_dash="dot", line_color="gray")
        
        # Add shaded regions
        fig_zscore.add_hrect(y0=z_threshold, y1=3, fillcolor="red", opacity=0.1)
        fig_zscore.add_hrect(y0=-3, y1=-z_threshold, fillcolor="green", opacity=0.1)
        
        fig_zscore.update_layout(
            title=f"Z-Score Time Series ({ma_window}-Day Window)",
            xaxis_title="Date",
            yaxis_title="Z-Score",
            height=500,
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig_zscore, use_container_width=True)
        
        # Z-Score heatmap
        st.markdown("### Z-Score Distribution Heatmap")
        
        z_cols = [f'{fly}_z_score' for fly in selected_flies if f'{fly}_z_score' in stats_df.columns]
        if z_cols:
            z_data = stats_df[z_cols].T
            z_data.columns = stats_df['Date'].dt.strftime('%Y-%m-%d')
            z_data.index = [col.replace('_z_score', '') for col in z_data.index]
            
            fig_heatmap = go.Figure(data=go.Heatmap(
                z=z_data.values,
                x=z_data.columns[::5],  # Show every 5th date
                y=z_data.index,
                colorscale='RdYlGn_r',
                zmin=-3,
                zmax=3,
                hoverongaps=False
            ))
            
            fig_heatmap.update_layout(
                title="Z-Score Heatmap (Recent Period)",
                height=300,
                xaxis_title="Date",
                yaxis_title="Fly"
            )
            
            st.plotly_chart(fig_heatmap, use_container_width=True)
        
        # Latest Z-Scores bar chart
        st.markdown("### Current Z-Scores")
        
        latest_z = {fly: stats_df[f'{fly}_z_score'].iloc[-1] for fly in selected_flies 
                   if f'{fly}_z_score' in stats_df.columns}
        
        if latest_z:
            fig_bar = go.Figure()
            
            bar_colors = ['red' if v > z_threshold else ('green' if v < -z_threshold else 'gray') 
                         for v in latest_z.values()]
            
            fig_bar.add_trace(go.Bar(
                x=list(latest_z.keys()),
                y=list(latest_z.values()),
                marker_color=bar_colors
            ))
            
            fig_bar.add_hline(y=z_threshold, line_dash="dash", line_color="red")
            fig_bar.add_hline(y=-z_threshold, line_dash="dash", line_color="green")
            fig_bar.add_hline(y=0, line_dash="dot", line_color="gray")
            
            fig_bar.update_layout(
                title="Latest Z-Scores by Fly",
                xaxis_title="Fly",
                yaxis_title="Z-Score",
                height=350
            )
            
            st.plotly_chart(fig_bar, use_container_width=True)
    
    # Tab 2: Mean Reversion Analysis
    with tab2:
        st.markdown(f"### Mean Reversion Analysis - {primary_fly} Fly")
        
        # Detailed mean reversion chart for primary fly
        fig_mean_rev = go.Figure()
        
        raw_col = f'{primary_fly}_raw'
        mean_col = f'{primary_fly}_mean'
        
        if raw_col in stats_df.columns:
            # Add standard deviation bands
            if show_bands:
                fig_mean_rev.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[f'{primary_fly}_pos2_sd'],
                    mode='lines',
                    name='+2σ',
                    line=dict(color='rgba(255, 0, 0, 0.3)', width=1),
                    showlegend=True
                ))
                fig_mean_rev.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[f'{primary_fly}_neg2_sd'],
                    mode='lines',
                    name='-2σ',
                    fill='tonexty',
                    fillcolor='rgba(255, 0, 0, 0.1)',
                    line=dict(color='rgba(255, 0, 0, 0.3)', width=1),
                    showlegend=True
                ))
                
                fig_mean_rev.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[f'{primary_fly}_pos1_sd'],
                    mode='lines',
                    name='+1σ',
                    line=dict(color='rgba(255, 165, 0, 0.4)', width=1),
                    showlegend=True
                ))
                fig_mean_rev.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[f'{primary_fly}_neg1_sd'],
                    mode='lines',
                    name='-1σ',
                    fill='tonexty',
                    fillcolor='rgba(255, 165, 0, 0.1)',
                    line=dict(color='rgba(255, 165, 0, 0.4)', width=1),
                    showlegend=True
                ))
            
            # Add 20-day MA
            if show_20ma:
                fig_mean_rev.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[mean_col],
                    mode='lines',
                    name=f'{ma_window}-Day MA',
                    line=dict(color='blue', width=2, dash='dash')
                ))
            
            # Add raw values
            fig_mean_rev.add_trace(go.Scatter(
                x=stats_df['Date'],
                y=stats_df[raw_col],
                mode='lines',
                name=f'{primary_fly} Fly',
                line=dict(color='black', width=2)
            ))
            
            # Add signals if enabled
            if show_signals:
                signals = detect_mean_reversion(stats_df, primary_fly)
                
                # Overbought points
                overbought = signals[signals['Signal'] == 'Overbought']
                if len(overbought) > 0:
                    fig_mean_rev.add_trace(go.Scatter(
                        x=overbought['Date'],
                        y=overbought['Raw_Value'],
                        mode='markers',
                        name='Overbought',
                        marker=dict(color='red', size=10, symbol='triangle-down')
                    ))
                
                # Oversold points
                oversold = signals[signals['Signal'] == 'Oversold']
                if len(oversold) > 0:
                    fig_mean_rev.add_trace(go.Scatter(
                        x=oversold['Date'],
                        y=oversold['Raw_Value'],
                        mode='markers',
                        name='Oversold',
                        marker=dict(color='green', size=10, symbol='triangle-up')
                    ))
        
        fig_mean_rev.update_layout(
            title=f"{primary_fly} Fly - Mean Reversion Bands ({ma_window}-Day Window)",
            xaxis_title="Date",
            yaxis_title="Value",
            height=500,
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig_mean_rev, use_container_width=True)
        
        # Mean Reversion signals table
        st.markdown("### Recent Mean Reversion Signals")
        
        signals = detect_mean_reversion(stats_df, primary_fly)
        recent_signals = signals[signals['Reversion_Opportunity'] != 'None'].tail(10)
        
        if len(recent_signals) > 0:
            st.dataframe(
                recent_signals[['Date', 'Raw_Value', 'Mean', 'Z_Score', 'Signal', 'Reversion_Opportunity']],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No mean reversion signals in the selected period")
        
        # Multi-fly comparison
        st.markdown("### All Selected Flies - Value vs Mean")
        
        fig_compare = make_subplots(
            rows=len(selected_flies),
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=[f"{fly} Fly" for fly in selected_flies]
        )
        
        for i, fly in enumerate(selected_flies, 1):
            raw = f'{fly}_raw'
            mean = f'{fly}_mean'
            pos1 = f'{fly}_pos1_sd'
            neg1 = f'{fly}_neg1_sd'
            
            if raw in stats_df.columns:
                # Add bands
                fig_compare.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[pos1],
                    mode='lines',
                    showlegend=False,
                    line=dict(color='rgba(255, 165, 0, 0.3)', width=1)
                ), row=i, col=1)
                
                fig_compare.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[neg1],
                    mode='lines',
                    fill='tonexty',
                    fillcolor='rgba(255, 165, 0, 0.1)',
                    showlegend=False,
                    line=dict(color='rgba(255, 165, 0, 0.3)', width=1)
                ), row=i, col=1)
                
                # Add mean
                fig_compare.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[mean],
                    mode='lines',
                    showlegend=False,
                    line=dict(color='blue', width=1, dash='dash')
                ), row=i, col=1)
                
                # Add raw values
                fig_compare.add_trace(go.Scatter(
                    x=stats_df['Date'],
                    y=stats_df[raw],
                    mode='lines',
                    showlegend=False,
                    line=dict(color='black', width=1.5)
                ), row=i, col=1)
        
        fig_compare.update_layout(
            height=300 * len(selected_flies),
            hovermode='x unified',
            showlegend=False
        )
        
        st.plotly_chart(fig_compare, use_container_width=True)
    
    # Tab 3: Correlation Matrix
    with tab3:
        st.markdown(f"### Correlation Matrix ({ma_window}-Day Window)")
        
        # Static correlation heatmap
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu',
            zmin=-1,
            zmax=1,
            text=corr_matrix.values.round(3),
            texttemplate='%{text}',
            textfont={"size": 10}
        ))
        
        fig_corr.update_layout(
            title="Fly Correlation Matrix",
            height=600,
            xaxis_title="Fly",
            yaxis_title="Fly"
        )
        
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Correlation with 1st Fly over time
        st.markdown("### Correlation with 1st Fly Over Time")
        
        fig_corr_time = go.Figure()
        
        for i, fly in enumerate(selected_flies):
            if fly != '1st':
                # Calculate rolling correlation
                rolling_corr = df_filtered['1st Fly'].rolling(window=ma_window).corr(df_filtered[f'{fly} Fly'])
                
                fig_corr_time.add_trace(go.Scatter(
                    x=df_filtered['Date'],
                    y=rolling_corr,
                    mode='lines',
                    name=f'{fly} Fly',
                    line=dict(color=colors[i % len(colors)], width=2)
                ))
        
        fig_corr_time.add_hline(y=0.7, line_dash="dash", line_color="green", 
                               annotation_text="Strong +")
        fig_corr_time.add_hline(y=-0.7, line_dash="dash", line_color="red",
                               annotation_text="Strong -")
        fig_corr_time.add_hline(y=0, line_dash="dot", line_color="gray")
        
        fig_corr_time.update_layout(
            title=f"Rolling Correlation with 1st Fly ({ma_window}-Day Window)",
            xaxis_title="Date",
            yaxis_title="Correlation",
            height=400,
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig_corr_time, use_container_width=True)
        
        # Correlation stats table
        st.markdown("### Correlation Summary")
        
        corr_with_1st = corr_matrix['1st'].drop('1st').sort_values(ascending=False)
        corr_df = pd.DataFrame({
            'Fly': corr_with_1st.index,
            'Correlation': corr_with_1st.values,
            'Strength': ['Strong' if abs(v) > 0.7 else 'Moderate' if abs(v) > 0.4 else 'Weak' for v in corr_with_1st.values],
            'Direction': ['Positive' if v > 0 else 'Negative' for v in corr_with_1st.values]
        })
        
        st.dataframe(corr_df, use_container_width=True, hide_index=True)
    
    # Tab 4: R-Squared Analysis
    with tab4:
        st.markdown(f"### R-Squared Analysis ({ma_window}-Day Window)")
        
        # R-squared over time
        fig_rsq = go.Figure()
        
        for i, fly in enumerate(selected_flies):
            if fly != '1st' and fly in rsq_df.columns:
                fig_rsq.add_trace(go.Scatter(
                    x=rsq_df['Date'],
                    y=rsq_df[fly],
                    mode='lines',
                    name=f'{fly} Fly',
                    line=dict(color=colors[i % len(colors)], width=2)
                ))
        
        fig_rsq.add_hline(y=0.7, line_dash="dash", line_color="green",
                         annotation_text="Strong R² = 0.7")
        fig_rsq.add_hline(y=0.5, line_dash="dash", line_color="orange",
                         annotation_text="Moderate R² = 0.5")
        
        fig_rsq.update_layout(
            title=f"R-Squared vs 1st Fly Over Time ({ma_window}-Day Window)",
            xaxis_title="Date",
            yaxis_title="R-Squared",
            height=450,
            yaxis_range=[0, 1],
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig_rsq, use_container_width=True)
        
        # Latest R-squared bar chart
        st.markdown("### Current R-Squared Values")
        
        latest_rsq = {fly: rsq_df[fly].iloc[-1] for fly in selected_flies 
                     if fly != '1st' and fly in rsq_df.columns}
        
        if latest_rsq:
            fig_rsq_bar = go.Figure()
            
            bar_colors = ['green' if v > 0.7 else ('orange' if v > 0.5 else 'red') 
                         for v in latest_rsq.values()]
            
            fig_rsq_bar.add_trace(go.Bar(
                x=list(latest_rsq.keys()),
                y=list(latest_rsq.values()),
                marker_color=bar_colors,
                text=[f'{v:.3f}' for v in latest_rsq.values()],
                textposition='outside'
            ))
            
            fig_rsq_bar.add_hline(y=0.7, line_dash="dash", line_color="green")
            fig_rsq_bar.add_hline(y=0.5, line_dash="dash", line_color="orange")
            
            fig_rsq_bar.update_layout(
                title="Latest R-Squared by Fly",
                xaxis_title="Fly",
                yaxis_title="R-Squared",
                yaxis_range=[0, 1.1],
                height=400
            )
            
            st.plotly_chart(fig_rsq_bar, use_container_width=True)
        
        # R-squared summary table
        st.markdown("### R-Squared Summary")
        
        rsq_summary = []
        for fly in selected_flies:
            if fly != '1st' and fly in rsq_df.columns:
                rsq_vals = rsq_df[fly].dropna()
                rsq_summary.append({
                    'Fly': fly,
                    'Latest R²': rsq_vals.iloc[-1] if len(rsq_vals) > 0 else np.nan,
                    'Avg R²': rsq_vals.mean() if len(rsq_vals) > 0 else np.nan,
                    'Min R²': rsq_vals.min() if len(rsq_vals) > 0 else np.nan,
                    'Max R²': rsq_vals.max() if len(rsq_vals) > 0 else np.nan,
                    'Std R²': rsq_vals.std() if len(rsq_vals) > 0 else np.nan
                })
        
        if rsq_summary:
            rsq_df_summary = pd.DataFrame(rsq_summary)
            st.dataframe(rsq_df_summary.round(4), use_container_width=True, hide_index=True)
    
    # Tab 5: Data Table
    with tab5:
        st.markdown("### Detailed Data Table")
        
        # Create comprehensive data table
        table_cols = ['Date']
        
        for fly in selected_flies:
            table_cols.extend([
                f'{fly}_raw',
                f'{fly}_mean',
                f'{fly}_z_score',
                f'{fly}_atr'
            ])
        
        # Rename columns for display
        display_cols = ['Date']
        for fly in selected_flies:
            display_cols.extend([
                f'{fly} Value',
                f'{fly} MA',
                f'{fly} Z-Score',
                f'{fly} ATR'
            ])
        
        table_data = stats_df[table_cols].copy()
        table_data.columns = display_cols
        
        # Show last 50 rows by default
        st.dataframe(
            table_data.tail(50),
            use_container_width=True,
            hide_index=True,
            height=600
        )
        
        # Download button
        csv = table_data.to_csv(index=False)
        st.download_button(
            label="📥 Download Data as CSV",
            data=csv,
            file_name='er3_flies_data.csv',
            mime='text/csv'
        )
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>ER3 Flies Trading Dashboard | {ma_window}-Day Moving Average Window</p>
        <p>Data refresh: Real-time | Z-Score Threshold: ±{z_threshold}σ</p>
    </div>
    """.format(ma_window=ma_window, z_threshold=z_threshold), unsafe_allow_html=True)

def parse_excel_data(df):
    """
    Parse the complex Excel data structure into a clean DataFrame.
    Adjust this function based on your actual Excel structure.
    """
    # Try to identify the date column and fly columns
    fly_names = ['1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th', '9th', '10th', '11th', '12th']
    
    # Look for columns containing fly names
    date_col = None
    fly_cols = {}
    
    for col in df.columns:
        col_str = str(col)
        if 'Date' in col_str or 'date' in col_str.lower():
            date_col = col
        for fly in fly_names:
            if fly in col_str and 'Fly' in col_str:
                # Take the first occurrence (raw values)
                if fly not in fly_cols:
                    fly_cols[fly] = col
    
    if date_col is None or len(fly_cols) < 12:
        # If parsing fails, return sample data
        st.warning("Could not parse Excel structure. Using sample data.")
        return generate_sample_data()
    
    # Create clean DataFrame
    clean_df = pd.DataFrame()
    clean_df['Date'] = pd.to_datetime(df[date_col])
    
    for fly in fly_names:
        if fly in fly_cols:
            clean_df[f'{fly} Fly'] = pd.to_numeric(df[fly_cols[fly]], errors='coerce')
    
    # Drop rows with invalid dates
    clean_df = clean_df.dropna(subset=['Date'])
    
    return clean_df

if __name__ == "__main__":
    main()