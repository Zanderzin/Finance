"""
Streamlit ARIMA Forecast Dashboard

Single-file Streamlit app that:
- Downloads historical price data via yfinance
- Lets user choose tickers, date range, frequency
- Fits auto_arima to find (p,d,q)
- Optionally models prices or returns
- Shows train/test split, diagnostics, and forecasts
- Allows CSV download of forecast

Requirements:
pip install streamlit yfinance pmdarima statsmodels scikit-learn plotly

Run:
streamlit run streamlit_arima_dashboard.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import pmdarima as pm
from sklearn.metrics import mean_absolute_error, mean_squared_error
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="ARIMA Forecast Dashboard", layout="wide")

# ------------------------ Utilities ------------------------
@st.cache_data(ttl=60*60)
def download_data(ticker, start, end, interval="1d"):
    try:
        df = yf.download(ticker, start=start, end=end, interval=interval, auto_adjust=True, progress=False)
        if df.empty:
            return pd.DataFrame()
        # Fix multi-index columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        return df
    except Exception as e:
        st.error(f"Erro ao baixar dados: {e}")
        return pd.DataFrame()


def fit_auto_arima(series, seasonal=False, max_p=5, max_q=5, max_d=2, force_complex=True):
    try:
        if force_complex:
            # Force at least p=1 and q=1 with complete search
            model = pm.auto_arima(
                series,
                seasonal=seasonal,
                stepwise=False,  # Complete search for best model
                trace=False,
                suppress_warnings=True,
                error_action="ignore",
                start_p=1, start_q=1,
                max_p=max_p, max_q=max_q,
                start_d=0, max_d=max_d,
                d=None,
                information_criterion="aic"
            )
        else:
            model = pm.auto_arima(
                series,
                seasonal=seasonal,
                stepwise=True,
                trace=False,
                suppress_warnings=True,
                error_action="ignore",
                max_p=max_p, max_q=max_q, max_d=max_d,
                information_criterion="aic"
            )
        return model
    except Exception as e:
        st.warning(f"auto_arima falhou: {e}")
        return None


def build_price_from_returns(last_price, returns_pred, index):
    prices = [last_price]
    for r in returns_pred:
        prices.append(prices[-1] * (1 + r))
    return pd.Series(prices[1:], index=index)


# ------------------------ Sidebar ------------------------
st.sidebar.header("Configurações")
default_tickers = ["VALE3.SA", "PETR4.SA", "AAPL", "MSFT", "ITUB4.SA"]
selected_ticker = st.sidebar.selectbox("Ticker", default_tickers, index=1)

start_date = st.sidebar.date_input("Data Início", value=datetime.today() - timedelta(days=5*365))
end_date   = st.sidebar.date_input("Data Fim", value=datetime.today())
interval = st.sidebar.selectbox("Intervalo", ["1d", "1wk", "1mo"], index=0)

horizon = st.sidebar.number_input("Horizonte de previsão (dias úteis)", min_value=1, max_value=365, value=30)

model_on = st.sidebar.radio("Modelar sobre:", ("Preço (valores)", "Retornos percentuais"))
seasonal = st.sidebar.checkbox("Modelagem sazonal (SARIMA)", value=False)

# Advanced options
with st.sidebar.expander("⚙️ Configurações Avançadas"):
    force_complex = st.checkbox("Forçar modelo mais complexo (min p=1, q=1)", value=True, 
                                help="Evita modelos muito simples como ARIMA(0,1,0)")
    max_p = st.slider("Max P (AR)", 1, 10, 5)
    max_q = st.slider("Max Q (MA)", 1, 10, 5)
    max_d = st.slider("Max D (Diff)", 0, 2, 2)

run_button = st.sidebar.button("Executar Previsão")

st.title("📈 Dashboard de Previsão ARIMA para Ações")
st.markdown("Escolha um ticker e parâmetros no menu lateral. Clique em **Executar Previsão** para rodar o pipeline.")

# ------------------------ Main ------------------------
if not run_button:
    st.info("Configure parâmetros na lateral e clique em 'Executar Previsão'.")
    st.stop()

with st.spinner("Baixando dados..."):
    df = download_data(selected_ticker, start_date, end_date, interval=interval)

if df.empty:
    st.error("Nenhum dado retornado para o ticker/intervalo selecionado.")
    st.stop()

# Debug: show dataframe info
st.write(f"**Dados baixados:** {len(df)} linhas")
st.write(f"**Colunas disponíveis:** {list(df.columns)}")

close = df["Close"].dropna()
if close.empty:
    st.error("Série de fechamento vazia.")
    st.stop()

# Ensure close is a Series, not DataFrame
if isinstance(close, pd.DataFrame):
    close = close.iloc[:, 0]

st.write(f"**Série Close:** {len(close)} pontos, de {close.index.min()} até {close.index.max()}")

st.subheader(f"Série histórica — {selected_ticker}")
col1, col2 = st.columns([3,1])
with col1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=close.values, name="Close", mode='lines'))
    fig.update_layout(
        height=400, 
        margin=dict(l=20,r=20,t=30,b=20),
        xaxis_title="Data",
        yaxis_title="Preço de Fechamento",
        hovermode='x unified',
        showlegend=True
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
    st.plotly_chart(fig, width='stretch')

with col2:
    st.metric("Período", f"{close.index.min().date()} → {close.index.max().date()}")

    # Garantir que 'close' seja uma Series escalar para o último preço
    ultimo_val = close.iloc[-1]
    if isinstance(ultimo_val, (pd.Series, pd.DataFrame)):
        # Se for uma Series (ou DataFrame), tente extrair pelo ticker escolhido
        if isinstance(ultimo_val, pd.DataFrame):
            # escolher primeira coluna se DataFrame
            ultimo_val = ultimo_val.iloc[-1, 0]
        elif selected_ticker in ultimo_val.index:
            ultimo_val = ultimo_val[selected_ticker]
        else:
            # fallback: primeiro elemento
            ultimo_val = ultimo_val.iloc[0]

    try:
        ultimo_preco = float(ultimo_val)
        st.metric("Último preço", f"{ultimo_preco:.2f}")
    except Exception:
        st.metric("Último preço", str(ultimo_val))

    st.metric("Total pontos", len(close))

# Prepare series
serie = close.copy()
serie = serie.asfreq('B')  # business day freq — will introduce NaNs on non-trading days
serie = serie.ffill().dropna()

# Split train/test
h_test = min(90, int(len(serie) * 0.2))  # default test size: last 90 days or 20%
train = serie[:-h_test]
test  = serie[-h_test:]

st.write(f"Treino: {train.index[0].date()} → {train.index[-1].date()} ({len(train)} pontos) | Teste: {test.index[0].date()} → {test.index[-1].date()} ({len(test)} pontos)")

# Option: model on returns
if model_on == "Retornos percentuais":
    series_for_model = serie.pct_change().dropna()  
    train_model = series_for_model[:-h_test]
    test_model  = series_for_model[-h_test:]
else:
    series_for_model = serie.copy()
    train_model = series_for_model[:-h_test]
    test_model  = series_for_model[-h_test:]

st.subheader("Auto ARIMA — selecionando ordem")
with st.spinner("Executando auto_arima... isso pode levar alguns segundos"):
    auto = fit_auto_arima(train_model, seasonal=seasonal, max_p=max_p, max_q=max_q, max_d=max_d, force_complex=force_complex)

if auto is None:
    st.error("auto_arima não conseguiu encontrar um modelo.")
    st.stop()

order = auto.order
st.write(f"**Ordem sugerida por auto_arima:** ARIMA{order}")
st.write(f"**AIC do modelo:** {auto.aic():.2f}")

# Show if model is too simple
if order == (0, 1, 0):
    st.warning("⚠️ O modelo selecionado é ARIMA(0,1,0) = Random Walk. Isso resulta em previsões constantes (linha reta). Ative 'Forçar modelo mais complexo' nas configurações avançadas.")
elif order[0] == 0 and order[2] == 0:
    st.warning("⚠️ Modelo muito simples sem componentes AR ou MA. As previsões podem ser constantes. Ative 'Forçar modelo mais complexo' nas configurações avançadas.")

# Fit final ARIMA on train
p, d, q = order
st.info(f"Ajustando ARIMA({p},{d},{q}) aos dados de treino...")

with st.spinner("Ajustando modelo ARIMA..."):
    try:
        arima_model = ARIMA(train_model, order=(p,d,q)).fit()
    except Exception as e:
        st.error(f"Falha ao ajustar ARIMA: {e}")
        st.stop()

# Forecast on test horizon
with st.spinner("Prevendo sobre a janela de teste..."):
    try:
        pred_test = arima_model.forecast(steps=len(test_model))
    except Exception as e:
        st.error(f"Erro na previsão: {e}")
        st.stop()

# If modeled on returns, reconstruct prices
if model_on == "Retornos percentuais":
    last_price = train.iloc[-1]
    preco_prev = build_price_from_returns(last_price, pred_test, test.index)
    real_test_prices = test
else:
    preco_prev = pd.Series(pred_test, index=test.index)
    real_test_prices = test

# Metrics - FIXED: Calculate RMSE manually for compatibility
mae = mean_absolute_error(real_test_prices, preco_prev)
mse = mean_squared_error(real_test_prices, preco_prev)
rmse = np.sqrt(mse)  # Calculate RMSE manually

# Calculate MAPE and ensure it's a scalar value
mape_calc = np.abs((real_test_prices - preco_prev) / real_test_prices).mean()
if isinstance(mape_calc, pd.Series):
    mape = float(mape_calc.iloc[0]) * 100
else:
    mape = float(mape_calc) * 100

st.subheader("Desempenho — Janela de teste")
col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"{mae:.4f}")
col2.metric("RMSE", f"{rmse:.4f}")
col3.metric("MAPE", f"{mape:.2f}%")

# Plot test vs predicted with zoom on test period
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=train.index, y=train.values, name="Treino", mode='lines', line=dict(color='blue')))
fig2.add_trace(go.Scatter(x=real_test_prices.index, y=real_test_prices.values, name="Real (Teste)", mode='lines', line=dict(color='green', width=3)))
fig2.add_trace(go.Scatter(x=preco_prev.index, y=preco_prev.values, name="Previsto", mode='lines+markers', line=dict(color='red', width=2, dash='dash'), marker=dict(size=4)))

# Add statistical info
pred_std = preco_prev.std()
st.write(f"**Variação da previsão:** Desvio padrão = {pred_std:.4f}")

fig2.update_layout(
    title=f"Teste vs Previsto — {selected_ticker}", 
    height=450, 
    margin=dict(l=20,r=20,t=40,b=20),
    xaxis_title="Data",
    yaxis_title="Preço",
    hovermode='x unified',
    showlegend=True
)
fig2.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
fig2.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
st.plotly_chart(fig2, width='stretch')

# Add zoomed view of test period only
st.markdown("**🔍 Zoom no período de teste:**")
fig2_zoom = go.Figure()
fig2_zoom.add_trace(go.Scatter(x=real_test_prices.index, y=real_test_prices.values, name="Real", mode='lines+markers', line=dict(color='green', width=2), marker=dict(size=6)))
fig2_zoom.add_trace(go.Scatter(x=preco_prev.index, y=preco_prev.values, name="Previsto", mode='lines+markers', line=dict(color='red', width=2, dash='dash'), marker=dict(size=6)))
fig2_zoom.update_layout(
    height=350,
    margin=dict(l=20,r=20,t=20,b=20),
    xaxis_title="Data",
    yaxis_title="Preço",
    hovermode='x unified',
    showlegend=True
)
fig2_zoom.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
fig2_zoom.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
st.plotly_chart(fig2_zoom, width='stretch')

# Fit on full series and forecast future
st.subheader(f"Previsão futura — próximos {horizon} dias úteis")

# Show summary statistics
p, d, q = order
st.info(f"Ajustando ARIMA({p},{d},{q}) ao histórico completo...")

with st.spinner("Ajustando modelo ao histórico completo e gerando previsões..."):
    try:
        full_model = ARIMA(series_for_model, order=(p,d,q)).fit()
        fut_pred = full_model.forecast(steps=horizon)
        
        # Get confidence intervals if possible
        forecast_result = full_model.get_forecast(steps=horizon)
        conf_int = forecast_result.conf_int()
        
    except Exception as e:
        st.error(f"Falha ao ajustar/prev: {e}")
        st.stop()

if model_on == "Retornos percentuais":
    last_price = serie.iloc[-1]
    future_index = pd.date_range(start=serie.index[-1], periods=horizon+1, freq='B')[1:]
    future_prices = build_price_from_returns(last_price, fut_pred, future_index)
    
    # Convert confidence intervals
    lower_prices = build_price_from_returns(last_price, conf_int.iloc[:, 0], future_index)
    upper_prices = build_price_from_returns(last_price, conf_int.iloc[:, 1], future_index)
else:
    future_index = pd.date_range(start=serie.index[-1], periods=horizon+1, freq='B')[1:]
    future_prices = pd.Series(fut_pred, index=future_index)
    lower_prices = pd.Series(conf_int.iloc[:, 0].values, index=future_index)
    upper_prices = pd.Series(conf_int.iloc[:, 1].values, index=future_index)

st.write(f"**Previsão:** Média = {future_prices.mean():.2f}, Min = {future_prices.min():.2f}, Max = {future_prices.max():.2f}")

# Display future forecast
fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=serie.index, y=serie.values, name="Histórico", mode='lines', line=dict(color='blue')))
fig3.add_trace(go.Scatter(x=future_prices.index, y=future_prices.values, name="Previsão", mode='lines', line=dict(color='orange', width=2)))

# Add confidence interval
fig3.add_trace(go.Scatter(
    x=future_prices.index.tolist() + future_prices.index.tolist()[::-1],
    y=upper_prices.tolist() + lower_prices.tolist()[::-1],
    fill='toself',
    fillcolor='rgba(255,165,0,0.2)',
    line=dict(color='rgba(255,255,255,0)'),
    showlegend=True,
    name='IC 95%'
))

fig3.update_layout(
    title=f"Previsão {horizon} dias úteis — {selected_ticker}", 
    height=450, 
    margin=dict(l=20,r=20,t=40,b=20),
    xaxis_title="Data",
    yaxis_title="Preço",
    hovermode='x unified',
    showlegend=True
)
fig3.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
fig3.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
st.plotly_chart(fig3, width='stretch')

# Dataframe of future
df_future = pd.DataFrame({"data": future_prices.index, "preco_previsto": future_prices.values})
st.dataframe(df_future.set_index('data'))

# Download button
csv = df_future.to_csv(index=False).encode('utf-8')
st.download_button(label="Baixar previsões (CSV)", data=csv, file_name=f"previsoes_{selected_ticker}.csv", mime='text/csv')

st.markdown("---")
st.caption("Este dashboard usa ARIMA via statsmodels e pmdarima para seleção automática de ordem. Use com cautela — previsões de mercado têm alta incerteza.")

# End of app
# py -m streamlit run scripts\previsao.py