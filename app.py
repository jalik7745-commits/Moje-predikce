import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Inteligentní Skener Trhu", layout="wide")
st.title("🛡️ Automatický XGBoost Skener (BUY / SELL Ranking)")

watchlist = {
    "Abbott Laboratories": "ABT", "Advanced Micro Devices": "AMD", "Adobe Inc.": "ADBE",
    "Alphabet / Google": "GOOGL", "Amazon.com Inc.": "AMZN", "Apple Inc.": "AAPL",
    "Berkshire Hathaway": "BRK-B", "Broadcom Inc.": "AVGO", "Caterpillar Inc.": "CAT",
    "Costco Wholesale": "COST", "Eli Lilly & Co.": "LLY", "Exxon Mobil Corp.": "XOM",
    "Home Depot Inc.": "HD", "Chevron Corp.": "CVX", "Intel Corp.": "INTC",
    "JPMorgan Chase & Co.": "JPM", "Mastercard Inc.": "MA", "Meta Platforms": "META",
    "Microsoft Corp.": "MSFT", "Netflix Inc.": "NFLX", "NVIDIA Corp.": "NVDA",
    "Oracle Corp.": "ORCL", "PepsiCo Inc.": "PEP", "Pfizer Inc.": "PFE",
    "Procter & Gamble": "PG", "Qualcomm Inc.": "QCOM", "Salesforce Inc.": "CRM",
    "Tesla Inc.": "TSLA", "Visa Inc.": "V", "Walmart Inc.": "WMT"
}

st.sidebar.header("💰 Nastavení XTB Účtu")
kapital = st.sidebar.number_input("Zůstatek na účtu ($):", min_value=100.0, value=2000.0, step=100.0)
max_risk = st.sidebar.slider("Maximální risk na obchod (%):", 0.5, 5.0, 1.0, 0.5)
min_sila = st.sidebar.slider("Minimální síla signálu:", 50, 90, 60, 1)
pouzit_sentiment = st.sidebar.checkbox("Analyzovat sentiment zpráv", value=True)

@st.cache_data(ttl=900)
def stahni_data(tickers):
    return yf.download(tickers=tickers, period="2y", interval="1d", group_by="ticker", threads=False, progress=False)

@st.cache_data(ttl=900)
def ziskej_sentiment(ticker):
    try:
        zpravy = yf.Ticker(ticker).news
        if not zpravy: return 0.0
        analyzer = SentimentIntensityAnalyzer()
        skore = [analyzer.polarity_scores(z.get('title') or z.get('content', {}).get('title', ''))['compound'] for z in zpravy[:5] if (z.get('title') or z.get('content', {}).get('title', ''))]
        return float(np.mean(skore)) if skore else 0.0
    except Exception:
        return 0.0

def analyzuj_akcii(df_raw, ticker, nazev):
    df = df_raw.dropna(subset=['Close']).copy()
    if len(df) < 100: return None, None

    df['Return'] = df['Close'].pct_change()
    df['SMA_10'] = df['Close'].rolling(10).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['SMA_Ratio'] = df['SMA_10'] / df['SMA_50']
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / loss)))
    df['Volatility'] = df['Return'].rolling(14).std()
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

    posledni = df.tail(1).copy()
    train_df = df.iloc[:-1].dropna()
    features = ['Return', 'SMA_Ratio', 'RSI', 'Volatility']

    model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, eval_metric='logloss')
    X_train, X_test, y_train, y_test = train_test_split(train_df[features], train_df['Target'], test_size=0.2, shuffle=False)
    model.fit(X_train, y_train)

    presnost = float(accuracy_score(y_test, model.predict(X_test))) * 100
    p_rust = float(model.predict_proba(posledni[features]).flatten()[-1]) * 100
    p_pokles = 100.0 - p_rust
    cena = float(posledni['Close'].to_numpy().item())
    vol = float(posledni['Volatility'].to_numpy().item())
    rsi = float(posledni['RSI'].to_numpy().item())
    sent = ziskej_sentiment(ticker) if pouzit_sentiment else 0.0

    buy_skore = (p_rust * 0.60 + (sent + 1) * 50 * 0.25 + presnost * 0.15) if pouzit_sentiment else (p_rust * 0.80 + presnost * 0.20)
    sell_skore = (p_pokles * 0.60 + (1 - sent) * 50 * 0.25 + presnost * 0.15) if pouzit_sentiment else (p_pokles * 0.80 + presnost * 0.20)

    sl_vzdal = cena * (vol * 2) if (not np.isnan(vol) and vol > 0) else cena * 0.02
    if buy_skore >= sell_skore:
        smer = "🟢 BUY" if buy_skore >= min_sila else "⚪ NEUTRÁLNÍ"
        sila, sl = buy_skore, cena - sl_vzdal
    else:
        smer = "🔴 SELL" if sell_skore >= min_sila else "⚪ NEUTRÁLNÍ"
        sila, sl = sell_skore, cena + sl_vzdal

    kusy = min((kapital * (max_risk / 100.0)) / sl_vzdal, kapital / cena)
    return {
        "Společnost": nazev, "Ticker": ticker, "Signál": smer, "Síla (0-100)": round(sila, 1),
        "Cena ($)": round(cena, 2), "Růst (%)": round(p_rust, 1), "Pokles (%)": round(p_pokles, 1),
        "Sentiment": round(sent, 2), "RSI": round(rsi, 1) if not np.isnan(rsi) else 50.0,
        "Přesnost (%)": round(presnost, 1), "Stop-Loss ($)": round(sl, 2),
        "Objem (ks)": round(kusy, 2), "Pozice ($)": round(kusy * cena, 2)
    }, df

if "df_vysledky" not in st.session_state:
    st.session_state.df_vysledky = None
if "historie" not in st.session_state:
    st.session_state.historie = {}

if st.button("🚀 Spustit skenování a seřadit signály", type="primary"):
    with st.spinner("Stahuji a analyzuji 30 akcií..."):
        data = stahni_data(list(watchlist.values()))
        vysledky, hist = [], {}
        bar = st.progress(0)
        polozky = list(watchlist.items())
        for i in range(len(polozky)):
            nazev, ticker = polozky[i]
            try:
                df_t = data[ticker] if isinstance(data.columns, pd.MultiIndex) else data
                res, df_ind = analyzuj_akcii(df_t, ticker, nazev)
                if res:
                    vysledky.append(res)
                    hist[ticker] = df_ind
            except Exception:
                pass
            bar.progress((i + 1) / len(polozky))
        bar.empty()
        if vysledky:
            st.session_state.df_vysledky = pd.DataFrame(vysledky).sort_values("Síla (0-100)", ascending=False).reset_index(drop=True)
            st.session_state.historie = hist

if st.session_state.df_vysledky is not None:
    df_v = st.session_state.df_vysledky
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🟢 TOP 5 BUY")
        st.dataframe(df_v[df_v["Signál"].str.contains("BUY")].head(5), use_container_width=True, hide_index=True)
    with c2:
        st.subheader("🔴 TOP 5 SELL")
        st.dataframe(df_v[df_v["Signál"].str.contains("SELL")].head(5), use_container_width=True, hide_index=True)

    st.subheader("📊 Kompletní žebříček (klikněte na řádek pro graf)")
    udalost = st.dataframe(df_v, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row")

    st.subheader("📈 Detailní technický graf")
    vybrane = udalost.selection.rows if udalost and hasattr(udalost, "selection") else []
    vybrany = str(df_v.at[vybrane.pop(), "Ticker"]) if vybrane else st.selectbox("Vyberte akcii:", df_v["Ticker"].tolist())

    if vybrany in st.session_state.historie:
        info = df_v[df_v["Ticker"] == vybrany].tail(1).squeeze()
        df_p = st.session_state.historie[vybrany].tail(126)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
        fig.patch.set_facecolor('#0e1117')
        ax1.set_facecolor('#0e1117')
        ax1.plot(df_p.index, df_p['Close'], label='Cena ($)', color='#00d4ff', lw=2)
        ax1.plot(df_p.index, df_p['SMA_10'], label='SMA 10', color='#ffa500', lw=1.2)
        ax1.plot(df_p.index, df_p['SMA_50'], label='SMA 50', color='#ff4b4b', lw=1.2)
        ax1.axhline(info["Stop-Loss ($)"], color='#ff2b2b', ls='--', label=f"Stop-Loss ({info['Stop-Loss ($)']} $)")
        ax1.set_title(f"{info['Společnost']} ({vybrany}) — {info['Signál']}", color='white')
        ax1.tick_params(colors='white')
        ax1.legend(loc='upper left', facecolor='#1e2127', labelcolor='white')
        ax2.set_facecolor('#0e1117')
        ax2.plot(df_p.index, df_p['RSI'], color='#b19cd9', lw=1.5)
        ax2.axhline(70, color='#ff4b4b', ls='--')
        ax2.axhline(30, color='#00ff88', ls='--')
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("RSI", color='white')
        ax2.tick_params(colors='white')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
