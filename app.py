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
st.write("Live přehled 30 amerických mega-caps akcií seřazený podle síly obchodního signálu.")

watchlist = {
    "Abbott Laboratories": "ABT",
    "Advanced Micro Devices": "AMD",
    "Adobe Inc.": "ADBE",
    "Alphabet / Google": "GOOGL",
    "Amazon.com Inc.": "AMZN",
    "Apple Inc.": "AAPL",
    "Berkshire Hathaway": "BRK-B",
    "Broadcom Inc.": "AVGO",
    "Caterpillar Inc.": "CAT",
    "Costco Wholesale": "COST",
    "Eli Lilly & Co.": "LLY",
    "Exxon Mobil Corp.": "XOM",
    "Home Depot Inc.": "HD",
    "Chevron Corp.": "CVX",
    "Intel Corp.": "INTC",
    "JPMorgan Chase & Co.": "JPM",
    "Mastercard Inc.": "MA",
    "Meta Platforms": "META",
    "Microsoft Corp.": "MSFT",
    "Netflix Inc.": "NFLX",
    "NVIDIA Corp.": "NVDA",
    "Oracle Corp.": "ORCL",
    "PepsiCo Inc.": "PEP",
    "Pfizer Inc.": "PFE",
    "Procter & Gamble": "PG",
    "Qualcomm Inc.": "QCOM",
    "Salesforce Inc.": "CRM",
    "Tesla Inc.": "TSLA",
    "Visa Inc.": "V",
    "Walmart Inc.": "WMT"
}

st.sidebar.header("💰 Nastavení XTB Účtu")
kapital = st.sidebar.number_input("Zůstatek na účtu ($):", min_value=100.0, value=2000.0, step=100.0)
max_risk_procenta = st.sidebar.slider("Maximální risk na obchod (%):", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
min_sila_signalu = st.sidebar.slider("Minimální síla signálu pro doporučení:", min_value=50, max_value=90, value=60, step=1)
pouzit_sentiment = st.sidebar.checkbox("Analyzovat sentiment zpráv (pomalejší)", value=True)

@st.cache_data(ttl=900)
def stahni_hromadna_data(tickers_list):
    return yf.download(
        tickers=tickers_list,
        period="2y",
        interval="1d",
        group_by="ticker",
        threads=False,
        progress=False
    )

@st.cache_data(ttl=900)
def ziskej_sentiment_zprav(ticker):
    try:
        ticker_obj = yf.Ticker(ticker)
        zpravy = ticker_obj.news
        if not zpravy:
            return 0.0
        analyzer = SentimentIntensityAnalyzer()
        skore = []
        for z in zpravy[:5]:
            titulek = z.get('title') or z.get('content', {}).get('title', '')
            if titulek:
                skore.append(analyzer.polarity_scores(titulek)['compound'])
        return float(np.mean(skore)) if skore else 0.0
    except Exception:
        return 0.0

def analyzuj_akcii(df_raw, ticker, nazev):
    df = df_raw.dropna(subset=['Close']).copy()
    if len(df) < 100:
        return None, None

    df['Return'] = df['Close'].pct_change()
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_Ratio'] = df['SMA_10'] / df['SMA_50']

    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    df['Volatility'] = df['Return'].rolling(window=14).std()
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

    posledni_data = df.tail(1).copy()
    df_train = df.iloc[:-1].dropna()

    features = ['Return', 'SMA_Ratio', 'RSI', 'Volatility']
    X = df_train[features]
    y = df_train['Target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)

    presnost = float(accuracy_score(y_test, model.predict(X_test))) * 100

    X_aktualni = posledni_data[features]
    probas = model.predict_proba(X_aktualni)
    pravdepodobnost_rustu = float(probas.flatten()[-1]) * 100
    pravdepodobnost_poklesu = 100.0 - pravdepodobnost_rustu

    aktualni_cena = float(posledni_data['Close'].to_numpy().item())
    volatilita = float(posledni_data['Volatility'].to_numpy().item())
    rsi_aktualni = float(posledni_data['RSI'].to_numpy().item())

    sentiment = ziskej_sentiment_zprav(ticker) if pouzit_sentiment else 0.0

    if pouzit_sentiment:
        sentiment_buy_norm = (sentiment + 1) * 50
        sentiment_sell_norm = (1 - sentiment) * 50
        buy_skore = (pravdepodobnost_rustu * 0.60) + (sentiment_buy_norm * 0.25) + (presnost * 0.15)
        sell_skore = (pravdepodobnost_poklesu * 0.60) + (sentiment_sell_norm * 0.25) + (presnost * 0.15)
    else:
        buy_skore = (pravdepodobnost_rustu * 0.80) + (presnost * 0.20)
        sell_skore = (pravdepodobnost_poklesu * 0.80) + (presnost * 0.20)

    sl_vzdalenost = aktualni_cena * (volatilita * 2) if (not np.isnan(volatilita) and volatilita > 0) else aktualni_cena * 0.02

    if buy_skore >= sell_skore:
        smer = "🟢 BUY" if buy_skore >= min_sila_signalu else "⚪ NEUTRÁLNÍ (spíše Buy)"
        sila_signalu = buy_skore
        stop_loss = aktualni_cena - sl_vzdalenost
    else:
        smer = "🔴 SELL" if sell_skore >= min_sila_signalu else "⚪ NEUTRÁLNÍ (spíše Sell)"
        sila_signalu = sell_skore
        stop_loss = aktualni_cena + sl_vzdalenost

    risk_v_dolarech = kapital * (max_risk_procenta / 100.0)
    pocet_akcii = risk_v_dolarech / sl_vzdalenost
    hodnota_pozice = pocet_akcii * aktualni_cena

    if hodnota_pozice > kapital:
        pocet_akcii = kapital / aktualni_cena
        hodnota_pozice = kapital

    vysledek_dict = {
        "Společnost": nazev,
        "Ticker": ticker,
        "Signál": smer,
        "Síla signálu (0-100)": round(sila_signalu, 1),
        "Cena ($)": round(aktualni_cena, 2),
        "Šance Růst (%)": round(pravdepodobnost_rustu, 1),
        "Šance Pokles (%)": round(pravdepodobnost_poklesu, 1),
        "Sentiment": round(sentiment, 2),
        "RSI": round(rsi_aktualni, 1) if not np.isnan(rsi_aktualni) else 50.0,
        "Přesnost AI (%)": round(presnost, 1),
        "Stop-Loss ($)": round(stop_loss, 2),
        "Objem (ks)": round(pocet_akcii, 2),
        "Pozice ($)": round(hodnota_pozice, 2)
    }

    return vysledek_dict, df

def vykresli_graf_akcie(df_historie, info_radek, pocet_dni=126):
    df_plot = df_historie.tail(pocet_dni).copy()
    ticker = info_radek["Ticker"]
    nazev = info_radek["Společnost"]
    cena = info_radek["Cena ($)"]
    sl = info_radek["Stop-Loss ($)"]
    signal = info_radek["Signál"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    fig.patch.set_facecolor('#0e1117')

    ax1.set_facecolor('#0e1117')
    ax1.plot(df_plot.index, df_plot['Close'], label='Cena ($)', color='#00d4ff', linewidth=2)
    ax1.plot(df_plot.index, df_plot['SMA_10'], label='SMA 10', color='#ffa500', linestyle='-', linewidth=1.2, alpha=0.85)
    ax1.plot(df_plot.index, df_plot['SMA_50'], label='SMA 50', color='#ff4b4b', linestyle='-', linewidth=1.2, alpha=0.85)

    ax1.axhline(y=sl, color='#ff2b2b', linestyle='--', linewidth=1.3, label=f'Doporučený Stop-Loss ({sl} $)')
    ax1.scatter(df_plot.index[-1], cena, color='#00ff88', zorder=5, s=60, label=f'Aktuální cena ({cena} $)')

    ax1.set_title(f"{nazev} ({ticker}) — Signál: {signal} | Síla: {info_radek['Síla signálu (0-100)']}/100", color='white', fontsize=13, pad=12)
    ax1.set_ylabel("Cena ($)", color='white')
    ax1.tick_params(colors='white')
    ax1.grid(True, linestyle=':', alpha=0.25, color='gray')
    ax1.legend(loc='upper left', facecolor='#1e2127', edgecolor='none', labelcolor='white', fontsize=9)

    ax2.set_facecolor('#0e1117')
    ax2.plot(df_plot.index, df_plot['RSI'], label='RSI (14)', color='#b19cd9', linewidth=1.5)
    ax2.axhline(70, color='#ff4b4b', linestyle='--', linewidth=1, alpha=0.7)
    ax2.axhline(30, color='#00ff88', linestyle='--', linewidth=1, alpha=0.7)
    ax2.fill_between(df_plot.index, 70, 100, color='#ff4b4b', alpha=0.1)
    ax2.fill_between(df_plot.index, 0, 30, color='#00ff88', alpha=0.1)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("RSI", color='white')
    ax2.tick_params(colors='white')
    ax2.grid(True, linestyle=':', alpha=0.25, color='gray')

    plt.tight_layout()
    return fig

def zpracuj_vsechny_akcie(vsechna_data):
    vysledky = []
    historie_temp = {}
    chyby_temp = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    polozky = list(watchlist.items())
    celkem = len(polozky)

    for idx in range(celkem):
        nazev, ticker = polozky[idx]
        status_text.text(f"Trénuji XGBoost pro {nazev} ({ticker})... [{idx + 1}/{celkem}]")
        try:
            if isinstance(vsechna_data.columns, pd.MultiIndex):
                if ticker in vsechna_data.columns.get_level_values(0):
                    df_ticker = vsechna_data[ticker]
                else:
                    chyby_temp.append(f"{ticker}: Chybí v odpovědi ze serveru")
                    continue
            else:
                df_ticker = vsechna_data

            res, df_indikatory = analyzuj_akcii(df_ticker, ticker, nazev)
            if res is not None:
                vysledky.append(res)
                historie_temp[ticker] = df_indikatory
            else:
                chyby_temp.append(f"{ticker}: Nedostatek historických dat (<100 dní)")
        except Exception as e:
            chyby_temp.append(f"{ticker}: {str(e)}")

        progress_bar.progress((idx + 1) / celkem)

    status_text.empty()
    progress_bar.empty()
    return vysledky, historie_temp, chyby_temp

if "df_vysledky" not in st.session_state:
    st.session_state.df_vysledky = None
if "historie_dict" not in st.session_state:
    st.session_state.historie_dict = {}
if "chyby" not in st.session_state:
