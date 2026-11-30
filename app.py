import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Inteligentní Skener Trhu", layout="wide")

st.title("🛡️ Automatický XGBoost Skener (BUY / SELL Ranking)")
st.write("Live přehled 30 amerických mega-caps akcií seřazený podle síly obchodního signálu.")

# --- DIGITÁLNÍ WATCHLIST: 30 NEJVHODNĚJŠÍCH AMERICKÝCH AKCIÍ ---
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

# --- SIDEBAR CONFIG ---
st.sidebar.header("💰 Nastavení XTB Účtu")
kapital = st.sidebar.number_input("Zůstatek na účtu ($):", min_value=100.0, value=2000.0, step=100.0)
max_risk_procenta = st.sidebar.slider("Maximální risk na obchod (%):", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
min_sila_signalu = st.sidebar.slider("Minimální síla signálu pro doporučení:", min_value=50, max_value=90, value=60, step=1)
pouzit_sentiment = st.sidebar.checkbox("Analyzovat sentiment zpráv (pomalejší)", value=True)

# Hromadné stažení všech dat najednou (řeší blokování ze strany Yahoo Finance)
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
        for z in zpravy[:5]:  # Bere jen 5 nejnovějších zpráv pro rychlost
            titulek = z.get('title') or z.get('content', {}).get('title', '')
            if titulek:
                skore.append(analyzer.polarity_scores(titulek)['compound'])
        return float(np.mean(skore)) if skore else 0.0
    except Exception:
        return 0.0

def analyzuj_akcii(df_raw, ticker, nazev):
    # Očištění dat pro konkrétní ticker
    df = df_raw.dropna(subset=['Close']).copy()
    if len(df) < 100:
        return None

    # Technické indikátory
    df['Return'] = df['Close'].pct_change()
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_Ratio'] = df['SMA_10'] / df['SMA_50']
    
    # RSI (14 dní)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # Volatilita pro Stop-Loss
    df['Volatility'] = df['Return'].rolling(window=14).std()

    # Cílová proměnná: 1 = růst, 0 = pokles
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

    posledni_data = df.iloc[[-1]].copy()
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

    presnost = accuracy_score(y_test, model.predict(X_test)) * 100
    
    X_aktualni = posledni_data[features]
    pravdepodobnost_rustu = float(model.predict_proba(X_aktualni)) * 100
    pravdepodobnost_poklesu = 100.0 - pravdepodobnost_rustu
    
    aktualni_cena = float(posledni_data['Close'].iloc)
    volatilita = float(posledni_data['Volatility'].iloc)
    rsi_aktualni = float(posledni_data['RSI'].iloc)
    
    sentiment = ziskej_sentiment_zprav(ticker) if pouzit_sentiment else 0.0

    # Výpočet skóre (0 - 100 bodů)
    if pouzit_sentiment:
        sentiment_buy_norm = (sentiment + 1) * 50
        sentiment_sell_norm = (1 - sentiment) * 50
        buy_skore = (pravdepodobnost_rustu * 0.60) + (sentiment_buy_norm * 0.25) + (presnost * 0.15)
        sell_skore = (pravdepodobnost_poklesu * 0.60) + (sentiment_sell_norm * 0.25) + (presnost * 0.15)
    else:
        buy_skore = (pravdepodobnost_rustu * 0.80) + (presnost * 0.20)
        sell_skore = (pravdepodobnost_poklesu * 0.80) + (presnost * 0.20)

    sl_vzdalenost = aktualni_cena * (volatilita * 2) if volatilita > 0 else aktualni_cena * 0.02
    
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

    return {
        "Společnost": nazev,
        "Ticker": ticker,
        "Signál": smer,
        "Síla signálu (0-100)": round(sila_signalu, 1),
        "Cena ($)": round(aktualni_cena, 2),
        "Šance Růst (%)": round(pravdepodobnost_rustu, 1),
        "Šance Pokles (%)": round(pravdepodobnost_poklesu, 1),
        "Sentiment": round(sentiment, 2),
        "RSI": round(rsi_aktualni, 1),
        "Přesnost AI (%)": round(presnost, 1),
        "Stop-Loss ($)": round(stop_loss, 2),
        "Objem (ks)": round(pocet_akcii, 2),
        "Pozice ($)": round(hodnota_pozice, 2)
    }

# --- HLAVNÍ TLAČÍTKO A VÝPIS VÝSLEDKŮ ---
if st.button("🚀 Spustit skenování a seřadit signály", type="primary"):
    tickers_list = list(watchlist.values())
    
    with st.spinner("Stahuji historická data z trhu pro všech 30 akcií najednou..."):
        try:
            vsechna_data = stahni_hromadna_data(tickers_list)
        except Exception as e:
            st.error(f"Kritická chyba při stahování dat z Yahoo Finance: {e}")
            st.stop()

    if vsechna_data is None or vsechna_data.empty:
        st.error("Yahoo Finance vrátilo prázdnou tabulku. Pravděpodobně máte dočasně zablokovanou IP adresu (Rate Limit) nebo je potřeba aktualizovat knihovnu příkazem: pip install --upgrade yfinance")
        st.stop()

    vysledky = []
    chyby = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    celkem = len(watchlist)

    for i, (nazev, ticker) in enumerate(watchlist.items()):
        status_text.text(f"Trénuji XGBoost pro {nazev} ({ticker})... [{i+1}/{celkem}]")
        try:
            # Extrakce dat konkrétního tickeru z hromadného DataFrame
            if isinstance(vsechna_data.columns, pd.MultiIndex):
                if ticker in vsechna_data.columns.get_level_values(0):
                    df_ticker = vsechna_data[ticker]
                else:
                    chyby.append(f"{ticker}: Chybí v odpovědi ze serveru")
                    continue
            else:
                df_ticker = vsechna_data

            res = analyzuj_akcii(df_ticker, ticker, nazev)
            if res:
                vysledky.append(res)
            else:
                chyby.append(f"{ticker}: Nedostatek historických dat (<100 dní)")
        except Exception as e:
            chyby.append(f"{ticker}: {str(e)}")
            
        progress_bar.progress((i + 1) / celkem)

    status_text.empty()
    progress_bar.empty()

    if chyby:
        with st.expander(f"⚠️ Zobrazit technické detaily ({len(chyby)} upozornění)"):
            for ch in chyby:
                st.write(ch)

    if vysledky:
        df_vysledky = pd.DataFrame(vysledky)
        df_vysledky = df_vysledky.sort_values(by="Síla signálu (0-100)", ascending=False)

        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🟢 TOP Příležitosti pro BUY (Nákup)")
            top_buy = df_vysledky[df_vysledky["Signál"].str.contains("BUY")].head(5)
            if not top_buy.empty:
                st.dataframe(top_buy[["Ticker", "Síla signálu (0-100)", "Cena ($)", "Šance Růst (%)", "Sentiment", "Stop-Loss ($)", "Objem (ks)"]], use_container_width=True, hide_index=True)
            else:
                st.info("Žádná akcie nesplňuje limit pro silný BUY.")

        with col2:
            st.subheader("🔴 TOP Příležitosti pro SELL (Prodej / Short)")
            top_sell = df_vysledky[df_vysledky["Signál"].str.contains("SELL")].head(5)
            if not top_sell.empty:
                st.dataframe(top_sell[["Ticker", "Síla signálu (0-100)", "Cena ($)", "Šance Pokles (%)", "Sentiment", "Stop-Loss ($)", "Objem (ks)"]], use_container_width=True, hide_index=True)
            else:
                st.info("Žádná akcie nesplňuje limit pro silný SELL.")

        st.divider()
        st.subheader("📊 Kompletní žebříček všech akcií (od nejsilnějšího signálu)")
