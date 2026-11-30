import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Inteligentní Skener Trhu", layout="wide")

st.title("🛡️ Automatický XGBoost Skener (TOP 30 Akcií)")
st.write("Live přehled 30 nejvhodnějších amerických mega-caps akcií na jedno kliknutí.")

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
min_pravdepodobnost = st.sidebar.slider("Minimální jistota AI pro signál (%):", min_value=50, max_value=80, value=55, step=1)

def ziskej_sentiment_zprav(ticker):
    try:
        ticker_obj = yf.Ticker(ticker)
        zpravy = ticker_obj.news
        if not zpravy:
            return 0.0
        analyzer = SentimentIntensityAnalyzer()
        skore = []
        for z in zpravy:
            # Ošetření starší i novější struktury yfinance
            titulek = z.get('title') or z.get('content', {}).get('title', '')
            if titulek:
                skore.append(analyzer.polarity_scores(titulek)['compound'])
        return float(np.mean(skore)) if skore else 0.0
    except Exception:
        return 0.0

def priprav_data_a_predikuj(ticker):
    try:
        df = yf.download(ticker, period="2y", interval="1d", progress=False)
        if df.empty or len(df) < 100:
            return None

        # Odstranění MultiIndexu sloupců, pokud ho yfinance vrátí
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Technické indikátory (Features)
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

        # Volatilita (ATR aproximace pro Stop-Loss)
        df['Volatility'] = df['Return'].rolling(window=14).std()

        # Cílová proměnná: 1 pokud zítra cena zavře výše než dnes, jinak 0
        df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

        # Poslední řádek (dnešní data) pro finální predikci zítřka
        posledni_data = df.iloc[[-1]].copy()
        
        # Data pro trénink (bez posledního řádku, kde neznáme zítřek)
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
        
        # Predikce na zítřek
        X_aktualni = posledni_data[features]
        pravdepodobnost_rustu = float(model.predict_proba(X_aktualni)[0][1]) * 100
        
        aktualni_cena = float(posledni_data['Close'].iloc[0])
        volatilita = float(posledni_data['Volatility'].iloc[0])
        sentiment = ziskej_sentiment_zprav(ticker)

        # Výpočet position sizingu (Stop-Loss nastaven na 2x denní volatilitu)
        sl_vzdalenost = aktualni_cena * (volatilita * 2) if volatilita > 0 else aktualni_cena * 0.02
        risk_v_dolarech = kapital * (max_risk_procenta / 100.0)
        pocet_akcii = risk_v_dolarech / sl_vzdalenost
        hodnota_pozice = pocet_akcii * aktualni_cena

        # Omezení, aby hodnota pozice nepřesáhla dostupný kapitál
        if hodnota_pozice > kapital:
            pocet_akcii = kapital / aktualni_cena
            hodnota_pozice = kapital

        return {
            "Ticker": ticker,
            "Cena ($)": round(aktualni_cena, 2),
            "Šance na růst (%)": round(pravdepodobnost_rustu, 1),
            "Přesnost modelu (%)": round(presnost, 1),
            "Sentiment zpráv": round(sentiment, 2),
            "Stop-Loss ($)": round(aktualni_cena - sl_vzdalenost, 2),
            "Doporučený objem (ks)": round(pocet_akcii, 2),
            "Velikost pozice ($)": round(hodnota_pozice, 2)
        }
    except Exception:
        return None

# --- HLAVNÍ TLAČÍTKO A VÝPIS VÝSLEDKŮ ---
if st.button("🚀 Spustit skenování TOP 30 akcií", type="primary"):
    vysledky = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    celkem = len(watchlist)

    for i, (nazev, ticker) in enumerate(watchlist.items()):
        status_text.text(f"Analyzuji {nazev} ({ticker})... [{i+1}/{celkem}]")
        res = priprav_data_a_predikuj(ticker)
        if res:
            res["Společnost"] = nazev
            vysledky.append(res)
        progress_bar.progress((i + 1) / celkem)

    status_text.empty()
    progress_bar.empty()

    if vysledky:
        df_vysledky = pd.DataFrame(vysledky)
        # Seřazení podle pravděpodobnosti růstu od nejvyšší
        df_vysledky = df_vysledky.sort_values(by="Šance na růst (%)", ascending=False)

        # Přesunutí sloupce Společnost na začátek
        sloupce = ["Společnost"] + [c for c in df_vysledky.columns if c != "Společnost"]
        df_vysledky = df_vysledky[sloupce]

        # Filtrování nákupních signálů
        signaly = df_vysledky[
            (df_vysledky["Šance na růst (%)"] >= min_pravdepodobnost) & 
            (df_vysledky["Sentiment zpráv"] >= 0)
        ]

        st.subheader(f"🔥 Nejlepší příležitosti (Jistota ≥ {min_pravdepodobnost}% a pozitivní/neutrální sentiment)")
        if not signaly.empty:
            st.dataframe(signaly, use_container_width=True, hide_index=True)
        else:
            st.info("Žádná akcie momentálně nesplňuje přísná kritéria pro vstup.")

        st.subheader("📊 Kompletní přehled všech 30 akcií")
        st.dataframe(df_vysledky, use_container_width=True, hide_index=True)
    else:
        st.error("Nepodařilo se stáhnout data z trhu. Zkontrolujte připojení k internetu nebo knihovnu yfinance.")
