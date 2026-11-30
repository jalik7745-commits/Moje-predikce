def vykresli_graf_akcie(df_historie, info_radek, pocet_dni=126):
    df_plot = df_historie.tail(pocet_dni).copy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    fig.patch.set_facecolor('#0e1117')

    ax1.set_facecolor('#0e1117')
    ax1.plot(df_plot.index, df_plot['Close'], label='Cena ($)', color='#00d4ff', linewidth=2)
    ax1.plot(df_plot.index, df_plot['SMA_10'], label='SMA 10', color='#ffa500', linewidth=1.2)
    ax1.plot(df_plot.index, df_plot['SMA_50'], label='SMA 50', color='#ff4b4b', linewidth=1.2)
    ax1.axhline(y=info_radek["Stop-Loss ($)"], color='#ff2b2b', linestyle='--', linewidth=1.3, label=f"Stop-Loss ({info_radek['Stop-Loss ($)']} $)")
    ax1.scatter(df_plot.index[-1], info_radek["Cena ($)"], color='#00ff88', zorder=5, s=60, label=f"Aktuální cena ({info_radek['Cena ($)']} $)")
    ax1.set_title(f"{info_radek['Společnost']} ({info_radek['Ticker']}) — {info_radek['Signál']}", color='white', fontsize=13)
    ax1.tick_params(colors='white')
    ax1.grid(True, linestyle=':', alpha=0.25, color='gray')
    ax1.legend(loc='upper left', facecolor='#1e2127', edgecolor='none', labelcolor='white')

    ax2.set_facecolor('#0e1117')
    ax2.plot(df_plot.index, df_plot['RSI'], label='RSI (14)', color='#b19cd9', linewidth=1.5)
    ax2.axhline(70, color='#ff4b4b', linestyle='--', linewidth=1)
    ax2.axhline(30, color='#00ff88', linestyle='--', linewidth=1)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("RSI", color='white')
    ax2.tick_params(colors='white')
    ax2.grid(True, linestyle=':', alpha=0.25, color='gray')
    plt.tight_layout()
    return fig

if "df_vysledky" not in st.session_state:
    st.session_state.df_vysledky = None
if "historie_dict" not in st.session_state:
    st.session_state.historie_dict = {}

if st.button("🚀 Spustit skenování a seřadit signály", type="primary"):
    with st.spinner("Stahuji historická data pro 30 akcií najednou..."):
        vsechna_data = stahni_hromadna_data(list(watchlist.values()))

    if vsechna_data is None or vsechna_data.empty:
        st.error("Nepodařilo se stáhnout data z Yahoo Finance.")
        st.stop()

    vysledky = []
    historie_temp = {}
    progress_bar = st.progress(0)
    polozky = list(watchlist.items())

    for idx in range(len(polozky)):
        nazev, ticker = polozky[idx]
        try:
            df_ticker = vsechna_data[ticker] if isinstance(vsechna_data.columns, pd.MultiIndex) else vsechna_data
            res, df_ind = analyzuj_akcii(df_ticker, ticker, nazev)
            if res is not None:
                vysledky.append(res)
                historie_temp[ticker] = df_ind
        except Exception:
            pass
        progress_bar.progress((idx + 1) / len(polozky))

    progress_bar.empty()
    if vysledky:
        st.session_state.df_vysledky = pd.DataFrame(vysledky).sort_values(by="Síla signálu (0-100)", ascending=False).reset_index(drop=True)
        st.session_state.historie_dict = historie_temp

if st.session_state.df_vysledky is not None:
    df_vysledky = st.session_state.df_vysledky
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🟢 TOP 5 BUY (Nákup)")
        st.dataframe(df_vysledky[df_vysledky["Signál"].str.contains("BUY")].head(5)[["Ticker", "Síla signálu (0-100)", "Cena ($)", "Šance Růst (%)", "Stop-Loss ($)", "Objem (ks)"]], use_container_width=True, hide_index=True)
    with col2:
        st.subheader("🔴 TOP 5 SELL (Prodej / Short)")
        st.dataframe(df_vysledky[df_vysledky["Signál"].str.contains("SELL")].head(5)[["Ticker", "Síla signálu (0-100)", "Cena ($)", "Šance Pokles (%)", "Stop-Loss ($)", "Objem (ks)"]], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📊 Kompletní žebříček (klikněte na řádek pro zobrazení grafu)")
    udalost = st.dataframe(df_vysledky, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row")

    st.divider()
    st.subheader("📈 Detailní graf vybrané akcie")
    vybrane = udalost.selection.rows if udalost and hasattr(udalost, "selection") else []
    col_v, col_o = st.columns(2)
    with col_v:
        if vybrane:
            vybrany_ticker = str(df_vysledky.at[vybrane.pop(), "Ticker"])
            st.info(f"Vybráno z tabulky: **{vybrany_ticker}**")
        else:
            vybrany_ticker = st.selectbox("Nebo vyberte ze seznamu:", options=df_vysledky["Ticker"].tolist())
    with col_o:
        obdobi_map = {"3 měsíce": 63, "6 měsíců": 126, "1 rok": 252, "2 roky": 504}
        vybrane_obdobi = st.selectbox("Horizont:", list(obdobi_map.keys()), index=1)

    if vybrany_ticker in st.session_state.historie_dict:
        info_radek = df_vysledky[df_vysledky["Ticker"] == vybrany_ticker].tail(1).squeeze()
        fig = vykresli_graf_akcie(st.session_state.historie_dict[vybrany_ticker], info_radek, pocet_dni=obdobi_map[vybrane_obdobi])
        st.pyplot(fig)
        plt.close(fig)
