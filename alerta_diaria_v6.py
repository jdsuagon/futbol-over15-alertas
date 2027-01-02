import os
import json
import math
import urllib.parse
from datetime import datetime, timedelta, timezone
import requests
import pandas as pd
import numpy as np

# ==============================================================================
# MOTOR UNIFICADO V6.0 (CLOUD-FIRST)
# Modulos aprobados (>= 90% historico, ROI positivo):
#   1. OVER 1.5 (V5): Bundesliga (D1), Premier League (E0), Belgica (B1)
#   2. TOP 5 LOCAL 1X: La Liga (SP1) con cuota mercado 1X >= 1.10
#   3. DOBLE SUGERIDA (Parlay de 2): combinacion automatica de los 2 mejores picks
# ==============================================================================

TZ_COL = timezone(timedelta(hours=-5))
AHORA_COL = datetime.now(TZ_COL)
HORIZONTE_HORAS = 72  # Analiza partidos en las proximas 72 horas (incluye fin de semana)

ODDS_API_KEY = os.getenv("ODDS_API_KEY", "").strip()
WHATSAPP_PHONE = os.getenv("WHATSAPP_PHONE", "").strip()
CALLMEBOT_APIKEY = os.getenv("CALLMEBOT_APIKEY", "").strip()

# Parametros calibrados Over 1.5 V5
VENTANA_O15 = 10
MIN_PARTIDOS_O15 = 6
MIN_CONSISTENCIA = 0.80
MIN_DEFENSA_MURO = 0.85
MAX_AVG_OVER25 = 1.60
DIAS_PAUSA_LARGA = 14
DIAS_BLOQUEO_POST_PAUSA = 7

# Parametros calibrados La Liga Top 5 Local 1X
MIN_PARTIDOS_TABLA = 8
MIN_CUOTA_1X_MKT = 1.10

LIGAS_OVER15 = {
    "D1": {"nombre": "Bundesliga", "odds_key": "soccer_germany_bundesliga", "min_lambda": 3.2},
    "E0": {"nombre": "Premier League", "odds_key": "soccer_epl", "min_lambda": 3.2},
    "B1": {"nombre": "Jupiler Pro League", "odds_key": "soccer_belgium_first_div", "min_lambda": 3.2},
}

LIGA_TOP5_1X = {
    "SP1": {"nombre": "La Liga", "odds_key": "soccer_spain_la_liga"}
}

# Mapeo de nombres The Odds API -> Football-Data.co.uk
ALIAS_EQUIPOS = {
    # Premier League
    "manchester united": "man united",
    "manchester city": "man city",
    "newcastle united": "newcastle",
    "tottenham hotspur": "tottenham",
    "west ham united": "west ham",
    "wolverhampton wanderers": "wolves",
    "nottingham forest": "nott'm forest",
    "brighton and hove albion": "brighton",
    "leicester city": "leicester",
    "ipswich town": "ipswich",
    "leeds united": "leeds",
    "afc bournemouth": "bournemouth",
    # Bundesliga
    "bayern munich": "bayern munich",
    "fc bayern munchen": "bayern munich",
    "borussia dortmund": "dortmund",
    "bayer leverkusen": "leverkusen",
    "borussia monchengladbach": "m'gladbach",
    "eintracht frankfurt": "ein frankfurt",
    "rb leipzig": "rb leipzig",
    "vfb stuttgart": "stuttgart",
    "vfl wolfsburg": "wolfsburg",
    "sc freiburg": "freiburg",
    "fsv mainz 05": "mainz",
    "1. fsv mainz 05": "mainz",
    "tsg hoffenheim": "hoffenheim",
    "fc augsburg": "augsburg",
    "sv werder bremen": "werder bremen",
    "1. fc union berlin": "union berlin",
    "1. fc heidenheim": "heidenheim",
    "fc st. pauli": "st pauli",
    "vfl bochum": "bochum",
    "1. fc koln": "fc koln",
    # La Liga
    "atletico madrid": "ath madrid",
    "athletic bilbao": "ath bilbao",
    "real betis": "betis",
    "real sociedad": "sociedad",
    "celta vigo": "celta",
    "deportivo alaves": "alaves",
    "rayo vallecano": "vallecano",
    "rcd espanyol": "espanol",
    "rcd mallorca": "mallorca",
    "real valladolid": "valladolid",
    "ud las palmas": "las palmas",
    "cd leganes": "leganes",
    # Belgica
    "club brugge kv": "club brugge",
    "royal union saint-gilloise": "st. gilloise",
    "union saint-gilloise": "st. gilloise",
    "krc genk": "genk",
    "rsc anderlecht": "anderlecht",
    "kaa gent": "gent",
    "royal antwerp fc": "antwerp",
    "standard liege": "standard",
    "cercle brugge ksv": "cercle brugge",
    "kv mechelen": "mechelen",
    "oh leuven": "oud-heverlee leuven",
    "sint-truidense vv": "st truiden",
    "kvc westerlo": "westerlo",
    "sporting charleroi": "charleroi",
    "kv kortrijk": "kortrijk",
    "fcv dender eh": "dender",
}


def temporada_actual_codigo():
    """Devuelve codigo de temporada Football-Data (ej. Enero 2027 -> '2627')."""
    anio = AHORA_COL.year
    if AHORA_COL.month >= 8:
        return f"{str(anio)[-2:]}{str(anio + 1)[-2:]}"
    return f"{str(anio - 1)[-2:]}{str(anio)[-2:]}"


def normalizar_nombre(nombre):
    if not nombre:
        return ""
    s = str(nombre).strip().lower()
    reemplazos = {
        "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ñ": "n",
        "ü": "u", "ö": "o", "ä": "a", "ß": "ss"
    }
    for k, v in reemplazos.items():
        s = s.replace(k, v)
    return ALIAS_EQUIPOS.get(s, s)


def buscar_equipo_en_dict(nombre_api, diccionario):
    """Empareja nombre de The Odds API con claves del historial de Football-Data."""
    norm = normalizar_nombre(nombre_api)
    if norm in diccionario:
        return norm
    for k in diccionario.keys():
        if norm in k or k in norm:
            return k
    palabras = [p for p in norm.split() if len(p) >= 4]
    for k in diccionario.keys():
        if any(p in k for p in palabras):
            return k
    return None


def descargar_csv_liga(codigo_liga, temporada):
    """Descarga CSV oficial de Football-Data o usa copia local en datos/{temp}/."""
    ruta_local = os.path.join("datos", temporada, f"{codigo_liga}.csv")
    if os.path.exists(ruta_local):
        try:
            return pd.read_csv(ruta_local)
        except Exception:
            pass

    url = f"https://www.football-data.co.uk/mmz4281/{temporada}/{codigo_liga}.csv"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        resp.raise_for_status()
        from io import StringIO
        return pd.read_csv(StringIO(resp.text))
    except Exception as e:
        print(f"[AVISO] No se pudo cargar CSV {codigo_liga} ({temporada}): {e}")
        return None


def obtener_proximos_partidos_odds(sport_key, markets="h2h,totals"):
    """Consulta proximos partidos y cuotas en The Odds API (plan gratuito)."""
    if not ODDS_API_KEY:
        print("[AVISO] Falta ODDS_API_KEY en variables de entorno.")
        return []

    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "eu",
        "markets": markets,
        "oddsFormat": "decimal",
    }
    try:
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        eventos = r.json()
    except Exception as e:
        print(f"[AVISO] Error consultando The Odds API ({sport_key}): {e}")
        return []

    filtrados = []
    limite = AHORA_COL + timedelta(hours=HORIZONTE_HORAS)
    for ev in eventos:
        try:
            dt_utc = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
            dt_col = dt_utc.astimezone(TZ_COL)
            if AHORA_COL - timedelta(minutes=15) <= dt_col <= limite:
                ev["_dt_col"] = dt_col
                filtrados.append(ev)
        except Exception:
            continue
    return filtrados


def extraer_cuotas_evento(evento):
    """Extrae promedio de cuotas Over 2.5, Over 1.5 (si existe) y 1X2 (H, D, A)."""
    o25_list, o15_list, h_list, d_list, a_list = [], [], [], [], []
    home_raw = evento.get("home_team", "")
    away_raw = evento.get("away_team", "")

    for bm in evento.get("bookmakers", []):
        for m in bm.get("markets", []):
            key = m.get("key")
            if key == "totals":
                for out in m.get("outcomes", []):
                    if out.get("name") == "Over":
                        pt = out.get("point")
                        price = out.get("price")
                        if pt == 2.5 and price:
                            o25_list.append(float(price))
                        elif pt == 1.5 and price:
                            o15_list.append(float(price))
            elif key == "h2h":
                for out in m.get("outcomes", []):
                    nm = out.get("name")
                    price = out.get("price")
                    if not price:
                        continue
                    if nm == home_raw:
                        h_list.append(float(price))
                    elif nm == away_raw:
                        a_list.append(float(price))
                    elif nm == "Draw":
                        d_list.append(float(price))

    avg_o25 = round(float(np.mean(o25_list)), 3) if o25_list else None
    avg_o15 = round(float(np.mean(o15_list)), 3) if o15_list else None
    avg_h = round(float(np.mean(h_list)), 3) if h_list else None
    avg_d = round(float(np.mean(d_list)), 3) if d_list else None
    avg_a = round(float(np.mean(a_list)), 3) if a_list else None

    cuota_1x = None
    if avg_h and avg_d and avg_h > 1.0 and avg_d > 1.0:
        cuota_1x = round(1.0 / ((1.0 / avg_h) + (1.0 / avg_d)), 3)

    return {
        "avg_o25": avg_o25,
        "avg_o15": avg_o15,
        "avg_h": avg_h,
        "avg_d": avg_d,
        "avg_a": avg_a,
        "cuota_1x": cuota_1x,
    }


def verificar_pausa_larga(df_fechas):
    """Compuerta 5 automatica: verifica si la liga viene de una pausa >= 14 dias."""
    if df_fechas.empty:
        return False
    ultima_fecha = df_fechas.max()
    dias_desde_ultimo = (AHORA_COL.replace(tzinfo=None) - ultima_fecha).days
    if dias_desde_ultimo >= DIAS_PAUSA_LARGA:
        return True
    # Tambien revisa si hubo una pausa >= 14 dias en los ultimos 7 dias
    fechas = sorted(df_fechas.unique())
    for i in range(1, len(fechas)):
        if (fechas[i] - fechas[i - 1]).days >= DIAS_PAUSA_LARGA:
            dias_post = (AHORA_COL.replace(tzinfo=None) - fechas[i]).days
            if 0 <= dias_post < DIAS_BLOQUEO_POST_PAUSA:
                return True
    return False


def prob_over15(lam):
    p0 = math.exp(-lam)
    p1 = lam * p0
    return 1.0 - (p0 + p1)


def analizar_modulo_over15(temporada):
    """Evalua Bundesliga (D1), Premier League (E0) y Belgica (B1) con Motor V5."""
    picks = []
    for cod, cfg in LIGAS_OVER15.items():
        df = descargar_csv_liga(cod, temporada)
        if df is None:
            continue

        req = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST"]
        if not all(c in df.columns for c in req):
            continue

        df = df.dropna(subset=req).copy()
        df["Date_dt"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df = df.dropna(subset=["Date_dt"]).sort_values("Date_dt")

        if verificar_pausa_larga(df["Date_dt"]):
            print(f"[PAUSA] {cfg['nombre']} ({cod}) en bloqueo post-receso >= 14 dias.")
            continue

        hist_l, hist_v = {}, {}
        for _, row in df.iterrows():
            l_key = normalizar_nombre(row["HomeTeam"])
            v_key = normalizar_nombre(row["AwayTeam"])
            fthg, ftag = int(row["FTHG"]), int(row["FTAG"])
            hst, ast = float(row["HST"]), float(row["AST"])
            m_l = 0.60 * fthg + 0.40 * (hst * 0.32)
            m_v = 0.60 * ftag + 0.40 * (ast * 0.32)
            o15 = 1 if (fthg + ftag) >= 2 else 0

            hist_l.setdefault(l_key, []).append({"atk": m_l, "def": m_v, "o15": o15})
            hist_v.setdefault(v_key, []).append({"atk": m_v, "def": m_l, "o15": o15})

        eventos = obtener_proximos_partidos_odds(cfg["odds_key"], markets="totals")
        for ev in eventos:
            local_raw = ev.get("home_team", "")
            visita_raw = ev.get("away_team", "")
            l_k = buscar_equipo_en_dict(local_raw, hist_l)
            v_k = buscar_equipo_en_dict(visita_raw, hist_v)
            if not l_k or not v_k:
                continue

            hl = hist_l[l_k][-VENTANA_O15:]
            hv = hist_v[v_k][-VENTANA_O15:]
            if len(hl) < MIN_PARTIDOS_O15 or len(hv) < MIN_PARTIDOS_O15:
                continue

            cuotas = extraer_cuotas_evento(ev)
            avg_o25 = cuotas["avg_o25"]
            if avg_o25 is None or avg_o25 > MAX_AVG_OVER25:
                continue

            h_atk = float(np.mean([x["atk"] for x in hl]))
            h_def = float(np.mean([x["def"] for x in hl]))
            h_cons = float(np.mean([x["o15"] for x in hl]))

            a_atk = float(np.mean([x["atk"] for x in hv]))
            a_def = float(np.mean([x["def"] for x in hv]))
            a_cons = float(np.mean([x["o15"] for x in hv]))

            # Compuertas 2 y 3
            if h_cons < MIN_CONSISTENCIA or a_cons < MIN_CONSISTENCIA:
                continue
            if h_def < MIN_DEFENSA_MURO or a_def < MIN_DEFENSA_MURO:
                continue

            lam_tot = ((h_atk + a_def) / 2.0) + ((a_atk + h_def) / 2.0)
            if lam_tot < cfg["min_lambda"]:
                continue

            perfil = "FRANCOTIRADOR" if lam_tot >= 3.4 else "VOLUMEN"
            prob = round(prob_over15(lam_tot) * 100.0, 1)
            cuota_min = 1.12 if perfil == "FRANCOTIRADOR" else 1.14
            cuota_est = cuotas["avg_o15"] if cuotas["avg_o15"] else (1.15 if perfil == "FRANCOTIRADOR" else 1.17)
            dt_col = ev["_dt_col"]

            prioridad = 1 if (perfil == "FRANCOTIRADOR" and cod in ("D1", "E0")) else (3 if cod == "B1" else 4)

            picks.append({
                "id": f"O15_{cod}_{dt_col.strftime('%Y%m%d')}_{l_k[:6]}_{v_k[:6]}",
                "estrategia": "OVER 1.5",
                "perfil": perfil,
                "liga": cfg["nombre"],
                "codigo_liga": cod,
                "local": local_raw,
                "visitante": visita_raw,
                "fecha_col": dt_col.strftime("%Y-%m-%d %H:%M COL"),
                "fecha_iso": dt_col.isoformat(),
                "mercado_wplay": "Total Goles: Mas de 1.5",
                "cuota_min": cuota_min,
                "cuota_est": round(cuota_est, 2),
                "prob_pct": prob,
                "prob_historica": 94.8 if perfil == "FRANCOTIRADOR" else 92.3,
                "metrica_clave": f"Lambda {lam_tot:.2f} | Avg>2.5: {avg_o25:.2f}",
                "detalle_extra": f"Consistencia L:{int(h_cons*100)}% V:{int(a_cons*100)}% | Def L:{h_def:.2f} V:{a_def:.2f}",
                "prioridad": prioridad,
            })
    return picks


def analizar_modulo_laliga_1x(temporada):
    """Evalua La Liga (SP1) con estrategia validada Top 5 Local 1X (Cuota >= 1.10)."""
    picks = []
    cfg = LIGA_TOP5_1X["SP1"]
    df = descargar_csv_liga("SP1", temporada)
    if df is None:
        return picks

    req = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    if not all(c in df.columns for c in req):
        return picks

    df = df.dropna(subset=req).copy()
    df["Date_dt"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date_dt"]).sort_values("Date_dt")

    if verificar_pausa_larga(df["Date_dt"]):
        print("[PAUSA] La Liga (SP1) en bloqueo post-receso >= 14 dias.")
        return picks

    # Reconstruir tabla de posiciones real
    tabla = {}
    for _, row in df.iterrows():
        l_k = normalizar_nombre(row["HomeTeam"])
        v_k = normalizar_nombre(row["AwayTeam"])
        fthg, ftag = int(row["FTHG"]), int(row["FTAG"])
        for eq in (l_k, v_k):
            if eq not in tabla:
                tabla[eq] = {"pj": 0, "pts": 0, "gf": 0, "ga": 0}
        tabla[l_k]["pj"] += 1
        tabla[v_k]["pj"] += 1
        tabla[l_k]["gf"] += fthg
        tabla[l_k]["ga"] += ftag
        tabla[v_k]["gf"] += ftag
        tabla[v_k]["ga"] += fthg
        if fthg > ftag:
            tabla[l_k]["pts"] += 3
        elif fthg < ftag:
            tabla[v_k]["pts"] += 3
        else:
            tabla[l_k]["pts"] += 1
            tabla[v_k]["pts"] += 1

    ordenados = sorted(
        tabla.items(),
        key=lambda kv: (kv[1]["pts"], kv[1]["gf"] - kv[1]["ga"], kv[1]["gf"], kv[0]),
        reverse=True,
    )
    posiciones = {eq: idx for idx, (eq, _) in enumerate(ordenados, start=1)}

    eventos = obtener_proximos_partidos_odds(cfg["odds_key"], markets="h2h")
    for ev in eventos:
        local_raw = ev.get("home_team", "")
        visita_raw = ev.get("away_team", "")
        l_k = buscar_equipo_en_dict(local_raw, tabla)
        v_k = buscar_equipo_en_dict(visita_raw, tabla)
        if not l_k or not v_k:
            continue

        if tabla[l_k]["pj"] < MIN_PARTIDOS_TABLA or tabla[v_k]["pj"] < MIN_PARTIDOS_TABLA:
            continue

        pos_l = posiciones[l_k]
        pos_v = posiciones[v_k]

        # Regla validada: Local en Top 5 (1-5) vs Visitante fuera del Top 5 (6-20)
        if not (pos_l <= 5 and pos_v >= 6):
            continue

        cuotas = extraer_cuotas_evento(ev)
        c1x = cuotas["cuota_1x"]
        if c1x is None or c1x < MIN_CUOTA_1X_MKT:
            continue

        dt_col = ev["_dt_col"]
        prob_mkt = round((1.0 / c1x) * 100.0, 1)

        picks.append({
            "id": f"1X_SP1_{dt_col.strftime('%Y%m%d')}_{l_k[:6]}_{v_k[:6]}",
            "estrategia": "LA LIGA 1X",
            "perfil": "TOP 5 LOCAL",
            "liga": "La Liga",
            "codigo_liga": "SP1",
            "local": local_raw,
            "visitante": visita_raw,
            "fecha_col": dt_col.strftime("%Y-%m-%d %H:%M COL"),
            "fecha_iso": dt_col.isoformat(),
            "mercado_wplay": "Doble Oportunidad: 1X (Local o Empate)",
            "cuota_min": 1.12,
            "cuota_est": round(max(1.05, c1x - 0.02), 2),
            "prob_pct": prob_mkt,
            "prob_historica": 91.9,
            "metrica_clave": f"Tabla #{pos_l} vs #{pos_v} | 1X Mkt: {c1x:.2f}",
            "detalle_extra": f"Pts L:{tabla[l_k]['pts']} ({tabla[l_k]['pj']} PJ) vs V:{tabla[v_k]['pts']} ({tabla[v_k]['pj']} PJ)",
            "prioridad": 2,
        })

    return picks


def construir_doble_sugerida(picks):
    """Genera sugerencia de Parlay de 2 (maximo permitido) si hay >= 2 picks aprobados."""
    if len(picks) < 2:
        return None
    top2 = sorted(picks, key=lambda x: (x["prioridad"], -x["prob_historica"]))[:2]
    c_comb = round(top2[0]["cuota_est"] * top2[1]["cuota_est"], 2)
    p_conj = round((top2[0]["prob_historica"] / 100.0) * (top2[1]["prob_historica"] / 100.0) * 100.0, 1)
    return {
        "picks_ids": [top2[0]["id"], top2[1]["id"]],
        "resumen": [
            f"{top2[0]['local']} vs {top2[0]['visitante']} ({top2[0]['estrategia']})",
            f"{top2[1]['local']} vs {top2[1]['visitante']} ({top2[1]['estrategia']})",
        ],
        "cuota_combinada_est": c_comb,
        "prob_conjunta_pct": p_conj,
        "nota": "Parlay de 2 (maximo recomendado). Operar solo si ambos pasan Regla 5 y cuota minima en Wplay.",
    }


def enviar_whatsapp(picks, doble):
    if not WHATSAPP_PHONE or not CALLMEBOT_APIKEY:
        print("[INFO] Sin credenciales CallMeBot configuradas. Omitiendo WhatsApp.")
        return

    fecha_hoy = AHORA_COL.strftime("%Y-%m-%d")
    if not picks:
        print("[INFO] Sin picks aprobados hoy. No se envia spam a WhatsApp.")
        return

    lineas = [f"TOP PICKS V6 - {fecha_hoy}", "(Over 1.5 + La Liga 1X)", ""]
    for idx, p in enumerate(picks[:4], start=1):
        lineas.append(f"{idx}. [{p['estrategia']} - {p['perfil']}] {p['liga']}")
        lineas.append(f"   {p['local']} vs {p['visitante']} ({p['fecha_col']})")
        lineas.append(f"   {p['metrica_clave']} | Min Wplay: {p['cuota_min']}+")

    if doble:
        lineas.append("")
        lineas.append(f"DOBLE SUGERIDA (Cuota est. {doble['cuota_combinada_est']} | Prob ~{doble['prob_conjunta_pct']}%):")
        lineas.append(f" - {doble['resumen'][0]}")
        lineas.append(f" - {doble['resumen'][1]}")

    lineas.append("")
    lineas.append("Abre tu App V6 para alarma 45m, Regla 5 y Boleto Rapido.")
    mensaje = "\n".join(lineas)

    url = (
        f"https://api.callmebot.com/whatsapp.php?phone={WHATSAPP_PHONE}"
        f"&text={urllib.parse.quote(mensaje)}&apikey={CALLMEBOT_APIKEY}"
    )
    try:
        r = requests.get(url, timeout=20)
        print(f"[WhatsApp] Estado envio: {r.status_code}")
    except Exception as e:
        print(f"[AVISO] Error enviando WhatsApp: {e}")


def main():
    temporada = temporada_actual_codigo()
    print(f"=== MOTOR UNIFICADO V6.0 | Temporada {temporada} | {AHORA_COL.strftime('%Y-%m-%d %H:%M COL')} ===")

    picks_o15 = analizar_modulo_over15(temporada)
    picks_sp1 = analizar_modulo_laliga_1x(temporada)

    todos = sorted(picks_o15 + picks_sp1, key=lambda x: (x["prioridad"], x["fecha_iso"]))
    doble = construir_doble_sugerida(todos)

    salida = {
        "version": "V6.0",
        "actualizado_col": AHORA_COL.strftime("%Y-%m-%d %H:%M COL"),
        "temporada": temporada,
        "total_picks": len(todos),
        "picks": todos,
        "doble_sugerida": doble,
    }

    with open("picks_live.json", "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2)

    print(f"Picks aprobados: {len(todos)} (Over 1.5: {len(picks_o15)} | La Liga 1X: {len(picks_sp1)})")
    for p in todos:
        print(f"  - [{p['estrategia']}] {p['liga']}: {p['local']} vs {p['visitante']} | {p['metrica_clave']}")
    if doble:
        print(f"  >> DOBLE SUGERIDA: {doble['cuota_combinada_est']}x ({doble['prob_conjunta_pct']}%)")

    enviar_whatsapp(todos, doble)


if __name__ == "__main__":
    main()
