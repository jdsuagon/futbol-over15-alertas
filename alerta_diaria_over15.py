import difflib
import io
import math
import os
import urllib.parse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

# ==============================================================================
# 1. CONFIGURACIÓN DEL MODELO EN PRODUCCIÓN (FASE 3 - CLOUD FIRST)
# ==============================================================================
# Ligas validadas en Fase 2 (3 temporadas 2022-2025):
# - Bundesliga (D1): 97.92% Francotirador
# - Premier League (E0): 92.65% Francotirador
LIGAS_PRODUCCION = [
    {
        "nombre": "Bundesliga",
        "fd_code": "D1",
        "odds_sport": "soccer_germany_bundesliga",
    },
    {
        "nombre": "Premier League",
        "fd_code": "E0",
        "odds_sport": "soccer_epl",
    },
]

# Parámetros calibrados V5
MIN_PARTIDOS_HISTORIAL = 6
VENTANA_ULTIMOS = 10
UMBRAL_LAMBDA_FRANCOTIRADOR = 3.4
UMBRAL_LAMBDA_VOLUMEN = 3.2
UMBRAL_CONSISTENCIA = 0.80
MIN_DEFENSA_CONTRA = 0.85
MAX_AVG_O25 = 1.60
DIAS_PAUSA_RECESO = 14
DIAS_EXCLUSION_POSRECESO = 7

# Horizonte de partidos a revisar (en horas desde ahora: 24h = partidos del día)
HORAS_ADELANTE = 24
TOP_MAX_ALERTAS = 3

# Credenciales leídas desde GitHub Secrets (nunca escribir claves en el código)
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "").strip()
WHATSAPP_PHONE = os.environ.get("WHATSAPP_PHONE", "").strip()
CALLMEBOT_APIKEY = os.environ.get("CALLMEBOT_APIKEY", "").strip()
ENVIAR_SI_VACIO = os.environ.get("ENVIAR_SI_VACIO", "true").lower() == "true"

# Zona horaria Colombia (UTC-5)
TZ_COL = timezone(timedelta(hours=-5))

# Equivalencias comunes entre nombres de equipos en The Odds API y Football-Data.co.uk
ALIAS_EQUIPOS = {
    # Premier League
    "manchester city": "Man City",
    "manchester united": "Man United",
    "nottingham forest": "Nott'm Forest",
    "wolverhampton wanderers": "Wolves",
    "tottenham hotspur": "Tottenham",
    "newcastle united": "Newcastle",
    "west ham united": "West Ham",
    "brighton and hove albion": "Brighton",
    "leicester city": "Leicester",
    "ipswich town": "Ipswich",
    "leeds united": "Leeds",
    "sheffield united": "Sheffield United",
    "afc bournemouth": "Bournemouth",
    # Bundesliga
    "bayern munich": "Bayern Munich",
    "fc bayern munchen": "Bayern Munich",
    "borussia dortmund": "Dortmund",
    "bayer leverkusen": "Leverkusen",
    "borussia monchengladbach": "M'gladbach",
    "eintracht frankfurt": "Ein Frankfurt",
    "rb leipzig": "RB Leipzig",
    "vfb stuttgart": "Stuttgart",
    "vfl wolfsburg": "Wolfsburg",
    "vfl bochum": "Bochum",
    "tsg hoffenheim": "Hoffenheim",
    "1899 hoffenheim": "Hoffenheim",
    "sc freiburg": "Freiburg",
    "1. fsv mainz 05": "Mainz",
    "fsv mainz 05": "Mainz",
    "fc augsburg": "Augsburg",
    "sv werder bremen": "Werder Bremen",
    "1. fc union berlin": "Union Berlin",
    "fc st. pauli": "St Pauli",
    "1. fc heidenheim": "Heidenheim",
    "holstein kiel": "Holstein Kiel",
    "1. fc koln": "FC Koln",
    "hamburger sv": "Hamburg",
}


# ==============================================================================
# 2. UTILIDADES MATEMÁTICAS Y DE TEMPORADA
# ==============================================================================
def prob_over_15(lambda_total: float) -> float:
    p_0 = math.exp(-lambda_total)
    p_1 = lambda_total * math.exp(-lambda_total)
    return 1.0 - (p_0 + p_1)


def codigo_temporada_actual(ahora_utc: datetime) -> str:
    """Devuelve el código de Football-Data (ej. '2627' para 2026-2027)."""
    anio = ahora_utc.year
    if ahora_utc.month >= 7:
        return f"{str(anio)[-2:]}{str(anio + 1)[-2:]}"
    return f"{str(anio - 1)[-2:]}{str(anio)[-2:]}"


def mapear_equipo(nombre_api: str, equipos_csv: list) -> str:
    """Empareja el nombre de equipo de The Odds API con el nombre exacto en Football-Data."""
    if nombre_api in equipos_csv:
        return nombre_api

    clave = nombre_api.strip().lower()
    if clave in ALIAS_EQUIPOS and ALIAS_EQUIPOS[clave] in equipos_csv:
        return ALIAS_EQUIPOS[clave]

    # Búsqueda por coincidencia aproximada
    mapa_lower = {e.lower(): e for e in equipos_csv}
    if clave in mapa_lower:
        return mapa_lower[clave]

    coincidencias = difflib.get_close_matches(clave, list(mapa_lower.keys()), n=1, cutoff=0.55)
    if coincidencias:
        return mapa_lower[coincidencias[0]]

    # Último intento: subcadena
    for e_low, e_orig in mapa_lower.items():
        if e_low in clave or clave in e_low:
            return e_orig

    return nombre_api


# ==============================================================================
# 3. DESCARGA DE HISTORIAL ACTUAL (FOOTBALL-DATA.CO.UK)
# ==============================================================================
def cargar_historial_liga(fd_code: str, ahora_utc: datetime):
    temp_code = codigo_temporada_actual(ahora_utc)
    url = f"https://www.football-data.co.uk/mmz4281/{temp_code}/{fd_code}.csv"
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}

    r = requests.get(url, headers=headers, timeout=25)
    r.raise_for_status()

    df = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
    cols_base = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    df = df.dropna(subset=cols_base).copy()
    df["Date_dt"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date_dt"]).sort_values("Date_dt").reset_index(drop=True)

    tiene_tiros = ("HST" in df.columns) and ("AST" in df.columns)
    hist_local = {}
    hist_visitante = {}

    for _, row in df.iterrows():
        home = str(row["HomeTeam"])
        away = str(row["AwayTeam"])
        gh = int(row["FTHG"])
        ga = int(row["FTAG"])

        if tiene_tiros and pd.notna(row["HST"]) and pd.notna(row["AST"]):
            mh = 0.60 * gh + 0.40 * (float(row["HST"]) * 0.32)
            ma = 0.60 * ga + 0.40 * (float(row["AST"]) * 0.32)
        else:
            mh = float(gh)
            ma = float(ga)

        total_g = gh + ga
        hist_local.setdefault(home, []).append((mh, ma, total_g))
        hist_visitante.setdefault(away, []).append((ma, mh, total_g))

    ultima_fecha = df["Date_dt"].max() if not df.empty else None
    equipos = sorted(set(df["HomeTeam"].astype(str)).union(set(df["AwayTeam"].astype(str))))
    return hist_local, hist_visitante, equipos, ultima_fecha


# ==============================================================================
# 4. DESCARGA DE PARTIDOS Y CUOTAS DEL DÍA (THE ODDS API)
# ==============================================================================
def obtener_partidos_y_cuotas(odds_sport: str, ahora_utc: datetime):
    url = f"https://api.the-odds-api.com/v4/sports/{odds_sport}/odds/"
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "eu,uk",
        "markets": "totals",
        "oddsFormat": "decimal",
    }
    r = requests.get(url, params=params, timeout=25)
    r.raise_for_status()
    eventos = r.json()

    limite_utc = ahora_utc + timedelta(hours=HORAS_ADELANTE)
    candidatos = []

    for ev in eventos:
        hora_iso = ev.get("commence_time")
        if not hora_iso:
            continue
        dt_partido = datetime.fromisoformat(hora_iso.replace("Z", "+00:00"))
        if not (ahora_utc <= dt_partido <= limite_utc):
            continue

        cuotas_o25 = []
        cuotas_o15 = []
        for bm in ev.get("bookmakers", []):
            for mk in bm.get("markets", []):
                if mk.get("key") != "totals":
                    continue
                for out in mk.get("outcomes", []):
                    if out.get("name") == "Over":
                        pt = out.get("point")
                        pr = out.get("price")
                        if pt == 2.5 and pr:
                            cuotas_o25.append(float(pr))
                        elif pt == 1.5 and pr:
                            cuotas_o15.append(float(pr))

        candidatos.append({
            "home_api": ev["home_team"],
            "away_api": ev["away_team"],
            "dt_utc": dt_partido,
            "avg_o25": float(np.mean(cuotas_o25)) if cuotas_o25 else np.nan,
            "avg_o15": float(np.mean(cuotas_o15)) if cuotas_o15 else np.nan,
        })

    return candidatos


# ==============================================================================
# 5. ENVÍO A WHATSAPP VÍA CALLMEBOT
# ==============================================================================
def enviar_whatsapp(mensaje: str):
    if not WHATSAPP_PHONE or not CALLMEBOT_APIKEY:
        print("[AVISO] Faltan WHATSAPP_PHONE o CALLMEBOT_APIKEY. Mostrando mensaje solo en consola:\n")
        print(mensaje)
        return

    texto_codificado = urllib.parse.quote(mensaje)
    url = (
        f"https://api.callmebot.com/whatsapp.php"
        f"?phone={WHATSAPP_PHONE}&text={texto_codificado}&apikey={CALLMEBOT_APIKEY}"
    )
    r = requests.get(url, timeout=25)
    print(f"Respuesta CallMeBot (HTTP {r.status_code}): {r.text[:150]}")


# ==============================================================================
# 6. EJECUCIÓN DIARIA PRINCIPAL
# ==============================================================================
def main():
    if not ODDS_API_KEY:
        raise ValueError("Falta configurar el Secret ODDS_API_KEY en GitHub.")

    ahora_utc = datetime.now(timezone.utc)
    fecha_col = ahora_utc.astimezone(TZ_COL).strftime("%Y-%m-%d")
    picks = []

    for cfg in LIGAS_PRODUCCION:
        liga = cfg["nombre"]
        print(f"\nAnalizando {liga}...")

        try:
            hist_l, hist_v, equipos_csv, ultima_fecha = cargar_historial_liga(cfg["fd_code"], ahora_utc)
        except Exception as e:
            print(f"  [Error historial {liga}]: {e}")
            continue

        try:
            partidos_hoy = obtener_partidos_y_cuotas(cfg["odds_sport"], ahora_utc)
        except Exception as e:
            print(f"  [Error cuotas {liga}]: {e}")
            continue

        print(f"  Partidos en las próximas {HORAS_ADELANTE}h: {len(partidos_hoy)}")

        for p in partidos_hoy:
            # Regla 5 (automática): verificar si la liga vuelve de pausa >= 14 días
            if ultima_fecha is not None:
                dias_desde_ultimo = (p["dt_utc"].replace(tzinfo=None) - ultima_fecha.to_pydatetime()).days
                if dias_desde_ultimo >= DIAS_PAUSA_RECESO:
                    print(f"  [Descartado Regla 5 Posreceso] {p['home_api']} vs {p['away_api']} (pausa de {dias_desde_ultimo} días)")
                    continue

            home = mapear_equipo(p["home_api"], equipos_csv)
            away = mapear_equipo(p["away_api"], equipos_csv)

            h_stats = hist_l.get(home, [])[-VENTANA_ULTIMOS:]
            a_stats = hist_v.get(away, [])[-VENTANA_ULTIMOS:]

            if len(h_stats) < MIN_PARTIDOS_HISTORIAL or len(a_stats) < MIN_PARTIDOS_HISTORIAL:
                print(f"  [Sin historial suficiente] {home} ({len(h_stats)}) vs {away} ({len(a_stats)})")
                continue

            h_atk = np.mean([x[0] for x in h_stats])
            h_def = np.mean([x[1] for x in h_stats])
            a_atk = np.mean([x[0] for x in a_stats])
            a_def = np.mean([x[1] for x in a_stats])

            h_cons = np.mean([x[2] >= 2 for x in h_stats])
            a_cons = np.mean([x[2] >= 2 for x in a_stats])

            lam_total = (h_atk + a_def) / 2.0 + (a_atk + h_def) / 2.0
            prob = prob_over_15(lam_total)
            cuota_justa = 1.0 / prob

            # Evaluar compuertas calibradas V5
            pasa_r2 = (h_cons >= UMBRAL_CONSISTENCIA) and (a_cons >= UMBRAL_CONSISTENCIA)
            pasa_r3 = (h_def >= MIN_DEFENSA_CONTRA) and (a_def >= MIN_DEFENSA_CONTRA)
            pasa_r4 = pd.notna(p["avg_o25"]) and (p["avg_o25"] <= MAX_AVG_O25)

            if pasa_r2 and pasa_r3 and pasa_r4 and lam_total >= UMBRAL_LAMBDA_VOLUMEN:
                perfil = "FRANCOTIRADOR" if lam_total >= UMBRAL_LAMBDA_FRANCOTIRADOR else "VOLUMEN"
                hora_col = p["dt_utc"].astimezone(TZ_COL).strftime("%H:%M")

                picks.append({
                    "perfil": perfil,
                    "prioridad": 1 if perfil == "FRANCOTIRADOR" else 2,
                    "liga": liga,
                    "local": home,
                    "visitante": away,
                    "hora_col": hora_col,
                    "lambda": round(lam_total, 2),
                    "prob": round(prob * 100, 1),
                    "cuota_justa": round(cuota_justa, 2),
                    "avg_o25": round(p["avg_o25"], 2),
                })

    # Ordenar: primero Francotirador, luego mayor Lambda
    picks.sort(key=lambda x: (x["prioridad"], -x["lambda"]))
    top_picks = picks[:TOP_MAX_ALERTAS]

    if not top_picks:
        if ENVIAR_SI_VACIO:
            msg = (
                f"TOP PICKS OVER 1.5 - {fecha_col}\n"
                f"Sin partidos aprobados hoy en Bundesliga/Premier League.\n"
                f"Disciplina primero: hoy no se opera."
            )
            enviar_whatsapp(msg)
        else:
            print("Sin partidos aprobados hoy. No se envía mensaje.")
        return

    lineas = [
        f"TOP PICKS OVER 1.5 - {fecha_col}",
        "(Bundesliga + Premier League)",
        "",
    ]
    for idx, pk in enumerate(top_picks, start=1):
        cuota_min = "1.12+" if pk["perfil"] == "FRANCOTIRADOR" else "1.14+"
        lineas.append(
            f"{idx}. [{pk['perfil']}] | {pk['liga']} | {pk['local']} vs {pk['visitante']} ({pk['hora_col']} COL)\n"
            f"   Lambda: {pk['lambda']:.2f} | Prob: {pk['prob']:.1f}% | Avg>2.5: {pk['avg_o25']:.2f} | Cuota min O1.5: {cuota_min}"
        )

    lineas.append("")
    lineas.append("Stake sugerido: 1%-3% fijo. Verificar Regla 5 (bajas/derbis/Big 6).")
    mensaje_final = "\n".join(lineas)

    print("\n--- MENSAJE GENERADO ---\n" + mensaje_final + "\n------------------------")
    enviar_whatsapp(mensaje_final)


if __name__ == "__main__":
    main()
