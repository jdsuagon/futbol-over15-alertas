import codecs
import difflib
import io
import json
import math
import os
import re
import urllib.parse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

# ==============================================================================
# 1. CONFIGURACIÓN DEL MODELO EN PRODUCCIÓN (V5.1.1 - DIAGNÓSTICO + FECHA EXACTA)
# ==============================================================================
VERSION_MODELO = "V5.1.1"

LIGAS_PRODUCCION = [
    {
        "nombre": "Bundesliga",
        "fd_code": "D1",
        "odds_sport": "soccer_germany_bundesliga",
        "understat_slug": "Bundesliga",
    },
    {
        "nombre": "Premier League",
        "fd_code": "E0",
        "odds_sport": "soccer_epl",
        "understat_slug": "EPL",
    },
]

# Parámetros calibrados V5 (INTOCABLES)
MIN_PARTIDOS_HISTORIAL = 6
VENTANA_ULTIMOS = 10
UMBRAL_LAMBDA_FRANCOTIRADOR = 3.4
UMBRAL_LAMBDA_VOLUMEN = 3.2
UMBRAL_CONSISTENCIA = 0.80
MIN_DEFENSA_CONTRA = 0.85
MAX_AVG_O25 = 1.60
DIAS_PAUSA_RECESO = 14
DIAS_EXCLUSION_POSRECESO = 7

# Umbrales informativos de clima adverso (Open-Meteo)
UMBRAL_LLUVIA_MM = 2.0
UMBRAL_VIENTO_KMH = 35.0

HORAS_ADELANTE = 24
TOP_MAX_ALERTAS = 3

# Credenciales desde GitHub Secrets
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "").strip()
WHATSAPP_PHONE = os.environ.get("WHATSAPP_PHONE", "").strip()
CALLMEBOT_APIKEY = os.environ.get("CALLMEBOT_APIKEY", "").strip()
ENVIAR_SI_VACIO = os.environ.get("ENVIAR_SI_VACIO", "true").lower() == "true"

TZ_COL = timezone(timedelta(hours=-5))
ARCHIVO_PICKS_JSON = "picks_live.json"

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
    "burnley fc": "Burnley",
    "sunderland afc": "Sunderland",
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

# Coordenadas aproximadas de estadios (lat, lon) para diagnóstico de clima Open-Meteo
COORDS_ESTADIOS = {
    # Premier League
    "Arsenal": (51.5549, -0.1084),
    "Aston Villa": (52.5092, -1.8848),
    "Bournemouth": (50.7352, -1.8383),
    "Brentford": (51.4907, -0.2886),
    "Brighton": (50.8616, -0.0837),
    "Burnley": (53.7890, -2.2302),
    "Chelsea": (51.4817, -0.1910),
    "Crystal Palace": (51.3983, -0.0855),
    "Everton": (53.4388, -2.9664),
    "Fulham": (51.4749, -0.2217),
    "Ipswich": (52.0544, 1.1448),
    "Leeds": (53.7778, -1.5722),
    "Leicester": (52.6204, -1.1422),
    "Liverpool": (53.4308, -2.9608),
    "Man City": (53.4831, -2.2004),
    "Man United": (53.4631, -2.2913),
    "Newcastle": (54.9756, -1.6217),
    "Nott'm Forest": (52.9399, -1.1329),
    "Sheffield United": (53.3703, -1.4709),
    "Southampton": (50.9058, -1.3910),
    "Sunderland": (54.9144, -1.3882),
    "Tottenham": (51.6043, -0.0664),
    "West Ham": (51.5387, -0.0166),
    "Wolves": (52.5902, -2.1304),
    # Bundesliga
    "Augsburg": (48.3232, 10.8859),
    "Bayern Munich": (48.2188, 11.6247),
    "Bochum": (51.4900, 7.2367),
    "Dortmund": (51.4926, 7.4518),
    "Ein Frankfurt": (50.0686, 8.6454),
    "FC Koln": (50.9335, 6.8750),
    "Freiburg": (48.0211, 7.8297),
    "Hamburg": (53.5872, 9.8986),
    "Heidenheim": (48.6685, 10.1394),
    "Hoffenheim": (49.2380, 8.8876),
    "Holstein Kiel": (54.3492, 10.1236),
    "Leverkusen": (51.0383, 7.0022),
    "M'gladbach": (51.1746, 6.3855),
    "Mainz": (49.9840, 8.2244),
    "RB Leipzig": (51.3458, 12.3482),
    "St Pauli": (53.5546, 9.9677),
    "Stuttgart": (48.7923, 9.2320),
    "Union Berlin": (52.4573, 13.5681),
    "Werder Bremen": (53.0664, 8.8376),
    "Wolfsburg": (52.4326, 10.8039),
}


def prob_over_15(lambda_total: float) -> float:
    p_0 = math.exp(-lambda_total)
    p_1 = lambda_total * math.exp(-lambda_total)
    return 1.0 - (p_0 + p_1)


def anio_inicio_temporada(ahora_utc: datetime) -> int:
    return ahora_utc.year if ahora_utc.month >= 7 else ahora_utc.year - 1


def codigo_temporada_actual(ahora_utc: datetime) -> str:
    anio = anio_inicio_temporada(ahora_utc)
    return f"{str(anio)[-2:]}{str(anio + 1)[-2:]}"


def mapear_equipo(nombre_api: str, equipos_csv: list) -> str:
    if nombre_api in equipos_csv:
        return nombre_api
    clave = nombre_api.strip().lower()
    if clave in ALIAS_EQUIPOS and ALIAS_EQUIPOS[clave] in equipos_csv:
        return ALIAS_EQUIPOS[clave]
    mapa_lower = {e.lower(): e for e in equipos_csv}
    if clave in mapa_lower:
        return mapa_lower[clave]
    coincidencias = difflib.get_close_matches(clave, list(mapa_lower.keys()), n=1, cutoff=0.55)
    if coincidencias:
        return mapa_lower[coincidencias[0]]
    for e_low, e_orig in mapa_lower.items():
        if e_low in clave or clave in e_low:
            return e_orig
    return nombre_api


# ==============================================================================
# 2. CAPA DIAGNÓSTICO SILENCIOSO V5.1 (BLINDADA CON TRY/EXCEPT)
# ==============================================================================
def obtener_clima_partido(equipo_local: str, dt_partido_utc: datetime):
    """Consulta Open-Meteo (100% gratis, sin API key) para la hora exacta del partido."""
    try:
        coords = COORDS_ESTADIOS.get(equipo_local)
        if not coords:
            return None
        lat, lon = coords
        fecha_iso = dt_partido_utc.strftime("%Y-%m-%d")
        hora_objetivo = dt_partido_utc.strftime("%Y-%m-%dT%H:00")

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,precipitation,wind_speed_10m",
            "timezone": "UTC",
            "start_date": fecha_iso,
            "end_date": fecha_iso,
        }
        r = requests.get(url, params=params, timeout=12)
        r.raise_for_status()
        hourly = r.json().get("hourly", {})
        tiempos = hourly.get("time", [])
        if hora_objetivo not in tiempos:
            return None

        idx = tiempos.index(hora_objetivo)
        temp = float(hourly["temperature_2m"][idx])
        lluvia = float(hourly["precipitation"][idx])
        viento = float(hourly["wind_speed_10m"][idx])
        adverso = (lluvia >= UMBRAL_LLUVIA_MM) or (viento >= UMBRAL_VIENTO_KMH)

        etiqueta = "Normal"
        if lluvia >= UMBRAL_LLUVIA_MM and viento >= UMBRAL_VIENTO_KMH:
            etiqueta = "Lluvia fuerte + Viento"
        elif lluvia >= UMBRAL_LLUVIA_MM:
            etiqueta = "Lluvia fuerte"
        elif viento >= UMBRAL_VIENTO_KMH:
            etiqueta = "Viento fuerte"

        return {
            "temp_c": round(temp, 1),
            "lluvia_mm": round(lluvia, 1),
            "viento_kmh": round(viento, 1),
            "adverso": adverso,
            "estado": etiqueta,
        }
    except Exception as e:
        print(f"  [Diag V5.1 Clima omitido para {equipo_local}]: {e}")
        return None


def cargar_xg_understat(understat_slug: str, ahora_utc: datetime):
    """Descarga splits Local/Visitante de xG real desde Understat (solo informativo)."""
    try:
        anio = anio_inicio_temporada(ahora_utc)
        url = f"https://understat.com/league/{understat_slug}/{anio}"
        headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
        r = requests.get(url, headers=headers, timeout=18)
        r.raise_for_status()

        m = re.search(r"teamsData\s*=\s*JSON\.parse\('([^']+)'\)", r.text)
        if not m:
            return {}

        json_str = codecs.decode(m.group(1), "unicode_escape")
        data = json.loads(json_str)

        splits = {}
        for _, team_obj in data.items():
            title = str(team_obj.get("title", "")).strip()
            hist = team_obj.get("history", [])
            home_games = [g for g in hist if g.get("h_a") == "h"][-VENTANA_ULTIMOS:]
            away_games = [g for g in hist if g.get("h_a") == "a"][-VENTANA_ULTIMOS:]

            splits[title] = {
                "h_xg": float(np.mean([float(g["xG"]) for g in home_games])) if home_games else None,
                "h_xga": float(np.mean([float(g["xGA"]) for g in home_games])) if home_games else None,
                "a_xg": float(np.mean([float(g["xG"]) for g in away_games])) if away_games else None,
                "a_xga": float(np.mean([float(g["xGA"]) for g in away_games])) if away_games else None,
                "n_h": len(home_games),
                "n_a": len(away_games),
            }
        print(f"  [Diag V5.1 Understat] {len(splits)} equipos cargados para {understat_slug}.")
        return splits
    except Exception as e:
        print(f"  [Diag V5.1 Understat omitido para {understat_slug}]: {e}")
        return {}


def construir_diagnostico_xg(home_api: str, away_api: str, home_fd: str, away_fd: str, understat_map: dict):
    """Calcula Lambda con xG reales de Understat para comparar frente a Lambda V5."""
    try:
        if not understat_map:
            return None
        nombres_us = list(understat_map.keys())
        h_key = mapear_equipo(home_api, nombres_us)
        if h_key not in understat_map:
            h_key = mapear_equipo(home_fd, nombres_us)
        a_key = mapear_equipo(away_api, nombres_us)
        if a_key not in understat_map:
            a_key = mapear_equipo(away_fd, nombres_us)

        if h_key not in understat_map or a_key not in understat_map:
            return None

        hs = understat_map[h_key]
        as_ = understat_map[a_key]
        if None in (hs["h_xg"], hs["h_xga"], as_["a_xg"], as_["a_xga"]):
            return None

        lam_xg = (hs["h_xg"] + as_["a_xga"]) / 2.0 + (as_["a_xg"] + hs["h_xga"]) / 2.0
        return {
            "lambda_xg_real": round(lam_xg, 2),
            "prob_xg_real": round(prob_over_15(lam_xg) * 100, 1),
            "local_xg": round(hs["h_xg"], 2),
            "visitante_xg": round(as_["a_xg"], 2),
        }
    except Exception:
        return None


# ==============================================================================
# 3. DESCARGA HISTORIAL Y CUOTAS (NÚCLEO V5.0)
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


def guardar_picks_json(fecha_col: str, hora_col_act: str, top_picks: list):
    historial = []
    if os.path.exists(ARCHIVO_PICKS_JSON):
        try:
            with open(ARCHIVO_PICKS_JSON, "r", encoding="utf-8") as f:
                prev = json.load(f)
                historial = prev.get("historial_picks", [])
        except Exception:
            historial = []

    ids_existentes = {item.get("id") for item in historial}
    for pk in top_picks:
        if pk["id"] not in ids_existentes:
            historial.insert(0, pk)

    historial = historial[:60]

    payload = {
        "version": VERSION_MODELO,
        "actualizado_fecha": fecha_col,
        "actualizado_hora_col": hora_col_act,
        "modelo": "Over 1.5 V5.1.1 (Núcleo V5 + Diagnóstico Clima/xG Real + Fecha Exacta)",
        "picks_hoy": top_picks,
        "historial_picks": historial,
    }
    with open(ARCHIVO_PICKS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Archivo {ARCHIVO_PICKS_JSON} actualizado ({VERSION_MODELO}, {len(top_picks)} picks hoy).")


def enviar_whatsapp(mensaje: str):
    if not WHATSAPP_PHONE or not CALLMEBOT_APIKEY:
        print("[AVISO] Faltan WHATSAPP_PHONE o CALLMEBOT_APIKEY. Mensaje en consola:\n")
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
# 4. EJECUCIÓN DIARIA PRINCIPAL
# ==============================================================================
def main():
    if not ODDS_API_KEY:
        raise ValueError("Falta configurar el Secret ODDS_API_KEY en GitHub.")

    ahora_utc = datetime.now(timezone.utc)
    ahora_col = ahora_utc.astimezone(TZ_COL)
    fecha_col = ahora_col.strftime("%Y-%m-%d")
    hora_col_act = ahora_col.strftime("%H:%M")
    picks = []

    for cfg in LIGAS_PRODUCCION:
        liga = cfg["nombre"]
        print(f"\nAnalizando {liga} ({VERSION_MODELO})...")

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

        # Cargar Understat solo si hay partidos hoy (ahorra tiempo y peticiones)
        understat_map = cargar_xg_understat(cfg["understat_slug"], ahora_utc) if partidos_hoy else {}

        for p in partidos_hoy:
            if ultima_fecha is not None:
                dias_desde_ultimo = (p["dt_utc"].replace(tzinfo=None) - ultima_fecha.to_pydatetime()).days
                if dias_desde_ultimo >= DIAS_PAUSA_RECESO:
                    print(f"  [Descartado Regla 5 Posreceso] {p['home_api']} vs {p['away_api']}")
                    continue

            home = mapear_equipo(p["home_api"], equipos_csv)
            away = mapear_equipo(p["away_api"], equipos_csv)

            h_stats = hist_l.get(home, [])[-VENTANA_ULTIMOS:]
            a_stats = hist_v.get(away, [])[-VENTANA_ULTIMOS:]

            if len(h_stats) < MIN_PARTIDOS_HISTORIAL or len(a_stats) < MIN_PARTIDOS_HISTORIAL:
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

            pasa_r2 = (h_cons >= UMBRAL_CONSISTENCIA) and (a_cons >= UMBRAL_CONSISTENCIA)
            pasa_r3 = (h_def >= MIN_DEFENSA_CONTRA) and (a_def >= MIN_DEFENSA_CONTRA)
            pasa_r4 = pd.notna(p["avg_o25"]) and (p["avg_o25"] <= MAX_AVG_O25)

            if pasa_r2 and pasa_r3 and pasa_r4 and lam_total >= UMBRAL_LAMBDA_VOLUMEN:
                perfil = "FRANCOTIRADOR" if lam_total >= UMBRAL_LAMBDA_FRANCOTIRADOR else "VOLUMEN"
                # Fecha y hora exactas del partido en hora Colombia (corrige partidos del día siguiente)
                dt_col_partido = p["dt_utc"].astimezone(TZ_COL)
                fecha_partido = dt_col_partido.strftime("%Y-%m-%d")
                hora_col = dt_col_partido.strftime("%H:%M")
                cuota_min = 1.12 if perfil == "FRANCOTIRADOR" else 1.14
                pick_id = f"{fecha_partido}_{liga}_{home}_vs_{away}".replace(" ", "_")

                # Capa V5.1: Diagnóstico silencioso (nunca bloquea el pick si falla)
                diag_clima = obtener_clima_partido(home, p["dt_utc"])
                diag_xg = construir_diagnostico_xg(p["home_api"], p["away_api"], home, away, understat_map)

                picks.append({
                    "id": pick_id,
                    "fecha": fecha_partido,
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
                    "cuota_min_o15": cuota_min,
                    "diagnostico_v51": {
                        "clima": diag_clima,
                        "xg_real": diag_xg,
                    },
                })

    picks.sort(key=lambda x: (x["prioridad"], -x["lambda"]))
    top_picks = picks[:TOP_MAX_ALERTAS]

    guardar_picks_json(fecha_col, hora_col_act, top_picks)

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
        cuota_min = f"{pk['cuota_min_o15']:.2f}+"
        lineas.append(
            f"{idx}. [{pk['perfil']}] | {pk['liga']} | {pk['local']} vs {pk['visitante']} ({pk['fecha']} {pk['hora_col']} COL)\n"
            f"   Lambda: {pk['lambda']:.2f} | Prob: {pk['prob']:.1f}% | Avg>2.5: {pk['avg_o25']:.2f} | Cuota min O1.5: {cuota_min}"
        )

    lineas.append("")
    lineas.append("Stake sugerido: 1%-3% fijo. Verificar Regla 5 (bajas/derbis/Big 6).")
    mensaje_final = "\n".join(lineas)

    print("\n--- MENSAJE GENERADO ---\n" + mensaje_final + "\n------------------------")
    enviar_whatsapp(mensaje_final)


if __name__ == "__main__":
    main()
