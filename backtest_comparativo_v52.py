import io
import math
import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq

# ==============================================================================
# BACKTEST COMPARATIVO V5.2 (3 TEMPORADAS: 2022-2025)
# Compara:
#   1) V5.0 (Poisson + xGProxy ventana plana 10 partidos)
#   2) B1   (Dixon-Coles rho=-0.10 + Decaimiento Exponencial xi=0.12 por partido)
#   3) B2   (Linea Asiatica Over 2.0 sobre V5.0 y sobre B1)
# ==============================================================================
TEMPORADAS = ["2223", "2324", "2425"]
LIGAS = [
    ("Bundesliga", "D1"),
    ("Premier League", "E0"),
]

# Parametros V5
MIN_HIST = 6
VENTANA = 10
UMBRAL_CONS = 0.80
MIN_DEF = 0.85
MAX_AVG_O25 = 1.60
DIAS_RECESO = 14
DIAS_EXCLUSION = 7

# Parametros B1 (Dixon-Coles + Decaimiento Exponencial)
RHO_DC = -0.10       # Correlacion de marcadores bajos (0-0, 1-0, 0-1, 1-1)
XI_DECAY = 0.12      # Peso exponencial: partidos recientes pesan mas


def prob_over15_poisson(lam_total: float) -> float:
    return 1.0 - math.exp(-lam_total) * (1.0 + lam_total)


def prob_over15_dixon_coles(lam_h: float, lam_a: float, rho: float = RHO_DC) -> float:
    """Calcula P(Goles >= 2) aplicando ajuste Dixon-Coles en (0,0), (1,0), (0,1)."""
    p00 = math.exp(-(lam_h + lam_a)) * max(0.0, 1.0 - lam_h * lam_a * rho)
    p10 = lam_h * math.exp(-(lam_h + lam_a)) * max(0.0, 1.0 + lam_a * rho)
    p01 = lam_a * math.exp(-(lam_h + lam_a)) * max(0.0, 1.0 + lam_h * rho)
    return max(0.0, min(1.0, 1.0 - (p00 + p10 + p01)))


def implied_odds_from_o25(o25: float, margin: float = 0.05):
    p_fair = min(0.98, max(0.05, (1.0 - margin) / o25))
    L = brentq(lambda x: (1.0 - math.exp(-x) * (1.0 + x + 0.5 * x * x)) - p_fair, 0.2, 12.0)
    p0 = math.exp(-L)
    p1 = L * p0
    p2 = 0.5 * L * L * p0
    p_o15 = 1.0 - (p0 + p1)
    p_o25 = 1.0 - (p0 + p1 + p2)
    p_o20_cond = p_o25 / (1.0 - p2)
    return max(1.02, (1.0 - margin) / p_o15), max(1.04, (1.0 - margin) / p_o20_cond)


def media_ponderada(valores, xi=XI_DECAY):
    n = len(valores)
    # El partido mas reciente (final de la lista) tiene mayor peso
    pesos = np.array([math.exp(-xi * (n - 1 - i)) for i in range(n)], dtype=float)
    return float(np.sum(np.array(valores) * pesos) / np.sum(pesos))


def descargar_csv(temp_code: str, fd_code: str) -> pd.DataFrame:
    url = f"https://www.football-data.co.uk/mmz4281/{temp_code}/{fd_code}.csv"
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
    cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    df = df.dropna(subset=cols).copy()
    df["Date_dt"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date_dt"]).sort_values("Date_dt").reset_index(drop=True)
    return df


def evaluar_resultados(df_res: pd.DataFrame, titulo: str):
    if df_res.empty:
        print(f"{titulo}: 0 partidos")
        return
    n = len(df_res)
    w15 = (df_res["Total_Goles"] >= 2).sum()
    w20 = (df_res["Total_Goles"] >= 3).sum()
    p20 = (df_res["Total_Goles"] == 2).sum()
    l = (df_res["Total_Goles"] <= 1).sum()

    roi_115 = (w15 * 15 - l * 100) / (n * 100) * 100
    prof_o15_est = np.where(df_res["Total_Goles"] >= 2, 100 * (df_res["Est_O15"] - 1), -100).sum()
    prof_o20_est = np.where(df_res["Total_Goles"] >= 3, 100 * (df_res["Est_O20"] - 1),
                   np.where(df_res["Total_Goles"] == 2, 0.0, -100)).sum()

    print(f"\n=== {titulo} (N={n}) ===")
    print(f"  Over 1.5 -> Acierto: {w15}/{n} ({w15/n*100:.2f}%) | Fallos: {l} | ROI @1.15: {roi_115:+.2f}% | ROI Est.Merc: {prof_o15_est/(n*100)*100:+.2f}%")
    print(f"  Over 2.0 -> 3+:{w20} | Push(2):{p20} | Fallos:{l} | Acierto s/Push: {w20/(w20+l)*100:.2f}% | ROI Est.Merc: {prof_o20_est/(n*100)*100:+.2f}%")


def main():
    reg_v5_franco, reg_b1_franco = [], []

    for temp in TEMPORADAS:
        for liga, code in LIGAS:
            print(f"Descargando {liga} {temp}...")
            df = descargar_csv(temp, code)
            tiene_tiros = ("HST" in df.columns) and ("AST" in df.columns)
            col_o25 = "Avg>2.5" if "Avg>2.5" in df.columns else ("B365>2.5" if "B365>2.5" in df.columns else None)
            if not col_o25:
                continue

            hist_l, hist_v = {}, {}
            ultima_fecha = None
            fecha_fin_exclusion = None

            for _, row in df.iterrows():
                dt = row["Date_dt"]
                if ultima_fecha is not None and (dt - ultima_fecha).days >= DIAS_RECESO:
                    fecha_fin_exclusion = dt + pd.Timedelta(days=DIAS_EXCLUSION)
                ultima_fecha = dt

                home, away = str(row["HomeTeam"]), str(row["AwayTeam"])
                gh, ga = int(row["FTHG"]), int(row["FTAG"])
                total_g = gh + ga
                o25 = row[col_o25]

                en_exclusion = (fecha_fin_exclusion is not None) and (dt <= fecha_fin_exclusion)

                # Evaluar ANTES de actualizar historial (cero data leakage)
                hl = hist_l.get(home, [])[-VENTANA:]
                av = hist_v.get(away, [])[-VENTANA:]

                if (not en_exclusion) and len(hl) >= MIN_HIST and len(av) >= MIN_HIST and pd.notna(o25) and float(o25) <= MAX_AVG_O25:
                    o25_val = float(o25)
                    est_o15, est_o20 = implied_odds_from_o25(o25_val)

                    # --- V5.0 (Media plana + Poisson estandar) ---
                    h_atk = np.mean([x[0] for x in hl])
                    h_def = np.mean([x[1] for x in hl])
                    a_atk = np.mean([x[0] for x in av])
                    a_def = np.mean([x[1] for x in av])
                    h_cons = np.mean([x[2] >= 2 for x in hl])
                    a_cons = np.mean([x[2] >= 2 for x in av])
                    lam_v5 = (h_atk + a_def) / 2.0 + (a_atk + h_def) / 2.0

                    if h_cons >= UMBRAL_CONS and a_cons >= UMBRAL_CONS and h_def >= MIN_DEF and a_def >= MIN_DEF and lam_v5 >= 3.4:
                        reg_v5_franco.append({
                            "Temporada": temp, "Liga": liga, "Fecha": dt.strftime("%Y-%m-%d"),
                            "Partido": f"{home} vs {away}", "Total_Goles": total_g,
                            "Lambda": round(lam_v5, 2), "Avg_O25": o25_val,
                            "Est_O15": est_o15, "Est_O20": est_o20,
                        })

                    # --- B1 (Decaimiento exponencial + Dixon-Coles) ---
                    h_atk_dc = media_ponderada([x[0] for x in hl])
                    h_def_dc = media_ponderada([x[1] for x in hl])
                    a_atk_dc = media_ponderada([x[0] for x in av])
                    a_def_dc = media_ponderada([x[1] for x in av])
                    lam_h_dc = (h_atk_dc + a_def_dc) / 2.0
                    lam_a_dc = (a_atk_dc + h_def_dc) / 2.0
                    prob_dc = prob_over15_dixon_coles(lam_h_dc, lam_a_dc, RHO_DC)

                    # Umbral equivalente: P_DC(O1.5) >= P_Poisson(3.4) = 0.8532
                    if h_cons >= UMBRAL_CONS and a_cons >= UMBRAL_CONS and h_def_dc >= MIN_DEF and a_def_dc >= MIN_DEF and prob_dc >= prob_over15_poisson(3.4):
                        reg_b1_franco.append({
                            "Temporada": temp, "Liga": liga, "Fecha": dt.strftime("%Y-%m-%d"),
                            "Partido": f"{home} vs {away}", "Total_Goles": total_g,
                            "Prob_DC": round(prob_dc * 100, 2), "Avg_O25": o25_val,
                            "Est_O15": est_o15, "Est_O20": est_o20,
                        })

                # Actualizar historial DESPUES del partido
                if tiene_tiros and pd.notna(row["HST"]) and pd.notna(row["AST"]):
                    mh = 0.60 * gh + 0.40 * (float(row["HST"]) * 0.32)
                    ma = 0.60 * ga + 0.40 * (float(row["AST"]) * 0.32)
                else:
                    mh, ma = float(gh), float(ga)
                hist_l.setdefault(home, []).append((mh, ma, total_g))
                hist_v.setdefault(away, []).append((ma, mh, total_g))

    df_v5 = pd.DataFrame(reg_v5_franco)
    df_b1 = pd.DataFrame(reg_b1_franco)
    evaluar_resultados(df_v5, "V5.0 FRANCOTIRADOR (Poisson Estandar)")
    evaluar_resultados(df_b1, "B1 FRANCOTIRADOR (Dixon-Coles + Decaimiento Exponencial)")
    df_b1.to_csv("resultados_b1_dixon_coles.csv", index=False)
    print("\nGuardado: resultados_b1_dixon_coles.csv")


if __name__ == "__main__":
    main()
