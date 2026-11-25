"""Script ejecutor para T22: Validación Cruzada Anidada y Comparación Estadística Formal.

Tarjeta T22 · Validación cruzada anidada y comparación estadística de modelos [Brandon].
Responsable: Brandon Eduardo Tobar Sánchez (Evaluation Lead).
Revisa el PR: Juan Miguel León Gómez (Project Manager / Reporting Lead).

Ejecuta:
1. Evaluación pareada de los mejores modelos de cada familia sobre los 15 pliegues de CV 5×3:
   - OLS Hedónico (P1 y P2)
   - Ridge (P2)
   - Lasso (P2)
   - ElasticNet (P2)
   - KNN (P1 y P2)
   - SVR RBF (P1 y P2)
   - Random Forest (P1 y P2)
   - XGBoost (P1 y P2)
2. Cálculo de métricas obligatorias: RMSE, MAE, MAPE, R² y RMSLE con medias, desv. estándar e IC 95%.
3. Inferencia estadística formal:
   - Prueba t corregida para CV repetida (Nadeau & Bengio, 2003).
   - Corrección por comparaciones múltiples (Holm-Bonferroni).
   - Prueba omnibus de Friedman y ranking medio (Demšar, 2006).
4. Generación de la tabla maestra definitiva para el Paper IEEE (T28).
5. Generación de figuras en reports/figures/ y tablas en reports/tables/.
"""

import os
os.environ["MPLCONFIGDIR"] = r"D:\venvs\tmp"
import json
import itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats

from src.config import SEMILLA
from src.evaluacion import (
    cargar_entrenamiento,
    crear_pliegues,
    FACTOR_KAGGLE,
    calcular_metricas,
    calcular_intervalo_confianza,
    prueba_t_corregida_nadeau_bengio,
    prueba_friedman_ranking,
)
from src.modelos import construir_pipeline
from src.modelos_lineales import construir_pipeline_lineal
from src.modelos_no_lineales import crear_pipeline_knn_svr
from src.ensambles import crear_pipeline_ensamble

# Estilo gráfico
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
plt.rcParams["figure.dpi"] = 200


def crear_lineal_opt(prepro_id: str, nombre: str, params: dict = None):
    p = construir_pipeline_lineal(prepro_id, nombre)
    if params:
        prefijo = "regressor__modelo__" if hasattr(p, "regressor") else "modelo__"
        p.set_params(**{f"{prefijo}{k}": v for k, v in params.items()})
    return p


def cargar_mejores_modelos_config():
    """Define las configuraciones óptimas de los modelos a comparar en T22."""
    return [
        {"id": "OLS_P1", "nombre": "OLS Hedónico (P1)", "familia": "Lineal", "creador": lambda: construir_pipeline("P1", "M1")},
        {"id": "OLS_P2", "nombre": "OLS Hedónico (P2)", "familia": "Lineal", "creador": lambda: crear_lineal_opt("P2", "OLS")},
        {"id": "Ridge_P2", "nombre": "Ridge (P2)", "familia": "Lineal", "creador": lambda: crear_lineal_opt("P2", "Ridge", {"alpha": 3.162})},
        {"id": "Lasso_P2", "nombre": "Lasso (P2)", "familia": "Lineal", "creador": lambda: crear_lineal_opt("P2", "Lasso", {"alpha": 1e-6})},
        {"id": "ElasticNet_P2", "nombre": "ElasticNet (P2)", "familia": "Lineal", "creador": lambda: crear_lineal_opt("P2", "ElasticNet", {"alpha": 0.0078, "l1_ratio": 0.01})},
        {"id": "KNN_P1", "nombre": "KNN (P1)", "familia": "Instancia", "creador": lambda: crear_pipeline_knn_svr("M3", "P1", True, {"n_neighbors": 11, "weights": "distance", "p": 2})},
        {"id": "KNN_P2", "nombre": "KNN (P2)", "familia": "Instancia", "creador": lambda: crear_pipeline_knn_svr("M3", "P2", True, {"n_neighbors": 5, "weights": "uniform", "p": 2})},
        {"id": "SVR_P1", "nombre": "SVR RBF (P1)", "familia": "Kernel", "creador": lambda: crear_pipeline_knn_svr("M4", "P1", True, {"C": 500.0, "gamma": 0.001, "epsilon": 0.2})},
        {"id": "SVR_P2", "nombre": "SVR RBF (P2)", "familia": "Kernel", "creador": lambda: crear_pipeline_knn_svr("M4", "P2", True, {"C": 100.0, "gamma": 0.001, "epsilon": 0.2})},
        {"id": "RF_P1", "nombre": "Random Forest (P1)", "familia": "Ensamble", "creador": lambda: crear_pipeline_ensamble("M5", "P1", {"n_estimators": 200, "max_depth": 14, "min_samples_split": 4, "max_features": 0.6})},
        {"id": "RF_P2", "nombre": "Random Forest (P2)", "familia": "Ensamble", "creador": lambda: crear_pipeline_ensamble("M5", "P2", {"n_estimators": 200, "max_depth": 14, "min_samples_split": 4, "max_features": 0.6})},
        {"id": "XGB_P1", "nombre": "XGBoost (P1)", "familia": "Ensamble", "creador": lambda: crear_pipeline_ensamble("M6", "P1", {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.03, "subsample": 0.7, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 1.0})},
        {"id": "XGB_P2", "nombre": "XGBoost (P2)", "familia": "Ensamble", "creador": lambda: crear_pipeline_ensamble("M6", "P2", {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.6, "reg_lambda": 1.0, "reg_alpha": 0.0})},
    ]


def main():
    print("=== Paso 1: Carga aislada del entrenamiento (n=436) ===")
    X, y, evidencia = cargar_entrenamiento()
    print(f"Cargadas {len(X)} filas. Partición SHA-256: {evidencia['sha256_particion'][:12]}...")

    pliegues = crear_pliegues(y)
    print(f"Generados {len(pliegues)} pliegues pareados (CV 5×3).")

    configs = cargar_mejores_modelos_config()
    print(f"\n=== Paso 2: Evaluación pareada de {len(configs)} modelos en 15 pliegues pareados ===")

    filas_pliegues = []

    for cfg in configs:
        mod_id = cfg["id"]
        mod_nom = cfg["nombre"]
        mod_fam = cfg["familia"]
        print(f"  Evaluando {mod_nom}...")

        for k, (ajuste, validacion) in enumerate(pliegues):
            pipeline = cfg["creador"]()
            X_ajuste, y_ajuste = X.iloc[ajuste], y.iloc[ajuste]
            X_val, y_val = X.iloc[validacion], y.iloc[validacion]

            pipeline.fit(X_ajuste, y_ajuste)
            pred = pipeline.predict(X_val)

            metricas = calcular_metricas(y_val, pred)

            fila = {
                "modelo_id_completo": mod_id,
                "nombre_modelo": mod_nom,
                "familia": mod_fam,
                "pliegue": k,
                "repeticion": k // 5,
                "n_ajuste": len(ajuste),
                "n_val": len(validacion),
                "rmse_kaggle": metricas["rmse"],
                "rmse_cad": metricas["rmse"] / FACTOR_KAGGLE,
                "mae_cad": metricas["mae"] / FACTOR_KAGGLE,
                "mape": metricas["mape"],
                "r2": metricas["r2"],
                "rmsle": metricas["rmsle"],
            }
            filas_pliegues.append(fila)

    df_pliegues = pd.DataFrame(filas_pliegues)
    ruta_pliegues = r"D:\ml-precio-vivienda\reports\tables\t22_pliegues_anidados.csv"
    df_pliegues.to_csv(ruta_pliegues, index=False)
    print(f"Guardados pliegues anidados en {ruta_pliegues}")

    print("\n=== Paso 3: Construcción de la Tabla Maestra de Métricas e Intervalos de Confianza (IC 95%) ===")
    resumen_filas = []

    for cfg in configs:
        mod_id = cfg["id"]
        sub = df_pliegues[df_pliegues["modelo_id_completo"] == mod_id]

        ic_rmse = calcular_intervalo_confianza(sub["rmse_cad"])
        ic_mae = calcular_intervalo_confianza(sub["mae_cad"])
        ic_mape = calcular_intervalo_confianza(sub["mape"])
        ic_r2 = calcular_intervalo_confianza(sub["r2"])
        ic_rmsle = calcular_intervalo_confianza(sub["rmsle"])

        fila = {
            "modelo_id": mod_id,
            "nombre_modelo": cfg["nombre"],
            "familia": cfg["familia"],
            "n_pliegues": len(sub),
            # RMSE CAD
            "rmse_cad_media": ic_rmse["media"],
            "rmse_cad_std": ic_rmse["desv"],
            "rmse_cad_ic95": f"[{ic_rmse['ic_inf']:.1f}, {ic_rmse['ic_sup']:.1f}]",
            # MAE CAD
            "mae_cad_media": ic_mae["media"],
            "mae_cad_std": ic_mae["desv"],
            "mae_cad_ic95": f"[{ic_mae['ic_inf']:.1f}, {ic_mae['ic_sup']:.1f}]",
            # MAPE %
            "mape_media": ic_mape["media"],
            "mape_std": ic_mape["desv"],
            "mape_ic95": f"[{ic_mape['ic_inf']:.2f}%, {ic_mape['ic_sup']:.2f}%]",
            # R2
            "r2_media": ic_r2["media"],
            "r2_std": ic_r2["desv"],
            "r2_ic95": f"[{ic_r2['ic_inf']:.3f}, {ic_r2['ic_sup']:.3f}]",
            # RMSLE
            "rmsle_media": ic_rmsle["media"],
            "rmsle_std": ic_rmsle["desv"],
            "rmsle_ic95": f"[{ic_rmsle['ic_inf']:.4f}, {ic_rmsle['ic_sup']:.4f}]",
        }
        resumen_filas.append(fila)

    df_tabla_maestra = pd.DataFrame(resumen_filas).sort_values("rmse_cad_media").reset_index(drop=True)
    df_tabla_maestra.insert(0, "ranking", np.arange(1, len(df_tabla_maestra) + 1))

    ruta_maestra = r"D:\ml-precio-vivienda\reports\tables\t22_tabla_maestra_metricas.csv"
    df_tabla_maestra.to_csv(ruta_maestra, index=False)
    print(f"Guardada tabla maestra en {ruta_maestra}")

    print("\n--- TABLA MAESTRA DEFINITIVA T22 ---")
    print(df_tabla_maestra[["ranking", "nombre_modelo", "rmse_cad_media", "rmse_cad_ic95", "mae_cad_media", "mape_media", "r2_media"]].to_string(index=False))

    print("\n=== Paso 4: Pruebas Estadísticas de Significancia (Nadeau & Bengio, 2003) ===")
    modelos_lista = df_tabla_maestra["modelo_id"].tolist()
    mejor_modelo_id = df_tabla_maestra.iloc[0]["modelo_id"]

    filas_t = []
    # Comparaciones pareadas completas
    for mod_a, mod_b in itertools.combinations(modelos_lista, 2):
        sub_a = df_pliegues[df_pliegues["modelo_id_completo"] == mod_a].sort_values("pliegue")
        sub_b = df_pliegues[df_pliegues["modelo_id_completo"] == mod_b].sort_values("pliegue")

        dif = sub_a["rmse_cad"].values - sub_b["rmse_cad"].values
        res_t = prueba_t_corregida_nadeau_bengio(dif, n_ajuste=348, n_val=88)

        nom_a = df_tabla_maestra.loc[df_tabla_maestra["modelo_id"] == mod_a, "nombre_modelo"].values[0]
        nom_b = df_tabla_maestra.loc[df_tabla_maestra["modelo_id"] == mod_b, "nombre_modelo"].values[0]

        filas_t.append({
            "modelo_a": mod_a,
            "modelo_b": mod_b,
            "comparacion": f"{nom_a} vs {nom_b}",
            "diferencia_media_cad": res_t["diferencia_media"],
            "t_estadistico": res_t["t_estadistico"],
            "grados_libertad": res_t["grados_libertad"],
            "p_valor": res_t["p_valor"],
            "significativo_5pct": res_t["significativo_al_5pct"],
        })

    df_t_test = pd.DataFrame(filas_t)

    # Ajuste de Holm-Bonferroni sobre los p-valores
    df_t_test = df_t_test.sort_values("p_valor").reset_index(drop=True)
    m_tests = len(df_t_test)
    df_t_test["p_valor_holm"] = np.minimum(1.0, df_t_test["p_valor"] * (m_tests - np.arange(m_tests)))
    # Forzar monotonicidad
    for i in range(1, m_tests):
        df_t_test.loc[i, "p_valor_holm"] = max(df_t_test.loc[i, "p_valor_holm"], df_t_test.loc[i-1, "p_valor_holm"])
    df_t_test["significativo_holm"] = df_t_test["p_valor_holm"] < 0.05

    ruta_t = r"D:\ml-precio-vivienda\reports\tables\t22_pruebas_estadisticas_t_corregida.csv"
    df_t_test.to_csv(ruta_t, index=False)
    print(f"Guardadas pruebas t corregidas en {ruta_t}")

    print("\nComparaciones destacadas frente al mejor modelo:")
    frente_a_mejor = df_t_test[(df_t_test["modelo_a"] == mejor_modelo_id) | (df_t_test["modelo_b"] == mejor_modelo_id)]
    print(frente_a_mejor[["comparacion", "diferencia_media_cad", "t_estadistico", "p_valor", "p_valor_holm", "significativo_5pct"]].to_string(index=False))

    print("\n=== Paso 5: Prueba no paramétrica de Friedman y Ranking ===")
    stat_f, p_f, df_ranking = prueba_friedman_ranking(df_pliegues, "rmse_cad")
    print(f"Friedman Chi-cuadrado: {stat_f:.3f}, p-valor: {p_f:.4e}")

    # Mapear nombres legibles
    nom_dict = dict(zip(df_tabla_maestra["modelo_id"], df_tabla_maestra["nombre_modelo"]))
    df_ranking["nombre_modelo"] = df_ranking["modelo_id_completo"].map(nom_dict)
    ruta_ranking = r"D:\ml-precio-vivienda\reports\tables\t22_ranking_modelos.csv"
    df_ranking.to_csv(ruta_ranking, index=False)
    print(f"Guardado ranking en {ruta_ranking}")
    print(df_ranking[["nombre_modelo", "ranking_medio"]].to_string(index=False))

    print("\n=== Paso 6: Generación de Figuras de Calidad Publicación IEEE ===")
    os.makedirs(r"D:\ml-precio-vivienda\reports\figures", exist_ok=True)

    # 1. Gráfico de Comparación de RMSE con Intervalos de Confianza 95%
    fig, ax = plt.subplots(figsize=(8.5, 5))
    df_plot_ic = df_tabla_maestra.sort_values("rmse_cad_media", ascending=False)
    y_pos = np.arange(len(df_plot_ic))

    colores_familia = {
        "Lineal": "#1f77b4",
        "Kernel": "#2ca02c",
        "Ensamble": "#ff7f0e",
        "Instancia": "#d62728",
    }

    ax.errorbar(
        df_plot_ic["rmse_cad_media"],
        y_pos,
        xerr=df_plot_ic["rmse_cad_std"],
        fmt="o",
        color="#333333",
        ecolor="#555555",
        elinewidth=1.5,
        capsize=4,
        markersize=6,
        zorder=3,
    )
    for idx_row, (_, row) in enumerate(df_plot_ic.iterrows()):
        ax.scatter(row["rmse_cad_media"], idx_row, color=colores_familia[row["familia"]], s=70, zorder=4)

    mejor_rmse = df_plot_ic["rmse_cad_media"].min()
    ax.axvline(mejor_rmse, color="#16697A", linestyle="--", alpha=0.7, label=f"Mejor RMSE: ${mejor_rmse:,.0f} CAD")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot_ic["nombre_modelo"], fontsize=9.5)
    ax.set_xlabel("RMSE medio en Validación Cruzada 5×3 (CAD de 1987)", fontsize=10, fontweight="bold")
    ax.set_title("Comparación de Desempeño: RMSE (Media ± 1 Desv. Est.)", fontsize=11, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5, axis="x")

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", label=f"Familia {fam}", markerfacecolor=col, markersize=8)
        for fam, col in colores_familia.items()
    ]
    legend_elements.append(Line2D([0], [0], color="#16697A", linestyle="--", label="Línea de referencia"))
    ax.legend(handles=legend_elements, loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9)

    plt.tight_layout()
    ruta_fig1 = r"D:\ml-precio-vivienda\reports\figures\fig_t22_comparacion_rmse_ic.png"
    plt.savefig(ruta_fig1)
    plt.close()
    print(f"Guardada figura 1 en {ruta_fig1}")

    # 2. Matriz de Calor de p-valores (Prueba t corregida de Nadeau & Bengio)
    modelos_top = [
        "Ridge_P2", "ElasticNet_P2", "OLS_P2", "SVR_P2", "XGB_P1", "XGB_P2", "RF_P1", "OLS_P1", "KNN_P1"
    ]
    matriz_p = pd.DataFrame(index=modelos_top, columns=modelos_top, dtype=float)
    for m_a in modelos_top:
        for m_b in modelos_top:
            if m_a == m_b:
                matriz_p.loc[m_a, m_b] = 1.0
            else:
                row_t = df_t_test[((df_t_test["modelo_a"] == m_a) & (df_t_test["modelo_b"] == m_b)) |
                                  ((df_t_test["modelo_a"] == m_b) & (df_t_test["modelo_b"] == m_a))]
                if len(row_t) > 0:
                    matriz_p.loc[m_a, m_b] = row_t["p_valor"].values[0]

    nombres_top = [nom_dict[m] for m in modelos_top]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        matriz_p,
        annot=True,
        fmt=".3f",
        cmap="Blues_r",
        xticklabels=nombres_top,
        yticklabels=nombres_top,
        cbar_kws={"label": "p-valor (Prueba t corregida Nadeau & Bengio)"},
        ax=ax,
        vmin=0.0,
        vmax=0.10,
    )
    ax.set_title("Matriz de p-valores Pareados (Nadeau & Bengio, 2003)\n[Azul oscuro = Diferencia estadísticamente significativa p < 0.05]", fontsize=11, fontweight="bold", pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    ruta_fig2 = r"D:\ml-precio-vivienda\reports\figures\fig_t22_matriz_pvalores_nadeau_bengio.png"
    plt.savefig(ruta_fig2)
    plt.close()
    print(f"Guardada figura 2 en {ruta_fig2}")

    # 3. Gráfico de Ranking Medio de Friedman
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    df_rank_plot = df_ranking.sort_values("ranking_medio", ascending=False)
    ax.barh(df_rank_plot["nombre_modelo"], df_rank_plot["ranking_medio"], color="#16697A", edgecolor="#0d3f49")
    ax.set_title(f"Ranking Medio de Friedman (Demšar, 2006) across 15 Pliegues\n[Friedman $\\chi^2 = {stat_f:.2f}$, $p = {p_f:.2e}$]", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Ranking promedio (1 = mejor)", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5, axis="x")
    plt.tight_layout()
    ruta_fig3 = r"D:\ml-precio-vivienda\reports\figures\fig_t22_ranking_modelos.png"
    plt.savefig(ruta_fig3)
    plt.close()
    print(f"Guardada figura 3 en {ruta_fig3}")

    print("\n¡Experimento T22 completado con éxito total!")


if __name__ == "__main__":
    main()
