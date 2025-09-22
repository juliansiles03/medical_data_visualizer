import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1) Importar datos
df = pd.read_csv("medical_examination.csv")

# 2) Agregar columna 'overweight' (IMC > 25 => 1, si no 0)
bmi = df["weight"] / ((df["height"] / 100) ** 2)
df["overweight"] = (bmi > 25).astype(int)

# 3) Normalizar colesterol y glucosa: 0 = bueno (valor 1), 1 = malo (valor >1)
df["cholesterol"] = (df["cholesterol"] > 1).astype(int)
df["gluc"]        = (df["gluc"] > 1).astype(int)


def draw_cat_plot():
    # 4) Data para el gráfico categórico
    df_cat = pd.melt(
        df,
        id_vars=["cardio"],
        value_vars=["cholesterol", "gluc", "smoke", "alco", "active", "overweight"]
    )

    # 5) Contar ocurrencias por cardio / variable / value
    df_cat["total"] = 1
    df_cat = df_cat.groupby(["cardio", "variable", "value"], as_index=False)["total"].count()

    # 6) Catplot (dos paneles por cardio, barras apiladas por value)
    g = sns.catplot(
        data=df_cat,
        x="variable",
        y="total",
        hue="value",
        col="cardio",
        kind="bar"
    )

    # 7) Devolver la figura
    fig = g.fig
    return fig


def draw_heat_map():
    # 8) Limpiar datos
    df_heat = df[
        (df["ap_lo"] <= df["ap_hi"]) &
        (df["height"] >= df["height"].quantile(0.025)) &
        (df["height"] <= df["height"].quantile(0.975)) &
        (df["weight"] >= df["weight"].quantile(0.025)) &
        (df["weight"] <= df["weight"].quantile(0.975))
    ]

    # 9) Matriz de correlación
    corr = df_heat.corr(numeric_only=True)

    # 10) Máscara del triángulo superior
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 11) Figura y heatmap
    fig, ax = plt.subplots(figsize=(12, 12))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".1f",
        center=0,
        square=True,
        linewidths=.5,
        cbar_kws={"shrink": .5}
    )

    return fig
    