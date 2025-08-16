import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ===== Datos desde Power BI =====
df = dataset.rename(columns={'Time (Minutes)': 'time'}).copy()
df['time'] = pd.to_numeric(df['time'], errors='coerce')
df = df.dropna(subset=['time'])

if df.empty:
    print("No hay datos. Asegúrate de arrastrar 'Time (Minutes)' sin resumir.")
else:
    # ===== Estadísticos =====
    mean_val   = df['time'].mean()
    median_val = df['time'].median()
    std_val    = df['time'].std()
    p25        = df['time'].quantile(0.25)
    p75        = df['time'].quantile(0.75)
    iqr        = p75 - p25

    stats = pd.DataFrame({
        'Media':[round(mean_val,2)],
        'Mediana':[round(median_val,2)],
        'Desv.Std':[round(std_val,2)],
        'P25':[round(p25,2)],
        'P75':[round(p75,2)],
        'IQR':[round(iqr,2)]
    })

    # ===== Layout =====
    fig = plt.figure(figsize=(12,7))
    gs = GridSpec(2, 2, height_ratios=[3, 1.2], hspace=0.35, wspace=0.3)

    ax_hist  = fig.add_subplot(gs[0, 0])
    ax_dens  = fig.add_subplot(gs[0, 1])
    ax_table = fig.add_subplot(gs[1, :])
    ax_table.axis("off")

    # ===== Histograma =====
    ax_hist.hist(df['time'], bins=10, color='#6fa8dc', edgecolor='black', alpha=0.7)
    ax_hist.set_title("Histograma - Inspección de QA")
    ax_hist.set_xlabel("Tiempo (minutos)")
    ax_hist.set_ylabel("Frecuencia")

    # Líneas de media y mediana
    ax_hist.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f"Media: {mean_val:.2f}")
    ax_hist.axvline(median_val, color='green', linestyle=':', linewidth=2, label=f"Mediana: {median_val:.2f}")
    ax_hist.legend()

    # ===== Densidad =====
    try:
        from scipy.stats import gaussian_kde
        xs = np.linspace(df['time'].min(), df['time'].max(), 200)
        kde = gaussian_kde(df['time'])
        ax_dens.fill_between(xs, kde(xs), color='#f4cccc', alpha=0.7)
        ax_dens.plot(xs, kde(xs), color='darkred')
    except Exception:
        # Si no está scipy, usamos histograma normalizado
        counts, edges = np.histogram(df['time'], bins=20, density=True)
        centers = 0.5*(edges[1:] + edges[:-1])
        ax_dens.fill_between(centers, counts, color='#f4cccc', alpha=0.7)
        ax_dens.plot(centers, counts, color='darkred')

    ax_dens.set_title("Densidad - Inspección de QA")
    ax_dens.set_xlabel("Tiempo (minutos)")
    ax_dens.set_ylabel("Densidad")

    # ===== Tabla =====
    table = ax_table.table(cellText=stats.values,
                           colLabels=stats.columns,
                           loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.3)

    plt.show()
