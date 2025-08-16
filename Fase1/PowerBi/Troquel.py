import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ====== Datos desde Power BI ======
df = dataset.rename(columns={'Time (Minutes)': 'time'}).copy()
df['time'] = pd.to_numeric(df['time'], errors='coerce')
df = df.dropna(subset=['time'])

if df.empty:
    print("No hay datos. Arrastra 'Time (Minutes)' al visual y marca 'Do not summarize'.")
else:
    x = df['time'].values.astype(float)

    # ====== Estadísticos ======
    n = len(x)
    mean_val   = float(np.mean(x))
    median_val = float(np.median(x))
    std_val    = float(np.std(x, ddof=1))
    p25        = float(np.percentile(x, 25))
    p75        = float(np.percentile(x, 75))
    iqr        = p75 - p25
    min_v      = float(np.min(x))
    max_v      = float(np.max(x))

    stats = pd.DataFrame({
        'N':[n],
        'Media':[round(mean_val,2)],
        'Mediana':[round(median_val,2)],
        'Desv.Std':[round(std_val,2)],
        'P25':[round(p25,2)],
        'P75':[round(p75,2)],
        'IQR':[round(iqr,2)],
        'Min':[round(min_v,2)],
        'Max':[round(max_v,2)]
    })

    # ====== Layout (2 gráficos arriba + tabla abajo) ======
    fig = plt.figure(figsize=(12,7))
    gs = GridSpec(2, 2, height_ratios=[3, 1.2], hspace=0.35, wspace=0.3)
    ax_qq    = fig.add_subplot(gs[0, 0])
    ax_hist  = fig.add_subplot(gs[0, 1])
    ax_table = fig.add_subplot(gs[1, :]); ax_table.axis("off")

    # ====== Q–Q plot ======
    try:
        from scipy import stats as scistats
        (osm, osr), (slope, intercept, r) = scistats.probplot(x, dist="norm")
        ax_qq.scatter(osm, osr, s=25, color='#1f77b4', alpha=0.8)
        ax_qq.plot(osm, slope*osm + intercept, color='red', linewidth=2)
    except ImportError:
        # Fallback sin scipy: cuantiles empíricos vs normal teórica
        p = (np.arange(1, n+1) - 0.5) / n
        osm = np.sort(np.random.normal(0,1,n))  # cuantiles teóricos aproximados
        osr = np.sort(x)
        slope, intercept = np.polyfit(osm, osr, 1)
        ax_qq.scatter(osm, osr, s=25, color='#1f77b4', alpha=0.8)
        ax_qq.plot(osm, slope*osm + intercept, color='red', linewidth=2)

    ax_qq.set_title("Q–Q Plot - Cambio de Troquel (Normal)")
    ax_qq.set_xlabel("Cuantiles teóricos")
    ax_qq.set_ylabel("Cuantiles de datos")

    # ====== Histograma ======
    counts, edges, _ = ax_hist.hist(x, bins=8, color='#8ecae6', edgecolor='black', alpha=0.7)
    ax_hist.set_title("Histograma - Tiempo de Cambio de Troquel")
    ax_hist.set_xlabel("Tiempo (minutos)")
    ax_hist.set_ylabel("Frecuencia")

    # Líneas de media y mediana
    ax_hist.axvline(mean_val,   color='red', linestyle='--', linewidth=2, label=f"Media: {mean_val:.2f}")
    ax_hist.axvline(median_val, color='green', linestyle=':',  linewidth=2, label=f"Mediana: {median_val:.2f}")
    ax_hist.legend()

    # ====== Tabla ======
    table = ax_table.table(cellText=stats.values,
                           colLabels=stats.columns,
                           loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.3)

    plt.show()
