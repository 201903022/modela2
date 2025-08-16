import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Datos desde Power BI
df = dataset.rename(columns={'Time (Minutes)': 'time', 'Task': 'task'}).copy()
df['time'] = pd.to_numeric(df['time'], errors='coerce')
df = df.dropna(subset=['time', 'task'])

if df.empty:
    print("No hay datos para graficar. Asegúrate de no resumir 'Time (Minutes)'.")
else:
    mean_val = df['time'].mean()
    median_val = df['time'].median()

    # ================= ESTADÍSTICOS POR TASK =================
    stats = (
        df.groupby('task')['time']
          .agg(Media='mean',
               Mediana='median',
               DesvStd='std',
               P25=lambda s: s.quantile(0.25),
               P75=lambda s: s.quantile(0.75))
          .reset_index()
    )
    stats['IQR'] = stats['P75'] - stats['P25']
    # Redondear a 2 decimales
    stats = stats.round(2)

    # ================= LAYOUT =================
    fig = plt.figure(figsize=(12,7))
    gs = GridSpec(2, 2, height_ratios=[3, 1.2], hspace=0.35, wspace=0.3)

    ax_box   = fig.add_subplot(gs[0, 0])
    ax_hist  = fig.add_subplot(gs[0, 1])
    ax_table = fig.add_subplot(gs[1, :])
    ax_table.axis("off")  # tabla sin ejes

    # ================= BOX PLOT (izquierda) =================
    df.boxplot(column='time', by='task', ax=ax_box, grid=False, patch_artist=True)
    plt.suptitle('')
    ax_box.set_title('Boxplot - Recolección vs Entrega')
    ax_box.set_xlabel('Tarea')
    ax_box.set_ylabel('Tiempo (minutos)')

    colors = ['#7da9d1', '#8fd1b5']
    for i, artist in enumerate(ax_box.artists):
        artist.set_facecolor(colors[i % len(colors)])
        artist.set_edgecolor('black')
        artist.set_alpha(0.9)

    # ================= HISTOGRAMA (derecha) =================
    counts, bins, _ = ax_hist.hist(df['time'], bins=12, color='lightblue', edgecolor='black', alpha=0.6)
    ax_hist.set_title('Histograma - Tiempos de Manipulación por Orden')
    ax_hist.set_xlabel('Tiempo (minutos)')
    ax_hist.set_ylabel('Frecuencia')

    # Líneas de media y mediana
    ax_hist.axvline(mean_val,   color='red',   linestyle='--', linewidth=2, label=f'Media: {mean_val:.2f}')
    ax_hist.axvline(median_val, color='green', linestyle=':',  linewidth=2, label=f'Mediana: {median_val:.2f}')

    # Curva suavizada opcional (si scipy está disponible)
    try:
        from scipy.stats import gaussian_kde
        xs = np.linspace(df['time'].min(), df['time'].max(), 200)
        kde = gaussian_kde(df['time'])
        scale = len(df) * (bins[1] - bins[0])
        ax_hist.plot(xs, kde(xs) * scale, color='blue')
    except Exception:
        pass

    ax_hist.legend()

    # ================= TABLA (abajo) =================
    table = ax_table.table(cellText=stats.values,
                           colLabels=stats.columns,
                           loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.3)  # ancho, alto

    plt.show()
