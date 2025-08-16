import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ===== Preparar datos =====
df = dataset.rename(columns={'Time (Minutes)': 'time'}).copy()
if not {'Task','Design','time'}.issubset(df.columns):
    print("Arrastra Task, Design y Time (Minutes) al visual. 'Time' en Do not summarize.")
else:
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df = df.dropna(subset=['time','Task','Design'])
    if df.empty:
        print("No hay datos después de limpiar nulos.")
    else:
        # Ordenes útiles
        task_order = ['Sew Garment', 'Change Thread', 'Place Order on QA Table']
        tasks_present = [t for t in task_order if t in df['Task'].unique()]
        if not tasks_present:
            tasks_present = sorted(df['Task'].unique())
        designs = sorted(df['Design'].unique())

        # Colores por diseño (consistentes en todo el layout)
        design_colors = {
            d: c for d, c in zip(
                designs,
                ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#d62728']  # agrega más si hay más diseños
            )
        }

        # ==== Estadísticos por Task x Design ====
        stats = (
            df.groupby(['Task','Design'])['time']
              .agg(N='count',
                   Media='mean',
                   Mediana='median',
                   DesvStd=lambda s: s.std(ddof=1),
                   P25=lambda s: s.quantile(0.25),
                   P75=lambda s: s.quantile(0.75))
              .reset_index()
        )
        stats['IQR'] = stats['P75'] - stats['P25']
        stats = stats.round({'Media':2,'Mediana':2,'DesvStd':2,'P25':2,'P75':2,'IQR':2})

        # ==== Helpers ====
        def freedman_bins(series):
            if len(series) < 2:
                return 5
            q75, q25 = np.percentile(series, [75,25])
            iqr = max(q75-q25, 1e-9)
            bw = 2 * iqr / (len(series)**(1/3))
            return max(6, min(30, int(np.ceil((series.max()-series.min())/max(bw,1e-9)))))

        def bars_mean_by_design(ax, task_label):
            sub = stats[stats['Task']==task_label][['Design','Media']]
            if sub.empty:
                ax.text(0.5,0.5,"Sin datos", ha='center', va='center'); return
            # asegurar orden por designs presentes
            sub = sub.set_index('Design').reindex(designs).dropna().reset_index()
            colors = [design_colors[d] for d in sub['Design']]
            bars = ax.bar(sub['Design'], sub['Media'], color=colors, edgecolor='black', alpha=0.9)
            # etiquetas encima
            for b in bars:
                ax.text(b.get_x()+b.get_width()/2, b.get_height(),
                        f"{b.get_height():.2f}",
                        ha='center', va='bottom', fontsize=9)
            ax.set_title(f"Tiempo promedio por diseño ({task_label})")
            ax.set_xlabel("Diseño"); ax.set_ylabel("Promedio (min)")

        # ==== Layout ====
        fig = plt.figure(figsize=(15,10))
        gs = GridSpec(3, 3, height_ratios=[2.3, 2.0, 2.0], hspace=0.55, wspace=0.4)

        # --- 1) Histogramas por tarea (3) ---
        for i, task in enumerate(tasks_present[:3]):
            ax = fig.add_subplot(gs[0, i])
            serie = df.loc[df['Task']==task, 'time']
            if serie.empty:
                ax.text(0.5,0.5,"Sin datos", ha='center', va='center')
            else:
                bins = freedman_bins(serie)
                ax.hist(serie, bins=bins, edgecolor='black', alpha=0.7, color='#89cff0')
                # líneas de media/mediana
                ax.axvline(serie.mean(),   linestyle='--', linewidth=2, label=f"Media {serie.mean():.2f}")
                ax.axvline(serie.median(), linestyle=':',  linewidth=2, label=f"Mediana {serie.median():.2f}")
                ax.legend(fontsize=8)
            ax.set_title(f"Histograma: {task}")
            ax.set_xlabel("Tiempo (min)"); ax.set_ylabel("Frecuencia")

        # --- 2) Barras de promedios por diseño para cada tarea ---
        for i, task in enumerate(tasks_present[:3]):
            ax = fig.add_subplot(gs[1, i])
            bars_mean_by_design(ax, task)

        # --- 3) KDE por diseño para Change Thread ---
        ax_kde = fig.add_subplot(gs[2, 0:2])
        ct_label = None
        for candidate in ['Change Thread', 'Cambio de Hilo']:
            if candidate in tasks_present: ct_label = candidate; break
        if ct_label is None:
            ax_kde.text(0.5,0.5,"No se encontró la tarea 'Change Thread'", ha='center', va='center')
        else:
            for d in designs:
                s = df[(df['Task']==ct_label) & (df['Design']==d)]['time']
                if s.empty: continue
                xs = np.linspace(s.min(), s.max(), 250)
                try:
                    from scipy.stats import gaussian_kde
                    kde = gaussian_kde(s)
                    ax_kde.plot(xs, kde(xs), label=d, color=design_colors[d], linewidth=2)
                except Exception:
                    # Fallback sin scipy: curva a partir de histograma normalizado
                    dens, edges = np.histogram(s, bins=20, density=True)
                    centers = 0.5*(edges[1:]+edges[:-1])
                    ax_kde.plot(centers, dens, label=d, color=design_colors[d], linewidth=2)
            ax_kde.set_title(f"Densidad (KDE) por diseño — {ct_label}")
            ax_kde.set_xlabel("Tiempo (min)"); ax_kde.set_ylabel("Densidad")
            ax_kde.legend(title="Design")

        # --- 4) Tabla de estadísticos (Task×Design) ---
        ax_tbl = fig.add_subplot(gs[2, 2]); ax_tbl.axis('off')
        # ordenar por task_order y diseño
        order_map = {t:i for i,t in enumerate(tasks_present)}
        tdf = stats.copy()
        tdf['__o'] = tdf['Task'].map(order_map)
        tdf = tdf.sort_values(['__o','Design']).drop(columns='__o')
        show_cols = ['Task','Design','N','Media','Mediana','DesvStd','P25','P75','IQR']
        tdf = tdf[show_cols]
        tbl = ax_tbl.table(cellText=tdf.values, colLabels=tdf.columns, loc='center')
        tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1.05, 1.25)

        plt.show()
