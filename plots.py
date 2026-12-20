"""
Abbildungen für die Auswertung der BAT-Simulation.

 1. Modellbeschreibung : Leistungskurve, h_max(z)
 2. Validierung        : AEP_k20 gegen AEP_full, Streudiagramm der 60 Profile
 3. Ergebnis           : Dauerlinie, Histogramm der optimalen Betriebshöhe
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Schriftart: Computer Modern (LaTeX-Standardschrift)
#   USE_TEX = False : Matplotlib-eigene Computer-Modern-Schrift (cmr10 + mathtext "cm"),
#                     keine LaTeX-Installation nötig.
#   USE_TEX = True  : echtes LaTeX (text.usetex), nötig z. B. wenn die Vorlage eine andere
#                     Schrift lädt. Erfordert eine LaTeX-Installation (und dvipng für PNG).
# ----------------------------------------------------------------------------
USE_TEX = False
PCT = "%"          # Prozentzeichen; im LaTeX-Modus "\\%"


def set_style(use_tex: bool = USE_TEX):
    global PCT
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "axes.grid": True,
                         "grid.alpha": 0.3, "font.size": 10})
    if use_tex:
        plt.rcParams.update({"text.usetex": True, "font.family": "serif",
                             "font.serif": ["Computer Modern Roman"]})
        PCT = r"\%"
    else:
        plt.rcParams.update({"text.usetex": False, "font.family": "serif",
                             "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                             "axes.formatter.use_mathtext": True,
                             "axes.unicode_minus": False})   # cmr10 hat kein Unicode-Minus
        PCT = "%"


set_style(USE_TEX)


def _isa_density(z):
    return 1.225 * (1 - (0.0065 * np.asarray(z, dtype=float)) / 288.15) ** 4.25588


def _save(fig, outdir, name, tight=True):
    """tight=False behält die exakte Figurengröße (z. B. 80 x 60 mm)."""
    os.makedirs(outdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"),
                    bbox_inches="tight" if tight else None)
    plt.close(fig)


# ---------------------------------------------------------------- 1. Modell
def plot_power_curve(turbine, outdir, heights=(10, 500, 1000)):
    v = np.linspace(0, 30, 600)
    fig, ax = plt.subplots(figsize=(6, 4))
    for z in heights:
        rho = float(_isa_density(z))
        p = turbine.c_p * turbine.rotor_area * 0.5 * rho * v ** 3
        p = np.minimum(p, turbine.rated_power)
        p = np.where((v >= turbine.cut_in) & (v <= turbine.cut_out), p, 0.0)
        ax.plot(v, p / 1e3, label=f"z = {z} m ($\\rho$ = {rho:.3f} kg/m³)")
    ax.axvline(turbine.cut_in, color="grey", ls=":", lw=1)
    ax.axvline(turbine.cut_out, color="grey", ls=":", lw=1)
    ax.axhline(turbine.rated_power / 1e3, color="k", ls="--", lw=0.8)
    ax.text(turbine.cut_in, ax.get_ylim()[1] * 0.02, " cut-in", rotation=90, va="bottom", fontsize=8)
    ax.text(turbine.cut_out, ax.get_ylim()[1] * 0.02, " cut-out", rotation=90, va="bottom", fontsize=8)
    ax.set_xlabel("Windgeschwindigkeit $v$ [m/s]")
    ax.set_ylabel("Leistung $P$ [kW]")
    ax.set_title("Leistungskurve (Pitch-Regelung: konstant ab $P_{rated}$)")
    ax.legend(loc="center right", fontsize=8)
    _save(fig, outdir, "01_leistungskurve")


def plot_hmax(turbine, outdir, z_data_max=1200.0):
    z = np.linspace(0, 1500, 1501)
    rho = _isa_density(z)
    off = turbine.hub_offset
    h_max_hub = turbine.max_hub_height(rho)          # max. Seillänge + Nabenversatz
    f_b = turbine.buoyancy(rho)
    ok = (z >= off) & (z - off <= turbine.max_height(rho))
    z_reach = z[ok].max() if ok.any() else 0.0

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(z, h_max_hub, label="$h_{max}(\\rho(z)) + \\Delta h_{hub}$")
    ax.plot(z, z, "k--", lw=0.8, label="$h_{hub} = z$")
    ax.axvline(z_data_max, color="grey", ls=":", lw=1)
    ax.text(z_data_max, 20, " obere Höhe der Winddaten", rotation=90, fontsize=8, va="bottom", ha="right")
    ax.axvline(z_reach, color="tab:red", ls="-.", lw=1)
    ax.annotate(f"Nabe erreichbar bis {z_reach:.0f} m", xy=(z_reach, z_reach),
                xytext=(z_reach * 0.30, z_reach * 0.15 + 100),
                arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.set_xlabel("Nabenhöhe $z$ [m]")
    ax.set_ylabel("maximale Nabenhöhe [m]")
    ax.set_title("Erreichbare Höhe: $z - \\Delta h_{hub} \\leq h_{max}(\\rho(z))$")
    ax2 = ax.twinx()
    ax2.plot(z, f_b / 1e3, color="tab:green", lw=1, alpha=0.7)
    ax2.set_ylabel("Netto-Auftrieb $F_B$ [kN]", color="tab:green")
    ax2.grid(False)
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, outdir, "02_hmax")


# ------------------------------------------------------------ 2. Validierung
def plot_aep_comparison(res_k20, res_full, outdir):
    a_k, a_f = res_k20["AEP_MWh"], res_full["AEP_MWh"]
    dev = 100 * (a_k - a_f) / a_f
    fig, ax = plt.subplots(figsize=(4.5, 4))
    bars = ax.bar(["$AEP_{k20}$", "$AEP_{full}$"], [a_k, a_f], color=["tab:blue", "tab:grey"])
    for b, val in zip(bars, (a_k, a_f)):
        ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.0f}", ha="center", va="bottom")
    ax.set_ylabel("AEP [MWh/a]")
    ax.set_title(f"Abweichung $AEP_{{k20}}$ zu $AEP_{{full}}$: {dev:+.1f} {PCT}")
    ax.set_ylim(0, max(a_k, a_f) * 1.15)
    _save(fig, outdir, "03_aep_vergleich")


def plot_profile_scatter(profiles, opt_full, rated_power, outdir):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    if opt_full is not None and "U_ref_100_400" in opt_full:
        sub = opt_full.sample(min(len(opt_full), 8000), random_state=0)
        ax.scatter(sub["U_ref_100_400"], sub["power_W"] / 1e3, s=3, color="lightgrey",
                   label="alle Zeitschritte (Stichprobe)", zorder=1)
    markers = {"P5": "v", "P50": "o", "P95": "^"}
    cmap = plt.get_cmap("viridis")
    nc = profiles["cluster_sorted"].max()
    for pname, mk in markers.items():
        s = profiles[profiles["percentile"] == pname]
        sc = ax.scatter(s["U_ref_100_400"], s["power_W"] / 1e3, c=s["cluster_sorted"],
                        cmap=cmap, vmin=1, vmax=nc, marker=mk, s=45, edgecolor="k",
                        linewidth=0.5, label=pname, zorder=3)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Cluster (sortiert nach $U_{ref}$)")
    ax.axhline(rated_power / 1e3, color="k", ls="--", lw=0.8)
    ax.set_xlabel("$U_{ref}$ (100–400 m) [m/s]")
    ax.set_ylabel("optimale Leistung $P_{c,p}$ [kW]")
    ax.set_title("60 Sommerfeld-Profile gegenüber allen Zeitschritten")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, outdir, "04_profile_streudiagramm")


# --------------------------------------------------------------- 3. Ergebnis
def plot_duration_curve(opt_full, profiles, rated_power, outdir, hours=8760.0):
    p = np.sort(opt_full["power_W"].to_numpy())[::-1] / 1e3
    t = np.linspace(0, hours, len(p))
    fig, ax = plt.subplots(figsize=(80/25.4, 60/25.4))
    ax.plot(t, p, color="tab:grey", label="all timesteps ($AEP_{full}$)")
    # gewichtete Dauerlinie der 60 Profile (Treppe)
    pr = profiles.sort_values("power_W", ascending=False)
    cum_t = np.concatenate([[0], np.cumsum(pr["cluster_weight"].to_numpy()) * hours])
    pw = pr["power_W"].to_numpy() / 1e3
    ax.step(cum_t, np.concatenate([[pw[0]], pw]), where="post", color="tab:blue",
            label="60 profiles ($AEP_{k20}$)")
    ax.axhline(rated_power / 1e3, color="k", ls="--", lw=0.8)
    h_rated = (opt_full["power_W"] >= rated_power * 0.999).mean() * hours
    h_zero = (opt_full["power_W"] <= 0).mean() * hours
    #ax.set_title(f"Annual duration line")
    ax.set_xlabel("hours of year (in h)")
    ax.set_ylabel("power (in kW)")
    ax.set_xticks([0,2000,4000,6000,8000])
    ax.set_xlim(0, hours)
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, outdir, "05_dauerlinie")


def plot_height_histogram(opt_full, rated_power, outdir):
    d = opt_full[opt_full["power_W"] > 0]
    levels = np.sort(d["opt_height"].unique())
    at_rated = d["power_W"] >= rated_power * 0.999
    n = len(opt_full)
    part = [((d["opt_height"] == z) & ~at_rated).sum() / n * 100 for z in levels]
    full = [((d["opt_height"] == z) & at_rated).sum() / n * 100 for z in levels]
    x = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x, part, label="Teillast", color="tab:blue")
    ax.bar(x, full, bottom=part, label="Nennleistung (Gleichstand: geringste Höhenänderung)",
           color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{z:.0f}" for z in levels], rotation=90)
    ax.set_xlabel("optimale Betriebshöhe [m]")
    ax.set_ylabel(f"Anteil aller Zeitschritte [{PCT}]")
    ax.set_title(f"Verteilung der optimalen Betriebshöhe (Erzeugung in {len(d)/n*100:.1f} {PCT} der Zeit)")
    ax.legend(fontsize=8)
    _save(fig, outdir, "06_hoehenhistogramm")


# ----------------------------------------------- 4. Abbildungen für den Artikel
MM = 1 / 25.4                      # Millimeter -> Zoll
FIG_W, FIG_H = 80 * MM, 60 * MM    # Spaltenbreite 80 mm
ARTICLE_RC = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
              "ytick.labelsize": 7, "axes.grid": False}


def full_year_frame(opt_full, turbine=None):
    """Bringt das Ergebnis von aep_full_year in das Schema der CSV aep_full_year_results.csv."""
    return opt_full.assign(operating_height_m=opt_full["height"],
                           power_kW=opt_full["power_W"] / 1e3)[
        ["timestamp", "operating_height_m", "power_kW"]]


def height_distribution_table(df_full, bin_size=50.0):
    """Häufigkeit und mittlere Leistung je Höhen-Bin (Breite bin_size)."""
    heights = df_full["operating_height_m"].to_numpy()
    power = df_full["power_kW"].to_numpy()
    top = max(bin_size, np.ceil(heights.max() / bin_size) * bin_size)
    edges = np.arange(0, top + 1, bin_size)
    # Bins links geschlossen; der Maximalwert (liegt auf der letzten Kante) wird in den
    # letzten Bin einsortiert
    idx = np.clip(np.digitize(heights, edges, right=False) - 1, 0, len(edges) - 2)
    counts = np.bincount(idx, minlength=len(edges) - 1)
    psum = np.bincount(idx, weights=power, minlength=len(edges) - 1)
    mean_power = np.divide(psum, counts, out=np.full(len(counts), np.nan), where=counts > 0)
    return pd.DataFrame({"von_m": edges[:-1], "bis_m": edges[1:], "anzahl": counts,
                         "rel_haeufigkeit": counts / len(heights),
                         "mittl_leistung_kW": mean_power})


def plot_height_distribution(df_full, outdir, bin_size=50.0, name="07_hoehenverteilung_leistung"):
    """Relative Häufigkeit der Betriebshöhe (Bins à bin_size m), eingefärbt nach mittlerer Leistung."""
    import matplotlib.colors as mcolors
    import matplotlib.cm as cm
    tab = height_distribution_table(df_full, bin_size)
    print(tab.round(4).to_string(index=False))

    cmap = plt.get_cmap("plasma")
    norm = mcolors.Normalize(vmin=np.nanmin(tab["mittl_leistung_kW"]),
                             vmax=np.nanmax(tab["mittl_leistung_kW"]))
    colors = [cmap(norm(v)) if not np.isnan(v) else "none" for v in tab["mittl_leistung_kW"]]

    with plt.rc_context(ARTICLE_RC):
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), constrained_layout=True)
        ax.bar(tab["von_m"], tab["rel_haeufigkeit"], width=bin_size, align="edge",
               color=colors, edgecolor="black", linewidth=0.4)
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.04, fraction=0.05)
        cbar.set_label("mean power (in kW)")
        ax.set_xlabel("operating height (in m)")
        ax.set_ylabel("relative frequency (-)")
        _save(fig, outdir, name, tight=False)
    return tab


def plot_height_heatmap(df_full, outdir, name="08_heatmap_betriebshoehe"):
    """Betriebshöhe über Jahr (x) und Tageszeit (y)."""
    import matplotlib.dates as mdates
    d = df_full.copy()
    d["date"] = d["timestamp"].dt.date
    d["hour"] = d["timestamp"].dt.hour + d["timestamp"].dt.minute / 60
    pivot = d.pivot(index="hour", columns="date", values="operating_height_m")

    with plt.rc_context(ARTICLE_RC):
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), constrained_layout=True)
        x_dates = mdates.date2num(pivot.columns)
        pcm = ax.pcolormesh(x_dates, pivot.index, pivot.values, cmap="viridis",
                            shading="auto", rasterized=True)
        ax.xaxis_date()
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlabel("month")
        ax.set_ylabel("time (in h)")
        cbar = fig.colorbar(pcm, ax=ax, pad=0.04, fraction=0.05)
        cbar.set_label("operating height (in m)")
        _save(fig, outdir, name, tight=False)


# ------------------------------------------------------------------- Sammler
def make_all_plots(turbine, profiles, res_k20, res_full=None, opt_full=None, outdir="plots"):
    plot_power_curve(turbine, outdir)
    plot_hmax(turbine, outdir)
    plot_profile_scatter(profiles, opt_full, turbine.rated_power, outdir)
    if res_full is not None and opt_full is not None:
        plot_aep_comparison(res_k20, res_full, outdir)
        plot_duration_curve(opt_full, profiles, turbine.rated_power, outdir)
        plot_height_histogram(opt_full, turbine.rated_power, outdir)
        df_full = full_year_frame(opt_full)
        plot_height_distribution(df_full, outdir)
        plot_height_heatmap(df_full, outdir)
    print(f"Abbildungen gespeichert in: {os.path.abspath(outdir)}")
