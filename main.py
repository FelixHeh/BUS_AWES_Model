"""
Hauptskript: Jahresenergieertrag (AEP) einer Buoyant Airborne Turbine (BAT)
am Standort Pritzwalk nach der Sommerfeld-Methodik.

Aufruf:
    python main.py                                   # nutzt Pritzwalk_cluster_wind_interp.p im aktuellen Ordner
    python main.py --pickle pfad/zur/datei.p --k 20
"""
import argparse
import pickle as pck

import numpy as np
import pandas as pd

from aep_sommerfeld import BAT, aep_sommerfeld, aep_full_year, sommerfeld_error, height_change_stats
from auslegung import design
from plots import make_all_plots

# Höhe der Rotornabe über dem Seilanschlagpunkt [m].
# None = halber Außendurchmesser der Hülle (Anschlag am Rumpf, Nabe in der Hüllenmitte); 0.0 = kein Versatz.
HUB_OFFSET_M = None


# ----------------------------------------------------------------------------
# 1. Daten laden und DataFrame im Long-Format aufbauen (wie Zelle 1 im Notebook)
# ----------------------------------------------------------------------------
def build_dataframe(pickle_path: str, k: int = 20) -> pd.DataFrame:
    with open(pickle_path, "rb") as file:
        pritz = pck.load(file)

    wd = pritz["wind_data"]
    z = np.array(wd["Z_mean"])
    rho_z = 1.225 * (1 - (0.0065 * z) / 288.15) ** 4.25588   # ISA-Dichte

    hws = np.array(wd["HWS"])                                # (52560, N_heights)
    wpd = 0.5 * rho_z[np.newaxis, :] * hws ** 3              # W/m²
    labels = pritz["cluster_object"][f"Pritzwalk_k_{k}"].labels_

    n_steps, n_heights = hws.shape

    # WICHTIG: Als Schlüssel dient ein laufender Schrittindex und NICHT der Zeitstempel.
    # Sind die Zeitstempel nicht eindeutig, würden Gruppierungen/Merges über "time"
    # verschiedene Zeitschritte vermischen (U_ref gemittelt, Maximum über fremde Schritte).
    if "time" in wd:
        # 'time' ist ein MATLAB-Datenum (Tage seit 0000-01-01) und lückenlos in 10-min-Schritten.
        # 'time_str' ist im Pickle fehlerhaft (springt tageweise, Zeitstempel doppelt) und wird NICHT genutzt.
        datenum = np.array(wd["time"], dtype=float).ravel()
        timestamps = pd.to_datetime(datenum - 719529, unit="D").round("10min")
    else:
        timestamps = pd.to_datetime(wd["time_str"])
    n_unique = pd.Series(timestamps).nunique()
    if n_unique != n_steps or not pd.Series(timestamps).is_monotonic_increasing:
        print(f"  WARNUNG: {n_steps} Zeitschritte, {n_unique} eindeutige Zeitstempel, "
              f"monoton: {pd.Series(timestamps).is_monotonic_increasing}. "
              f"Die Array-Reihenfolge wird als zeitliche Reihenfolge angenommen.")
    print(f"  Zeitraum: {timestamps.min()} bis {timestamps.max()}")

    return pd.DataFrame({
        "time": np.repeat(np.arange(n_steps), n_heights),        # Schrittindex (eindeutig)
        "timestamp": np.repeat(timestamps, n_heights),           # nur zur Information
        "cluster": np.repeat(labels, n_heights),
        "height": np.tile(z, n_steps),
        "HWS": hws.flatten(),
        "u_main": np.array(wd["u_main"]).flatten(),
        "u_dev": np.array(wd["u_deviation"]).flatten(),
        "rho": np.tile(rho_z, n_steps),
        "WPD": wpd.flatten(),
    })


# ----------------------------------------------------------------------------
# 2. Sommerfeld-Profilauswahl (wie Zelle 4 im Notebook)
# ----------------------------------------------------------------------------
def select_sommerfeld_profiles(df: pd.DataFrame, ref_range=(100, 400),
                               percentiles=(5, 50, 95)):
    """Gibt (df mit U_ref & cluster_sorted, ref_meta, df_profiles) zurück."""
    # Referenzwindgeschwindigkeit je Zeitschritt
    ref_mask = df["height"].between(*ref_range)
    u_ref = df[ref_mask].groupby("time")["HWS"].mean().rename("U_ref_100_400")
    df = df.merge(u_ref, on="time", how="left")

    # Cluster aufsteigend nach mittlerem U_ref sortieren (1 ... k)
    steps = df[["time", "cluster", "U_ref_100_400"]].drop_duplicates("time")
    order = steps.groupby("cluster")["U_ref_100_400"].mean().sort_values()
    label_map = {old: new for new, old in enumerate(order.index, start=1)}
    df["cluster_sorted"] = df["cluster"].map(label_map)

    # Clusterhäufigkeiten f_c
    steps = df[["time", "cluster_sorted", "U_ref_100_400"]].drop_duplicates("time")
    cluster_freq = steps["cluster_sorted"].value_counts(normalize=True).sort_index()

    # 3 Perzentilprofile je Cluster -> Zeitschritt mit U_ref nächst dem Perzentilwert
    records = []
    for c_id, group in steps.groupby("cluster_sorted"):
        for p in percentiles:
            target = np.percentile(group["U_ref_100_400"], p)
            idx = (group["U_ref_100_400"] - target).abs().idxmin()
            records.append({
                "cluster_sorted": c_id,
                "percentile": f"P{p}",
                "time": group.loc[idx, "time"],
                "U_ref_100_400": group.loc[idx, "U_ref_100_400"],
                "cluster_weight": cluster_freq.loc[c_id] / len(percentiles),   # w = f_c / 3
            })
    ref_meta = pd.DataFrame(records)

    # Vollständige Höhenprofile der 60 Zeitschritte
    # (merge auf time + cluster_sorted + U_ref, damit "percentile" korrekt zugeordnet wird
    #  und U_ref_100_400 nicht doppelt als _x/_y-Spalte auftaucht)
    df_profiles = (
        df.drop(columns=["U_ref_100_400"])
          .merge(ref_meta, on=["time", "cluster_sorted"], how="inner")
          .sort_values(["cluster_sorted", "percentile", "height"])
          .reset_index(drop=True)
    )
    return df, ref_meta, df_profiles


# ----------------------------------------------------------------------------
# 4. Jahresverlauf (alle Zeitschritte, ohne Cluster) als CSV speichern
# ----------------------------------------------------------------------------
def save_full_year_csv(opt_full: pd.DataFrame, turbine: BAT, path: str = "aep_full_year_results.csv",
                       dt_hours: float = 10 / 60):
    """Schreibt je Zeitschritt Betriebshöhe, Wind und Leistung (ohne Clusterinformation)."""
    out = pd.DataFrame({
        "step": opt_full["time"].to_numpy(),
        "timestamp": opt_full["timestamp"].to_numpy(),
        "operating_height_m": opt_full["height"].to_numpy(),      # Nabenhöhe; bei P = 0: zuletzt gehaltene Höhe
        "tether_length_m": opt_full["tether_length"].to_numpy(),  # Seillänge = Nabenhöhe - Nabenversatz
        "HWS_m_s": opt_full["HWS"].to_numpy(),                    # Wind auf Betriebshöhe
        "U_ref_100_400_m_s": opt_full["U_ref_100_400"].to_numpy(),
        "rho_kg_m3": opt_full["rho"].to_numpy(),
        "P_aero_kW": (turbine.c_p * turbine.rotor_area * opt_full["WPD"] / 1e3).to_numpy(),
        "power_kW": (opt_full["power_W"] / 1e3).to_numpy(),
    })
    out["producing"] = out["power_kW"] > 0
    out["at_rated_power"] = out["power_kW"] >= turbine.rated_power / 1e3 * 0.999
    out["energy_kWh"] = out["power_kW"] * dt_hours
    out = out.sort_values("step").reset_index(drop=True)
    out.to_csv(path, index=False)
    print(f"Jahresverlauf gespeichert: {path} ({len(out)} Zeilen, "
          f"Summe Energie = {out['energy_kWh'].sum() / 1e3:.1f} MWh)")
    return out


# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="BAT-AEP nach Sommerfeld")
    parser.add_argument("--pickle", default="Pritzwalk_cluster_wind_interp.p")
    parser.add_argument("--k", type=int, default=20, help="Anzahl k-Means-Cluster")
    parser.add_argument("--no-full", action="store_true",
                        help="Vollrechnung über alle Zeitschritte überspringen")
    parser.add_argument("--no-plots", action="store_true", help="keine Abbildungen erzeugen")
    parser.add_argument("--plotdir", default="plots", help="Ausgabeordner der Abbildungen")
    args = parser.parse_args()

    # --- Hüllenauslegung (Seil bis 1 km, Delta_rho = 1,0 kg/m³, L/D = 1,5) ---
    # Das Kabel (2100 kg/km) wird nur zur Dimensionierung des Volumens berücksichtigt.
    # In initial_mass steht es nicht, weil das Modell die Seilmasse höhenabhängig addiert.
    design_res = design(d=32.2, m_gen=1.33 * 250, m_cable=2100.0,
                        rho_fabric=0.45, d_rho=1.0, LD=1.5)

    # --- Turbinendefinition: 250 kW Nennleistung bei 10 m/s (Bezugsdichte 1,225 kg/m³) ---
    # Die Rotorfläche wird daraus berechnet und nicht mehr frei vorgegeben.
    turbine = BAT.from_rated(
        rated_power=250_000.0,     # W
        rated_wind_speed=10.0,     # m/s
        ref_density=1.225,         # kg/m³ (ISA Meereshöhe)
        c_p=0.5,
        cut_in=3.0,
        cut_out=25.0,
        tether_strength=1.0e9,     # 1 GPa (Annahme)
        tether_density=1977.66,    # kg/m³
        tether_diameter=0.026 * np.sqrt(2),   # 2 Kabel à 26 mm -> äquivalenter Durchmesser
        volume=design_res["V"],                              # ca. 7534 m³
        gas_density=0.164,         # kg/m³ Helium
        initial_mass=design_res["m_gen"] + design_res["m_shell"],   # ca. 5434 kg, ohne Kabel
        minimal_force=500.0,       # N
        hub_offset=HUB_OFFSET_M if HUB_OFFSET_M is not None else design_res["D"] / 2,
    )
    print(f"Hülle: D = {design_res['D']:.1f} m, L = {design_res['L']:.1f} m, "
          f"V = {design_res['V']:.0f} m³, initial_mass = {turbine.initial_mass:.0f} kg")
    print(f"Rotorfläche: {turbine.rotor_area:.0f} m² "
          f"(Durchmesser {2*np.sqrt(turbine.rotor_area/np.pi):.1f} m)")
    print(f"Netto-Auftrieb am Boden: {turbine.buoyancy(1.225)/1e3:.1f} kN, "
          f"max. Seillänge am Boden: {turbine.max_height(1.225):.0f} m")
    print(f"Nabenversatz (Nabe über Seilanschlag): {turbine.hub_offset:.1f} m")

    print("Lade Daten ...")
    df = build_dataframe(args.pickle, args.k)
    print(f"  {df['time'].nunique()} Zeitschritte x {df['height'].nunique()} Höhen")

    print("Wähle Sommerfeld-Profile ...")
    df, ref_meta, df_profiles = select_sommerfeld_profiles(df)
    print(f"  {len(ref_meta)} Profile, Summe der Gewichte = {ref_meta['cluster_weight'].sum():.6f}")

    # --- Sommerfeld-AEP ---
    res, profiles = aep_sommerfeld(turbine, df_profiles)

    print("\n=== Ergebnis (Sommerfeld, 60 Profile) ===")
    print(f"Mittlere Jahresleistung : {res['P_year_kW']:.2f} kW")
    print(f"AEP                     : {res['AEP_MWh']:.1f} MWh/a")
    if np.isfinite(res["capacity_factor"]):
        print(f"Kapazitätsfaktor        : {res['capacity_factor'] * 100:.1f} %")
    print(f"Anteil produzierender Profile (gewichtet): {res['share_of_time_producing'] * 100:.1f} %")

    # Clusterweise Zusammenfassung
    summary = (profiles.groupby("cluster_sorted")
               .agg(U_ref=("U_ref_100_400", "mean"),
                    P_mean_kW=("power_W", lambda x: x.mean() / 1e3),
                    h_opt_mean_m=("opt_height", "mean"),
                    weight=("cluster_weight", "sum")))
    pd.set_option("display.width", 120)
    print("\nClusterübersicht:")
    print(summary.round(2))

    profiles.to_csv("aep_profile_results.csv", index=False)
    print("\nProfilergebnisse gespeichert: aep_profile_results.csv")

    # --- Validierung gegen die Vollrechnung ---
    res_full, opt_full = None, None
    if not args.no_full:
        print("\nVollrechnung über alle Zeitschritte (Validierung) ...")
        res_full, opt_full = aep_full_year(turbine, df)
        print(f"AEP (voll)              : {res_full['AEP_MWh']:.1f} MWh/a")
        print(f"Abweichung Sommerfeld   : {sommerfeld_error(res, res_full):+.2f} %")
        hs = height_change_stats(opt_full)
        print(f"Höhenwechsel (Kontinuitätsregel): mittlere |Δh| = {hs['mean_abs_dh_m']:.1f} m/Schritt, "
              f"Höhenwechsel in {hs['share_steps_with_change'] * 100:.1f} % der Schritte, "
              f"max. |Δh| = {hs['max_abs_dh_m']:.0f} m")

    if opt_full is not None:
        save_full_year_csv(opt_full, turbine, "aep_full_year_results.csv")

    if not args.no_plots:
        make_all_plots(turbine, profiles, res, res_full, opt_full, args.plotdir)


if __name__ == "__main__":
    main()
