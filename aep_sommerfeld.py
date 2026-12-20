"""
AEP-Berechnung einer Buoyant Airborne Turbine (BAT) nach der Sommerfeld-Methodik.

Methodik:
  * 20 k-Means-Cluster, sortiert nach mittlerer Referenzwindgeschwindigkeit U_ref (100-400 m)
  * je Cluster 3 repräsentative Profile (P5, P50, P95 von U_ref) -> 60 Profile
  * Gewichte w_{c,p} = f_c / 3
  * P_Jahr = sum_{c,p} w_{c,p} * P_{c,p},   AEP = P_Jahr * 8760 h
  * P_{c,p} = max_z P(z)  (optimale Betriebshöhe je Profil, begrenzt durch h_max der BAT)
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class BAT:
    cut_in: float
    c_p: float
    cut_out: float
    tether_strength: float
    tether_density: float
    tether_diameter: float
    volume: float
    gas_density: float
    rotor_area: float
    initial_mass: float
    minimal_force: float
    rated_power: float = np.inf
    hub_offset: float = 0.0      # Höhe der Rotornabe über dem Seilanschlagpunkt [m]

    def __post_init__(self):
        if not (0 < self.c_p <= 0.593):
            raise ValueError(f"c_p ({self.c_p}) liegt außerhalb von (0, 0.593].")
        if self.cut_out < self.cut_in:
            raise ValueError("cut_out darf nicht kleiner als cut_in sein.")
        if self.hub_offset < 0:
            raise ValueError("hub_offset darf nicht negativ sein.")

    @classmethod
    def from_rated(cls, rated_power: float, rated_wind_speed: float, c_p: float,
                   ref_density: float = 1.225, **kwargs):
        """Erzeugt eine BAT aus Nennleistung und Nennwindgeschwindigkeit.

        Die Rotorfläche folgt aus P_rated = 0.5 * rho_ref * c_p * A * v_rated^3.
        rho_ref ist die Bezugsdichte der Nennbedingung (Standard: ISA Meereshöhe).
        Übrige Parameter (cut_in, cut_out, tether_*, volume, ...) als kwargs.
        """
        rotor_area = rated_power / (0.5 * ref_density * c_p * rated_wind_speed ** 3)
        return cls(c_p=c_p, rotor_area=rotor_area, rated_power=rated_power, **kwargs)

    def rated_wind_speed(self, air_density: float = 1.225) -> float:
        """Windgeschwindigkeit, ab der die Nennleistung bei gegebener Luftdichte erreicht wird."""
        return (2 * self.rated_power / (air_density * self.c_p * self.rotor_area)) ** (1 / 3)

    def buoyancy(self, air_density):
        g = 9.81
        return (self.volume * (air_density - self.gas_density) - self.initial_mass) * g

    def max_height(self, air_density):
        g = 9.81
        f_b = self.buoyancy(air_density)
        area_tether = np.pi * (self.tether_diameter ** 2) / 4
        max_allowable_force = area_tether * self.tether_strength
        f_b_arr = np.asarray(f_b, dtype=float)
        h_max = np.where(
            (f_b_arr <= self.minimal_force) | (f_b_arr > max_allowable_force),
            0.0,
            (f_b_arr - self.minimal_force) / (self.tether_density * area_tether * g),
        )
        return float(h_max) if np.ndim(air_density) == 0 else h_max

    def max_hub_height(self, air_density):
        """Maximale Nabenhöhe = maximale Seillänge + hub_offset (bei gegebener Luftdichte)."""
        return self.max_height(air_density) + self.hub_offset

    def evaluate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        res = df.copy()
        res['F_B'] = self.buoyancy(res['rho'].to_numpy())
        res['h_max'] = self.max_height(res['rho'].to_numpy())
        # 'height' ist die Nabenhöhe (Windhöhe). Die Seillänge ist um hub_offset kürzer;
        # h_max ist die maximale Seillänge. Die Nabe kann nicht unter dem Anschlagpunkt liegen.
        res['tether_length'] = res['height'] - self.hub_offset
        res['is_reachable'] = (res['tether_length'] >= 0) & (res['tether_length'] <= res['h_max'])
        raw_power = self.c_p * self.rotor_area * res['WPD'].to_numpy()
        in_wind_range = (res['HWS'] >= self.cut_in) & (res['HWS'] <= self.cut_out)
        valid = res['is_reachable'] & in_wind_range
        res['power_W'] = np.where(valid, np.minimum(raw_power, self.rated_power), 0.0)
        return res


def _optimal_per_timestep(turbine, df, group_cols=('time',)):
    """Pro Gruppe (Standard: Zeitschritt) die Höhe mit maximaler Leistung.
    Für die 60 Profile wird nach (cluster_sorted, percentile) gruppiert, damit ein
    Zeitschritt, der für zwei Perzentile gewählt wurde, nicht verloren geht.
    Bei Gleichstand (z. B. Nennleistung auf mehreren Höhen) gilt hier die niedrigste Höhe."""
    ev = turbine.evaluate_dataframe(df).reset_index(drop=True)
    idx = ev.groupby(list(group_cols))['power_W'].idxmax()
    opt = ev.loc[idx].reset_index(drop=True)
    # Bei P = 0 ist die "optimale Höhe" bedeutungslos (idxmax liefert die erste Zeile)
    opt['opt_height'] = np.where(opt['power_W'] > 0, opt['height'], np.nan)
    return opt


def _optimal_continuous(turbine, df, rel_tol=1e-9):
    """Optimale Höhe je Zeitschritt mit Kontinuitätsregel bei Gleichstand.

    Unter allen Höhen mit maximaler Leistung (Gleichstand, in der Praxis Nennleistung)
    wird die Höhe gewählt, die der zuletzt gewählten Höhe am nächsten liegt.
    * Die Zeitschritte müssen in zeitlicher Reihenfolge nach 'time' sortierbar sein.
    * Bei P = 0 (keine Erzeugung) bleibt die Anlage auf der letzten Höhe; diese gilt
      als "vorherige Höhe" für den nächsten Schritt.
    * Am ersten Zeitschritt wird bei Gleichstand die niedrigste Höhe gewählt.
    """
    ev = turbine.evaluate_dataframe(df).sort_values(['time', 'height']).reset_index(drop=True)
    heights = np.sort(ev['height'].unique())
    n_h = len(heights)
    n_steps = len(ev) // n_h
    if n_steps * n_h != len(ev):
        raise ValueError("Jeder Zeitschritt muss alle Höhenstufen enthalten.")
    P = ev['power_W'].to_numpy().reshape(n_steps, n_h)
    p_max = P.max(axis=1)

    chosen = np.empty(n_steps, dtype=int)
    last = 0                                   # Index der zuletzt gewählten Höhe
    for i in range(n_steps):
        if p_max[i] <= 0:
            cand = np.array([last])            # keine Erzeugung: Höhe beibehalten
        else:
            cand = np.flatnonzero(P[i] >= p_max[i] * (1 - rel_tol))
        if len(cand) == 1:
            last = cand[0]
        else:
            # kleinster Abstand zur vorherigen Höhe; bei gleichem Abstand die niedrigere
            last = cand[np.argmin(np.abs(heights[cand] - heights[last]))]
        chosen[i] = last

    rows = np.arange(n_steps) * n_h + chosen
    opt = ev.iloc[rows].reset_index(drop=True)
    opt['opt_height'] = np.where(opt['power_W'] > 0, opt['height'], np.nan)
    return opt


def height_change_stats(opt):
    """Kennzahlen zur Höhenänderung zwischen aufeinanderfolgenden Zeitschritten."""
    dh = np.abs(np.diff(opt.sort_values('time')['height'].to_numpy()))
    return {'mean_abs_dh_m': float(dh.mean()),
            'share_steps_with_change': float((dh > 0).mean()),
            'max_abs_dh_m': float(dh.max())}


def aep_sommerfeld(turbine: BAT, df_60_profiles: pd.DataFrame, hours_per_year: float = 8760.0):
    """
    df_60_profiles: Long-Format-DataFrame der 60 Profile mit Spalten
        time, cluster_sorted, percentile, cluster_weight (= f_c/3), height, HWS, rho, WPD
    Rückgabe: (Ergebnis-dict, DataFrame mit den 60 Profilleistungen)
    """
    opt = _optimal_per_timestep(turbine, df_60_profiles, ('cluster_sorted', 'percentile'))
    cols = ['cluster_sorted', 'percentile', 'time', 'cluster_weight',
            'U_ref_100_400', 'power_W', 'opt_height']
    if 'timestamp' in opt.columns:
        cols.insert(3, 'timestamp')
    prof = opt[cols].copy()
    prof = prof.sort_values(['cluster_sorted', 'percentile']).reset_index(drop=True)
    prof['weighted_power_W'] = prof['cluster_weight'] * prof['power_W']

    p_year = prof['weighted_power_W'].sum()          # [W]
    aep_wh = p_year * hours_per_year                 # [Wh]
    res = {
        'weight_sum': prof['cluster_weight'].sum(),  # Kontrolle: soll 1 sein
        'P_year_kW': p_year / 1e3,
        'AEP_MWh': aep_wh / 1e6,
        'capacity_factor': (p_year / turbine.rated_power
                            if np.isfinite(turbine.rated_power) else np.nan),
        'share_of_time_producing': prof.loc[prof['power_W'] > 0, 'cluster_weight'].sum(),
    }
    return res, prof


def aep_full_year(turbine: BAT, df: pd.DataFrame, hours_per_year: float = 8760.0,
                  tie_break: str = 'continuity'):
    """Referenz/Validierung: alle Zeitschritte, jeweils mit optimaler Höhe.

    tie_break = 'continuity': bei Leistungsgleichstand wird die Höhe mit dem kleinsten
                              Abstand zur Höhe des Vorschritts gewählt (Standard)
    tie_break = 'lowest'    : bei Gleichstand die niedrigste Höhe
    Die Leistung (und damit der AEP) ist in beiden Fällen identisch, nur die Höhenwahl
    unterscheidet sich.
    """
    if tie_break == 'continuity':
        opt = _optimal_continuous(turbine, df)
    else:
        opt = _optimal_per_timestep(turbine, df, ('time',))
    p_year = opt['power_W'].mean()
    return {'P_year_kW': p_year / 1e3, 'AEP_MWh': p_year * hours_per_year / 1e6}, opt


def sommerfeld_error(res_sommerfeld, res_full):
    return 100 * (res_sommerfeld['AEP_MWh'] - res_full['AEP_MWh']) / res_full['AEP_MWh']
