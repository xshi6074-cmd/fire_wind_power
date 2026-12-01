"""Construct the workbook's M input tier without future SCADA leakage."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'outputs/all_turbines_seasonal_v1'
OUT = ROOT / 'outputs/multivariate_seasonal_v1'
WEATHER = ROOT / 'data/weather/gefs'
FEATURES = ['gefs_u80_mean', 'gefs_v80_mean', 'gefs_t80_mean', 'gefs_p80_mean',
            'gefs_speed80_mean', 'gefs_speed80_std', 'gefs_speed80_p10',
            'gefs_speed80_p50', 'gefs_speed80_p90', 'gefs_dir_sin', 'gefs_dir_cos']
PAST = ['direction_sin', 'direction_cos', 'ambient_temperature']


def write_json(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=128)
def raw_batch(day, farm):
    path = WEATHER / f'{day}.npz'
    with np.load(path) as data:
        farm_idx = data['farms'].tolist().index(farm)
        assert data['ensemble_member'].tolist() == list(range(31))
        return data['lead_hours'].copy(), [data[v][farm_idx].copy() for v in
                                          ['wind_u_80m', 'wind_v_80m', 'temperature_80m', 'pressure_80m']]


def choose_init(issue, valid_end):
    latest = (issue - pd.Timedelta(hours=6)).floor('D')
    for back in range(3):
        init = latest - pd.Timedelta(days=back)
        if (WEATHER / f'{init.date()}.npz').exists() and valid_end <= init + pd.Timedelta(hours=72):
            assert init + pd.Timedelta(hours=6) <= issue
            return init
    raise ValueError(f'No available GEFS batch for issue={issue}, valid_end={valid_end}')


def weather_features(farm, times, origin=None):
    """History uses each timestamp's available batch; future uses origin's fixed batch."""
    times = times.as_unit('ns')
    if origin is None:
        inits = pd.DatetimeIndex([choose_init(t, t) for t in times]).as_unit('ns')
    else:
        inits = pd.DatetimeIndex([choose_init(origin, times[-1])] * len(times)).as_unit('ns')
    result = np.empty((len(FEATURES), len(times)), dtype=np.float32)
    for init in inits.unique():
        take = np.flatnonzero(inits == init)
        leads, raw = raw_batch(str(init.date()), farm)
        x = (times[take] - init).total_seconds().to_numpy() / 3600
        assert x.min() >= leads.min() and x.max() <= leads.max(), 'No extrapolation'
        u, v, temp, pressure = [np.stack([np.interp(x, leads, member) for member in values]) for values in raw]
        speed = np.hypot(u, v)
        mu, mv = u.mean(axis=0), v.mean(axis=0)
        mean_norm = np.hypot(mu, mv)
        direction_sin = np.divide(-mu, mean_norm, out=np.zeros_like(mu), where=mean_norm > 0)
        direction_cos = np.divide(-mv, mean_norm, out=np.zeros_like(mv), where=mean_norm > 0)
        values = np.stack([mu, mv, temp.mean(axis=0), pressure.mean(axis=0),
                           speed.mean(axis=0), speed.std(axis=0, ddof=0),
                           *np.quantile(speed, [.1, .5, .9], axis=0), direction_sin, direction_cos])
        result[:, take] = values
    assert np.isfinite(result).all()
    if origin is None:
        assert (inits + pd.Timedelta(hours=6) <= times).all()
    else:
        assert inits.nunique() == 1 and (inits + pd.Timedelta(hours=6) <= origin).all()
    return result, inits.asi8


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'inputs').mkdir(exist_ok=True)
    source = json.loads((OLD / 'input_manifest.json').read_text())
    old_protocol = json.loads((OLD / 'protocol.json').read_text())
    protocol = {**old_protocol, 'cohort': 'multivariate_seasonal_v1', 'group': 'M',
                'known_features': FEATURES, 'past_wind_features': PAST,
                'past_power_features': ['wind_speed', *PAST],
                'direction_encoding': 'sin/cos of meteorological direction; GEFS direction from member-mean u/v',
                'gefs_interpolation': 'Linear within batch for each member u/v/T/P, then derive speed and statistics',
                'gefs_history': 'Latest available initialization at each historical timestamp (causal archive series)',
                'gefs_future': 'One latest available initialization at origin, fixed across all 144 future steps',
                'gefs_assumed_available_hours': 6,
                'gefs_pressure_temperature_height_m': 80,
                'gefs_spread_ddof': 0,
                'M_plus_S': 'Separate constant-channel encoded control through native covariate APIs; no dedicated pretrained static encoder is claimed',
                'limitation': 'Same 20 turbines and four test dates as U; not full-year. SCADA interval timing and GEFS 6h dissemination lag remain assumptions.',
                'reuse': 'Only U inputs/truth reused; all M predictions must be new'}
    if (OUT / 'protocol.json').exists():
        assert json.loads((OUT / 'protocol.json').read_text(encoding='utf-8')) == protocol
    write_json(OUT / 'protocol.json', protocol)
    static_rows, input_rows, groups = [], [], []
    for farm, record in [('Kelmarsh', '16807551'), ('Penmanshiel', '16807304')]:
        p = ROOT / f'data/raw/{record}/{farm}_WT_static.csv'
        table = pd.read_csv(p, encoding='utf-8-sig').dropna(subset=['Latitude', 'Longitude'])
        for _, row in table.iterrows():
            alt = row['Alternative Title']
            import re
            turbine = int(re.search(r'(\d+)$', alt).group())
            static_rows.append({'farm': farm, 'turbine': turbine, 'rated_power_kw': row['Rated power (kW)'],
                                'hub_height_m': row['Hub Height (m)'], 'rotor_diameter_m': row['Rotor Diameter (m)'],
                                'model': row['Model'], 'latitude': row['Latitude'], 'longitude': row['Longitude'],
                                'used_in_M': False, 'available_for_MS_encoding': True, 'source_sha256': sha(p)})
    pd.DataFrame(static_rows).to_csv(OUT / 'static_parameters.csv', index=False, encoding='utf-8-sig')
    weather_cache = {}
    clean_cache = {}
    for group in source['groups']:
        farm, turbine, target, days = [group[k] for k in ['farm', 'turbine', 'target', 'history_days']]
        key = farm, turbine
        if key not in clean_cache:
            clean_cache[key] = pd.read_parquet(ROOT / f'data/clean/{farm}/WT{turbine:02d}_2023.parquet')
            clean_cache[key].index = clean_cache[key].index.as_unit('ns')
        clean = clean_cache[key]
        old_path = OLD / group['input_path'] if 'input_path' in group else OLD / 'inputs' / f'{farm}_WT{turbine:02d}_{target}_{days}d.npz'
        with np.load(old_path) as original:
            histories, truth, origins = [original[k].copy() for k in ['histories', 'actual', 'origins']]
        past, known, history_inits, future_inits = [], [], [], []
        feature_names = (['wind_speed'] if target == 'power_kw' else []) + PAST
        for i, origin_int in enumerate(origins):
            origin = pd.Timestamp(int(origin_int), unit='ns', tz='UTC')
            times = pd.date_range(end=origin, periods=144 * days, freq='10min', unit='ns')
            future = pd.date_range(origin + pd.Timedelta(minutes=10), periods=144, freq='10min', unit='ns')
            observed = clean.reindex(times)
            np.testing.assert_array_equal(observed[target].to_numpy(dtype=np.float32), histories[i])
            np.testing.assert_array_equal(clean[target].reindex(future).to_numpy(), truth[i])
            angle = np.deg2rad(observed.wind_direction.to_numpy())
            channels = ([observed.wind_speed.to_numpy()] if target == 'power_kw' else []) + [np.sin(angle), np.cos(angle), observed.ambient_temperature.to_numpy()]
            past.append(np.stack(channels))
            weather_key = farm, days, int(origin_int)
            if weather_key not in weather_cache:
                hist_weather, hist_init = weather_features(farm, times)
                future_weather, future_init = weather_features(farm, future, origin)
                weather_cache[weather_key] = np.concatenate([hist_weather, future_weather], axis=1), hist_init, future_init
            all_weather, hi, fi = weather_cache[weather_key]
            known.append(all_weather)
            history_inits.append(hi)
            future_inits.append(fi)
        path = OUT / 'inputs' / f'{farm}_WT{turbine:02d}_{target}_{days}d.npz'
        np.savez_compressed(path, histories=histories, actual=truth, origins=origins,
                            past=np.asarray(past, dtype=np.float32), known=np.asarray(known, dtype=np.float32),
                            history_weather_inits=np.asarray(history_inits), future_weather_inits=np.asarray(future_inits),
                            past_names=np.array(feature_names), known_names=np.array(FEATURES))
        missing = {name: int(np.isnan(np.asarray(past)[:, j]).sum()) for j, name in enumerate(feature_names)}
        new_group = {**group, 'input_path': str(path.relative_to(OUT)), 'input_sha256': sha(path),
                     'past_features': feature_names, 'known_features': FEATURES, 'missing_past_values': missing}
        groups.append(new_group)
        input_rows.append({'farm': farm, 'turbine': turbine, 'target': target, 'history_days': days,
                           'origins': len(origins), 'past_channels': len(feature_names), 'known_channels': len(FEATURES),
                           'missing_past_values': sum(missing.values())})
        if len(groups) % 16 == 0:
            print(f'M inputs: {len(groups)}/{len(source["groups"])} groups', flush=True)
    pd.DataFrame(input_rows).to_csv(OUT / 'input_coverage.csv', index=False, encoding='utf-8-sig')
    write_json(OUT / 'input_manifest.json', {'groups': groups, 'origin_storage_unit': 'ns',
               'source_U_manifest_sha256': sha(OLD / 'input_manifest.json'), 'weather_source': json.loads((WEATHER / 'source.json').read_text(encoding='utf-8')),
               'checks': {'truth_matches_U': True, 'target_history_matches_U': True,
                          'known_weather_all_finite': True, 'available_before_use': True, 'future_weather_batch_fixed': True}})
    print('All M inputs prepared and checked', flush=True)


if __name__ == '__main__':
    main()
