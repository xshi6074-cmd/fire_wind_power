"""Independent input provenance and availability checks for the M experiment."""
import json
import numpy as np
import pandas as pd
from prepare_multivariate import ROOT, OLD, OUT, WEATHER, sha, write_json, raw_batch


def main():
    manifest = json.loads((OUT / 'input_manifest.json').read_text(encoding='utf-8'))
    weather = json.loads((WEATHER / 'manifest.json').read_text(encoding='utf-8'))
    assert len(weather['batches']) == 40
    for entry in weather['batches']:
        assert sha(WEATHER / entry['path']) == entry['sha256']
        with np.load(WEATHER / entry['path']) as a:
            assert a['ensemble_member'].tolist() == list(range(31))
            for v in ['wind_u_80m','wind_v_80m','temperature_80m','pressure_80m']:
                assert a[v].shape == (2,31,25) and np.isfinite(a[v]).all()
    alignment = []
    max_age = 0
    missing_past = 0
    for group in manifest['groups']:
        path = OUT / group['input_path']
        assert sha(path) == group['input_sha256']
        with np.load(path) as a, np.load(OLD / 'inputs' / group['input_file']) as old:
            for name in ['histories', 'actual', 'origins']:
                np.testing.assert_array_equal(a[name], old[name])
            assert a['past'].shape[0] == a['known'].shape[0] == len(a['origins'])
            steps = 144 * group['history_days']
            assert a['known'].shape[-1] == steps + 144
            assert a['past'].shape[-1] == steps
            hist_times = a['origins'][:,None] - np.arange(steps-1,-1,-1)[None,:] * 600 * 10**9
            assert (a['history_weather_inits'] + 6 * 3600 * 10**9 <= hist_times).all()
            assert (a['future_weather_inits'] + 6 * 3600 * 10**9 <= a['origins'][:,None]).all()
            assert (np.diff(a['future_weather_inits'], axis=1) == 0).all()
            assert np.isfinite(a['known']).all()
            missing_past += int(np.isnan(a['past']).sum())
            ages = (a['origins'] - a['future_weather_inits'][:,0]) / (3600 * 10**9)
            max_age = max(max_age, float(ages.max()))
            assert ages.min() >= 6
            if group['turbine'] == 1 and group['target'] == 'wind_speed' and group['history_days'] == 1:
                issue = np.repeat(a['origins'],144)
                init = a['future_weather_inits'].ravel()
                valid = issue + np.tile(np.arange(1,145),len(a['origins'])) * 600 * 10**9
                alignment.append(pd.DataFrame({'farm':group['farm'], 'origin':pd.to_datetime(issue,utc=True),
                  'init_time':pd.to_datetime(init,utc=True), 'available_time':pd.to_datetime(init+6*3600*10**9,utc=True),
                  'valid_time':pd.to_datetime(valid,utc=True), 'age_at_origin_hours':(issue-init)/(3600*10**9),
                  'forecast_lead_hours':(valid-init)/(3600*10**9)}))
    pd.concat(alignment,ignore_index=True).to_parquet(OUT/'weather_alignment.parquet',index=False)
    static = pd.read_csv(OUT/'static_parameters.csv')
    assert len(static) == 20 and not static.used_in_M.any()
    assert static[['rated_power_kw','hub_height_m','rotor_diameter_m','model','latitude','longitude']].notna().all().all()
    # Independent interpolation example: at +1.5h, interpolate u/v per member first.
    with np.load(OUT/'inputs/Penmanshiel_WT02_wind_speed_7d.npz') as a:
        i = int(np.flatnonzero(a['origins'] == pd.Timestamp('2023-02-08T00:00Z').value)[0])
        leads, raw = raw_batch('2023-02-07','Penmanshiel')
        # Future step9 = +1.5h from origin, hence lead25.5h from previous-day batch.
        k = int(np.flatnonzero(leads == 24)[0])
        u, v = [(x[:,k]+x[:,k+1])/2 for x in raw[:2]]
        speed = np.hypot(u,v)
        expected = [u.mean(),v.mean(),speed.mean(),speed.std(),*np.quantile(speed,[.1,.5,.9])]
        stored = a['known'][i,[0,1,4,5,6,7,8],1008+8]
        np.testing.assert_allclose(stored,expected,rtol=2e-6,atol=2e-6)
    inventory = [
      ('历史风速','20台','M风速及功率','已输入；与U历史窗口一致'),
      ('历史功率','20台','M功率','已输入；与U历史窗口一致'),
      ('历史风向','20台','M风速及功率','正弦、余弦两通道'),
      ('可用环境温度','20台','M风速及功率','原生缺失机制，未虚填缺测'),
      ('GEFS 80m风u/v、温度、气压','40批×2格点×31成员','M风速及功率','已下载；原生3h预报逐成员插值到10min'),
      ('GEFS集合统计','11通道','M风速及功率','成员均值；风速标准差（分散程度）与10/50/90分位数；风向正弦余弦'),
      ('预报时间与年龄','27648条未来天气对齐记录','可追溯记录','初始化、可用、有效时间及预报年龄已保存'),
      ('额定功率、轮毂高度、叶轮直径','20台','M+S条件项','数据已齐；当前原生常量编码丢失关键数值，完整M+S标N/A'),
      ('机型与坐标','20台','静态支持检查','数据已齐；机型按单列0/1检查，完整静态支持条件未通过'),
      ('GEFS发布时间','初始化后6h','协议暂定条件','已遵守；非历史发布延迟的实测结论'),
      ('SCADA时间戳','原时刻+10min','暂定为区间末端','原时间戳起止语义及实际到达延迟仍待确认'),
      ('运行范围','20台×4测试日×4历史长度','与旧U同一批样本','不是2023全年结果')]
    pd.DataFrame(inventory,columns=['项目','范围','用途','落实情况']).to_csv(OUT/'input_fulfillment.csv',index=False,encoding='utf-8-sig')
    report = {'input_groups':len(manifest['groups']),'target_inputs_exactly_match_U':True,
              'labels_origins_exactly_match_U':True,'weather_batches':40,'ensemble_members':31,
              'all_weather_hashes_verified':True,'historical_weather_causal_at_every_point':True,
              'future_weather_fixed_available_batch':True,'future_batch_age_max_hours':max_age,
              'member_interpolation_independently_checked':True,'static_rows':20,
              'static_fields_complete':True,'static_input':'Data complete; native constant encoding erases key numeric parameters, full M+S N/A. See static_information_check.json',
              'missing_past_covariate_values':missing_past,'past_fill':'none outside native model mechanism',
              'input_manifest_sha256':sha(OUT/'input_manifest.json')}
    write_json(OUT/'input_verification.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
