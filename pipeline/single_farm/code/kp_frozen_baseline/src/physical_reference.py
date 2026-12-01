"""Manufacturer power curves + frozen physics; no SCADA fitting or residual target."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.physics_deps'))
import numpy as np
import windpowerlib
from windpowerlib import wind_speed,temperature,density,power_output

DATA=ROOT/'data/physical'
ALPHA=1/7
FEATURE='physical_reference_power_kw'


def curves():
    return json.loads((DATA/'manufacturer_curves.json').read_text(encoding='utf-8'))


def reference_power(speed80,temp80_c,pressure80_pa,model,hub_height,rated_power_kw):
    """Map the SAME M ensemble-mean weather to one reference kW sequence.

    Density correction uses windpowerlib's speed-dependent exponent. The
    operating cut-in/out gates use physical hub wind, not equivalent wind.
    A rated plateau extends the numerical curve to 100m/s for density
    interpolation only; the actual 24/25m/s cut-out is applied afterwards.
    """
    c=curves()['models'][model]
    arrays=np.broadcast_arrays(np.asarray(speed80,dtype=float),np.asarray(temp80_c,dtype=float),np.asarray(pressure80_pa,dtype=float))
    shape=arrays[0].shape
    speed,t,p=[a.reshape(-1) for a in arrays]
    assert np.isfinite(np.stack([speed,t,p])).all() and (speed>=0).all()
    vhub=wind_speed.hellman(speed,80,float(hub_height),hellman_exponent=ALPHA)
    thub=temperature.linear_gradient(t+273.15,80,float(hub_height))
    rho=density.ideal_gas(p,80,float(hub_height),thub)
    assert np.all((thub>180)&(thub<350)) and np.all((rho>.5)&(rho<1.8))
    x=np.r_[np.asarray(c['wind_speed_ms'],dtype=float),100.]
    values=np.r_[np.asarray(c['power_kw'],dtype=float),c['reference_rating_kw']]*1000
    power=power_output.power_curve(vhub,x,values,density=rho,density_correction=True)/1000
    power*=float(rated_power_kw)/c['reference_rating_kw']
    power=np.where((vhub<c['cut_in_ms'])|(vhub>=c['cut_out_ms']),0.,power)
    power=np.clip(power,0,float(rated_power_kw))
    assert np.isfinite(power).all()
    return power.reshape(shape)


def from_known(known,names,static):
    names=list(names)
    return reference_power(known[:,names.index('gefs_speed80_mean')],
                           known[:,names.index('gefs_t80_mean')],
                           known[:,names.index('gefs_p80_mean')],
                           str(static['model']),float(static['hub_height_m']),float(static['rated_power_kw']))


def settings():
    return {'windpowerlib_version':windpowerlib.__version__, 'weather_height_m':80,
        'wind_height_model':'Hellman power law', 'shear_exponent':ALPHA,
        'shear_note':'Fixed assumption; not measured or fitted to target SCADA',
        'temperature_model':'linear_gradient: -0.0065 K/m',
        'density_model':'ideal_gas; Rs=287.058; pressure gradient -12.5 Pa/m',
        'density_correction':'windpowerlib.power_curve, exponent 1/3 below7.5m/s, linear to2/3 at12.5m/s',
        'weather_aggregation':'Use existing M GEFS ensemble-mean speed, temperature, pressure; curve(mean weather), not mean(member power)',
        'power_unit':'kW', 'cut_out':'Physical hub wind >= model cut-out gives zero; no hysteresis',
        'curve_extension':'Rated plateau at100m/s prevents density correction from moving the operational cut-out; physical cut-out mask applied explicitly',
        'curve_site_status':'Generic unrestricted manufacturer curves; not a certified curve for either site in2023',
        'static_usage':{'model':'Select manufacturer curve', 'hub_height_m':'Wind/temperature/pressure height conversion',
            'rated_power_kw':'Reference-power scale and cap; absolute scale may still be removed by backbone normalization',
            'rotor_diameter_m':'Not independently used; rotor design implicit in selected manufacturer curve',
            'latitude_longitude':'No new coordinate input; reuse existing M fixed weather grid'},
        'excluded_effects':['wake losses','curtailment','availability','icing','learned SCADA curve calibration'],
        'complete_M_plus_S':False,'residual_prediction':False,'final_output_adds_reference':False}
