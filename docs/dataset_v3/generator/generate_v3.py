#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_v3.py  --  SAE Synthetic Dataset V3 (independent implementation)

Synthetic multimodal ICU time-series for research on sepsis-associated encephalopathy (SAE)
prognostication.  EVERYTHING produced here is SIMULATED.  It is not patient data, the SAE labels are
not diagnoses, and no coefficient in this file is clinically validated unless the documentation says so
(see SIMULATION_MODEL.md / references.md).  Not for clinical use.

Design in one paragraph
-----------------------
Each patient is simulated on a 5-minute grid for up to 60 h after simulated sepsis onset.  Hidden
(latent) physiological states -- systemic illness burden, haemodynamic, respiratory, metabolic and renal
burdens, autonomic dysfunction, cerebral stress and EEG-slowing state -- evolve as mean-reverting
stochastic processes with patient-specific parameters, scenario-specific trajectories, patient-specific
cross-modal delays and treatment feedback (vasopressors, ventilation, sedation) that depends only on
present/past observed values.  Observed features are noisy, partly confounded read-outs of those states.
SAE onset is the first event of a discrete-time survival process whose hazard is computed from present/past
latent states only; the sampled outcome never feeds back into any physiology, so no observation is
constructed "backwards" from a predetermined outcome.

Usage
-----
python generate_v3.py --out-dir SAE_V3 --seed 20261226                    # full 7,600 + 6 live
python generate_v3.py --out-dir /tmp/t --n-train 200 --n-val 50 --n-test 50 --no-live
python generate_v3.py --self-test        # determinism / batch invariance / causality tests
python generate_v3.py --calibrate 3000   # report incidence on a separate calibration stream
"""
from __future__ import annotations
import argparse, glob, gzip, hashlib, json, os, platform, shutil, sys, time
import numpy as np
import pandas as pd

GENERATOR_VERSION = "3.0.0"
DATASET_VERSION = "V3"
STREAM_TAG = 3                       # part of every RNG entropy list -> never reuses V2 streams
DT_MIN = 5
STEP_H = DT_MIN / 60.0
T_STEPS = 720                        # 60 h of simulated follow-up (5-min steps)
H6, H12, H24 = 72, 144, 288          # horizons in steps
MIN_WINDOW_ROWS = 72                 # 6 h x 12 obs/h
LIVE_ROWS = 432                      # 36 h exported for every live-demo patient

SCEN_NAMES = ["circulatory", "respiratory", "neurological", "metabolic", "autonomic",
              "mixed_multisystem", "recovering_responsive", "stable"]
SCEN_COLS = ["S0", "dU", "rho", "t_resp_h", "vH", "vR", "vM", "vN", "vA", "epiH", "epiR", "epiM"]
SCEN = np.array([  # simulation scenario table (ASSUMPTIONS; not clinical subtypes)
    [1.10, 0.50, 0.35, 14, 1.8, 0.8, 1.0, 1.0, 1.0, 2.5, 0.6, 0.8],   # circulatory
    [1.00, 0.45, 0.35, 16, 0.8, 1.9, 1.0, 1.0, 0.9, 0.6, 2.5, 0.8],   # respiratory
    [0.90, 0.40, 0.30, 18, 0.9, 0.9, 0.9, 1.9, 1.1, 0.8, 0.8, 0.8],   # neurological
    [1.00, 0.45, 0.30, 16, 0.9, 0.9, 1.9, 1.1, 0.9, 0.8, 0.8, 2.5],   # metabolic
    [0.95, 0.40, 0.30, 16, 1.0, 0.9, 1.0, 1.1, 1.9, 1.0, 0.8, 0.8],   # autonomic
    [1.40, 0.70, 0.25, 22, 1.4, 1.4, 1.4, 1.4, 1.3, 1.6, 1.6, 1.6],   # mixed multisystem
    [1.00, 0.10, 0.75, 5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8],    # recovering / treatment-responsive
    [0.55, 0.05, 0.40, 10, 0.6, 0.6, 0.6, 0.7, 0.7, 0.3, 0.3, 0.3],   # relatively stable
])

COLS = ["patient_id", "minutes_since_sepsis",
        "age_years", "sex_male", "comorbidity_count", "mechanical_ventilation",
        "sedation_level_sim_0_3", "vasopressor_exposure",
        "eeg_delta_rel_power", "eeg_theta_rel_power", "eeg_alpha_rel_power", "eeg_beta_rel_power",
        "eeg_alpha_delta_ratio", "eeg_burst_suppression_pct", "eeg_spectral_entropy", "eeg_mean_coherence",
        "ecg_mean_rr_ms", "ecg_rmssd_ms", "ecg_sdnn_ms",
        "heart_rate_bpm", "sbp_mmhg", "dbp_mmhg", "map_mmhg", "spo2_pct", "respiratory_rate_bpm",
        "temperature_c", "lactate_mmol_l", "glucose_mg_dl", "creatinine_mg_dl",
        "target_sae_6h", "target_sae_12h", "target_sae_24h"]
FEATURES27 = COLS[2:29]
TARGETS = COLS[29:]
assert len(COLS) == 32 and len(FEATURES27) == 27

# Physiological bounds: (lo, hi, soft width).  Values are squashed smoothly inside the bounds (no spike at the
# edge); how often the RAW simulated value would have crossed a bound is recorded in the config (clip_stats).
BOUNDS = {
    "heart_rate_bpm": (35, 170, 2.0), "sbp_mmhg": (50, 190, 2.5), "dbp_mmhg": (20, 125, 1.5),
    "map_mmhg": (35, 145, 2.0), "spo2_pct": (80, 100, 0.6), "respiratory_rate_bpm": (5, 45, 0.8),
    "temperature_c": (34.5, 41.0, 0.12), "lactate_mmol_l": (0.4, 18.0, 0.1),
    "glucose_mg_dl": (40, 400, 3.0), "creatinine_mg_dl": (0.2, 10.0, 0.05),
    "ecg_rmssd_ms": (2, 180, 0.6), "ecg_sdnn_ms": (3, 220, 0.8),
    "eeg_spectral_entropy": (0.0, 1.0, 0.012), "eeg_mean_coherence": (0.0, 1.0, 0.02),
    "eeg_burst_suppression_pct": (0.0, 100.0, 0.3),
}

# ----------------------------------------------------------------------------------------------------------
# Model parameters.  Every number the simulator uses lives here (dumped to simulation_config.json).
# basis = A (simulation assumption) / L (direction supported by literature, magnitude assumed) -- see docs.
# ----------------------------------------------------------------------------------------------------------
P = dict(
    scen_probs=[0.17, 0.14, 0.09, 0.12, 0.08, 0.17, 0.13, 0.10],
    mon_lo_h=24.0, mon_hi_h=36.0,                   # planned exported monitoring duration (uniform)
    p_censor=0.04, censor_lo_h=18.0, censor_hi_h=59.0,   # non-informative administrative censoring
    delay_scale=1.0,                                # global multiplier on all cross-modal delays
    hazard_scale=4.0,                               # multiplier on exposure-driven pathways (calibrated to marginal incidence)
    # --- hazard (events per hour) -------------------------------------------------------------------------
    hz_c_bg=0.0004, hz_c_neu=0.030, hz_p_neu=2.2, hz_c_hem=0.0100, hz_c_res=0.0080, hz_c_met=0.0070,
    hz_c_aut=0.0008, hz_c_sys=0.0005, hz_c_sed=0.0010, hz_c_i1=0.040, hz_c_i2=0.015, hz_c_i3=0.008,
    hz_rec=12.0, hz_age_per_decade=0.22, hz_cm=0.08, hz_male=0.0, hz_frailty_sd=0.55,
    # --- latent dynamics ---------------------------------------------------------------------------------
    tau_H=2.0, tau_R=3.0, tau_M=6.0, tau_A=3.0, tau_L=2.5, tau_G=3.0, tau_K=14.0, tau_C=6.0, tau_N=2.0,
    w_pd=0.95, w_hx=0.85, w_met=0.75, w_si=0.38, gam_N=3.0,
    mu_H=20.0, vent_gain=0.45,
    kappa0=0.9, kappa_lam=0.9,
)
ZCH = ['S', 'H', 'R', 'M', 'A', 'C', 'N', 'HR', 'MAP', 'PP', 'SPO2', 'RR', 'T', 'Ed', 'Et', 'Ea', 'Eb', 'Ent',
       'Coh', 'Bs', 'RM', 'SL', 'U', 'G', 'L', 'wHR', 'wMAP', 'wPP', 'wSPO2', 'wRR', 'wT', 'wEd', 'wEt', 'wEa',
       'wEb', 'wEnt', 'wCoh', 'wBs', 'wRM', 'wSL', 'jLac', 'jGlu', 'jCr', 'mLac', 'mGlu', 'mCr', 'aH', 'aR', 'aM',
       'sed', 'art', 'af', 'hypoG']
ZI = {n: i for i, n in enumerate(ZCH)}
KZ = len(ZCH)
UCH = ['event', 'hypo', 'hypox', 'metab', 'eeg_art', 'vit_art', 'sed_eval', 'sed_dir', 'wean', 'af_on', 'af_off',
       'antipyr', 'hypoG', 'art_dur']
UI = {n: i for i, n in enumerate(UCH)}
KU = len(UCH)
ZN = ['cm', 'cv', 'resp', 'metab', 'neuro', 'auto', 'renal', 'ckd', 'map', 'hr', 'temp', 'tslope', 'gHR', 'gT', 'pp',
      'spo2off', 'la', 'S0', 'dU', 'rho', 'tr', 'tauU', 'tauD', 'vH', 'vR', 'vM', 'vN', 'vA', 'd_pd', 'd_hx', 'd_met',
      'd_S', 'd_n', 'd_na', 'tauC', 'thetaN', 'vp_target', 'vp_gain', 'vp_lag', 'vp_max', 'sens', 'sed_pref', 'eeg_d',
      'eeg_t', 'eeg_a', 'eeg_b', 'eeg_ent', 'eeg_coh', 'eeg_bs', 'rm_ref', 'sl_ref', 'frailty', 'noise', 'lac_clear',
      'L0', 'G0', 'gstress', 'm_lac', 'm_glu', 'm_cr', 'thrS', 'thrR', 'ndec', 'tmin', 'setrate', 'art_rate',
      'lac_tat', 'cr_tat', 'circ']
UN = ['scen', 'sex', 'cm', 'dm', 'ckd', 'htn', 'bb', 'af', 'af0', 'vp_resp', 'vp0', 'vent0', 'cens', 'cens_t', 'mon',
      'hypoT', 'sed0']


# ----------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def softplus(x):
    return np.logaddexp(0.0, x)


def smooth_bounds(x, lo, hi, w):
    """Smoothly confine x to (lo, hi): ~identity in the interior, asymptotic (no point mass) at the edges."""
    y = lo + w * softplus((x - lo) / w)
    return hi - w * softplus((hi - y) / w)


def poisson_inv(lam, u, kmax):
    p = np.exp(-lam)
    cdf = p.copy()
    out = np.zeros_like(lam)
    for j in range(kmax):
        out += (u > cdf)
        p = p * lam / (j + 1)
        cdf = cdf + p
    return out


def ou(x, phi, sd_stat, z, first):
    """Exact-discretisation Ornstein-Uhlenbeck step with stationary sd `sd_stat`."""
    if first:
        return sd_stat * z
    return phi * x + sd_stat * np.sqrt(1.0 - phi * phi) * z


def phi_of(tau_h):
    return np.exp(-STEP_H / tau_h)


def patient_rng(master_seed, pnum):
    ss = np.random.SeedSequence([int(master_seed), STREAM_TAG, int(pnum)])
    return np.random.Generator(np.random.PCG64(ss))


def draw_patient(master_seed, pnum, T=T_STEPS):
    """All randomness of one patient comes from its own stream => batch-size independent & reproducible."""
    rng = patient_rng(master_seed, pnum)
    zs = rng.standard_normal(len(ZN))
    us = rng.random(len(UN))
    ab = rng.beta(3.3, 2.2)
    Z = rng.standard_normal((T + 1, KZ)).astype(np.float32)
    U = rng.random((T + 1, KU)).astype(np.float32)
    return zs, us, ab, Z, U


def draw_batch(master_seed, pnums, T=T_STEPS):
    zs, us, ab, Z, U = [], [], [], [], []
    for p in pnums:
        a, b, c, d, e = draw_patient(master_seed, p, T)
        zs.append(a); us.append(b); ab.append(c); Z.append(d); U.append(e)
    Z = np.ascontiguousarray(np.stack(Z).transpose(1, 2, 0))   # (T+1, KZ, B)
    U = np.ascontiguousarray(np.stack(U).transpose(1, 2, 0))   # (T+1, KU, B)
    return np.stack(zs), np.stack(us), np.array(ab), Z, U


# ----------------------------------------------------------------------------------------------------------
# static (per-patient) parameters
# ----------------------------------------------------------------------------------------------------------
def derive_static(zs, us, ab, forced_scen=None):
    z = {n: zs[:, i].astype(np.float64) for i, n in enumerate(ZN)}
    u = {n: us[:, i].astype(np.float64) for i, n in enumerate(UN)}
    s = {}
    age = 18.0 + 77.0 * ab                                           # 18-95, no clipping needed
    sex = (u['sex'] < 0.57).astype(float)
    cm = poisson_inv(np.exp(0.35 + 0.018 * (age - 50) + 0.30 * z['cm']), u['cm'], 8)
    cum = np.cumsum(P['scen_probs']); cum = cum / cum[-1]
    scen = np.minimum(np.searchsorted(cum, u['scen']), 7)
    if forced_scen is not None:
        scen = np.asarray(forced_scen, dtype=int)
    row = SCEN[scen]
    s.update(age=age, sex=sex, cm=cm, scen=scen)
    # reserves / susceptibilities (age & comorbidity shift them, plus independent random effects)
    s['CR'] = sigmoid(0.8 - 0.020 * (age - 60) - 0.20 * (cm - 2) + 0.7 * z['cv'])
    s['RRs'] = sigmoid(0.9 - 0.014 * (age - 60) - 0.22 * (cm - 2) + 0.7 * z['resp'])
    s['MV'] = np.exp(0.012 * (age - 60) + 0.10 * (cm - 2) + 0.35 * z['metab'])
    s['NS'] = np.exp(0.018 * (age - 65) + 0.07 * (cm - 2) + 0.35 * z['neuro'])
    s['AR'] = sigmoid(0.5 - 0.030 * (age - 60) - 0.10 * (cm - 2) + 0.6 * z['auto'])
    ckd = (u['ckd'] < sigmoid(-2.6 + 0.03 * (age - 60) + 0.30 * (cm - 2))).astype(float)
    htn = (u['htn'] < sigmoid(-0.5 + 0.03 * (age - 60))).astype(float)
    dm = (u['dm'] < sigmoid(-1.3 + 0.015 * (age - 60) + 0.25 * (cm - 2))).astype(float)
    s['bb'] = (u['bb'] < 0.12 + 0.05 * htn).astype(float)
    s['af_susc'] = (u['af'] < sigmoid(-2.7 + 0.04 * (age - 60))).astype(float)
    s['af0'] = s['af_susc'] * (u['af0'] < 0.25)
    s['ckd'], s['htn'], s['dm'] = ckd, htn, dm
    s['cr_base'] = (0.80 + 0.22 * sex) * np.exp(0.28 * z['renal']) * (1 + ckd * (0.9 + 0.6 * np.abs(z['ckd'])))
    # scenario-dependent course
    s['S0'] = row[:, 0] * np.exp(0.30 * z['S0']) * (1 + 0.008 * (age - 65) + 0.04 * (cm - 2))
    s['dU'] = row[:, 1] * np.exp(0.45 * z['dU'])
    s['rho'] = np.clip(row[:, 2] + 0.12 * z['rho'], 0.0, 0.92)
    s['t_r'] = row[:, 3] * np.exp(0.45 * z['tr'])
    s['tauU'] = 5.0 * np.exp(0.4 * z['tauU'])
    s['tauD'] = 10.0 * np.exp(0.4 * z['tauD'])
    for j, n in zip(range(4, 9), ['vH', 'vR', 'vM', 'vN', 'vA']):
        s[n] = row[:, j] * np.exp(0.28 * z[n])
    s['epiH'], s['epiR'], s['epiM'] = row[:, 9], row[:, 10], row[:, 11]
    # patient-specific cross-modal delays (steps); medians in minutes are EXPERIMENTAL simulation parameters
    def dly(med, sig, n):
        return np.clip(np.round(med * np.exp(sig * z[n]) * P['delay_scale'] / DT_MIN), 1, 144).astype(int)
    s['d_pd'], s['d_hx'], s['d_met'] = dly(75, .6, 'd_pd'), dly(110, .6, 'd_hx'), dly(240, .6, 'd_met')
    s['d_S'], s['d_n'], s['d_na'] = dly(180, .6, 'd_S'), dly(60, .6, 'd_n'), dly(90, .6, 'd_na')
    s['tauC'] = 6.0 * np.exp(0.35 * z['tauC']) * P['tau_C'] / 6.0
    s['thetaN'] = 1.05 + 0.22 * z['thetaN']
    # baselines
    s['MAPref'] = 86.0 + 6.5 * z['map'] + 4.0 * htn
    s['PPb'] = np.maximum(44.0 + 0.35 * (age - 60) + 6.0 * z['pp'], 25.0)
    s['HRb'] = 78.0 + 7.0 * z['hr'] - 0.12 * (age - 60)
    s['gHR'], s['gT'] = np.exp(0.4 * z['gHR']), np.exp(0.3 * z['gT'])
    s['Tbase'] = 36.9 + 0.25 * z['temp']
    hypoT = (u['hypoT'] < 0.10)
    s['betaT'] = np.where(hypoT, -0.5 + 0.15 * z['tslope'], 0.55 + 0.25 * z['tslope'])
    s['circ_ph'] = 12.0 + 4.0 * z['circ']
    s['spo2off'] = 0.6 * z['spo2off']
    s['LLA'] = 60.0 + 6.0 * htn + 0.12 * (age - 65) + 3.0 * z['la']
    # treatment policies (decide from observed values only)
    s['vp_target'] = np.clip(65.0 + 2.5 * z['vp_target'], 58, 72)
    s['g_vp'] = 0.65 * np.exp(0.35 * z['vp_gain']) * np.where(u['vp_resp'] < 0.12, 0.25, 1.0)
    s['vp_lag'] = np.clip(np.round(3 + 1.5 * z['vp_lag']), 1, 8).astype(int)
    s['dose_max'] = np.clip(0.30 * np.exp(0.30 * z['vp_max']), 0.15, 0.60)
    s['thrS'], s['thrR'] = 88.5 + 1.5 * z['thrS'], 33.0 + 3.0 * z['thrR']
    s['ndec'] = np.clip(np.round(6 + 3 * z['ndec']), 2, 18).astype(int)
    s['tmin'] = np.clip(np.round((30 + 10 * z['tmin']) * 12), 120, 600).astype(int)
    s['setrate'] = np.clip(16 + 2 * z['setrate'], 12, 22)
    s['sed_pref'] = sigmoid(1.2 * z['sed_pref'])
    s['sens'] = np.exp(0.30 * z['sens'])
    # observation-model patient effects
    s['off_d'], s['off_t'], s['off_a'], s['off_b'] = (0.30 * z['eeg_d'], 0.30 * z['eeg_t'], 0.30 * z['eeg_a'], 0.30 * z['eeg_b'])
    s['off_ent'], s['off_coh'], s['off_bs'] = 0.25 * z['eeg_ent'], 0.04 * z['eeg_coh'], 0.8 * z['eeg_bs']
    s['rm_ref'] = np.exp(np.log(48.0) - 0.020 * (age - 50) + 0.35 * z['rm_ref'])
    s['sl_ref'] = 30.0 * np.exp(0.35 * z['sl_ref'])
    s['nz'] = np.exp(0.25 * z['noise'])
    s['art_rate'] = np.exp(0.5 * z['art_rate'])
    s['frailty'] = P['hz_frailty_sd'] * z['frailty']
    # metabolic / lab behaviour
    s['lac_clear'] = np.exp(0.30 * z['lac_clear'])
    s['L0'] = 1.05 * np.exp(0.25 * z['L0'])
    s['G0'] = 108.0 + 40.0 * dm + 10.0 * z['G0']
    s['gstress'] = np.exp(0.35 * z['gstress'])
    s['m_lac'], s['m_glu'], s['m_cr'] = np.exp(0.30 * z['m_lac']), np.exp(0.30 * z['m_glu']), np.exp(0.25 * z['m_cr'])
    s['lac_tat'] = np.clip(np.round(3 + 1.0 * z['lac_tat']), 1, 8).astype(int)
    s['cr_tat'] = np.clip(np.round(14 + 4 * z['cr_tat']), 6, 30).astype(int)
    # design: planned monitoring length and (non-informative) censoring
    s['mon_steps'] = np.round(12 * (P['mon_lo_h'] + (P['mon_hi_h'] - P['mon_lo_h']) * u['mon'])).astype(int)
    cens = u['cens'] < P['p_censor']
    s['cens'] = cens.astype(int)
    s['F'] = np.where(cens, np.round(12 * (P['censor_lo_h'] + (P['censor_hi_h'] - P['censor_lo_h']) * u['cens_t'])),
                      T_STEPS).astype(int)
    s['u_vp0'], s['u_vent0'], s['u_sed0'] = u['vp0'], u['vent0'], u['sed0']
    return s


# ----------------------------------------------------------------------------------------------------------
# simulation of a batch of patients (vectorised over patients, sequential over 5-minute steps)
# ----------------------------------------------------------------------------------------------------------
OUT_NAMES = ['HR', 'SBP', 'DBP', 'SPO2', 'RRr', 'TEMP', 'delta', 'theta', 'alpha', 'beta', 'bsr', 'ent', 'coh', 'rmssd',
             'sdnn', 'lac', 'glu', 'cr', 'vent', 'sed', 'vp', 'MAPo',
             'S', 'H', 'R', 'M', 'A', 'C', 'N', 'pd', 'hx', 'met', 'Ce', 'lam', 'p_ev']
LAB_MAX = {'lac': 40, 'glu': 64, 'cr': 16}


def simulate(zs, us, ab, Z, U, forced_scen=None):
    s = derive_static(zs, us, ab, forced_scen)
    B = zs.shape[0]
    T = Z.shape[0] - 1
    ar = np.arange(B)
    zi, ui = ZI, UI
    age, sex, cm, nz = s['age'], s['sex'], s['cm'], s['nz']
    out = {n: np.zeros((T + 1, B)) for n in OUT_NAMES}
    # constants / filters
    phiS, phiH, phiR, phiM, phiA = phi_of(8.0), phi_of(P['tau_H']), phi_of(P['tau_R']), phi_of(P['tau_M']), phi_of(P['tau_A'])
    phiHn, phiRn, phiMn, phiAn = phi_of(3.0), phi_of(3.0), phi_of(6.0), phi_of(4.0)
    phiL = phi_of(P['tau_L'] * s['lac_clear']); phiG = phi_of(P['tau_G']); phiGn = phi_of(2.0); phiK = phi_of(P['tau_K'])
    phiC = phi_of(s['tauC']); phiN = phi_of(P['tau_N']); phiU = phi_of(1.5); phiT = phi_of(1.5); phiMAP = phi_of(0.5)
    decEH, decER, decEM, decEG, decET = phi_of(2.0), phi_of(1.2), phi_of(4.0), phi_of(1.5), phi_of(3.0)
    a_pd, a_hx, a_met, a_rec = 1 - phi_of(3.0), 1 - phi_of(4.0), 1 - phi_of(6.0), 1 - phi_of(4.0)
    a_ce = 1 - np.exp(-DT_MIN / 30.0)
    cH, cR, cM, cA = 0.70, 0.70, 0.55, 0.55
    muH = P['mu_H']
    rateH0, rateR0, rateM0 = 0.03, 0.03, 0.02
    # initial treatment state from expected initial burden (policy sees only the patient's presentation)
    S_i = s['S0']
    H_i = cH * s['vH'] * S_i ** 1.15 * (1.35 - s['CR'])
    R_i = cR * s['vR'] * S_i ** 1.1 * (1.35 - s['RRs'])
    need = np.maximum(s['vp_target'] + 6.0 - (s['MAPref'] - muH * H_i), 0.0)
    xx = np.clip(need / (90.0 * np.maximum(s['g_vp'], 1e-3)), 0, 0.9)
    dose = np.minimum(0.12 * xx / (1 - xx), s['dose_max']) * (s['u_vp0'] < 0.9)
    dose_lag = dose.copy()
    vent = (s['u_vent0'] < sigmoid(-2.2 + 1.5 * R_i + 0.5 * H_i + 0.3 * (S_i - 1))).astype(float)
    vent_eff = vent.copy()
    vent_steps = np.where(vent > 0.5, (s['u_sed0'] * 0.5 * s['tmin']).astype(int), 0)
    level = np.where(vent > 0.5, np.clip(np.round(1 + 1.3 * s['sed_pref'] + 0.4 * (s['u_sed0'] - 0.5)), 1, 3),
                     (s['u_sed0'] < 0.10).astype(float))
    Ce = level.copy()
    vcnt = np.zeros(B, int)
    af = s['af0'].copy()
    # state holders
    hist = {n: np.zeros((T + 1, B)) for n in ('pd', 'hx', 'met', 'S', 'C', 'N', 'err')}
    xS = xH = xR = xM = xA = xN = xMAP = xPP = xSP = xRRn = xT = xG = xU = xHR = 0.0
    xEd = xEt = xEa = xEb = xEnt = xCoh = xBs = xRM = xSL = 0.0
    E_H = E_R = E_M = E_G = E_T = 0.0
    AKI = 0.6 * np.maximum(s['S0'] - 0.9, 0) * 1.0 + 0.2 * s['ckd']
    art_left = np.zeros(B)
    T_prev = s['Tbase'].copy()
    MAP_sm = SpO2_sm = RR_sm = None
    S_prev = None
    pd_ema = hx_ema = met_ema = 0.0       # exposure integrals start at zero at sepsis onset
    rec = np.zeros(B)
    onset = np.zeros(B, int)
    # lab machinery
    lab = {}
    for L in ('lac', 'glu', 'cr'):
        lab[L] = dict(next_k=np.zeros(B, int), pend_k=-np.ones(B, int), pend_v=np.zeros(B), cur=np.zeros(B),
                      n=np.zeros(B, int), sk=-np.ones((B, LAB_MAX[L]), int), ak=-np.ones((B, LAB_MAX[L]), int),
                      val=np.zeros((B, LAB_MAX[L])))
    lab['glu']['cur'] = s['G0'].copy()          # only used for the insulin-protocol switch before the first sample
    clip_stats = {k: np.zeros(3) for k in BOUNDS}
    for k in range(T + 1):
        first = (k == 0)
        th = k * STEP_H
        zk, uk = Z[k], U[k]
        out['vent'][k], out['sed'][k], out['vp'][k] = vent, level, (dose > 0.02).astype(float)
        out['Ce'][k] = Ce
        # ---- systemic illness burden S (scenario course x multiplicative stochastic term) -------------------
        xS = ou(xS, phiS, 0.12, zk[zi['S']], first)
        S = (s['S0'] + s['dU'] * (1 - np.exp(-th / s['tauU']))) * \
            (1 - s['rho'] * (1 - np.exp(-np.maximum(th - s['t_r'], 0) / s['tauD']))) * np.exp(xS)
        # ---- haemodynamic burden H, MAP ---------------------------------------------------------------------
        Htgt = cH * s['vH'] * S ** 1.15 * (1.35 - s['CR'])
        Hc = Htgt if first else Htgt + phiH * (Hc - Htgt)
        xH = ou(xH, phiHn, 0.22, zk[zi['H']], first)
        trig = uk[ui['hypo']] < 1 - np.exp(-rateH0 * s['epiH'] * (0.25 + s['vH'] * S) * STEP_H)
        E_H = E_H * decEH + trig * 0.45 * np.exp(0.35 * zk[zi['aH']])
        H = 4.0 * np.tanh((Hc * np.exp(xH) + E_H) / 4.0)          # burdens saturate (no unbounded extremes)
        xMAP = ou(xMAP, phiMAP, 3.5 * nz, zk[zi['MAP']], first)
        vp_eff = s['g_vp'] * 90.0 * dose_lag / (0.12 + dose_lag)
        MAP_true = s['MAPref'] - muH * H + vp_eff + xMAP
        # ---- respiratory burden R, oxygenation --------------------------------------------------------------
        Rtgt = cR * s['vR'] * S ** 1.1 * (1.35 - s['RRs'])
        Rc = Rtgt if first else Rtgt + phiR * (Rc - Rtgt)
        xR = ou(xR, phiRn, 0.22, zk[zi['R']], first)
        trig = uk[ui['hypox']] < 1 - np.exp(-rateR0 * s['epiR'] * (0.2 + s['vR'] * S) * STEP_H)
        E_R = E_R * decER + trig * 0.5 * np.exp(0.35 * zk[zi['aR']])
        R = 4.0 * np.tanh((Rc * np.exp(xR) + E_R) / 4.0)
        Reff = R * (1 - P['vent_gain'] * vent_eff)
        SpO2_true = 98.8 - 17.0 * np.tanh(Reff / 2.0) + s['spo2off']
        # ---- metabolic burden M, lactate, glucose, renal injury / creatinine --------------------------------
        Mtgt = cM * s['vM'] * s['MV'] * S
        Mc = Mtgt if first else Mtgt + phiM * (Mc - Mtgt)
        xM = ou(xM, phiMn, 0.28, zk[zi['M']], first)
        trig = uk[ui['metab']] < 1 - np.exp(-rateM0 * s['epiM'] * (0.25 + s['vM'] * S) * STEP_H)
        E_M = E_M * decEM + trig * 0.6 * np.exp(0.35 * zk[zi['aM']])
        M = 3.5 * np.tanh((Mc * np.exp(xM) + E_M) / 3.5)
        Ltgt = s['L0'] * np.exp(0.34 * M + 0.30 * H + 0.10 * (S - 1.0) + 0.9 * dose_lag)
        Lc = Ltgt if first else Ltgt + phiL * (Lc - Ltgt)
        Lact = Lc * np.exp(0.05 * zk[zi['L']])
        ins_on = (lab['glu']['cur'] >= 175).astype(float)
        Gtgt = (s['G0'] + 24.0 * s['gstress'] * (S - 0.8) + 18.0 * M) * (1 - 0.20 * ins_on)
        lnGt = np.log(np.maximum(Gtgt, 40.0))
        lnGc = lnGt if first else lnGt + phiG * (lnGc - lnGt)
        xG = ou(xG, phiGn, 0.10, zk[zi['G']], first)
        trig = (uk[ui['hypoG']] < 0.0010 * ins_on * (1 + s['epiM']))
        E_G = E_G * decEG + trig * (0.40 + 0.15 * np.abs(zk[zi['hypoG']]))
        Glu = np.exp(lnGc + xG - E_G)
        if not first:
            AKI = AKI + STEP_H * (0.02 * np.maximum(S - 0.7, 0) + 0.07 * pd_ema - AKI / 60.0)
        Crt = s['cr_base'] * (1 + 1.0 * AKI)
        Cr = Crt if first else Crt + phiK * (Cr - Crt)
        # ---- temperature ------------------------------------------------------------------------------------
        xT = ou(xT, phiT, 0.12 * nz, zk[zi['T']], first)
        trig = (T_prev > 38.6) & (uk[ui['antipyr']] < 0.12)
        E_T = E_T * decET + trig * 0.8
        T_true = s['Tbase'] + s['betaT'] * (S - 0.8) + 0.25 * np.sin(2 * np.pi * (th - s['circ_ph']) / 24.0) + xT - E_T
        T_prev = T_true
        # ---- cerebral stress C and EEG-slowing state N (delayed, integrating, patient-specific) --------------
        LLA_eff = s['LLA'] + 5.0 * np.maximum(S - 0.8, 0)
        pd_k = softplus((LLA_eff - MAP_true) / 4.0) * 4.0 / 20.0
        hx_k = softplus((92.0 - SpO2_true) / 1.5) * 1.5 / 8.0
        met_k = (0.45 * np.log1p(np.maximum(Lact - 2, 0) / 2) + 0.50 * softplus((70 - Glu) / 8) * 8 / 30
                 + 0.22 * softplus((Glu - 250) / 25) * 25 / 150 + 0.35 * np.log1p(np.maximum(Cr - 2.0, 0) / 1.5))
        hist['pd'][k], hist['hx'][k], hist['met'][k], hist['S'][k] = pd_k, hx_k, met_k, S
        Id = s['NS'] * s['vN'] * (P['w_pd'] * hist['pd'][np.maximum(k - s['d_pd'], 0), ar]
                                  + P['w_hx'] * hist['hx'][np.maximum(k - s['d_hx'], 0), ar]
                                  + P['w_met'] * hist['met'][np.maximum(k - s['d_met'], 0), ar]
                                  + P['w_si'] * hist['S'][np.maximum(k - s['d_S'], 0), ar])
        C = 0.15 * Id if first else C + (1 - phiC) * (Id - C) + 0.10 * np.sqrt(1 - phiC ** 2) * zk[zi['C']]
        hist['C'][k] = C
        xN = ou(xN, phiN, 0.35, zk[zi['N']], first)
        N = sigmoid(P['gam_N'] * (hist['C'][np.maximum(k - s['d_n'], 0), ar] - s['thetaN']) + xN)
        hist['N'][k] = N
        # ---- autonomic dysfunction A (brain -> heart link with its own delay) and shared central drive ----------
        N_l = hist['N'][np.maximum(k - s['d_na'], 0), ar]
        Atgt = np.maximum(cA * s['vA'] * S * (1.25 - s['AR']) + 0.30 * H + 0.35 * N_l + 0.15 * (age - 60) / 20.0, 0.02)
        Ac = Atgt if first else Atgt + phiA * (Ac - Atgt)
        xA = ou(xA, phiAn, 0.22, zk[zi['A']], first)
        A = 4.0 * np.tanh(Ac * np.exp(xA) / 4.0)
        xU = ou(xU, phiU, 1.0, zk[zi['U']], first)
        kappa = P['kappa0'] * np.exp(-P['kappa_lam'] * (0.5 * S + 0.5 * A))   # brain-heart coupling weakens with severity
        if not first:
            af = np.where(af > 0.5, (uk[ui['af_off']] > 0.0125).astype(float),
                          (uk[ui['af_on']] < 0.0033 * s['af_susc']).astype(float))
        D = 4.5 * np.tanh(s['sens'] * Ce / 4.5)               # effective sedative load, smoothly saturating
        # ---- heart rate and blood pressure ------------------------------------------------------------------
        blunt = np.exp(-0.45 * A) * (1 - 0.5 * s['bb'])
        HR_true = (s['HRb'] + 26.0 * s['gHR'] * blunt * H + 7.2 * s['gT'] * (T_true - 37.0) + 6.0 * S * blunt
                   + 4.0 * Reff + 70.0 * dose_lag - 2.0 * D + af * (22.0 + 6.0 * zk[zi['af']]) - 2.0 * kappa * xU)
        xHR = ou(xHR, 0.88, 3.6 * nz, zk[zi['HR']], first)
        HR_raw = HR_true + xHR + 0.8 * nz * zk[zi['wHR']]
        xPP = ou(xPP, 0.85, 3.0 * nz, zk[zi['PP']], first)
        PP = 14.0 + softplus(s['PPb'] * np.exp(-0.30 * H) + xPP + 1.5 * nz * zk[zi['wPP']] - 14.0)
        art_m = uk[ui['vit_art']] < 0.003
        art_s = uk[ui['vit_art']] > 0.996
        mag = 8.0 + 8.0 * np.abs(zk[zi['art']])
        MAP_unb = MAP_true + 1.2 * nz * zk[zi['wMAP']] - art_m * mag
        MAP_raw = smooth_bounds(MAP_unb, 35.0, 145.0, 2.0)          # bound MAP first, then derive SBP/DBP from MAP and PP
        if k >= 1:
            clip_stats['map_mmhg'] += (MAP_unb.size, int((MAP_unb < 35.0).sum()), int((MAP_unb > 145.0).sum()))
        SBP_raw, DBP_raw = MAP_raw + 2.0 * PP / 3.0, MAP_raw - PP / 3.0
        xSP = ou(xSP, 0.9, 0.8 * nz, zk[zi['SPO2']], first)
        SpO2_raw = SpO2_true + xSP + 0.5 * nz * zk[zi['wSPO2']] - art_s * (3.0 + 4.0 * np.abs(zk[zi['art']]))
        RRsp = (14.5 + 5.5 * Reff + 0.8 * np.maximum(Lact - 2, 0) + 1.2 * np.maximum(T_true - 37, 0)
                + 1.8 * (S - 0.8) - 1.5 * D)
        kv = vent_eff * (0.45 + 0.10 * Ce)
        xRRn = ou(xRRn, 0.88, 1.6 * nz, zk[zi['RR']], first)
        RR_raw = (1 - kv) * RRsp + kv * s['setrate'] + xRRn + 0.6 * nz * zk[zi['wRR']]
        T_raw = T_true + 0.05 * nz * zk[zi['wT']]
        # ---- EEG summaries --------------------------------------------------------------------------------------
        new_art = (uk[ui['eeg_art']] < 0.006 * s['art_rate']) & (art_left <= 0)
        art_left = np.where(new_art, 1 + np.floor(uk[ui['art_dur']] * 3), np.maximum(art_left - 1, 0))
        art_act = (art_left > 0).astype(float)
        xEd = ou(xEd, 0.90, 0.22 * nz, zk[zi['Ed']], first); xEt = ou(xEt, 0.90, 0.22 * nz, zk[zi['Et']], first)
        xEa = ou(xEa, 0.90, 0.22 * nz, zk[zi['Ea']], first); xEb = ou(xEb, 0.90, 0.22 * nz, zk[zi['Eb']], first)
        l_d = -1.56 + s['off_d'] + 0.012 * (age - 60) + 2.1 * N + 0.38 * D + xEd + 0.10 * nz * zk[zi['wEd']] \
            + 0.6 * art_act - 0.25 * kappa * xU
        l_t = -1.61 + s['off_t'] + 0.004 * (age - 60) + 1.2 * N + 0.28 * D + xEt + 0.10 * nz * zk[zi['wEt']]
        l_a = -0.94 + s['off_a'] - 0.014 * (age - 60) - 0.95 * N - 0.12 * D + xEa + 0.10 * nz * zk[zi['wEa']]
        l_b = -1.61 + s['off_b'] - 0.90 * N - 0.08 * D + xEb + 0.10 * nz * zk[zi['wEb']] + 1.4 * art_act
        lg = np.clip(np.stack([l_d, l_t, l_a, l_b]), -7, 7)
        eg = np.exp(lg - lg.max(0))
        pb = eg / eg.sum(0)
        Hb = -(pb * np.log(pb)).sum(0) / np.log(4.0)
        xBs = ou(xBs, 0.90, 0.4 * nz, zk[zi['Bs']], first)
        bsr = 100.0 * sigmoid(-6.8 + 0.65 * D ** 1.6 + 2.0 * np.maximum(N - 0.70, 0) + s['off_bs'] + xBs
                              + 0.3 * nz * zk[zi['wBs']])
        xEnt = ou(xEnt, 0.90, 0.18 * nz, zk[zi['Ent']], first)
        z_e = (2.7 - 2.2 * N - 0.5 * D - 0.012 * (age - 60) + s['off_ent'] + 0.35 * kappa * xU + 2.0 * (Hb - 0.93)
               - 0.012 * bsr + xEnt + 0.08 * nz * zk[zi['wEnt']] + 0.15 * art_act)
        ent = 0.12 + 0.865 * sigmoid(z_e)                      # bounded in (0.12, 0.985) without clipping
        xCoh = ou(xCoh, 0.90, 0.03 * nz, zk[zi['Coh']], first)
        coh = (0.52 - 0.17 * N + 0.035 * D + s['off_coh'] + 0.03 * kappa * xU + xCoh
               + 0.012 * nz * zk[zi['wCoh']] - 0.08 * art_act)
        # ---- ECG-derived HRV summaries (log-normal state-space model, not a fixed RMSSD/SDNN relation) ---------
        xRM = ou(xRM, 0.85, 0.18 * nz, zk[zi['RM']], first)
        lnRM = (np.log(s['rm_ref']) - 0.80 * A - 0.28 * D - 0.35 * np.minimum(dose_lag / 0.15, 2.0)
                - 0.6 * np.log(np.maximum(HR_raw, 35) / 70.0) + 0.32 * kappa * xU + xRM
                + 0.10 * nz * zk[zi['wRM']] + 0.9 * af)
        xSL = ou(xSL, 0.93, 0.35 * nz, zk[zi['SL']], first)
        lnSL = (np.log(s['sl_ref']) - 0.70 * A - 0.22 * D - 0.012 * (age - 50) + 0.25 * H + 0.28 * kappa * xU + xSL
                + 0.12 * nz * zk[zi['wSL']] + 0.5 * af)
        RM_raw = np.sqrt(np.exp(2 * lnRM) + 2.5 ** 2)          # 2.5 ms timing-jitter noise floor
        SD_raw = np.sqrt(RM_raw ** 2 / 2.0 + np.exp(2 * lnSL) + 2.0 ** 2)
        # ---- smooth physiological bounds + bookkeeping of how often raw values would have crossed them ----------
        raw = {'heart_rate_bpm': HR_raw, 'sbp_mmhg': SBP_raw, 'dbp_mmhg': DBP_raw, 'spo2_pct': SpO2_raw,
               'respiratory_rate_bpm': RR_raw, 'temperature_c': T_raw, 'ecg_rmssd_ms': RM_raw, 'ecg_sdnn_ms': SD_raw,
               'eeg_spectral_entropy': ent, 'eeg_mean_coherence': coh, 'eeg_burst_suppression_pct': bsr}
        sm = {}
        for n, v in raw.items():
            lo, hi, w = BOUNDS[n]
            if k >= 1:
                clip_stats[n] += (v.size, int((v < lo).sum()), int((v > hi).sum()))
            sm[n] = smooth_bounds(v, lo, hi, w)
        out['HR'][k], out['SBP'][k], out['DBP'][k] = sm['heart_rate_bpm'], sm['sbp_mmhg'], sm['dbp_mmhg']
        out['SPO2'][k], out['RRr'][k], out['TEMP'][k] = sm['spo2_pct'], sm['respiratory_rate_bpm'], sm['temperature_c']
        out['rmssd'][k], out['sdnn'][k] = sm['ecg_rmssd_ms'], sm['ecg_sdnn_ms']
        out['ent'][k], out['coh'][k], out['bsr'][k] = sm['eeg_spectral_entropy'], sm['eeg_mean_coherence'], \
            sm['eeg_burst_suppression_pct']
        out['delta'][k], out['theta'][k], out['alpha'][k], out['beta'][k] = pb[0], pb[1], pb[2], pb[3]
        out['MAPo'][k] = MAP_true
        # ---- intermittent laboratory sampling (decisions use only the value just measured) --------------------
        for L, truev, mz, jz, key, noise, dec in (
                ('lac', Lact, 'mLac', 'jLac', 'lactate_mmol_l', 0.05, 1), ('glu', Glu, 'mGlu', 'jGlu', 'glucose_mg_dl', 0.035, 0),
                ('cr', Cr, 'mCr', 'jCr', 'creatinine_mg_dl', 0.03, 2)):
            d = lab[L]
            due = (k >= d['next_k']) & (d['n'] < LAB_MAX[L])
            if due.any():
                idx = np.nonzero(due)[0]
                lo, hi, w = BOUNDS[key]
                meas = np.round(smooth_bounds(truev[idx] * np.exp(noise * zk[zi[mz]][idx]), lo, hi, w), dec)
                tat = (np.zeros(idx.size, int) if first else
                       {'lac': s['lac_tat'], 'glu': np.ones(B, int), 'cr': s['cr_tat']}[L][idx])
                d['sk'][idx, d['n'][idx]] = k
                d['ak'][idx, d['n'][idx]] = k + tat
                d['val'][idx, d['n'][idx]] = meas
                d['n'][idx] += 1
                d['pend_k'][idx] = k + tat
                d['pend_v'][idx] = meas
                if L == 'lac':
                    ih = np.where(meas >= 4, 2.0, np.where(meas >= 2, 4.0, 12.0)); mm = s['m_lac'][idx]
                elif L == 'glu':
                    ih = np.where((meas > 180) | (meas < 80), 2.0, 6.0); mm = s['m_glu'][idx]
                else:
                    ih = np.where(meas >= 2.0, 12.0, 24.0); mm = s['m_cr'][idx]
                jj = zk[zi[jz]][idx]
                ff = (0.4 + 0.6 * sigmoid(1.7 * jj)) if first else 1.0
                d['next_k'][idx] = k + np.maximum(12, np.round(12 * ih * mm * np.exp(0.2 * jj) * ff)).astype(int)
            arrive = (d['pend_k'] >= 0) & (d['pend_k'] <= k)
            d['cur'] = np.where(arrive, d['pend_v'], d['cur'])
            d['pend_k'] = np.where(arrive, -1, d['pend_k'])
        out['lac'][k], out['glu'][k], out['cr'][k] = lab['lac']['cur'], lab['glu']['cur'], lab['cr']['cur']
        # ---- hazard of SAE onset in the next 5-minute interval (present/past latent states only) ---------------
        pd_ema = pd_ema + a_pd * (pd_k - pd_ema)
        hx_ema = hx_ema + a_hx * (hx_k - hx_ema)
        met_ema = met_ema + a_met * (met_k - met_ema)
        if not first:
            rec = rec + a_rec * (np.maximum(-(S - S_prev) / STEP_H, 0) - rec)
        S_prev = S
        r_bg = P['hz_c_bg']
        r_neu = P['hz_c_neu'] * N ** P['hz_p_neu']
        r_hem = P['hz_c_hem'] * pd_ema
        r_res = P['hz_c_res'] * hx_ema
        r_met = P['hz_c_met'] * met_ema
        r_aut = P['hz_c_aut'] * A ** 1.5
        r_sys = P['hz_c_sys'] * S ** 2
        r_sed = P['hz_c_sed'] * np.maximum(D - 0.5, 0) * (1 + 0.02 * (age - 65))
        r_int = (P['hz_c_i1'] * pd_ema * hx_ema + P['hz_c_i2'] * met_ema * pd_ema
                 + P['hz_c_i3'] * N * np.maximum(S - 0.8, 0))
        psi = np.exp(-P['hz_rec'] * rec)
        dyn = r_neu + r_hem + r_res + r_met + r_int          # exposure-driven pathways (scaled by hazard_scale)
        stat = r_bg + r_aut + r_sys + r_sed                  # slowly varying / background pathways (not scaled)
        rate = np.exp(s['frailty'] + P['hz_age_per_decade'] * (age - 65) / 10.0 + P['hz_cm'] * (cm - 2)
                      + P['hz_male'] * sex) * psi * (P['hazard_scale'] * dyn + stat)
        p_ev = 1.0 - np.exp(-rate * STEP_H)
        if k < T:
            new = (onset == 0) & (uk[ui['event']] < p_ev)
            onset = np.where(new, k + 1, onset)
        for n_, v_ in (('S', S), ('H', H), ('R', R), ('M', M), ('A', A), ('C', C), ('N', N), ('pd', pd_ema),
                       ('hx', hx_ema), ('met', met_ema), ('lam', rate), ('p_ev', p_ev)):
            out[n_][k] = v_
        # ---- treatment decisions for the next step: observed values only --------------------------------------
        MAP_obs = SBP_raw / 3.0 + 2.0 * DBP_raw / 3.0
        MAP_sm = MAP_obs if first else 0.7 * MAP_sm + 0.3 * MAP_obs
        SpO2_sm = sm['spo2_pct'] if first else 0.72 * SpO2_sm + 0.28 * sm['spo2_pct']
        RR_sm = sm['respiratory_rate_bpm'] if first else 0.72 * RR_sm + 0.28 * sm['respiratory_rate_bpm']
        hist['err'][k] = s['vp_target'] - MAP_sm
        err_d = hist['err'][np.maximum(k - s['vp_lag'], 0), ar]
        dose = np.clip(dose + 0.0006 * np.maximum(err_d - 1.5, 0) - 0.0010 * np.maximum(-err_d - 7.0, 0), 0, s['dose_max'])
        dose = dose * np.where(err_d < -3.0, 0.985, 1.0)
        dose_lag = 0.78 * dose_lag + 0.22 * dose
        cond = (SpO2_sm < s['thrS']) | (RR_sm > s['thrR'])
        vcnt = np.where(cond, vcnt + 1, 0)
        intub = (vent < 0.5) & (vcnt >= s['ndec'])
        elig = (vent > 0.5) & (vent_steps >= s['tmin']) & (SpO2_sm > 94.5) & (dose < 0.04) & (RR_sm < 24)
        extub = elig & (uk[ui['wean']] < 0.03)
        vent_steps = np.where(intub, 0, np.where(vent > 0.5, vent_steps + 1, 0))
        vent = np.where(intub, 1.0, np.where(extub, 0.0, vent))
        vent_eff = vent_eff + 0.3 * (vent - vent_eff)
        reeval = uk[ui['sed_eval']] < (1 - np.exp(-STEP_H / 2.5))
        tl = np.where(vent > 0.5,
                      1.0 + 1.3 * s['sed_pref'] + 0.45 * np.maximum(Reff - 1.0, 0) + 0.35 * np.maximum(H - 1.0, 0)
                      + 0.6 * zk[zi['sed']],
                      0.10 + 0.45 * s['sed_pref'] + 0.35 * zk[zi['sed']])
        newlev = np.clip(np.round(tl), 0, 3)
        level = np.where(reeval, level + np.clip(newlev - level, -1, 1), level)
        level = np.where(intub, np.maximum(level, np.where(s['sed_pref'] > 0.35, 2.0, 1.0)), level)
        level = np.where(extub, np.minimum(level, 1.0), level)
        Ce = Ce + a_ce * (level - Ce)
    res = {n: v.T.copy() for n, v in out.items()}        # (B, T+1)
    res['onset'] = onset
    res['labs'] = {L: {kk: d[kk] for kk in ('sk', 'ak', 'val', 'n')} for L, d in lab.items()}
    res['clip_stats'] = clip_stats
    res['static'] = s
    return res


# ----------------------------------------------------------------------------------------------------------
# export: rows, targets, audit, laboratory metadata
# ----------------------------------------------------------------------------------------------------------
UNITS = {'lac': ('lactate', 'mmol/L'), 'glu': ('glucose', 'mg/dL'), 'cr': ('creatinine', 'mg/dL')}


def build_export(res, pnums, split, live=False):
    s = res['static']
    B, T1 = res['HR'].shape
    kk = np.arange(T1)[None, :]
    onset = res['onset']
    F = np.full(B, T_STEPS) if live else s['F']
    mon = np.full(B, LIVE_ROWS) if live else s['mon_steps']
    BIG = 10 ** 9
    event_obs = (onset > 0) & (onset <= F)
    last = np.minimum(np.minimum(mon, F), np.where(event_obs, onset - 1, BIG))
    rem = np.where(event_obs[:, None], onset[:, None] - kk, BIG)
    complete = (rem <= H24) | ((F[:, None] - kk) >= H24)
    mask = (kk >= 1) & (kk <= LIVE_ROWS) if live else (kk >= 1) & (kk <= last[:, None]) & complete
    mask = np.broadcast_to(mask, (B, T1)) if live else mask
    bi, ki = np.nonzero(mask)
    ids = np.array([f"PT{p}" for p in pnums])
    g = lambda n: res[n][bi, ki]
    hr = np.round(g('HR'), 1)
    sbp, dbp = np.round(g('SBP'), 1), np.round(g('DBP'), 1)
    d_, t_, a_ = np.round(g('delta'), 4), np.round(g('theta'), 4), np.round(g('alpha'), 4)
    b_ = np.round(1.0 - (d_ + t_ + a_), 4)
    age_i = np.clip(np.round(s['age']), 18, 95).astype(int)
    data = {
        'patient_id': ids[bi], 'minutes_since_sepsis': (ki * DT_MIN).astype(int),
        'age_years': age_i[bi], 'sex_male': s['sex'].astype(int)[bi], 'comorbidity_count': s['cm'].astype(int)[bi],
        'mechanical_ventilation': g('vent').astype(int), 'sedation_level_sim_0_3': g('sed').astype(int),
        'vasopressor_exposure': g('vp').astype(int),
        'eeg_delta_rel_power': d_, 'eeg_theta_rel_power': t_, 'eeg_alpha_rel_power': a_, 'eeg_beta_rel_power': b_,
        'eeg_alpha_delta_ratio': np.round(a_ / d_, 4), 'eeg_burst_suppression_pct': np.round(g('bsr'), 2),
        'eeg_spectral_entropy': np.round(g('ent'), 4), 'eeg_mean_coherence': np.round(g('coh'), 4),
        'ecg_mean_rr_ms': np.round(60000.0 / hr, 1), 'ecg_rmssd_ms': np.round(g('rmssd'), 1),
        'ecg_sdnn_ms': np.round(g('sdnn'), 1),
        'heart_rate_bpm': hr, 'sbp_mmhg': sbp, 'dbp_mmhg': dbp, 'map_mmhg': np.round((sbp + 2 * dbp) / 3.0, 2),
        'spo2_pct': np.round(g('SPO2'), 1), 'respiratory_rate_bpm': np.round(g('RRr'), 1),
        'temperature_c': np.round(g('TEMP'), 2), 'lactate_mmol_l': np.round(g('lac'), 1),
        'glucose_mg_dl': np.round(g('glu')).astype(int), 'creatinine_mg_dl': np.round(g('cr'), 2),
    }
    if not live:
        r = rem[bi, ki]
        data['target_sae_6h'] = ((r > 0) & (r <= H6)).astype(int)
        data['target_sae_12h'] = ((r > 0) & (r <= H12)).astype(int)
        data['target_sae_24h'] = ((r > 0) & (r <= H24)).astype(int)
    df = pd.DataFrame(data)[COLS[:29] if live else COLS]
    elig = mask & (kk >= MIN_WINDOW_ROWS)
    n_rows, n_elig = mask.sum(1), elig.sum(1)
    last_exp = np.where(mask.any(1), (mask * kk).max(1), 0)
    inwin = lambda H: (elig & (rem > 0) & (rem <= H)).sum(1)
    aud = pd.DataFrame({
        'patient_id': ids, 'dataset_split': split, 'dataset_version': DATASET_VERSION,
        'scenario_id': s['scen'], 'simulation_scenario': [SCEN_NAMES[i] for i in s['scen']],
        'event_indicator': event_obs.astype(int),
        'sae_onset_min': pd.array(np.where(event_obs, onset * DT_MIN, -1), dtype='Int64').astype('Int64'),
        'follow_up_end_min': F * DT_MIN, 'censored_before_60h': ((F < T_STEPS) & ~event_obs).astype(int),
        'planned_monitoring_min': mon * DT_MIN, 'exported_duration_min': last_exp * DT_MIN,
        'n_exported_rows': n_rows, 'n_eligible_windows': n_elig,
        'early_onset_before_first_window': (event_obs & (onset * DT_MIN <= 360)).astype(int),
        'onset_within_12h': (event_obs & (onset * DT_MIN <= 720)).astype(int),
        'n_pos_windows_6h': inwin(H6), 'n_pos_windows_12h': inwin(H12), 'n_pos_windows_24h': inwin(H24),
        'age_years': age_i, 'sex_male': s['sex'].astype(int), 'comorbidity_count': s['cm'].astype(int),
    })
    aud.loc[aud['sae_onset_min'] < 0, 'sae_onset_min'] = pd.NA
    labs = []
    for L, d in res['labs'].items():
        m_ = d['sk'].shape[1]
        valid = (np.arange(m_)[None, :] < d['n'][:, None]) & (d['ak'] <= last_exp[:, None])
        pb, jb = np.nonzero(valid)
        if pb.size:
            nm, un = UNITS[L]
            labs.append(pd.DataFrame({
                'patient_id': ids[pb], 'dataset_split': split, 'lab_name': nm, 'sample_index': jb,
                'sample_minute': d['sk'][pb, jb] * DT_MIN, 'result_available_minute': d['ak'][pb, jb] * DT_MIN,
                'value': d['val'][pb, jb], 'unit': un}))
    labs = pd.concat(labs, ignore_index=True) if labs else pd.DataFrame()
    return df, aud, labs


def write_csv(df, path, first):
    df.to_csv(path, mode='w' if first else 'a', header=first, index=False)


def run_split(split, pnums, seed, batch, parts_dir, latent_n=0, log=print):
    first = True
    audits, labs_all, clip = [], [], {k: np.zeros(3) for k in BOUNDS}
    lat_rows = []
    t0 = time.time()
    for i in range(0, len(pnums), batch):
        pn = pnums[i:i + batch]
        zs, us, ab, Z, U = draw_batch(seed, pn)
        res = simulate(zs, us, ab, Z, U)
        df, aud, labs = build_export(res, pn, split)
        write_csv(df, os.path.join(parts_dir, f"{split}.csv"), first)
        first = False
        audits.append(aud); labs_all.append(labs)
        for k_, v_ in res['clip_stats'].items():
            clip[k_] += v_
        if latent_n and i == 0:
            nl = min(latent_n, len(pn))
            kk = np.arange(1, LIVE_ROWS + 1)
            rows = {'patient_id': np.repeat([f"PT{p}" for p in pn[:nl]], kk.size), 'minutes_since_sepsis': np.tile(kk * DT_MIN, nl)}
            for n_ in ('S', 'H', 'R', 'M', 'A', 'C', 'N', 'pd', 'hx', 'met', 'Ce', 'lam', 'p_ev', 'MAPo'):
                rows['latent_' + n_] = res[n_][:nl, 1:LIVE_ROWS + 1].reshape(-1)
            lat_rows.append(pd.DataFrame(rows).round(5))
        log(f"  [{split}] {min(i + batch, len(pnums))}/{len(pnums)} patients, {time.time() - t0:.0f}s")
    pd.concat(audits, ignore_index=True).to_csv(os.path.join(parts_dir, f"{split}_audit.csv"), index=False)
    pd.concat(labs_all, ignore_index=True).to_csv(os.path.join(parts_dir, f"{split}_labs.csv"), index=False)
    json.dump({k: v.tolist() for k, v in clip.items()}, open(os.path.join(parts_dir, f"{split}_clip.json"), 'w'))
    if lat_rows:
        lat_rows[0].to_csv(os.path.join(parts_dir, "latent_sample.csv"), index=False)


# ----------------------------------------------------------------------------------------------------------
# live demonstration patients: selected by rejection among independently simulated candidates (documented)
# ----------------------------------------------------------------------------------------------------------
LIVE_SPECS = [
    dict(name='gradual_neurological_deterioration', scen=2, event=True, onset_h=(14, 30), cond=None),
    dict(name='cardiovascular_instability_then_neurological_change', scen=0, event=True, onset_h=(16, 34), cond='hypo_early'),
    dict(name='respiratory_disturbance_then_delayed_neurological_change', scen=1, event=True, onset_h=(16, 34), cond='hypox_early'),
    dict(name='severe_abnormalities_without_sae', scen=5, event=False, cond='severe'),
    dict(name='treatment_responsive_patient', scen=6, event=False, cond='responsive'),
    dict(name='relatively_stable_septic_patient', scen=7, event=False, cond='stable'),
]
LIVE_STREAM0 = 5_000_000


def live_ok(res, spec):
    B = res['HR'].shape[0]
    on, ev = res['onset'], res['onset'] > 0
    sl = slice(1, LIVE_ROWS + 1)
    mp = (res['SBP'][:, sl] + 2 * res['DBP'][:, sl]) / 3.0
    ok = np.ones(B, bool)
    if spec['event']:
        lo, hi = spec['onset_h']
        ok &= ev & (on * DT_MIN >= lo * 60) & (on * DT_MIN <= hi * 60)
    else:
        ok &= ~ev
    c = spec['cond']
    if c == 'hypo_early':
        ok &= (mp[:, :144] < 60).sum(1) >= 12
    elif c == 'hypox_early':
        ok &= (res['SPO2'][:, 1:145] < 90).sum(1) >= 12
    elif c == 'severe':
        ok &= ((mp < 55).sum(1) >= 12) & (res['lac'][:, sl].max(1) >= 4.0)
    elif c == 'responsive':
        ok &= (res['vp'][:, 1:145].max(1) > 0.5) & (res['vp'][:, 373:433].max(1) < 0.5)
    elif c == 'stable':
        ok &= (res['vp'][:, sl].max(1) < 0.5) & (res['vent'][:, sl].max(1) < 0.5) & \
              (np.percentile(res['SPO2'][:, sl], 10, axis=1) >= 94) & (np.percentile(mp, 5, axis=1) >= 66) & \
              (res['lac'][:, sl].max(1) < 2.5)
    return ok


def make_live(seed, first_pnum, parts_dir, out_dir, log=print):
    key_rows, audits, labs_all = [], [], []
    for di, spec in enumerate(LIVE_SPECS):
        pnum = first_pnum + di
        found, tried, relaxed = None, 0, 0
        for attempt in range(8):
            streams = [LIVE_STREAM0 + di * 100_000 + attempt * 300 + j for j in range(300)]
            zs, us, ab, Z, U = draw_batch(seed, streams)
            forced = np.full(300, spec['scen'])
            res = simulate(zs, us, ab, Z, U, forced_scen=forced)
            ok = live_ok(res, spec)
            tried += 300
            if ok.any():
                found = (streams[int(np.nonzero(ok)[0][0])], int(np.nonzero(ok)[0][0]), res)
                break
        if found is None:
            raise RuntimeError(f"no live candidate found for {spec['name']}")
        stream, b, res = found
        sub = {n: (v[[b]] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == 300 else v)
               for n, v in res.items() if n not in ('labs', 'clip_stats', 'static')}
        sub['static'] = {n: (v[[b]] if isinstance(v, np.ndarray) and v.shape[:1] == (300,) else v)
                         for n, v in res['static'].items()}
        sub['labs'] = {L: {kk_: d[kk_][[b]] if kk_ != 'n' else d[kk_][[b]] for kk_ in d} for L, d in res['labs'].items()}
        df, aud, labs = build_export(sub, [pnum], 'live', live=True)
        df.to_csv(os.path.join(out_dir, f"synthetic_live_PT{pnum}.csv"), index=False)
        on = int(sub['onset'][0])
        key_rows.append(dict(
            patient_id=f"PT{pnum}", demo_scenario=spec['name'], simulation_scenario=SCEN_NAMES[spec['scen']],
            event_within_60h=int(on > 0), sae_onset_min=(on * DT_MIN if on > 0 else ''),
            rows_in_file=len(df), file_end_min=int(df['minutes_since_sepsis'].max()),
            first_post_onset_row_min=(on * DT_MIN if on > 0 and on * DT_MIN <= LIVE_ROWS * DT_MIN else ''),
            target_rule="target_sae_Hh = 1 if 0 < sae_onset_min - minutes_since_sepsis <= H*60 (rows at/after onset are post-onset)",
            selection_rule=("event with onset in %s h" % (spec['onset_h'],) if spec['event'] else "no event in 60 h follow-up")
            + ("; condition=%s" % spec['cond'] if spec['cond'] else ""),
            candidate_stream_id=stream, n_candidates_simulated=tried,
            note="Selected by rejection sampling among independent candidates; physiology was NOT edited after selection."))
        aud['dataset_split'] = 'live'; labs['dataset_split'] = 'live'
        audits.append(aud); labs_all.append(labs)
        log(f"  [live] PT{pnum} {spec['name']} (stream {stream}, tried {tried}, onset_min={on * DT_MIN if on else None})")
    pd.DataFrame(key_rows).to_csv(os.path.join(out_dir, 'live_answer_key.csv'), index=False)
    pd.concat(audits, ignore_index=True).to_csv(os.path.join(parts_dir, "live_audit.csv"), index=False)
    pd.concat(labs_all, ignore_index=True).to_csv(os.path.join(parts_dir, "live_labs.csv"), index=False)


# ----------------------------------------------------------------------------------------------------------
# self tests, calibration, finalisation
# ----------------------------------------------------------------------------------------------------------
def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def self_test(seed=12345, log=print):
    results = {}
    pn = list(range(3000, 3024))
    zs, us, ab, Z, U = draw_batch(seed, pn)
    r1 = simulate(zs, us, ab, Z, U)
    r1b = simulate(zs, us, ab, Z, U)
    results['determinism_same_seed'] = all(np.array_equal(r1[n], r1b[n]) for n in OUT_NAMES) and np.array_equal(r1['onset'], r1b['onset'])
    ok = True
    for i in range(0, 24, 8):                                  # batch-size invariance (per-patient RNG streams)
        zs2, us2, ab2, Z2, U2 = draw_batch(seed, pn[i:i + 8])
        r2 = simulate(zs2, us2, ab2, Z2, U2)
        ok &= all(np.array_equal(r1[n][i:i + 8], r2[n]) for n in OUT_NAMES) and np.array_equal(r1['onset'][i:i + 8], r2['onset'])
    results['batch_size_invariance'] = bool(ok)
    U3 = U.copy(); U3[:, UI['event'], :] = 1.0 - U3[:, UI['event'], :]     # change ONLY the outcome draws
    r3 = simulate(zs, us, ab, Z, U3)
    results['outcome_draws_do_not_change_any_feature'] = all(np.array_equal(r1[n], r3[n]) for n in OUT_NAMES)
    results['outcome_draws_do_change_onsets'] = bool((r1['onset'] != r3['onset']).any())
    Ts = 300                                  # future invariance: same noise inputs, truncated horizon
    r4 = simulate(zs, us, ab, np.ascontiguousarray(Z[:Ts + 1]), np.ascontiguousarray(U[:Ts + 1]))
    results['future_invariance_features_up_to_step_300'] = all(
        np.array_equal(r1[n][:, :Ts + 1], r4[n]) for n in OUT_NAMES if n not in ('p_ev', 'lam'))
    for k_, v_ in results.items():
        log(f"  self-test {k_}: {'PASS' if v_ else 'FAIL'}")
    return results


def calibrate(n, seed, log=print, batch=500):
    on = []
    summ = {}
    for i in range(0, n, batch):
        pn = [6_000_000 + j for j in range(i, min(i + batch, n))]
        zs, us, ab, Z, U = draw_batch(seed, pn)
        res = simulate(zs, us, ab, Z, U)
        on.append(res['onset'])
        if i == 0:
            sl = slice(1, 433)
            for nm in ('HR', 'SBP', 'DBP', 'SPO2', 'RRr', 'TEMP', 'delta', 'theta', 'alpha', 'beta', 'bsr', 'ent', 'coh',
                       'rmssd', 'sdnn', 'lac', 'glu', 'cr', 'vent', 'sed', 'vp', 'N', 'A', 'H', 'R', 'S'):
                v = res[nm][:, sl].ravel()
                summ[nm] = [round(float(x), 3) for x in np.percentile(v, [2.5, 25, 50, 75, 97.5])] + [round(float(v.mean()), 3)]
    on = np.concatenate(on)
    ev = on > 0
    rep = dict(n=int(n), seed=seed, hazard_scale=P['hazard_scale'], incidence_60h=float(ev.mean()),
               onset_le_6h=float(((on > 0) & (on * 5 <= 360)).mean()), onset_le_12h=float(((on > 0) & (on * 5 <= 720)).mean()),
               onset_le_24h=float(((on > 0) & (on * 5 <= 1440)).mean()), onset_le_36h=float(((on > 0) & (on * 5 <= 2160)).mean()),
               median_onset_h=float(np.median(on[ev] * 5 / 60)) if ev.any() else None, marginals_p2_5_25_50_75_97_5_mean=summ)
    log(json.dumps(rep, indent=1))
    return rep


CALIBRATION = {       # produced with:  python generate_v3.py --calibrate 3000 --set hazard_scale=4.0
    "purpose": "set the overall marginal SAE incidence only; no machine-learning model, no exported patient and no test cohort was used",
    "calibration_stream": "patient numbers 6,000,000-6,002,999 under master seed 20261226 (never exported)",
    "design_target": "about 40% of simulated septic patients with first SAE onset within 60 h (published SAE incidences span roughly 9-76% depending on definition)",
    "tuned_parameter": "hazard_scale (multiplies exposure-driven pathways only)",
    "history": "hazard_scale 4.0 chosen after exploratory runs of 1.0-5.0 judged only on incidence and onset-time profile",
    "achieved_with_hazard_scale_4.0": {"n": 3000, "incidence_60h": 0.403, "onset_le_6h": 0.073, "onset_le_12h": 0.140,
                                       "onset_le_24h": 0.247, "onset_le_36h": 0.320, "median_onset_h": 18.7},
}


def finalize(out_dir, parts_dir, prefix, args, log=print):
    t0 = time.time()
    present = [s_ for s_ in ('train', 'validation', 'test') if os.path.exists(os.path.join(parts_dir, f"{s_}.csv"))]
    with open(os.path.join(out_dir, f"{prefix}_all.csv"), 'wb') as fo:
        for s_ in present:
            shutil.copyfile(os.path.join(parts_dir, f"{s_}.csv"), os.path.join(out_dir, f"{prefix}_{s_}.csv"))
            with open(os.path.join(parts_dir, f"{s_}.csv"), 'rb') as fi:
                if s_ != present[0]:
                    fi.readline()                                 # skip repeated header
                shutil.copyfileobj(fi, fo, 1 << 22)
    aud = [pd.read_csv(os.path.join(parts_dir, f"{s_}_audit.csv")) for s_ in present + ['live']
           if os.path.exists(os.path.join(parts_dir, f"{s_}_audit.csv"))]
    pd.concat(aud, ignore_index=True).to_csv(os.path.join(out_dir, 'audit_v3.csv'), index=False)
    labs = [pd.read_csv(os.path.join(parts_dir, f"{s_}_labs.csv")) for s_ in present + ['live']
            if os.path.exists(os.path.join(parts_dir, f"{s_}_labs.csv"))]
    pd.concat(labs, ignore_index=True).to_csv(os.path.join(out_dir, 'laboratory_metadata.csv'), index=False)
    lat = os.path.join(parts_dir, 'latent_sample.csv')
    if os.path.exists(lat):
        with open(lat, 'rb') as fi, gzip.open(os.path.join(out_dir, 'latent_trajectories_sample_v3.csv.gz'), 'wb') as fo:
            shutil.copyfileobj(fi, fo)
    clip = {k: np.zeros(3) for k in BOUNDS}
    for s_ in present:
        c = json.load(open(os.path.join(parts_dir, f"{s_}_clip.json")))
        for k_, v_ in c.items():
            clip[k_] += np.array(v_)
    cfg = dict(
        dataset="SAE Synthetic Dataset V3 (SIMULATED data; not patient data)", generator_version=GENERATOR_VERSION,
        dataset_version=DATASET_VERSION, created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        master_seed=args.seed, rng="numpy PCG64; one SeedSequence([master_seed, %d, patient_number]) stream per patient" % STREAM_TAG,
        patient_counts=dict(train=args.n_train, validation=args.n_val, test=args.n_test, live=0 if args.no_live else len(LIVE_SPECS)),
        patient_id_blocks=dict(first_modelling_id=args.id_start, train=[args.id_start, args.id_start + args.n_train - 1],
                               validation=[args.id_start + args.n_train, args.id_start + args.n_train + args.n_val - 1],
                               test=[args.id_start + args.n_train + args.n_val, args.id_start + args.n_train + args.n_val + args.n_test - 1],
                               live_first=args.id_start + args.n_train + args.n_val + args.n_test),
        split_assignment="contiguous patient-id blocks; patients are i.i.d. draws so blocks are equivalent to a random split",
        time_grid_minutes=DT_MIN, outcome_follow_up_hours=T_STEPS * DT_MIN / 60, observation_window_rows=MIN_WINDOW_ROWS,
        exported_monitoring_hours=[P['mon_lo_h'], P['mon_hi_h']], live_rows_per_patient=LIVE_ROWS,
        scenario_names=SCEN_NAMES, scenario_columns=SCEN_COLS, scenario_table=SCEN.tolist(),
        parameters=P, calibration=CALIBRATION, soft_physiological_bounds=BOUNDS,
        clip_stats_raw_values_crossing_bounds={k: dict(n=int(v[0]), frac_below=float(v[1] / max(v[0], 1)),
                                                       frac_above=float(v[2] / max(v[0], 1))) for k, v in clip.items()},
        column_order=COLS, rounding="HR/SBP/DBP/SpO2/RR/RMSSD/SDNN/RR-interval 1 dp; MAP 2 dp; EEG fractions/ratio/entropy/coherence 4 dp; "
                                     "BSR 2 dp; temperature 2 dp; lactate 1 dp; glucose integer; creatinine 2 dp; beta = 1 - (delta+theta+alpha)",
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, platform=platform.platform()),
        command_line=" ".join(sys.argv), generator_script_sha256=sha256(os.path.abspath(__file__)),
    )
    files = {}
    for fn in sorted(os.listdir(out_dir)):
        if fn.endswith(('.csv', '.csv.gz')):
            files[fn] = sha256(os.path.join(out_dir, fn))
    cfg['sha256_of_data_files'] = files
    json.dump(cfg, open(os.path.join(out_dir, 'simulation_config.json'), 'w'), indent=1, default=float)
    shutil.rmtree(parts_dir, ignore_errors=True)
    log(f"finalised in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------------------
# documentation helper: coefficient table is generated from the live parameter dict so docs cannot drift
# ----------------------------------------------------------------------------------------------------------
COEFF_NOTES = {
    'hz_c_bg': ("Background event rate (per h) unrelated to modelled physiology", "A", "Sets the floor of the hazard"),
    'hz_c_neu': ("Rate coefficient for the EEG-slowing / neurological-dysfunction state N", "D", "Hazard grows with N**hz_p_neu; dominant pathway late in the stay"),
    'hz_p_neu': ("Convexity of the N pathway", "A", "Little effect until N is clearly raised, then steep"),
    'hz_c_hem': ("Rate per unit of 3-h-averaged MAP deficit below the patient's autoregulation limit", "D", "Sustained hypotension raises hazard; brief dips do not"),
    'hz_c_res': ("Rate per unit of 4-h-averaged hypoxaemia exposure (SpO2 below 92%)", "D", "Sustained desaturation raises hazard"),
    'hz_c_met': ("Rate per unit of 6-h-averaged metabolic exposure (lactate, glucose extremes, uraemia)", "D", "Cumulative metabolic burden raises hazard"),
    'hz_c_aut': ("Rate coefficient for autonomic dysfunction (A**1.5)", "A", "Kept small: brain-heart decoupling in sepsis is documented, a causal path to SAE is not"),
    'hz_c_sys': ("Rate coefficient for systemic illness burden (S**2)", "A", "Higher systemic severity raises hazard"),
    'hz_c_sed': ("Rate per unit of sedative load above light sedation", "D", "Deliriogenic-sedation / confounding-by-indication pathway"),
    'hz_c_i1': ("Interaction: hypoperfusion x hypoxaemia ('two-hit')", "A", "Non-additive: raises hazard only when both exposures coincide"),
    'hz_c_i2': ("Interaction: metabolic x hypoperfusion", "A", "Non-additive pathway"),
    'hz_c_i3': ("Interaction: EEG slowing x systemic severity above 0.8", "A", "Non-additive pathway"),
    'hz_rec': ("Protective factor exp(-hz_rec * recovery rate), recovery rate = 4-h average rate of fall of S per hour", "A", "Improving patients have lower hazard"),
    'hz_age_per_decade': ("Log-hazard increment per decade of age (reference 65 y)", "D", "Older patients at higher risk"),
    'hz_cm': ("Log-hazard increment per comorbidity (reference 2)", "A", "More comorbidity, higher risk"),
    'hz_male': ("Log-hazard increment for male sex", "A", "Set to 0: published sex effects are inconsistent"),
    'hz_frailty_sd': ("SD of unobserved patient-level log-susceptibility (multiplies every pathway)", "A", "Guarantees unexplained heterogeneity: identical physiology can have different outcomes"),
    'hazard_scale': ("Multiplier on the exposure-driven pathways (N, hypoperfusion, hypoxaemia, metabolic, interactions)", "C", "Calibrated ONLY to the overall ~40% incidence by 60 h on a separate stream"),
    'tau_H': ("Time constant (h) of haemodynamic burden lag", "A", "Speed of circulatory change"),
    'tau_R': ("Time constant (h) of respiratory burden lag", "A", "Speed of respiratory change"),
    'tau_M': ("Time constant (h) of metabolic burden lag", "A", "Slow metabolic accumulation"),
    'tau_A': ("Time constant (h) of autonomic dysfunction lag", "A", ""),
    'tau_L': ("Median lactate clearance time constant (h)", "A", "Patient-specific multiplier exp(0.3 z)"),
    'tau_G': ("Time constant (h) of glucose lag", "A", ""),
    'tau_K': ("Time constant (h) of creatinine lag", "A", "Creatinine moves over many hours"),
    'tau_C': ("Median time constant (h) of cerebral stress integration", "A", "Brain integrates insults slowly"),
    'tau_N': ("Time constant (h) of the stochastic part of the EEG-slowing logit", "A", ""),
    'w_pd': ("Weight of delayed MAP-deficit input to cerebral stress", "D", "Hypotension -> later cerebral stress"),
    'w_hx': ("Weight of delayed hypoxaemia input", "D", "Hypoxaemia -> later cerebral stress"),
    'w_met': ("Weight of delayed metabolic input", "D", "Metabolic disturbance -> later cerebral stress"),
    'w_si': ("Weight of delayed systemic-inflammation input", "D", "Neuro-inflammation proxy"),
    'gam_N': ("Steepness of logistic map from cerebral stress to EEG-slowing state", "A", "Threshold-like onset of slowing"),
    'mu_H': ("MAP fall (mmHg) per unit haemodynamic burden before vasopressors", "A", ""),
    'vent_gain': ("Fractional reduction of respiratory burden by mechanical ventilation", "D", "Ventilation raises SpO2, lowers RR variability"),
    'kappa0': ("Strength of shared central drive between EEG and HRV when healthy", "A", "Brain-heart coupling hypothesis (Admiraal 2017: coupling disrupted in sepsis)"),
    'kappa_lam': ("Decay of that coupling with systemic severity and autonomic dysfunction", "A", "Coupling weakens as illness worsens"),
}


def model_doc_markdown():
    L = ["| parameter | value | what it represents | basis | role in the simulation |", "|---|---|---|---|---|"]
    legend = {'A': 'simulation assumption', 'D': 'direction supported by cited literature; magnitude is an assumption', 'C': 'calibrated to marginal incidence only'}
    for k_, (meaning, basis, effect) in COEFF_NOTES.items():
        L.append(f"| `{k_}` | {P[k_]} | {meaning} | {legend[basis]} | {effect} |")
    L += ["", "Cross-modal delays (patient-specific, log-normal, sigma 0.6; EXPERIMENTAL simulation parameters, scaled by `delay_scale`): "
          "MAP deficit -> cerebral stress median 75 min; hypoxaemia -> 110 min; metabolic -> 240 min; systemic inflammation -> 180 min; "
          "cerebral stress -> EEG slowing 60 min; EEG slowing -> autonomic dysfunction 90 min (clamped to 5 min - 12 h).", "",
          "Scenario table (assumptions): " + "; ".join(f"{n}: " + ", ".join(f"{c}={v}" for c, v in zip(SCEN_COLS, row))
                                                          for n, row in zip(SCEN_NAMES, SCEN.tolist()))]
    return "\n".join(L)


def parse_set(items):
    for it in items or []:
        k, v = it.split('=', 1)
        if k not in P:
            raise SystemExit(f"unknown parameter {k}")
        P[k] = json.loads(v)


def main():
    ap = argparse.ArgumentParser(description="SAE Synthetic Dataset V3 generator (SIMULATED data)")
    ap.add_argument('--out-dir', default='SAE_V3'); ap.add_argument('--seed', type=int, default=20261226)
    ap.add_argument('--n-train', type=int, default=5800); ap.add_argument('--n-val', type=int, default=800)
    ap.add_argument('--n-test', type=int, default=1000); ap.add_argument('--id-start', type=int, default=2407)
    ap.add_argument('--batch-size', type=int, default=500); ap.add_argument('--no-live', action='store_true')
    ap.add_argument('--splits', nargs='*', default=['train', 'validation', 'test'])
    ap.add_argument('--no-finalize', action='store_true'); ap.add_argument('--finalize-only', action='store_true')
    ap.add_argument('--prefix', default='synthetic_sae_v3'); ap.add_argument('--latent-sample', type=int, default=100)
    ap.add_argument('--set', nargs='*', help="override model parameter, e.g. hazard_scale=1.2 delay_scale=2")
    ap.add_argument('--self-test', action='store_true'); ap.add_argument('--calibrate', type=int, default=0)
    ap.add_argument('--write-model-doc', default=None, help='write the coefficient table (markdown) to this path and exit')
    args = ap.parse_args()
    parse_set(args.set)
    if args.write_model_doc:
        open(args.write_model_doc, 'w').write(model_doc_markdown()); return
    if args.self_test:
        r = self_test(); sys.exit(0 if all(r.values()) else 1)
    if args.calibrate:
        calibrate(args.calibrate, args.seed); return
    out_dir = args.out_dir; parts = os.path.join(out_dir, '_parts')
    os.makedirs(parts, exist_ok=True)
    if not args.finalize_only:
        a0 = args.id_start
        blocks = {'train': (a0, args.n_train), 'validation': (a0 + args.n_train, args.n_val),
                  'test': (a0 + args.n_train + args.n_val, args.n_test)}
        for sp in args.splits:
            st, n = blocks[sp]
            if n > 0:
                print(f"generating {sp}: PT{st}..PT{st + n - 1}")
                run_split(sp, list(range(st, st + n)), args.seed, args.batch_size, parts,
                          latent_n=args.latent_sample if sp == 'train' else 0)
        if not args.no_live and 'live' not in args.splits:
            print("generating live demo patients")
            make_live(args.seed, a0 + args.n_train + args.n_val + args.n_test, parts, out_dir)
    if not args.no_finalize:
        finalize(out_dir, parts, args.prefix, args)


if __name__ == '__main__':
    main()
