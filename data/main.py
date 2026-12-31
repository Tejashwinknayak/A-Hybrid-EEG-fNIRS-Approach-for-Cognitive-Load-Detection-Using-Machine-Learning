# Standard library
import os
import copy

# Scientific computing
import numpy as np
import scipy.io                                          # read MATLAB .mat files
from scipy.signal import butter, sosfiltfilt, hilbert, resample
from scipy.interpolate import RBFInterpolator

# EEG processing
import mne
# mne.set_log_level('ERROR')                            # uncomment to silence MNE logs

# Machine learning 
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.cross_decomposition import CCA
from sklearn.metrics         import (accuracy_score, precision_score, recall_score, f1_score)
from xgboost import XGBClassifier

#  Deep learning 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Visualization
import matplotlib
matplotlib.use('Agg')                                   # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches



#  SECTION 1 - GLOBAL CONSTANTS


EEG_BANDPASS   = (0.5, 35)   # Hz  -- keeps delta through beta, removes noise & drift
EEG_SFREQ      = 200         # Hz  -- raw EEG sampling rate in the .mat files
FNIRS_SFREQ    = 10          # Hz  -- fNIRS sampling rate (also used after EEG resample)
INST_SEC       = 2           # s   -- instruction period at trial start (excluded/skipped)
TASK_SEC       = 10          # s   -- mental arithmetic task period per trial
REST_SEC       = 10          # s   -- rest period per trial (10 s = same as task)
RAW_TRIAL_SEC  = 27          # s   -- physical cycle in raw recording (2 + 10 + 15 s)

WIN_SEC        = 3           # s   -- sliding window length
OVERLAP_SEC    = 2           # s   -- sliding window overlap
N_CCA_COMP     = None        # None -> auto-select min(n_eeg_ch, n_nirs_ch) per CCA pair
N_SPLITS       = 10          # number of K-Fold splits (used for both ML and DL)
TOPO_IMG_SIZE  = 24          # px  -- spatial grid size (24x24) for CCA topomap 2D CNN / ViT
TOPO_VIS_SIZE  = 96          # px  -- high-res spatial grid size for saved topomap figures



# Data paths (resolved relative to this script)
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
EEG_DIR   = os.path.join(BASE_DIR, "eeg")
FNIRS_DIR = os.path.join(BASE_DIR, "fnirs")




def inspect_dataset():
    # -- Paths for Subject 01 
    eeg_path   = os.path.join(EEG_DIR,   "subject 01", "cnt.mat")
    fnirs_path = os.path.join(FNIRS_DIR, "subject 01", "cnt.mat")

    if not os.path.exists(eeg_path) or not os.path.exists(fnirs_path):
        print("[Dataset Inspection] Subject 01 files not found - skipping.")
        return

    eeg_mat   = scipy.io.loadmat(eeg_path)
    fnirs_mat = scipy.io.loadmat(fnirs_path)

    eeg_cnt   = eeg_mat['cnt']    # MATLAB cell: shape (1, 6)
    fnirs_cnt = fnirs_mat['cnt']

    n_sessions = eeg_cnt.shape[1]   # always 6

    # Session type map
    SESSION_LABELS = {
        0: 'Baseline  (skip)',
        1: 'Mental Arithmetic',
        2: 'Baseline  (skip)',
        3: 'Mental Arithmetic',
        4: 'Baseline  (skip)',
        5: 'Mental Arithmetic',
    }

    print()
    print('=' * 65)
    print('  DATASET INSPECTION (Subject 01)')
    print('=' * 65)

    # 1. Session overview
    print(f'\n  Total sessions in .mat file : {n_sessions}')
    print(f'  Sessions USED (MA only)     : indices 1, 3, 5\n')
    print(f'  {"Index":<8} {"Type":<35} {"Used?"}')
    print(f'  {"-"*55}')
    for idx in range(n_sessions):
        used = 'YES' if idx in (1, 3, 5) else 'no'
        print(f'  {idx:<8} {SESSION_LABELS[idx]:<35} {used}')

    # -- 2. EEG structure (from one MA session) 
    ma_sess  = eeg_cnt[0, 1][0, 0]                        # first MA session
    ch_names = [str(n[0]) for n in ma_sess['clab'][0]]
    sfreq    = float(ma_sess['fs'][0, 0])
    eeg_data = ma_sess['x']                                # (samples, channels)
    n_samp, n_ch = eeg_data.shape
    duration_s   = n_samp / sfreq
    n_trials     = int(duration_s // RAW_TRIAL_SEC)

    print(f'\n  -- EEG (one MA session)')
    print(f'  Raw array shape     : {eeg_data.shape}  ->  (samples x channels)')
    print(f'  Transposed for code : ({n_ch}, {n_samp})  ->  (channels x samples)')
    print(f'  Sampling rate       : {sfreq:.0f} Hz')
    print(f'  Duration            : {duration_s:.1f} s  ~  {n_trials} trials x {RAW_TRIAL_SEC}s')
    print(f'  Total channels      : {n_ch}  (30 EEG + 2 EOG = {n_ch})')
    print(f'\n  Channel names:')
    for row_start in range(0, n_ch, 8):
        chunk = ch_names[row_start : row_start + 8]
        print('    ' + '  '.join(f'{c:<6}' for c in chunk))

    # -- 3. fNIRS structure 
    nirs_sess      = fnirs_cnt[0, 1][0, 0]
    nirs_sfreq     = float(nirs_sess['fs'][0, 0])
    nirs_data      = nirs_sess['x']                        # (samples, 72)
    n_nirs_samp, n_nirs_ch = nirs_data.shape
    nirs_duration  = n_nirs_samp / nirs_sfreq

    print(f'\n  -- fNIRS (one MA session)')
    print(f'  Raw array shape     : {nirs_data.shape}  ->  (samples x channels)')
    print(f'  Sampling rate       : {nirs_sfreq:.0f} Hz')
    print(f'  Duration            : {nirs_duration:.1f} s')
    print(f'  Total columns       : {n_nirs_ch}')
    print(f'    Columns  0-35     : 760 nm wavelength  ->  36 optode channels')
    print(f'    Columns 36-71     : 850 nm wavelength  ->  36 optode channels')
    print(f'  After Beer-Lambert  : HbO (36 ch) + HbR (36 ch) @ {nirs_sfreq:.0f} Hz')

    # -- 4. Trial structure 
    print(f'\n  -- Trial / Window Structure ')
    print(f'  One raw trial cycle : {RAW_TRIAL_SEC}s')
    print(f'    |-- {INST_SEC}s  Instruction  (skip)')
    print(f'    |-- {TASK_SEC}s  TASK period  -> label = Task')
    print(f'    |-- {REST_SEC}s  REST period  -> label = Rest')
    print(f'    +--  5s  Discarded tail')
    win_per_block = (TASK_SEC - WIN_SEC) // (WIN_SEC - OVERLAP_SEC) + 1
    print(f'  Sliding window      : {WIN_SEC}s window, {OVERLAP_SEC}s overlap, 1s stride')
    print(f'  Windows per block   : {win_per_block}  (Task) + {win_per_block}  (Rest) = {win_per_block*2} per trial')
    print(f'  Windows per session : ~{n_trials * win_per_block * 2}  ({n_trials} trials x {win_per_block*2})')

    # -- 5. Data value snapshot 
    print(f'\n  -- Raw Signal Snapshot (EEG, Channel Fp1, first 27s)')
    fp1_idx  = 0                                           # first EEG channel (Fp1)
    snap     = eeg_data[:int(RAW_TRIAL_SEC * sfreq), fp1_idx]
    print(f'  Min  : {snap.min():.4f}   Max : {snap.max():.4f}')
    print(f'  Mean : {snap.mean():.4f}  Std : {snap.std():.4f}')
    print(f'  First 10 values : {np.round(snap[:10], 4).tolist()}')

    print(f'\n  -- Raw Signal Snapshot (fNIRS, Channel 0 @ 760nm, first 27s)')
    nirs_snap = nirs_data[:int(RAW_TRIAL_SEC * nirs_sfreq), 0]
    print(f'  Min  : {nirs_snap.min():.4f}   Max : {nirs_snap.max():.4f}')
    print(f'  Mean : {nirs_snap.mean():.4f}  Std : {nirs_snap.std():.4f}')

    # -- 6. Plot raw signals - one full trial 
    _plot_raw_overview(eeg_data, nirs_data, ch_names, sfreq, nirs_sfreq, n_trials)

    print('=' * 65)


def _plot_raw_overview(eeg_data, nirs_data, ch_names, eeg_fs, nirs_fs, n_trials):
    
    n_show_trials = min(2, n_trials)                      # show up to 2 trials
    eeg_samp  = int(n_show_trials * RAW_TRIAL_SEC * eeg_fs)
    nirs_samp = int(n_show_trials * RAW_TRIAL_SEC * nirs_fs)

    eeg_snip  = eeg_data[:eeg_samp,  :4].T               # first 4 EEG channels  (4, samples)
    hbo_snip  = nirs_data[:nirs_samp, :3].T               # first 3 fNIRS 760nm ch (3, samples)

    t_eeg  = np.arange(eeg_snip.shape[1])  / eeg_fs
    t_nirs = np.arange(hbo_snip.shape[1]) / nirs_fs

    fig, axes = plt.subplots(3, 1, figsize=(14, 9),
                             gridspec_kw={'height_ratios': [2.5, 2.5, 0.55]})
    fig.patch.set_facecolor('#0e1117')
    colors_eeg   = ['#4fc3f7', '#81c784', '#ffb74d', '#f06292']
    colors_nirs  = ['#ef5350', '#ab47bc', '#26c6da']

    for ax in axes[:2]:
        ax.set_facecolor('#1a1d27')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333')

    # -- colour bands for trial regions
    region_colors = {'skip': '#555555', 'task': '#1b5e20', 'rest': '#0d47a1'}
    for t_idx in range(n_show_trials):
        t0 = t_idx * RAW_TRIAL_SEC
        for ax in axes[:2]:
            ax.axvspan(t0,                      t0 + INST_SEC,           alpha=0.25, color=region_colors['skip'], lw=0)
            ax.axvspan(t0 + INST_SEC,           t0 + INST_SEC + TASK_SEC, alpha=0.22, color=region_colors['task'], lw=0)
            ax.axvspan(t0 + INST_SEC + TASK_SEC, t0 + INST_SEC + TASK_SEC + REST_SEC, alpha=0.22, color=region_colors['rest'], lw=0)

    # -- EEG panel 
    ax_eeg = axes[0]
    offset = 0
    step   = np.max(np.abs(eeg_snip)) * 1.4 + 1e-6
    for ci, (sig, col) in enumerate(zip(eeg_snip, colors_eeg)):
        ax_eeg.plot(t_eeg, sig + ci * step, color=col, lw=0.8, label=ch_names[ci])
    ax_eeg.set_title('Raw EEG Signal - Subject 01, Session 1  (first 2 trials, 4 channels)',
                     color='white', fontsize=11, pad=6)
    ax_eeg.set_ylabel('Amplitude (uV)', color='#aaa', fontsize=9)
    ax_eeg.tick_params(colors='#aaa', labelsize=8)
    ax_eeg.set_yticks([])
    ax_eeg.legend(loc='upper right', fontsize=8, framealpha=0.2,
                  labelcolor='white', facecolor='#222')
    ax_eeg.set_xlim(0, t_eeg[-1])

    # -- fNIRS panel 
    ax_nirs = axes[1]
    step_n  = np.max(np.abs(hbo_snip)) * 1.4 + 1e-6
    for ci, (sig, col) in enumerate(zip(hbo_snip, colors_nirs)):
        ax_nirs.plot(t_nirs, sig + ci * step_n, color=col, lw=0.9,
                     label=f'Ch {ci} @ 760nm')
    ax_nirs.set_title('Raw fNIRS Intensity - Subject 01, Session 1  (first 2 trials, 3 channels)',
                      color='white', fontsize=11, pad=6)
    ax_nirs.set_ylabel('Intensity (a.u.)', color='#aaa', fontsize=9)
    ax_nirs.set_xlabel('Time (s)', color='#aaa', fontsize=9)
    ax_nirs.tick_params(colors='#aaa', labelsize=8)
    ax_nirs.set_yticks([])
    ax_nirs.legend(loc='upper right', fontsize=8, framealpha=0.2,
                   labelcolor='white', facecolor='#222')
    ax_nirs.set_xlim(0, t_nirs[-1])

    # -- Legend panel
    ax_leg = axes[2]
    ax_leg.set_facecolor('#0e1117')
    ax_leg.axis('off')
    patches = [
        mpatches.Patch(color=region_colors['skip'], alpha=0.6, label=f'Instruction  ({INST_SEC}s - skipped)'),
        mpatches.Patch(color=region_colors['task'], alpha=0.6, label=f'TASK period  ({TASK_SEC}s - label = Task)'),
        mpatches.Patch(color=region_colors['rest'], alpha=0.6, label=f'REST period  ({REST_SEC}s - label = Rest)'),
        mpatches.Patch(color='#444',              alpha=0.6, label=' 5s tail discarded'),
    ]
    ax_leg.legend(handles=patches, loc='center', ncol=4, fontsize=9,
                  framealpha=0, labelcolor='white')

    plt.tight_layout(pad=1.2)

    out_path = os.path.join(os.path.dirname(EEG_DIR), 'dataset_overview.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f'\n  [Plot saved] -> {out_path}')


# Run dataset inspection once before any preprocessing
inspect_dataset()


#  SECTION 2 - EEG PREPROCESSING

def apply_ica_eeg(raw_eeg, raw_eog, n_components=None, random_state=42):
    n_ch = len(raw_eeg.ch_names)
    if n_components is None:
        n_components = min(20, n_ch - 1)   # leave headroom; 20 of 30 channels is typical

    ica = mne.preprocessing.ICA(
        n_components=n_components,
        method='fastica',
        random_state=random_state,
        max_iter='auto',
    )
    ica.fit(raw_eeg)

    excluded = []
    try:
        if raw_eog is not None and len(raw_eog.ch_names) > 0:
            # Combine EEG + EOG temporarily so MNE can correlate components to EOG
            combined = raw_eeg.copy().add_channels([raw_eog.copy()], force_update_info=True)
            eog_indices, eog_scores = ica.find_bads_eog(combined, threshold=3.0)
            excluded = eog_indices
    except Exception as e:
        # If EOG-based detection fails for any reason (e.g. montage mismatch),
        # fall back to no automatic exclusion rather than crashing the run.
        print(f"    [ICA] EOG-based component detection skipped ({e})")
        excluded = []

    ica.exclude = excluded
    cleaned_raw = raw_eeg.copy()
    ica.apply(cleaned_raw)

    if excluded:
        print(f"    [ICA] Removed {len(excluded)} component(s): {excluded}")
    else:
        print(f"    [ICA] No components flagged for removal (fit with {n_components} components)")

    return cleaned_raw


def apply_ica_fnirs(hbo, hbr, n_components=None, random_state=42, variance_threshold=3.0):
    
    from sklearn.decomposition import FastICA

    n_ch_total = hbo.shape[0] + hbr.shape[0]
    if n_components is None:
        n_components = min(20, n_ch_total - 1)

    X = np.vstack([hbo, hbr]).T   # (n_samples, 72)

    ica = FastICA(n_components=n_components, random_state=random_state, max_iter=1000, whiten='unit-variance')
    try:
        sources = ica.fit_transform(X)          # (n_samples, n_components)
    except Exception as e:
        print(f"    [ICA-fNIRS] FastICA failed ({e}) - skipping fNIRS ICA for this subject")
        return hbo, hbr

    comp_var   = np.var(sources, axis=0)
    log_var    = np.log(comp_var + 1e-12)
    z          = (log_var - log_var.mean()) / (log_var.std() + 1e-12)
    bad_comps  = np.where(np.abs(z) > variance_threshold)[0]

    if len(bad_comps) > 0:
        sources[:, bad_comps] = 0.0
        X_clean = ica.inverse_transform(sources)
        print(f"    [ICA-fNIRS] Removed {len(bad_comps)} outlier component(s): {bad_comps.tolist()}")
    else:
        X_clean = X
        print(f"    [ICA-fNIRS] No outlier components flagged (fit with {n_components} components)")

    hbo_clean = X_clean[:, :hbo.shape[0]].T
    hbr_clean = X_clean[:, hbo.shape[0]:].T
    return hbo_clean, hbr_clean


def process_subject_eeg(file_path, freq_target=EEG_BANDPASS):

    mat_data = scipy.io.loadmat(file_path)
    cnt_data = mat_data['cnt']          # MATLAB cell array: 6 sessions per subject

    #  Step 1-4: Load and wrap each MA session 
    ma_indices = [1, 3, 5]             # indices 0,2,4 = Baseline; 1,3,5 = MA Task
    raw_list   = []

    for idx in ma_indices:
        session  = cnt_data[0, idx][0, 0]
        ch_names = [str(n[0]) for n in session['clab'][0]]   # e.g. ['Fp1','Fp2',...,'VEOG']
        sfreq    = float(session['fs'][0, 0])                 # 200 Hz
        data     = session['x'].T                             # .T : (samplesxch) -> (chxsamples)

        info        = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')
        raw_session = mne.io.RawArray(data, info)

        # Mark eye channels so they are excluded during pick_types()
        raw_session.set_channel_types({'VEOG': 'eog', 'HEOG': 'eog'})

        # Assign 3D electrode positions (needed for spatial analysis / visualization)
        montage = mne.channels.make_standard_montage('standard_1005')
        raw_session.set_montage(montage, on_missing='ignore')

        raw_list.append(raw_session)

    #Step 5: Concatenate 3 MA sessions into one continuous recording 
    raw_ma = mne.concatenate_raws(raw_list)

    # Step 6: Drop eye channels, keep 30 EEG channels only (EOG kept aside for ICA use)
    raw_eog  = raw_ma.copy().pick_types(eeg=False, eog=True)   # VEOG, HEOG - used only to flag ICA components
    raw_eeg  = raw_ma.copy().pick_types(eeg=True)               # 32 ch -> 30 ch (drops VEOG, HEOG)

    # Step 7: Bandpass filter (0.5 - 35 Hz, zero-phase) 
    raw_eeg.filter(l_freq=freq_target[0], h_freq=freq_target[1])

   
    raw_eeg = apply_ica_eeg(raw_eeg, raw_eog)

    cleaned = raw_eeg.get_data()   # convert to numpy array: shape (30, N_samples)

    # Step 8: Per-trial baseline correction 
    sfreq     = raw_eeg.info['sfreq']
    block_len = int(RAW_TRIAL_SEC * sfreq)          # 27 s x 200 Hz = 5400 samples (physical cycle)
    n_blocks  = int(cleaned.shape[1] / block_len)

    for b in range(n_blocks):
        t0 = b * block_len
        t1 = t0 + block_len
        if t1 > cleaned.shape[1]:
            break
        # Baseline = mean of first 2 s (instruction) of this trial, per channel
        baseline = np.mean(cleaned[:, t0 : t0 + int(INST_SEC * sfreq)],
                           axis=1, keepdims=True)
        cleaned[:, t0:t1] -= baseline               # subtract from entire trial

    return mne.io.RawArray(cleaned, raw_eeg.info)

#  Load all EEG subjects (subjects 01-25)
subject_files_eeg = [
    os.path.join(EEG_DIR, f"subject {str(i).zfill(2)}", "cnt.mat")
    for i in range(1, 26)
]

processed_eeg = {}
for idx, fpath in enumerate(subject_files_eeg, start=1):
    if os.path.exists(fpath):
        print(f"EEG  subject {idx:02d} ...")
        processed_eeg[f'subject {idx}'] = process_subject_eeg(fpath)


# 
#  SECTION 3 - fNIRS PREPROCESSING
#

def beer_lambert(mat_x, dpf=6.0, distance=3.0):
    
    i_760 = mat_x[:, :36].T    # (36 channels, Samples) at 760 nm
    i_850 = mat_x[:, 36:].T    # (36 channels, Samples) at 850 nm

    def optical_density(intensity):
        """Convert raw intensity to optical density (OD = -log(I/I0))."""
        baseline = np.mean(intensity[:, :10], axis=1, keepdims=True)
        ratio    = np.maximum(intensity / (baseline + 1e-9), 1e-9)
        return -np.log(ratio)

    od_760 = optical_density(i_760)
    od_850 = optical_density(i_850)

    # Molar extinction coefficients [HbO, HbR] at [760 nm, 850 nm]
    eps     = np.array([[1.4866, 3.8437],
                        [2.5273, 1.7986]])
    inv_eps = np.linalg.inv(eps)
    factor  = distance * dpf    # modified path length

    hbo = np.zeros_like(od_760)
    hbr = np.zeros_like(od_760)

    for ch in range(36):
        od_vec     = np.vstack([od_760[ch, :], od_850[ch, :]])
        conc       = np.dot(inv_eps, od_vec) / factor
        hbo[ch, :] = conc[0, :]    # HbO concentration
        hbr[ch, :] = conc[1, :]    # HbR concentration

    return hbo, hbr


def bandpass_fnirs(hbo, hbr, fs):
    
    nyq = 0.5 * fs
    sos = butter(6, [0.01 / nyq, 0.1 / nyq], btype='band', output='sos')
    return sosfiltfilt(sos, hbo, axis=1), sosfiltfilt(sos, hbr, axis=1)


def baseline_correct_fnirs(hbo, hbr, fs):
    
    block_len = int(RAW_TRIAL_SEC * fs)              # 27 s per physical cycle
    n_blocks  = int(hbo.shape[1] / block_len)

    for b in range(n_blocks):
        t0    = b * block_len
        t1    = t0 + block_len
        b_hbo = np.mean(hbo[:, t0 : t0 + int(INST_SEC * fs)], axis=1, keepdims=True)
        b_hbr = np.mean(hbr[:, t0 : t0 + int(INST_SEC * fs)], axis=1, keepdims=True)
        hbo[:, t0:t1] -= b_hbo
        hbr[:, t0:t1] -= b_hbr

    return hbo, hbr


def process_subject_fnirs(file_path):
    
    mat_data = scipy.io.loadmat(file_path)
    cnt_data = mat_data['cnt']

    ma_indices   = [1, 3, 5]
    hbo_sessions = []
    hbr_sessions = []

    for idx in ma_indices:
        session       = cnt_data[0, idx][0, 0]
        fs            = float(session['fs'][0, 0])
        raw_intensity = session['x']               # shape: (Samples, 72)

        hbo, hbr     = beer_lambert(raw_intensity)        # convert intensity -> HbO/HbR
        hbo_f, hbr_f = bandpass_fnirs(hbo, hbr, fs)      # 0.01-0.1 Hz bandpass
        hbo_c, hbr_c = baseline_correct_fnirs(hbo_f, hbr_f, fs)  # baseline correct
        hbo_i, hbr_i = apply_ica_fnirs(hbo_c, hbr_c)     # ICA artifact removal

        hbo_sessions.append(hbo_i)
        hbr_sessions.append(hbr_i)

    # Concatenate all 3 MA sessions along the time axis
    return (np.concatenate(hbo_sessions, axis=1),
            np.concatenate(hbr_sessions, axis=1))


# Load fNIRS subjects (01-25, matching EEG subjects)
subject_files_nirs = [
    os.path.join(FNIRS_DIR, f"subject {str(i).zfill(2)}", "cnt.mat")
    for i in range(1, 26)
]

# Bundle EEG + fNIRS per subject
all_subjects = {}
for nirs_idx, fpath in enumerate(subject_files_nirs, start=1):
    if os.path.exists(fpath):
        print(f"fNIRS subject {nirs_idx:02d} ...")
        hbo_c, hbr_c = process_subject_fnirs(fpath)
        all_subjects[f'subject {nirs_idx}'] = {
            'eeg': processed_eeg.get(f'subject {nirs_idx}'),
            'hbo': hbo_c,
            'hbr': hbr_c,
        }



#  SECTION 4 - ALIGN EEG BANDS TO fNIRS (200 Hz -> 10 Hz)




def band_envelope_10hz(eeg_200hz, low, high, target_len, sfreq=EEG_SFREQ):
    
    nyq      = 0.5 * sfreq
    sos      = butter(6, [low / nyq, high / nyq], btype='band', output='sos')
    filtered = sosfiltfilt(sos, eeg_200hz, axis=-1)     # zero-phase bandpass (SOS - numerically stable)
    envelope = np.abs(hilbert(filtered, axis=-1))       # instantaneous amplitude
    return resample(envelope, target_len, axis=-1)      # downsample to 10 Hz


print("\nAligning EEG bands to fNIRS sampling rate (10 Hz) ...")
aligned = {}

for i in range(1, 26):
    key    = f'subject {i}'
    bundle = all_subjects.get(key)
    if bundle is None:
        continue

    raw_eeg = bundle['eeg']
    if raw_eeg is None:
        print(f"  Subject {i:02d}: no EEG data -> skipped.")
        continue

    eeg_2d     = raw_eeg.get_data()         # shape: (30 channels, N_samples) at 200 Hz
    target_len = bundle['hbo'].shape[1]     # fNIRS sample count at 10 Hz

    # Extract 4 EEG bands at 200 Hz, then resample envelopes to 10 Hz
    aligned[key] = {
        'delta': band_envelope_10hz(eeg_2d, 0.5,  4,  target_len),  # (30, target_len)
        'theta': band_envelope_10hz(eeg_2d, 4,    8,  target_len),
        'alpha': band_envelope_10hz(eeg_2d, 8,    13, target_len),
        'beta' : band_envelope_10hz(eeg_2d, 13,   30, target_len),
        'hbo'  : bundle['hbo'],                                       # (36, target_len)
        'hbr'  : bundle['hbr'],
    }
    print(f"  Subject {i:02d} aligned: {target_len} samples at {FNIRS_SFREQ} Hz")



#  SECTION 5 - SLIDING WINDOW FEATURE EXTRACTION



def sliding_windows(delta, theta, alpha, beta, hbo, hbr,
                    sfreq=FNIRS_SFREQ, win_sec=WIN_SEC, overlap_sec=OVERLAP_SEC):
    
    win    = int(win_sec * sfreq)            # 3 s x 10 Hz = 30 samples
    stride = int((win_sec - overlap_sec) * sfreq)   # 1 s x 10 Hz = 10 samples
    n_samp = hbo.shape[1]

    out = {k: [] for k in ['delta', 'theta', 'alpha', 'beta', 'hbo', 'hbr']}
    k   = 0
    while True:
        s, e = k * stride, k * stride + win
        if e > n_samp:
            break
        out['delta'].append(delta[:, s:e])
        out['theta'].append(theta[:, s:e])
        out['alpha'].append(alpha[:, s:e])
        out['beta'].append(beta[:, s:e])
        out['hbo'].append(hbo[:, s:e])
        out['hbr'].append(hbr[:, s:e])
        k += 1
    return out


print("\nExtracting windowed channel-level features ...")

# Global collectors - one row per window across all subjects (Averaged features for RF/XGBoost)
all_delta_ch = []   # shape per entry: (30,)
all_theta_ch = []
all_alpha_ch = []
all_beta_ch  = []
all_hbo_ch   = []   # shape per entry: (36,)
all_hbr_ch   = []
all_hbt_ch   = []   # HbT = HbO + HbR  (Total Hemoglobin)

# Global sequence collectors (retaining time dimension for sequence models)
all_delta_seq = []  # shape per entry: (30, 30) (time_steps, channels)
all_theta_seq = []
all_alpha_seq = []
all_beta_seq  = []
all_hbo_seq   = []  # shape per entry: (30, 36)
all_hbr_seq   = []
all_hbt_seq   = []

all_labels     = []   # 'Task' or 'Rest'
all_subject_ids = []  # int subject number (1-29) - one entry per window, for LOSO / group CV
all_session_ids = []  # int MA session number 1/2/3 (= raw sessions 2/4/6) - one entry per window

# Per-session window counters (Session 1 = 1st MA, Session 2 = 2nd MA, Session 3 = 3rd MA)
session_task = {1: 0, 2: 0, 3: 0}
session_rest = {1: 0, 2: 0, 3: 0}

# Trial sizes at fNIRS rate (10 Hz)
trial_size = int(RAW_TRIAL_SEC * FNIRS_SFREQ)  # 270 samples - physical cycle stride in raw arrays
inst_size  = int(INST_SEC      * FNIRS_SFREQ)  #  20 samples = 2s instruction (skip)
task_size  = int(TASK_SEC      * FNIRS_SFREQ)  # 100 samples = 10s task period
rest_size  = int(REST_SEC      * FNIRS_SFREQ)  # 100 samples = 10s rest period
# TRIAL_SEC = 22 s (2+10+10) is the effective trial duration extracted per cycle.

for i in range(1, 26):
    key = f'subject {i}'
    if key not in aligned:
        continue

    delta_data = aligned[key]['delta']
    theta_data = aligned[key]['theta']
    alpha_data = aligned[key]['alpha']
    beta_data  = aligned[key]['beta']
    hbo_data   = aligned[key]['hbo']
    hbr_data   = aligned[key]['hbr']

    n_trials = hbo_data.shape[1] // trial_size

    # Per-subject collectors (normalized separately)
    subj_delta, subj_theta = [], []
    subj_alpha, subj_beta  = [], []
    subj_hbo,   subj_hbr   = [], []
    subj_hbt,   subj_labels = [], []
    subj_task_count = 0
    subj_rest_count = 0

    # Sequence collectors (not averaged)
    subj_delta_seq, subj_theta_seq = [], []
    subj_alpha_seq, subj_beta_seq  = [], []
    subj_hbo_seq,   subj_hbr_seq   = [], []
    subj_hbt_seq = []

    trials_per_session = max(1, n_trials // 3)  # assume 3 equal MA sessions

    for t_idx in range(n_trials):
        sess_num = min(t_idx // trials_per_session + 1, 3)  # 1, 2, or 3
        rep_start  = t_idx * trial_size
        task_start = rep_start + inst_size            # skip 2s instruction
        task_end   = task_start + task_size           # end of 10s task
        rest_start = task_end
        rest_end   = rest_start + rest_size           # end of 10s rest (matching 10s task)

        # -- Task portion (10s after instruction) ----------------------------
        delta_blk = delta_data[:, task_start : task_end]   # (30, 100 samples)
        theta_blk = theta_data[:, task_start : task_end]
        alpha_blk = alpha_data[:, task_start : task_end]
        beta_blk  = beta_data[:,  task_start : task_end]
        hbo_blk   = hbo_data[:,   task_start : task_end]   # (36, 100 samples)
        hbr_blk   = hbr_data[:,   task_start : task_end]
        hbt_blk   = hbo_blk + hbr_blk
        label     = 'Task'

        # Apply sliding window across the 8-second block
        windows     = sliding_windows(delta_blk, theta_blk, alpha_blk,
                                      beta_blk, hbo_blk, hbr_blk)

        # Compute HbT windows using the same stride as the other modalities
        stride_s    = int((WIN_SEC - OVERLAP_SEC) * FNIRS_SFREQ)  # 10 samples
        win_s       = int(WIN_SEC * FNIRS_SFREQ)                   # 30 samples
        hbt_windows = [hbt_blk[:, k * stride_s : k * stride_s + win_s]
                       for k in range(len(windows['hbo']))]

        for de_w, th_w, al_w, be_w, hbo_w, hbr_w, hbt_w in zip(
                windows['delta'], windows['theta'], windows['alpha'],
                windows['beta'],  windows['hbo'],   windows['hbr'],
                hbt_windows):

            # Channel mean over time -> one feature value per channel per window
            subj_delta.append(np.mean(de_w,  axis=1))   # (30,)
            subj_theta.append(np.mean(th_w,  axis=1))
            subj_alpha.append(np.mean(al_w,  axis=1))
            subj_beta.append( np.mean(be_w,  axis=1))
            subj_hbo.append(  np.mean(hbo_w, axis=1))   # (36,)
            subj_hbr.append(  np.mean(hbr_w, axis=1))
            subj_hbt.append(  np.mean(hbt_w, axis=1))   # (36,)
            subj_labels.append(label)
            all_subject_ids.append(i)
            all_session_ids.append(sess_num)
            subj_task_count += 1
            session_task[sess_num] += 1

            # Store full sequence (time steps intact) for sequence models
            subj_delta_seq.append(de_w.T)
            subj_theta_seq.append(th_w.T)
            subj_alpha_seq.append(al_w.T)
            subj_beta_seq.append(be_w.T)
            subj_hbo_seq.append(hbo_w.T)
            subj_hbr_seq.append(hbr_w.T)
            subj_hbt_seq.append(hbt_w.T)

        # -- Rest portion (10s after task) 
        delta_blk = delta_data[:, rest_start : rest_end]
        theta_blk = theta_data[:, rest_start : rest_end]
        alpha_blk = alpha_data[:, rest_start : rest_end]
        beta_blk  = beta_data[:,  rest_start : rest_end]
        hbo_blk   = hbo_data[:,   rest_start : rest_end]
        hbr_blk   = hbr_data[:,   rest_start : rest_end]
        hbt_blk   = hbo_blk + hbr_blk
        label     = 'Rest'

        windows_rest = sliding_windows(delta_blk, theta_blk, alpha_blk,
                                       beta_blk, hbo_blk, hbr_blk)

        hbt_windows_rest = [hbt_blk[:, k * stride_s : k * stride_s + win_s]
                            for k in range(len(windows_rest['hbo']))]

        for de_w, th_w, al_w, be_w, hbo_w, hbr_w, hbt_w in zip(
                windows_rest['delta'], windows_rest['theta'], windows_rest['alpha'],
                windows_rest['beta'],  windows_rest['hbo'],   windows_rest['hbr'],
                hbt_windows_rest):

            subj_delta.append(np.mean(de_w,  axis=1))
            subj_theta.append(np.mean(th_w,  axis=1))
            subj_alpha.append(np.mean(al_w,  axis=1))
            subj_beta.append( np.mean(be_w,  axis=1))
            subj_hbo.append(  np.mean(hbo_w, axis=1))
            subj_hbr.append(  np.mean(hbr_w, axis=1))
            subj_hbt.append(  np.mean(hbt_w, axis=1))
            subj_labels.append(label)
            all_subject_ids.append(i)
            all_session_ids.append(sess_num)
            subj_rest_count += 1
            session_rest[sess_num] += 1

            # Store full sequence for sequence models
            subj_delta_seq.append(de_w.T)
            subj_theta_seq.append(th_w.T)
            subj_alpha_seq.append(al_w.T)
            subj_beta_seq.append(be_w.T)
            subj_hbo_seq.append(hbo_w.T)
            subj_hbr_seq.append(hbr_w.T)
            subj_hbt_seq.append(hbt_w.T)

    # Defer StandardScaler fitting until inside each CV fold to prevent data leakage.
    # Collected features here are raw channel-mean vectors and raw time sequences.
    all_delta_ch.extend(subj_delta)
    all_theta_ch.extend(subj_theta)
    all_alpha_ch.extend(subj_alpha)
    all_beta_ch.extend( subj_beta)
    all_hbo_ch.extend(  subj_hbo)
    all_hbr_ch.extend(  subj_hbr)
    all_hbt_ch.extend(  subj_hbt)

    all_delta_seq.extend(subj_delta_seq)
    all_theta_seq.extend(subj_theta_seq)
    all_alpha_seq.extend(subj_alpha_seq)
    all_beta_seq.extend( subj_beta_seq)
    all_hbo_seq.extend(  subj_hbo_seq)
    all_hbr_seq.extend(  subj_hbr_seq)
    all_hbt_seq.extend(  subj_hbt_seq)

    all_labels.extend(subj_labels)

    print(f"  Subject {i:02d}: {n_trials} trials | "
          f"Task: {subj_task_count} windows | "
          f"Rest: {subj_rest_count} windows | "
          f"Total: {len(subj_labels)} windows")

# Convert lists to NumPy arrays
all_delta_ch = np.array(all_delta_ch)   # (n_windows, 30)
all_theta_ch = np.array(all_theta_ch)
all_alpha_ch = np.array(all_alpha_ch)
all_beta_ch  = np.array(all_beta_ch)
all_hbo_ch   = np.array(all_hbo_ch)     # (n_windows, 36)
all_hbr_ch   = np.array(all_hbr_ch)
all_hbt_ch   = np.array(all_hbt_ch)     # (n_windows, 36)  HbT = HbO + HbR

# Sequence arrays (time dimension intact)
all_delta_seq = np.array(all_delta_seq, dtype=np.float32)  # (n_windows, 30, 30)
all_theta_seq = np.array(all_theta_seq, dtype=np.float32)
all_alpha_seq = np.array(all_alpha_seq, dtype=np.float32)
all_beta_seq  = np.array(all_beta_seq,  dtype=np.float32)
all_hbo_seq   = np.array(all_hbo_seq,   dtype=np.float32)  # (n_windows, 30, 36)
all_hbr_seq   = np.array(all_hbr_seq,   dtype=np.float32)
all_hbt_seq   = np.array(all_hbt_seq,   dtype=np.float32)

y_str = np.array(all_labels)            # string labels: 'Task' / 'Rest'
le    = LabelEncoder()
y_enc = le.fit_transform(y_str)         # numeric labels: 0 / 1

subject_ids = np.array(all_subject_ids)  # (n_windows,) int subject number, for LOSO / group CV
session_ids = np.array(all_session_ids)  # (n_windows,) int 1/2/3 = raw sessions 2/4/6 (for per-session analysis)

print(f"\nFeature extraction complete")
print(f"Total windows  : {len(y_str)}")

if len(y_str) == 0:
    print("\n[ERROR] No windows were extracted!")
    print("Likely causes:")
    print("  1. fNIRS files not found in FNIRS_DIR - check the path:")
    print(f"     {FNIRS_DIR}")
    print("  2. Folder names don't match 'subject 01', 'subject 02', ...")
    print("  3. 'aligned' dict is empty - no subject had both EEG + fNIRS")
    print(f"aligned dict has {len(aligned)} subjects: {list(aligned.keys())}")
    print(f"all_subjects dict has {len(all_subjects)} subjects: {list(all_subjects.keys())}")
    raise SystemExit("Fix the data paths above and re-run.")

print(f"EEG channels   : {all_delta_ch.shape[1] if all_delta_ch.ndim == 2 else all_delta_ch.shape[0]}  (per band)")
print(f"fNIRS channels : {all_hbo_ch.shape[1]   if all_hbo_ch.ndim   == 2 else all_hbo_ch.shape[0]}  (per signal)")
n_task = np.sum(y_str == 'Task')
n_rest = np.sum(y_str == 'Rest')
pct_task = 100.0 * n_task / len(y_str)
pct_rest = 100.0 * n_rest / len(y_str)
print(f"Task windows   : {n_task}  ({pct_task:.1f}%)")
print(f"Rest windows   : {n_rest}  ({pct_rest:.1f}%)")

# -- Per-Session Breakdown --
print()
for s in [1, 2, 3]:
    s_total = session_task[s] + session_rest[s]
    print(f"Session {s}  - Task : {session_task[s]}  |  Rest : {session_rest[s]}  |  Total : {s_total}")

# 
#  SECTION 6 - TREE CLASSIFICATION (CCA + Scaler INSIDE CV fold)

eeg_bands_raw = {
    'delta': all_delta_ch,    # (n_windows, 30)
    'theta': all_theta_ch,
    'alpha': all_alpha_ch,
    'beta' : all_beta_ch,
}
nirs_signals_raw = {
    'hbo': all_hbo_ch,        # (n_windows, 36)
    'hbr': all_hbr_ch,
    'hbt': all_hbt_ch,
}

# Raw sequence (pre-CCA) feature dicts - indexed by modality name (time steps intact)
eeg_bands_raw_seq = {
    'delta': all_delta_seq,   # (n_windows, 30, 30)
    'theta': all_theta_seq,
    'alpha': all_alpha_seq,
    'beta' : all_beta_seq,
}
nirs_signals_raw_seq = {
    'hbo': all_hbo_seq,       # (n_windows, 30, 36)
    'hbr': all_hbr_seq,
    'hbt': all_hbt_seq,
}

# 12 CCA pair definitions  (eeg_key, nirs_key)
CCA_PAIR_DEFS = [
    ('delta', 'hbo'), ('delta', 'hbr'), ('delta', 'hbt'),
    ('theta', 'hbo'), ('theta', 'hbr'), ('theta', 'hbt'),
    ('alpha', 'hbo'), ('alpha', 'hbr'), ('alpha', 'hbt'),
    ('beta',  'hbo'), ('beta',  'hbr'), ('beta',  'hbt'),
]


DEFAULT_RF_PARAMS = dict(
    n_estimators=300, max_depth=15, min_samples_leaf=2,
    max_features='sqrt', random_state=42, n_jobs=-1)

DEFAULT_XGB_PARAMS = dict(
    n_estimators=300, max_depth=8, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric='logloss', random_state=42, n_jobs=-1)


def resolve_cca_n_components(n_eeg_ch, n_nirs_ch, n_components=N_CCA_COMP):
    """Select min(n_eeg_ch, n_nirs_ch) when n_components is None, else safely clamp."""
    max_comp = min(int(n_eeg_ch), int(n_nirs_ch))
    if n_components is None:
        return max_comp
    return min(int(n_components), max_comp)


def _make_clf(clf_name, params):
    if clf_name == 'RF':
        return RandomForestClassifier(**params)
    else:
        return XGBClassifier(**params)


def fuse_features(tr_eeg, te_eeg, tr_nirs, te_nirs, pair_defs,
                   fusion_method='cca', n_components=N_CCA_COMP):
    
    if fusion_method == 'concat':
        tr_blocks, te_blocks = [], []
        seen = set()
        for eeg_key, nirs_key in pair_defs:
            for key, tr_dict, te_dict in [(eeg_key, tr_eeg, te_eeg), (nirs_key, tr_nirs, te_nirs)]:
                if key in seen:
                    continue
                seen.add(key)
                scaler = StandardScaler()
                tr_s = scaler.fit_transform(tr_dict[key])
                te_s = scaler.transform(te_dict[key])
                tr_blocks.append(tr_s)
                te_blocks.append(te_s)
        X_tr = np.hstack(tr_blocks).astype(np.float32)
        X_te = np.hstack(te_blocks).astype(np.float32)
        return X_tr, X_te

    # 'cca' fusion 
    eeg_scalers  = {k: StandardScaler().fit(v) for k, v in tr_eeg.items()}
    nirs_scalers = {k: StandardScaler().fit(v) for k, v in tr_nirs.items()}
    tr_eeg_s  = {k: eeg_scalers[k].transform(v)  for k, v in tr_eeg.items()}
    te_eeg_s  = {k: eeg_scalers[k].transform(v)  for k, v in te_eeg.items()}
    tr_nirs_s = {k: nirs_scalers[k].transform(v) for k, v in tr_nirs.items()}
    te_nirs_s = {k: nirs_scalers[k].transform(v) for k, v in te_nirs.items()}

    tr_fused, te_fused = [], []
    for eeg_key, nirs_key in pair_defs:
        n_comp = resolve_cca_n_components(
            tr_eeg_s[eeg_key].shape[1], tr_nirs_s[nirs_key].shape[1], n_components)
        cca = CCA(n_components=n_comp, max_iter=1000)
        eeg_tr, nirs_tr = cca.fit_transform(tr_eeg_s[eeg_key], tr_nirs_s[nirs_key])
        eeg_te, nirs_te = cca.transform(te_eeg_s[eeg_key],     te_nirs_s[nirs_key])
        tr_fused.append(np.hstack([eeg_tr, nirs_tr]))
        te_fused.append(np.hstack([eeg_te, nirs_te]))

    X_tr = np.hstack(tr_fused).astype(np.float32)
    X_te = np.hstack(te_fused).astype(np.float32)
    return X_tr, X_te


def run_kfold_with_cca_fixed(eeg_dict, nirs_dict, pair_defs, y_labels, y_encoded,
                              n_components=N_CCA_COMP, n_splits=N_SPLITS, clf_name='RF',
                              fusion_method='cca', rf_params=None, xgb_params=None,
                              cv_splitter=None, return_oof=False):
    
    rf_params  = rf_params  if rf_params  is not None else DEFAULT_RF_PARAMS
    xgb_params = xgb_params if xgb_params is not None else DEFAULT_XGB_PARAMS

    if cv_splitter is None:
        cv_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_metrics = {
        'accuracy'      : [],
        'precision'     : [],
        'recall'        : [],
        'f1'            : [],
        'train_accuracy': [],
    }

    n_total = len(y_labels)
    oof_pred = np.full(n_total, -1, dtype=int)
    oof_mask = np.zeros(n_total, dtype=bool)

    for fold, (train_idx, test_idx) in enumerate(cv_splitter.split(np.arange(n_total), y_labels), start=1):
        # -- Step 1: split raw features 
        tr_eeg  = {k: v[train_idx] for k, v in eeg_dict.items()}
        te_eeg  = {k: v[test_idx]  for k, v in eeg_dict.items()}
        tr_nirs = {k: v[train_idx] for k, v in nirs_dict.items()}
        te_nirs = {k: v[test_idx]  for k, v in nirs_dict.items()}

        # -- Step 2: fuse (scaler + CCA/concat fit on train only)
        X_tr, X_te = fuse_features(tr_eeg, te_eeg, tr_nirs, te_nirs, pair_defs,
                                    fusion_method=fusion_method, n_components=n_components)

        y_tr     = y_labels[train_idx]
        y_te     = y_labels[test_idx]
        y_tr_enc = y_encoded[train_idx]
        y_te_enc = y_encoded[test_idx]

        # -- Step 3: Train and evaluate classifier 
        if clf_name == 'RF':
            clf = _make_clf('RF', rf_params)
            clf.fit(X_tr, y_tr)
            y_pred       = clf.predict(X_te)
            y_train_pred = clf.predict(X_tr)
            y_true_te, y_true_tr = y_te, y_tr
            # Encode string predictions to 0/1 using the same str<->int
            # mapping as y_labels/y_encoded (assumes a consistent mapping
            # across the whole array, which holds since both come from the
            # same LabelEncoder fit upstream).
            _label_to_code = dict(zip(y_labels, y_encoded))
            y_pred_enc = np.array([_label_to_code.get(v, -1) for v in y_pred])

        else:    # XGBoost
            clf = _make_clf('XGB', xgb_params)
            clf.fit(X_tr, y_tr_enc)
            y_pred       = clf.predict(X_te)
            y_train_pred = clf.predict(X_tr)
            y_true_te, y_true_tr = y_te_enc, y_tr_enc
            y_pred_enc   = y_pred

        fold_metrics['accuracy'].append(accuracy_score(y_true_te, y_pred))
        fold_metrics['precision'].append(precision_score(y_true_te, y_pred, average='weighted'))
        fold_metrics['recall'].append(recall_score(y_true_te, y_pred, average='weighted'))
        fold_metrics['f1'].append(f1_score(y_true_te, y_pred, average='weighted'))
        fold_metrics['train_accuracy'].append(accuracy_score(y_true_tr, y_train_pred))

        if return_oof and y_pred_enc is not None:
            oof_pred[test_idx] = y_pred_enc
            oof_mask[test_idx] = True

    if return_oof:
        fold_metrics['oof_pred'] = oof_pred
        fold_metrics['oof_true'] = y_encoded
        fold_metrics['oof_mask'] = oof_mask

    return fold_metrics


def print_metrics(name, m):
    """Print a formatted results block for one classifier (K-Fold mean +/- std)."""
    acc_mean  = np.mean(m['accuracy'])
    acc_std   = np.std(m['accuracy'])
    prec_mean = np.mean(m['precision'])
    rec_mean  = np.mean(m['recall'])
    f1_mean   = np.mean(m['f1'])
    tr_mean   = np.mean(m['train_accuracy'])
    gap       = tr_mean - acc_mean
    print(f"\n  {name}")
    print(f"  {'Accuracy':<12}: {acc_mean:.4f} +/- {acc_std:.4f}")
    print(f"  {'Precision':<12}: {prec_mean:.4f}")
    print(f"  {'Recall':<12}: {rec_mean:.4f}")
    print(f"  {'F1-Score':<12}: {f1_mean:.4f}")
    print(f"  {'Train Acc':<12}: {tr_mean:.4f}  "
          f"(gap = {gap:.4f})")


#
#  SECTION 6.1 - GREEDY HYPERPARAMETER SEARCH (RF & XGBoost)
#
#  Coordinate-wise greedy search: tunes one hyperparameter at a time while
#  keeping others fixed at their current best, evaluated with 3-fold CV.
#  The selected hyperparameters are then evaluated with full N_SPLITS-fold CV
#  and LOSO below.

RF_GREEDY_GRID = [
    ('n_estimators',    [100, 200, 300, 500]),
    ('max_depth',       [8, 10, 15, 20, None]),
    ('min_samples_leaf',[1, 2, 4, 8]),
    ('max_features',    ['sqrt', 'log2', 0.5]),
]

XGB_GREEDY_GRID = [
    ('n_estimators',    [100, 200, 300, 500]),
    ('max_depth',       [4, 6, 8, 10]),
    ('learning_rate',   [0.01, 0.05, 0.1, 0.2]),
    ('subsample',       [0.6, 0.8, 1.0]),
]


def greedy_search_tree_params(eeg_dict, nirs_dict, pair_defs, y_labels, y_encoded,
                               clf_name='RF', base_params=None, grid=None,
                               search_splits=3, fusion_method='cca', verbose=True):
    """
    Forward greedy hyperparameter search for RF or XGBoost.

    For each hyperparameter (in the order given by `grid`), try every
    candidate value with all other hyperparameters fixed at their current
    best, score with `search_splits`-fold CV mean accuracy (leak-free:
    scaler/CCA refit per fold as usual), and keep the best value before
    moving to the next hyperparameter.

    Returns
    -------
    best_params : dict
    history     : list of (param_name, value, mean_cv_accuracy) tried, in order
    """
    base_params = dict(base_params or (DEFAULT_RF_PARAMS if clf_name == 'RF' else DEFAULT_XGB_PARAMS))
    grid = grid or (RF_GREEDY_GRID if clf_name == 'RF' else XGB_GREEDY_GRID)
    best_params = dict(base_params)
    history = []

    skf_search = StratifiedKFold(n_splits=search_splits, shuffle=True, random_state=42)

    for param_name, candidates in grid:
        best_val   = best_params[param_name]
        best_score = -1.0
        for val in candidates:
            trial_params = dict(best_params)
            trial_params[param_name] = val
            trial_rf  = trial_params if clf_name == 'RF'  else None
            trial_xgb = trial_params if clf_name == 'XGB' else None
            m = run_kfold_with_cca_fixed(
                eeg_dict, nirs_dict, pair_defs, y_labels, y_encoded,
                clf_name=clf_name, fusion_method=fusion_method,
                rf_params=trial_rf, xgb_params=trial_xgb,
                cv_splitter=skf_search)
            score = float(np.mean(m['accuracy']))
            history.append((param_name, val, score))
            if verbose:
                print(f"    [greedy:{clf_name}] {param_name}={val!r:<8} -> acc={score:.4f}")
            if score > best_score:
                best_score = score
                best_val   = val
        best_params[param_name] = best_val
        if verbose:
            print(f"    [greedy:{clf_name}] -> best {param_name} = {best_val!r} (acc={best_score:.4f})\n")

    return best_params, history


print(f"\n{'='*65}")
print("  SECTION 6.1: GREEDY HYPERPARAMETER SEARCH (RF & XGBoost)")
print("  (3-fold CV per candidate)")
print(f"{'='*65}")

print("\n[Greedy search] Random Forest ...")
best_rf_params, rf_search_history = greedy_search_tree_params(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_str, y_enc, clf_name='RF')

print("[Greedy search] XGBoost ...")
best_xgb_params, xgb_search_history = greedy_search_tree_params(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_str, y_enc, clf_name='XGB')

print(f"\n  Best RF  params : {best_rf_params}")
print(f"  Best XGB params : {best_xgb_params}")


print(f"\n{'='*65}")
print("  SECTION 6.2: TREE CLASSIFICATION (RF & XGBoost)")
print(f"  (CCA + Scaler fitted on train fold only - {N_SPLITS}-Fold CV)")
print(f"{'='*65}")

_n_cca_eff = resolve_cca_n_components(all_delta_ch.shape[1], all_hbo_ch.shape[1])
print(f"\n[Random Forest]  {N_SPLITS}-Fold cross-validation  "
      f"(n_cca = {_n_cca_eff} [min({all_delta_ch.shape[1]}, {all_hbo_ch.shape[1]})], 12 pairs, greedy-tuned params) ...")
rf_metrics = run_kfold_with_cca_fixed(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS,
    y_str, y_enc, clf_name='RF', rf_params=best_rf_params, return_oof=True)

print(f"\n[XGBoost]  {N_SPLITS}-Fold cross-validation  "
      f"(n_cca = {_n_cca_eff} [min({all_delta_ch.shape[1]}, {all_hbo_ch.shape[1]})], 12 pairs, greedy-tuned params) ...")
xgb_metrics = run_kfold_with_cca_fixed(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS,
    y_str, y_enc, clf_name='XGB', xgb_params=best_xgb_params, return_oof=True)

#  Results summary
print(f"\n{'='*55}")
print(f"  CLASSIFICATION RESULTS (Leak-Free, {N_SPLITS}-Fold CV, Mean +/- Std)")
print(f"{'='*55}")
print_metrics("Random Forest", rf_metrics)
print_metrics("XGBoost",       xgb_metrics)

print(f"\n  {'Metric':<15} {'Random Forest':>18} {'XGBoost':>18}")
print(f"  {'-'*51}")
for metric in ['accuracy', 'precision', 'recall', 'f1']:
    print(f"  {metric:<14}: "
          f"{np.mean(rf_metrics[metric]):>18.4f}  "
          f"{np.mean(xgb_metrics[metric]):>18.4f}")


#
#  SECTION 6.3 - K-FOLD SWEEP (k=5 and k=10)
#
#  Evaluates k=5 alongside the k=10 results above to verify stability
#  across fold counts without duplicating the k=10 run.

print(f"\n{'='*65}")
print("  SECTION 6.3: K-FOLD SWEEP (k = 5 and k = 10)")
print(f"{'='*65}")

print("\n  k = 5 ...")
rf_k5  = run_kfold_with_cca_fixed(eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS,
                                  y_str, y_enc, clf_name='RF',  n_splits=5,
                                  rf_params=best_rf_params)
xgb_k5 = run_kfold_with_cca_fixed(eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS,
                                  y_str, y_enc, clf_name='XGB', n_splits=5,
                                  xgb_params=best_xgb_params)
kfold_sweep_results = {
    5:  {'RF': rf_k5,      'XGB': xgb_k5},
    10: {'RF': rf_metrics, 'XGB': xgb_metrics},
}
for k, res in kfold_sweep_results.items():
    print(f"\n  k = {k:<2d}")
    print(f"    RF  : acc = {np.mean(res['RF']['accuracy']):.4f} +/- {np.std(res['RF']['accuracy']):.4f}   "
          f"f1 = {np.mean(res['RF']['f1']):.4f}")
    print(f"    XGB : acc = {np.mean(res['XGB']['accuracy']):.4f} +/- {np.std(res['XGB']['accuracy']):.4f}   "
          f"f1 = {np.mean(res['XGB']['f1']):.4f}")


#
#  SECTION 6.4 - LEAVE-ONE-SUBJECT-OUT CROSS-VALIDATION (LOSO)
#
#  Holds out all windows from one subject per fold using LeaveOneGroupOut
#  with subject_ids to measure cross-subject generalization.

from sklearn.model_selection import LeaveOneGroupOut

print(f"\n{'='*65}")
print("  SECTION 6.4: LEAVE-ONE-SUBJECT-OUT CROSS-VALIDATION (LOSO)")
print(f"  ({len(np.unique(subject_ids))} folds - one per subject)")
print(f"{'='*65}")

logo = LeaveOneGroupOut()


class _LOGOWrapper:
    """Adapts LeaveOneGroupOut (needs X, y, groups) to the (X, y)-only
    .split() signature expected by run_kfold_with_cca_fixed."""
    def __init__(self, groups):
        self.groups = groups

    def split(self, X, y):
        return logo.split(X, y, groups=self.groups)


print("\n  Running LOSO for Random Forest ...")
rf_loso = run_kfold_with_cca_fixed(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_str, y_enc,
    clf_name='RF', rf_params=best_rf_params, cv_splitter=_LOGOWrapper(subject_ids))

print("  Running LOSO for XGBoost ...")
xgb_loso = run_kfold_with_cca_fixed(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_str, y_enc,
    clf_name='XGB', xgb_params=best_xgb_params, cv_splitter=_LOGOWrapper(subject_ids))

print(f"\n  LOSO Results (mean +/- std across {len(np.unique(subject_ids))} held-out subjects)")
print(f"  {'Model':<15} {'Accuracy':>16} {'F1-Score':>10}")
print(f"  {'-'*43}")
print(f"  {'Random Forest':<15} {np.mean(rf_loso['accuracy']):>8.4f}+/-{np.std(rf_loso['accuracy']):.4f}  "
      f"{np.mean(rf_loso['f1']):>10.4f}")
print(f"  {'XGBoost':<15} {np.mean(xgb_loso['accuracy']):>8.4f}+/-{np.std(xgb_loso['accuracy']):.4f}  "
      f"{np.mean(xgb_loso['f1']):>10.4f}")


#
#  SECTION 6.5 - SESSION-WISE ANALYSIS (raw sessions 2, 4, 6)
#
#  Breaks out-of-fold predictions down by Mental-Arithmetic session
#  (internal indices 1/2/3 correspond to raw recording sessions 2, 4, 6).

RAW_SESSION_NUMBER = {1: 2, 2: 4, 3: 6}   # internal MA index -> raw session index

print(f"\n{'='*65}")
print("  SECTION 6.5: SESSION-WISE ANALYSIS (Session 2, Session 4, Session 6)")
print(f"{'='*65}")


def session_wise_breakdown(name, metrics):
    if 'oof_pred' not in metrics:
        print(f"  [{name}] no out-of-fold predictions collected - skipping.")
        return
    mask_valid = metrics['oof_mask']
    print(f"\n  {name}")
    print(f"  {'Session':<12} {'Raw idx':>8} {'n windows':>10} {'Accuracy':>10} {'F1':>8}")
    print(f"  {'-'*52}")
    for internal_sess in (1, 2, 3):
        sel = mask_valid & (session_ids == internal_sess)
        if sel.sum() == 0:
            continue
        acc = accuracy_score(metrics['oof_true'][sel], metrics['oof_pred'][sel])
        f1  = f1_score(metrics['oof_true'][sel], metrics['oof_pred'][sel], average='weighted', zero_division=0)
        print(f"  Session {internal_sess:<4} {RAW_SESSION_NUMBER[internal_sess]:>8d} "
              f"{sel.sum():>10d} {acc:>10.4f} {f1:>8.4f}")


session_wise_breakdown("Random Forest", rf_metrics)
session_wise_breakdown("XGBoost", xgb_metrics)


#
#  SECTION 6.6 - FUSION METHOD CROSS-CHECK (CCA vs. plain concatenation)
#
#  Compares CCA fusion against a concatenation baseline under identical
#  CV folds and hyperparameters.

print(f"\n{'='*65}")
print("  SECTION 6.6: FUSION METHOD CROSS-CHECK (CCA vs. Concatenation)")
print(f"{'='*65}")

print("\n  Running concat-fusion baseline (Random Forest) ...")
rf_concat = run_kfold_with_cca_fixed(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_str, y_enc,
    clf_name='RF', rf_params=best_rf_params, fusion_method='concat')

print("  Running concat-fusion baseline (XGBoost) ...")
xgb_concat = run_kfold_with_cca_fixed(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_str, y_enc,
    clf_name='XGB', xgb_params=best_xgb_params, fusion_method='concat')

print(f"\n  {'Model':<15} {'Fusion':<12} {'Accuracy':>10} {'F1-Score':>10}")
print(f"  {'-'*49}")
print(f"  {'Random Forest':<15} {'CCA':<12} {np.mean(rf_metrics['accuracy']):>10.4f} {np.mean(rf_metrics['f1']):>10.4f}")
print(f"  {'Random Forest':<15} {'Concat':<12} {np.mean(rf_concat['accuracy']):>10.4f} {np.mean(rf_concat['f1']):>10.4f}")
print(f"  {'XGBoost':<15} {'CCA':<12} {np.mean(xgb_metrics['accuracy']):>10.4f} {np.mean(xgb_metrics['f1']):>10.4f}")
print(f"  {'XGBoost':<15} {'Concat':<12} {np.mean(xgb_concat['accuracy']):>10.4f} {np.mean(xgb_concat['f1']):>10.4f}")


#
#  SECTION 7 - DEEP LEARNING SEQUENCE MODELS (Bi-LSTM & 2D CNN)
#
#  Evaluated with N_SPLITS-Fold CV; StandardScaler and CCA are fitted on
#  each training fold only.

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _scale_3d_on_train(seq_full, train_idx, val_idx):
    """Fit a StandardScaler on the train split of a (n_windows, T, C) array
    (flattened over windows*time so each channel gets its own scale) and
    apply it to both train and val. No test/val statistics are used."""
    n_win, n_steps, n_ch = seq_full.shape
    scaler = StandardScaler()
    tr_flat = seq_full[train_idx].reshape(-1, n_ch)
    scaler.fit(tr_flat)
    tr_scaled = scaler.transform(tr_flat).reshape(len(train_idx), n_steps, n_ch)
    va_flat = seq_full[val_idx].reshape(-1, n_ch)
    va_scaled = scaler.transform(va_flat).reshape(len(val_idx), n_steps, n_ch)
    return tr_scaled, va_scaled


def build_fused_features_for_lstm(eeg_dict, nirs_dict, pair_defs, train_idx, val_idx,
                                   n_components=N_CCA_COMP, fusion_method='cca'):
    """
    Build fused sequence feature matrices for the train and val splits.
    StandardScaler (and, for 'cca', CCA) is fitted on train_idx only and
    applied to train and val - no leakage from the val split.

    fusion_method:
      'cca'    - CCA-fuse each (band, signal) pair (fit on train-fold
                 per-window time-means), plus the raw (per-fold-scaled)
                 band/signal sequences appended alongside.
      'concat' - Skip CCA entirely; just scale each raw band/signal
                 sequence on the train fold and concatenate them. Used by
                 the fusion cross-check for the DL models.
    """
    if fusion_method == 'concat':
        tr_blocks, va_blocks = [], []
        for k in ['delta', 'theta', 'alpha', 'beta']:
            tr_s, va_s = _scale_3d_on_train(eeg_dict[k], train_idx, val_idx)
            tr_blocks.append(tr_s)
            va_blocks.append(va_s)
        for k in ['hbo', 'hbr', 'hbt']:
            tr_s, va_s = _scale_3d_on_train(nirs_dict[k], train_idx, val_idx)
            tr_blocks.append(tr_s)
            va_blocks.append(va_s)
        X_tr = np.concatenate(tr_blocks, axis=2).astype(np.float32)
        X_va = np.concatenate(va_blocks, axis=2).astype(np.float32)
        return X_tr, X_va

    # -- 'cca' fusion -----------------------------------------------------
    # Scale each modality's raw sequence on the train fold first (fit on
    # train only), THEN compute per-window time-means for CCA fitting.
    eeg_scaled_tr, eeg_scaled_va = {}, {}
    for k, v in eeg_dict.items():
        eeg_scaled_tr[k], eeg_scaled_va[k] = _scale_3d_on_train(v, train_idx, val_idx)
    nirs_scaled_tr, nirs_scaled_va = {}, {}
    for k, v in nirs_dict.items():
        nirs_scaled_tr[k], nirs_scaled_va[k] = _scale_3d_on_train(v, train_idx, val_idx)

    eeg_train_mean  = {k: np.mean(v, axis=1) for k, v in eeg_scaled_tr.items()}
    nirs_train_mean = {k: np.mean(v, axis=1) for k, v in nirs_scaled_tr.items()}

    fused_tr_blocks = []
    fused_va_blocks = []

    for eeg_key, nirs_key in pair_defs:
        n_tr, n_steps, n_ch_eeg  = eeg_scaled_tr[eeg_key].shape
        n_va                     = eeg_scaled_va[eeg_key].shape[0]
        n_ch_nirs                = nirs_scaled_tr[nirs_key].shape[2]
        n_comp = resolve_cca_n_components(n_ch_eeg, n_ch_nirs, n_components)

        cca = CCA(n_components=n_comp, max_iter=1000)

        # Fit CCA on the averaged, already-train-scaled windows only
        cca.fit(eeg_train_mean[eeg_key], nirs_train_mean[nirs_key])

        eeg_tr_flat  = eeg_scaled_tr[eeg_key].reshape(-1, n_ch_eeg)
        eeg_va_flat  = eeg_scaled_va[eeg_key].reshape(-1, n_ch_eeg)
        nirs_tr_flat = nirs_scaled_tr[nirs_key].reshape(-1, n_ch_nirs)
        nirs_va_flat = nirs_scaled_va[nirs_key].reshape(-1, n_ch_nirs)

        eeg_proj_tr, nirs_proj_tr = cca.transform(eeg_tr_flat, nirs_tr_flat)
        eeg_proj_va, nirs_proj_va = cca.transform(eeg_va_flat, nirs_va_flat)

        fused_tr = np.concatenate([
            eeg_proj_tr.reshape(n_tr, n_steps, n_comp),
            nirs_proj_tr.reshape(n_tr, n_steps, n_comp)], axis=2)
        fused_va = np.concatenate([
            eeg_proj_va.reshape(n_va, n_steps, n_comp),
            nirs_proj_va.reshape(n_va, n_steps, n_comp)], axis=2)

        fused_tr_blocks.append(fused_tr)
        fused_va_blocks.append(fused_va)

    # Include the (train-fold-scaled) raw temporal sequences alongside CCA features
    raw_tr_blocks = [eeg_scaled_tr[k] for k in ['delta', 'theta', 'alpha', 'beta']]
    raw_tr_blocks += [nirs_scaled_tr[k] for k in ['hbo', 'hbr', 'hbt']]
    raw_va_blocks = [eeg_scaled_va[k] for k in ['delta', 'theta', 'alpha', 'beta']]
    raw_va_blocks += [nirs_scaled_va[k] for k in ['hbo', 'hbr', 'hbt']]

    X_tr = np.concatenate(fused_tr_blocks + raw_tr_blocks, axis=2).astype(np.float32)
    X_va = np.concatenate(fused_va_blocks + raw_va_blocks, axis=2).astype(np.float32)

    return X_tr, X_va



class LSTMHead(nn.Module):
    """Bidirectional LSTM classifier head with pooling over window sequences."""
    def __init__(self, n_features, hidden_size=128, num_layers=2, dropout=0.4):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True,
                            bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        out_dim = hidden_size * 2
        # Combine mean pooling, max pooling, and last step representation
        self.classifier = nn.Sequential(
            nn.Linear(out_dim * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        out, _ = self.lstm(x)  # (batch, seq_len, out_dim)
        mean_pool = torch.mean(out, dim=1)
        max_pool, _ = torch.max(out, dim=1)
        last_step = out[:, -1, :]
        combined = torch.cat([mean_pool, max_pool, last_step], dim=1)
        return self.classifier(combined)


class CNN2DSeqHead(nn.Module):
    """2D Convolutional Neural Network classifier head for spatiotemporal (feature x time) sequences."""
    def __init__(self, dropout=0.4):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout / 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 2, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        # x: (batch, seq_len, n_features) -> (batch, 1, n_features, seq_len) for Conv2d
        x = x.permute(0, 2, 1).unsqueeze(1)
        out = self.conv_blocks(x)  # (batch, 128, H', W')
        mean_pool = torch.mean(out, dim=(2, 3))
        max_pool = torch.amax(out, dim=(2, 3))
        combined = torch.cat([mean_pool, max_pool], dim=1)
        return self.classifier(combined)


def _train_dl_model(model, X_tr_np, y_tr_np, X_va_np, y_va_np,
                    epochs=60, batch_size=64, lr=1e-3, weight_decay=1e-3):
    """Shared training loop for PyTorch sequence models (LSTM, CNN) with checkpointing."""
    X_tr = torch.from_numpy(np.ascontiguousarray(X_tr_np, dtype=np.float32))
    X_va = torch.from_numpy(np.ascontiguousarray(X_va_np, dtype=np.float32))
    y_tr = torch.tensor(y_tr_np, dtype=torch.long)
    y_va = torch.tensor(y_va_np, dtype=torch.long)

    model     = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()
    loader    = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=batch_size * 2, shuffle=False)

    def _predict_val():
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in va_loader:
                preds.append(model(xb.to(DEVICE)).argmax(dim=1).cpu().numpy())
        return np.concatenate(preds)

    best_acc   = -1.0
    best_state = None
    y_va_true  = y_va.numpy()

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        va_pred = _predict_val()
        acc     = accuracy_score(y_va_true, va_pred)
        if acc > best_acc:
            best_acc   = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    va_pred = _predict_val()

    result = {
        'accuracy' : accuracy_score(y_va_true, va_pred),
        'precision': precision_score(y_va_true, va_pred, average='weighted', zero_division=0),
        'recall'   : recall_score(y_va_true, va_pred, average='weighted', zero_division=0),
        'f1'       : f1_score(y_va_true, va_pred, average='weighted', zero_division=0),
        'val_pred' : va_pred,
    }
    del model, optimizer, scheduler
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return result


DEFAULT_LSTM_PARAMS = dict(hidden_size=128, num_layers=2, dropout=0.4,
                            epochs=60, batch_size=64, lr=1e-3, weight_decay=1e-3)
DEFAULT_CNN_PARAMS  = dict(dropout=0.4,
                            epochs=60, batch_size=64, lr=1e-3, weight_decay=1e-3)


def train_lstm_head(X_tr_np, y_tr_np, X_va_np, y_va_np, params=None):
    """Train the Bidirectional LSTM head with scheduler and validation checkpointing."""
    p = dict(DEFAULT_LSTM_PARAMS)
    if params:
        p.update(params)
    model = LSTMHead(n_features=X_tr_np.shape[2], hidden_size=p['hidden_size'],
                      num_layers=p['num_layers'], dropout=p['dropout'])
    return _train_dl_model(model, X_tr_np, y_tr_np, X_va_np, y_va_np,
                            epochs=p['epochs'], batch_size=p['batch_size'],
                            lr=p['lr'], weight_decay=p['weight_decay'])


def train_cnn_head(X_tr_np, y_tr_np, X_va_np, y_va_np, params=None):
    """Train the 2D Convolutional Neural Network head on spatiotemporal sequences."""
    p = dict(DEFAULT_CNN_PARAMS)
    if params:
        p.update(params)
    model = CNN2DSeqHead(dropout=p['dropout'])
    return _train_dl_model(model, X_tr_np, y_tr_np, X_va_np, y_va_np,
                            epochs=p['epochs'], batch_size=p['batch_size'],
                            lr=p['lr'], weight_decay=p['weight_decay'])


def run_kfold_dl(eeg_seq_dict, nirs_seq_dict, pair_defs, y_encoded,
                 n_splits=N_SPLITS, model_type='lstm', fusion_method='cca',
                 model_params=None, cv_splitter=None, return_oof=False,
                 y_for_split=None):
    """
    K-Fold cross-validation for DL models (LSTM / 2D CNN) using fused sequences.
    CCA and StandardScaler are fitted on each training fold only.

    Parameters
    ----------
    eeg_seq_dict   : dict {band_key: ndarray (n_windows, time_steps, n_eeg_ch)}
    nirs_seq_dict  : dict {signal_key: ndarray (n_windows, time_steps, n_nirs_ch)}
    pair_defs      : list [(eeg_key, nirs_key), ...]
    y_encoded      : ndarray of int  (0 / 1)
    model_type     : 'lstm' or 'cnn'
    fusion_method  : 'cca' or 'concat'
    model_params   : dict of architecture/training hyperparameter overrides
                      (for greedy search); defaults to DEFAULT_LSTM_PARAMS /
                      DEFAULT_CNN_PARAMS
    cv_splitter    : optional pre-built splitter with .split(X, y); defaults
                      to KFold(n_splits, shuffle=True, random_state=42).
                      Pass a LeaveOneGroupOut-based wrapper for LOSO.
    return_oof     : if True, also collect out-of-fold predictions (for
                      session-wise breakdowns)

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1
                    each a list of per-fold scores
    """
    if cv_splitter is None:
        cv_splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_for_split = y_for_split if y_for_split is not None else y_encoded

    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    n_total = len(y_encoded)
    oof_pred = np.full(n_total, -1, dtype=int)
    oof_mask = np.zeros(n_total, dtype=bool)

    for fold, (train_idx, val_idx) in enumerate(cv_splitter.split(np.arange(n_total), y_for_split), start=1):
        X_tr, X_va = build_fused_features_for_lstm(
            eeg_seq_dict, nirs_seq_dict, pair_defs, train_idx, val_idx,
            fusion_method=fusion_method)
        y_tr = y_encoded[train_idx]
        y_va = y_encoded[val_idx]

        if model_type == 'lstm':
            m = train_lstm_head(X_tr, y_tr, X_va, y_va, params=model_params)
        else:
            m = train_cnn_head(X_tr, y_tr, X_va, y_va, params=model_params)

        if return_oof:
            oof_pred[val_idx] = m['val_pred']
            oof_mask[val_idx] = True

        for key in fold_metrics:
            fold_metrics[key].append(m[key])

    if return_oof:
        fold_metrics['oof_pred'] = oof_pred
        fold_metrics['oof_true'] = y_encoded
        fold_metrics['oof_mask'] = oof_mask

    return fold_metrics


#
#  SECTION 7.1 - GREEDY HYPERPARAMETER SEARCH (LSTM & 2D CNN)
#
#  Coordinate-wise greedy search on a single held-out split with a reduced
#  epoch budget before full N_SPLITS-fold evaluation.

LSTM_GREEDY_GRID = [
    ('hidden_size', [64, 128, 256]),
    ('dropout',     [0.2, 0.4, 0.5]),
    ('lr',          [3e-4, 1e-3, 3e-3]),
]

CNN_GREEDY_GRID = [
    ('dropout',     [0.2, 0.4, 0.5]),
    ('lr',          [3e-4, 1e-3, 3e-3]),
    ('weight_decay',[1e-4, 1e-3, 1e-2]),
]

SEARCH_EPOCHS = 15   # reduced epoch budget for the search phase only


def greedy_search_dl_params(eeg_seq_dict, nirs_seq_dict, pair_defs, y_encoded,
                             train_idx, val_idx, model_type='lstm',
                             base_params=None, grid=None, verbose=True):
    """
    Forward greedy hyperparameter search for the LSTM or CNN head, scored
    on ONE fixed train/val split with a reduced epoch budget (fast) rather
    than full K-Fold CV (expensive) - consistent with the same
    coordinate-wise greedy strategy used for RF/XGBoost.
    """
    base_params = dict(base_params or (DEFAULT_LSTM_PARAMS if model_type == 'lstm' else DEFAULT_CNN_PARAMS))
    base_params['epochs'] = SEARCH_EPOCHS
    grid = grid or (LSTM_GREEDY_GRID if model_type == 'lstm' else CNN_GREEDY_GRID)
    best_params = dict(base_params)
    history = []

    X_tr, X_va = build_fused_features_for_lstm(eeg_seq_dict, nirs_seq_dict, pair_defs, train_idx, val_idx)
    y_tr, y_va = y_encoded[train_idx], y_encoded[val_idx]

    for param_name, candidates in grid:
        best_val, best_score = best_params[param_name], -1.0
        for val in candidates:
            trial = dict(best_params)
            trial[param_name] = val
            if model_type == 'lstm':
                m = train_lstm_head(X_tr, y_tr, X_va, y_va, params=trial)
            else:
                m = train_cnn_head(X_tr, y_tr, X_va, y_va, params=trial)
            score = m['accuracy']
            history.append((param_name, val, score))
            if verbose:
                print(f"    [greedy:{model_type.upper()}] {param_name}={val!r:<8} -> acc={score:.4f}")
            if score > best_score:
                best_score, best_val = score, val
        best_params[param_name] = best_val
        if verbose:
            print(f"    [greedy:{model_type.upper()}] -> best {param_name} = {best_val!r} (acc={best_score:.4f})\n")

    best_params['epochs'] = (DEFAULT_LSTM_PARAMS if model_type == 'lstm' else DEFAULT_CNN_PARAMS)['epochs']
    return best_params, history


print(f"\n{'='*65}")
print("  SECTION 7.1: GREEDY HYPERPARAMETER SEARCH (LSTM & 2D CNN)")
print(f"  (single split, {SEARCH_EPOCHS}-epoch budget)")
print(f"{'='*65}")

# A dedicated split used for DL hyperparameter search.
_kf_search = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
_search_train_idx, _search_val_idx = list(_kf_search.split(np.arange(len(y_enc))))[0]

print("\n[Greedy search] Bi-LSTM ...")
best_lstm_params, lstm_search_history = greedy_search_dl_params(
    eeg_bands_raw_seq, nirs_signals_raw_seq, CCA_PAIR_DEFS, y_enc,
    _search_train_idx, _search_val_idx, model_type='lstm')

print("[Greedy search] 2D CNN ...")
best_cnn_params, cnn_search_history = greedy_search_dl_params(
    eeg_bands_raw_seq, nirs_signals_raw_seq, CCA_PAIR_DEFS, y_enc,
    _search_train_idx, _search_val_idx, model_type='cnn')

print(f"\n  Best LSTM params   : {best_lstm_params}")
print(f"  Best 2D CNN params : {best_cnn_params}")


print(f"\n{'='*65}")
print("  SECTION 7.2: DEEP LEARNING CLASSIFIERS (LSTM / 2D CNN)")
print(f"  ({N_SPLITS}-Fold CV - CCA & Scaler fitted per fold)")
print(f"{'='*65}")

# K-Fold CV for both DL models (CCA & Scaling fit on each train fold only)
print(f"\n  Training Bidirectional LSTM ({N_SPLITS}-Fold CV) ...")
lstm_metrics = run_kfold_dl(
    eeg_bands_raw_seq, nirs_signals_raw_seq, CCA_PAIR_DEFS, y_enc,
    model_type='lstm', model_params=best_lstm_params, return_oof=True)

print(f"  Training 2D CNN ({N_SPLITS}-Fold CV) ...")
cnn_metrics = run_kfold_dl(
    eeg_bands_raw_seq, nirs_signals_raw_seq, CCA_PAIR_DEFS, y_enc,
    model_type='cnn', model_params=best_cnn_params, return_oof=True)

# Build a reference train/val split (fold 0) for Section 8 ablation reuse
_kf_ref = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
_splits_ref = list(_kf_ref.split(np.arange(len(y_enc))))
train_idx, val_idx = _splits_ref[0]   # use fold-0 indices for Section 8 helpers

print(f"\n  Deep Learning Results ({N_SPLITS}-Fold CV Mean +/- Std)")
print(f"  {'Model':<20} {'Accuracy':>14} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
print(f"  {'-'*67}")
print(f"  {'Bi-LSTM':<20} "
      f"{np.mean(lstm_metrics['accuracy']):>7.4f}+/-{np.std(lstm_metrics['accuracy']):.4f} "
      f"{np.mean(lstm_metrics['precision']):>10.4f} "
      f"{np.mean(lstm_metrics['recall']):>10.4f} "
      f"{np.mean(lstm_metrics['f1']):>10.4f}")
print(f"  {'2D CNN':<20} "
      f"{np.mean(cnn_metrics['accuracy']):>7.4f}+/-{np.std(cnn_metrics['accuracy']):.4f} "
      f"{np.mean(cnn_metrics['precision']):>10.4f} "
      f"{np.mean(cnn_metrics['recall']):>10.4f} "
      f"{np.mean(cnn_metrics['f1']):>10.4f}")

print(f"\n  Summary Comparison Across All 4 Classifiers ({N_SPLITS}-Fold Mean)")
print(f"  {'Model':<20} {'Accuracy':>10}")
print(f"  {'-'*32}")
print(f"  {'Random Forest':<20} {np.mean(rf_metrics['accuracy']):>10.4f}")
print(f"  {'XGBoost':<20} {np.mean(xgb_metrics['accuracy']):>10.4f}")
print(f"  {'Bi-LSTM':<20} {np.mean(lstm_metrics['accuracy']):>10.4f}")
print(f"  {'2D CNN':<20} {np.mean(cnn_metrics['accuracy']):>10.4f}")


#
#  SECTION 7.3 - LOSO FOR LSTM / 2D CNN
#

print(f"\n{'='*65}")
print("  SECTION 7.3: LEAVE-ONE-SUBJECT-OUT - LSTM / 2D CNN")
print(f"  ({len(np.unique(subject_ids))} folds - one per subject)")
print(f"{'='*65}")

print("\n  Running LOSO for Bi-LSTM ...")
lstm_loso = run_kfold_dl(
    eeg_bands_raw_seq, nirs_signals_raw_seq, CCA_PAIR_DEFS, y_enc,
    model_type='lstm', model_params=best_lstm_params,
    cv_splitter=_LOGOWrapper(subject_ids), y_for_split=subject_ids)

print("  Running LOSO for 2D CNN ...")
cnn_loso = run_kfold_dl(
    eeg_bands_raw_seq, nirs_signals_raw_seq, CCA_PAIR_DEFS, y_enc,
    model_type='cnn', model_params=best_cnn_params,
    cv_splitter=_LOGOWrapper(subject_ids), y_for_split=subject_ids)

print(f"\n  LOSO Results (mean +/- std across {len(np.unique(subject_ids))} held-out subjects)")
print(f"  {'Model':<15} {'Accuracy':>16} {'F1-Score':>10}")
print(f"  {'-'*43}")
print(f"  {'Bi-LSTM':<15} {np.mean(lstm_loso['accuracy']):>8.4f}+/-{np.std(lstm_loso['accuracy']):.4f}  "
      f"{np.mean(lstm_loso['f1']):>10.4f}")
print(f"  {'2D CNN':<15} {np.mean(cnn_loso['accuracy']):>8.4f}+/-{np.std(cnn_loso['accuracy']):.4f}  "
      f"{np.mean(cnn_loso['f1']):>10.4f}")


#
#  SECTION 7.4 - SESSION-WISE ANALYSIS FOR LSTM / 2D CNN (sessions 2, 4, 6)
#

print(f"\n{'='*65}")
print("  SECTION 7.4: SESSION-WISE ANALYSIS - LSTM / 2D CNN")
print(f"{'='*65}")

session_wise_breakdown("Bi-LSTM", lstm_metrics)
session_wise_breakdown("2D CNN",  cnn_metrics)


#
#  SECTION 7.5 - FUSION METHOD CROSS-CHECK FOR LSTM / 2D CNN
#

print(f"\n{'='*65}")
print("  SECTION 7.5: FUSION METHOD CROSS-CHECK - LSTM / 2D CNN (CCA vs. Concat)")
print(f"{'='*65}")

print("\n  Running concat-fusion baseline (Bi-LSTM) ...")
lstm_concat = run_kfold_dl(
    eeg_bands_raw_seq, nirs_signals_raw_seq, CCA_PAIR_DEFS, y_enc,
    model_type='lstm', model_params=best_lstm_params, fusion_method='concat')

print("  Running concat-fusion baseline (2D CNN) ...")
cnn_concat = run_kfold_dl(
    eeg_bands_raw_seq, nirs_signals_raw_seq, CCA_PAIR_DEFS, y_enc,
    model_type='cnn', model_params=best_cnn_params, fusion_method='concat')

print(f"\n  {'Model':<15} {'Fusion':<12} {'Accuracy':>10} {'F1-Score':>10}")
print(f"  {'-'*49}")
print(f"  {'Bi-LSTM':<15} {'CCA':<12} {np.mean(lstm_metrics['accuracy']):>10.4f} {np.mean(lstm_metrics['f1']):>10.4f}")
print(f"  {'Bi-LSTM':<15} {'Concat':<12} {np.mean(lstm_concat['accuracy']):>10.4f} {np.mean(lstm_concat['f1']):>10.4f}")
print(f"  {'2D CNN':<15} {'CCA':<12} {np.mean(cnn_metrics['accuracy']):>10.4f} {np.mean(cnn_metrics['f1']):>10.4f}")
print(f"  {'2D CNN':<15} {'Concat':<12} {np.mean(cnn_concat['accuracy']):>10.4f} {np.mean(cnn_concat['f1']):>10.4f}")



# =============================================================================
#  SECTION 8 - UNIFIED SUMMARY TABLE
#  RF / XGBoost / LSTM accuracy for:
#    - each individual EEG band            (unimodal)
#    - each individual fNIRS signal        (unimodal)
#    - each EEG band + fNIRS signal pairing (CCA-fused, leak-free)
#  No fold-by-fold or epoch-by-epoch output - only final accuracies.
# =============================================================================

def rf_xgb_accuracy(X, y_labels, y_encoded, n_splits=N_SPLITS,
                     rf_params=None, xgb_params=None):
    """Stratified K-Fold mean accuracy + weighted F1 for RF and XGB on a single feature block.
    Uses the greedy-tuned hyperparameters by default (best_rf_params / best_xgb_params
    found in Section 6.5) instead of hardcoded defaults, so Section 8's unimodal
    ablation is consistent with the tuned multimodal results above."""
    rf_params  = rf_params  if rf_params  is not None else best_rf_params
    xgb_params = xgb_params if xgb_params is not None else best_xgb_params
    X = X.astype(np.float32)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rf_accs, xgb_accs = [], []
    rf_f1s,  xgb_f1s  = [], []

    for tr_idx, te_idx in skf.split(X, y_labels):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])

        rf_clf = RandomForestClassifier(**rf_params)
        rf_clf.fit(X_tr, y_labels[tr_idx])
        rf_pred = rf_clf.predict(X_te)
        rf_accs.append(accuracy_score(y_labels[te_idx], rf_pred))
        rf_f1s.append(f1_score(y_labels[te_idx], rf_pred, average='weighted', zero_division=0))

        xgb_clf = XGBClassifier(**xgb_params)
        xgb_clf.fit(X_tr, y_encoded[tr_idx])
        xgb_pred = xgb_clf.predict(X_te)
        xgb_accs.append(accuracy_score(y_encoded[te_idx], xgb_pred))
        xgb_f1s.append(f1_score(y_encoded[te_idx], xgb_pred, average='weighted', zero_division=0))

    return (float(np.mean(rf_accs)), float(np.mean(xgb_accs)),
            float(np.mean(rf_f1s)),  float(np.mean(xgb_f1s)))


def _scale_seq_split(seq_data, train_idx, val_idx):
    """Z-score scale a 3D sequence array; fit scaler on train split only."""
    X = seq_data.astype(np.float32)
    X_tr, X_va = X[train_idx], X[val_idx]
    n_tr, n_steps, n_ch = X_tr.shape
    n_va = X_va.shape[0]
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr.reshape(-1, n_ch)).reshape(n_tr, n_steps, n_ch)
    X_va_s = scaler.transform(X_va.reshape(-1, n_ch)).reshape(n_va, n_steps, n_ch)
    return X_tr_s, X_va_s


def lstm_accuracy_single_modality(seq_data, y_encoded, train_idx, val_idx):
    """Train/val LSTM accuracy + F1 for ONE modality's raw time-series (no CCA needed)."""
    X_tr_s, X_va_s = _scale_seq_split(seq_data, train_idx, val_idx)
    m = train_lstm_head(X_tr_s, y_encoded[train_idx], X_va_s, y_encoded[val_idx], params=best_lstm_params)
    return m['accuracy'], m['f1']


def cnn_accuracy_single_modality(seq_data, y_encoded, train_idx, val_idx):
    """Train/val 2D CNN accuracy + F1 for ONE modality's raw time-series (no CCA needed)."""
    X_tr_s, X_va_s = _scale_seq_split(seq_data, train_idx, val_idx)
    m = train_cnn_head(X_tr_s, y_encoded[train_idx], X_va_s, y_encoded[val_idx], params=best_cnn_params)
    return m['accuracy'], m['f1']


def build_fused_pair_only(eeg_seq, nirs_seq, train_idx, val_idx, n_components=N_CCA_COMP):
    """CCA-fuse one (band, signal) pair with StandardScaler fit on train_idx only."""
    eeg_tr_s, eeg_va_s   = _scale_3d_on_train(eeg_seq,  train_idx, val_idx)
    nirs_tr_s, nirs_va_s = _scale_3d_on_train(nirs_seq, train_idx, val_idx)

    eeg_train_mean  = np.mean(eeg_tr_s,  axis=1)
    nirs_train_mean = np.mean(nirs_tr_s, axis=1)

    n_tr, n_steps, n_ch_eeg = eeg_tr_s.shape
    n_va                    = eeg_va_s.shape[0]
    n_ch_nirs               = nirs_tr_s.shape[2]
    n_comp = resolve_cca_n_components(n_ch_eeg, n_ch_nirs, n_components)

    cca = CCA(n_components=n_comp, max_iter=1000)
    cca.fit(eeg_train_mean, nirs_train_mean)

    eeg_tr_flat  = eeg_tr_s.reshape(-1, n_ch_eeg)
    eeg_va_flat  = eeg_va_s.reshape(-1, n_ch_eeg)
    nirs_tr_flat = nirs_tr_s.reshape(-1, n_ch_nirs)
    nirs_va_flat = nirs_va_s.reshape(-1, n_ch_nirs)

    eeg_proj_tr, nirs_proj_tr = cca.transform(eeg_tr_flat, nirs_tr_flat)
    eeg_proj_va, nirs_proj_va = cca.transform(eeg_va_flat, nirs_va_flat)

    X_tr = np.concatenate([
        eeg_proj_tr.reshape(n_tr, n_steps, n_comp),
        nirs_proj_tr.reshape(n_tr, n_steps, n_comp)], axis=2)
    X_va = np.concatenate([
        eeg_proj_va.reshape(n_va, n_steps, n_comp),
        nirs_proj_va.reshape(n_va, n_steps, n_comp)], axis=2)

    return X_tr.astype(np.float32), X_va.astype(np.float32)


def lstm_accuracy_pair(eeg_key, nirs_key, y_encoded, train_idx, val_idx):
    """LSTM accuracy + F1 for one CCA-fused (band, signal) pair."""
    X_tr, X_va = build_fused_pair_only(
        eeg_bands_raw_seq[eeg_key], nirs_signals_raw_seq[nirs_key], train_idx, val_idx)
    m = train_lstm_head(X_tr, y_encoded[train_idx], X_va, y_encoded[val_idx], params=best_lstm_params)
    return m['accuracy'], m['f1']


def cnn_accuracy_pair(eeg_key, nirs_key, y_encoded, train_idx, val_idx):
    """2D CNN accuracy + F1 for one CCA-fused (band, signal) pair."""
    X_tr, X_va = build_fused_pair_only(
        eeg_bands_raw_seq[eeg_key], nirs_signals_raw_seq[nirs_key], train_idx, val_idx)
    m = train_cnn_head(X_tr, y_encoded[train_idx], X_va, y_encoded[val_idx], params=best_cnn_params)
    return m['accuracy'], m['f1']



# Reuse the same train/val split as Section 7.5 (already defined: train_idx, val_idx) 

_eeg_bands   = [('Delta', 'delta', all_delta_ch), ('Theta', 'theta', all_theta_ch),
                ('Alpha', 'alpha', all_alpha_ch), ('Beta',  'beta',  all_beta_ch)]
_nirs_sigs   = [('HbO', 'hbo', all_hbo_ch), ('HbR', 'hbr', all_hbr_ch), ('HbT', 'hbt', all_hbt_ch)]

tree_results = []   # list of (label, rf_acc, xgb_acc, rf_f1, xgb_f1)

# -- SECTION 8A header update
print(f"\n{'='*75}")
print(f"  SECTION 8A: TREE CLASSIFIER RESULTS (Random Forest & XGBoost - {N_SPLITS}-Fold CV Mean)")
print(f"{'='*75}")

_step = 1
# Individual EEG bands
for band_name, band_key, band_data in _eeg_bands:
    print(f"  [{_step:02d}/19] Evaluating unimodal band: {band_name:<16} ...")
    rf_acc, xgb_acc, rf_f1, xgb_f1 = rf_xgb_accuracy(band_data, y_str, y_enc)
    tree_results.append((band_name, rf_acc, xgb_acc, rf_f1, xgb_f1))
    _step += 1

# Individual fNIRS signals
for sig_name, sig_key, sig_data in _nirs_sigs:
    print(f"  [{_step:02d}/19] Evaluating unimodal signal: {sig_name:<14} ...")
    rf_acc, xgb_acc, rf_f1, xgb_f1 = rf_xgb_accuracy(sig_data, y_str, y_enc)
    tree_results.append((sig_name, rf_acc, xgb_acc, rf_f1, xgb_f1))
    _step += 1

# Every band + signal pairing (CCA-fused, leak-free)

for band_name, band_key, _ in _eeg_bands:
    for sig_name, sig_key, _ in _nirs_sigs:
        pair_label = f"{band_name} + {sig_name}"
        print(f"  [{_step:02d}/19] Evaluating CCA-fused pair: {pair_label:<15} ...")
        p_rf  = run_kfold_with_cca_fixed(eeg_bands_raw, nirs_signals_raw, [(band_key, sig_key)],
                                          y_str, y_enc, clf_name='RF', rf_params=best_rf_params)
        p_xgb = run_kfold_with_cca_fixed(eeg_bands_raw, nirs_signals_raw, [(band_key, sig_key)],
                                          y_str, y_enc, clf_name='XGB', xgb_params=best_xgb_params)
        rf_acc  = float(np.mean(p_rf['accuracy']))
        xgb_acc = float(np.mean(p_xgb['accuracy']))
        rf_f1   = float(np.mean(p_rf['f1']))
        xgb_f1  = float(np.mean(p_xgb['f1']))
        tree_results.append((pair_label, rf_acc, xgb_acc, rf_f1, xgb_f1))
        _step += 1

# All EEG + all fNIRS combined (from Section 7)
tree_results.append(("All EEG + All fNIRS (CCA)",
                     float(np.mean(rf_metrics['accuracy'])),
                     float(np.mean(xgb_metrics['accuracy'])),
                     float(np.mean(rf_metrics['f1'])),
                     float(np.mean(xgb_metrics['f1']))))


def print_section_trees(title, rows, group_by=None):
    print(f"\n  {title}")
    print(f"  {'-'*79}")
    print(f"  {'Modality':<32}  {'RF Acc':>8}  {'RF F1':>8}  {'XGB Acc':>8}  {'XGB F1':>8}")
    print(f"  {'-'*79}")
    for idx, r in enumerate(rows):
        if group_by and idx > 0 and idx % group_by == 0:
            print(f"  {'-'*79}")
        print(f"  {r[0]:<32}  {r[1]:>8.4f}  {r[3]:>8.4f}  {r[2]:>8.4f}  {r[4]:>8.4f}")


print(f"\n{'='*83}")
print("  SUMMARY: TREE CLASSIFIERS (RF & XGBoost) - Accuracy + F1")
print(f"{'='*83}")
print_section_trees("Level 1 - Individual EEG Bands (Unimodal)", tree_results[0:4])
print_section_trees("Level 2 - Individual fNIRS Signals (Unimodal)", tree_results[4:7])
print_section_trees("Level 2.6 - Pairwise Multimodal Combinations (CCA-Fused)", tree_results[7:19], group_by=3)
print_section_trees("Level 4 - Full Multimodal Fusion (Proposed CCA Method)", [tree_results[19]])


# -- PHASE 2: DEEP LEARNING SEQUENCE TRAINING (LSTM / 2D CNN - 60 epochs, batch 64) --
print(f"\n{'='*80}")
print("  SECTION 8B: DEEP LEARNING ABLATION (LSTM / 2D CNN)")
print(f"{'='*80}")
print(f"  ({N_SPLITS}-Fold CV - fold-0 split reused for ablation efficiency)")

lstm_results = []   # list of (acc, f1)
cnn_results  = []
_step = 1

# - Unimodal EEG bands -
for band_name, band_key, _ in _eeg_bands:
    print(f"  [{_step:02d}/19] Unimodal EEG band: {band_name:<14} - LSTM ...", end='', flush=True)
    lstm_acc, lstm_f1 = lstm_accuracy_single_modality(eeg_bands_raw_seq[band_key], y_enc, train_idx, val_idx)
    print(f"  2D CNN ...")
    cnn_acc, cnn_f1  = cnn_accuracy_single_modality(eeg_bands_raw_seq[band_key], y_enc, train_idx, val_idx)
    lstm_results.append((lstm_acc, lstm_f1))
    cnn_results.append((cnn_acc, cnn_f1))
    _step += 1

# - Unimodal fNIRS signals -
for sig_name, sig_key, _ in _nirs_sigs:
    print(f"  [{_step:02d}/19] Unimodal fNIRS signal: {sig_name:<12} - LSTM ...", end='', flush=True)
    lstm_acc, lstm_f1 = lstm_accuracy_single_modality(nirs_signals_raw_seq[sig_key], y_enc, train_idx, val_idx)
    print(f"  2D CNN ...")
    cnn_acc, cnn_f1  = cnn_accuracy_single_modality(nirs_signals_raw_seq[sig_key], y_enc, train_idx, val_idx)
    lstm_results.append((lstm_acc, lstm_f1))
    cnn_results.append((cnn_acc, cnn_f1))
    _step += 1

# - Pairwise CCA-fused combinations -
for band_name, band_key, _ in _eeg_bands:
    for sig_name, sig_key, _ in _nirs_sigs:
        pair_label = f"{band_name} + {sig_name}"
        print(f"  [{_step:02d}/19] CCA-fused pair: {pair_label:<16} - LSTM ...", end='', flush=True)
        lstm_acc, lstm_f1 = lstm_accuracy_pair(band_key, sig_key, y_enc, train_idx, val_idx)
        print(f"  2D CNN ...")
        cnn_acc, cnn_f1  = cnn_accuracy_pair(band_key, sig_key, y_enc, train_idx, val_idx)
        lstm_results.append((lstm_acc, lstm_f1))
        cnn_results.append((cnn_acc, cnn_f1))
        _step += 1

# - Full multimodal fusion (from Section 7.2) -
lstm_results.append((float(np.mean(lstm_metrics['accuracy'])), float(np.mean(lstm_metrics['f1']))))
cnn_results.append( (float(np.mean(cnn_metrics['accuracy'])),  float(np.mean(cnn_metrics['f1']))))


# -- PHASE 3: FINAL UNIFIED COMPARISON MATRIX
final_results = []
for i in range(len(tree_results)):
    final_results.append((
        tree_results[i][0],
        tree_results[i][1],   # RF  acc
        tree_results[i][2],   # XGB acc
        tree_results[i][3],   # RF  f1
        tree_results[i][4],   # XGB f1
        lstm_results[i][0],   # LSTM acc
        lstm_results[i][1],   # LSTM f1
        cnn_results[i][0],    # CNN  acc
        cnn_results[i][1],    # CNN  f1
    ))

print(f"\n{'='*105}")
print("  SECTION 8C: FINAL UNIFIED ABLATION & MULTIMODAL RESULTS  (Accuracy | F1)")
print(f"{'='*105}")


def print_section_all(title, rows, group_by=None):
    print(f"\n  {title}")
    hdr = f"  {'Modality':<32}  {'RF Acc':>7}  {'RF F1':>7}  {'XGB Acc':>8}  {'XGB F1':>7}  {'LSTM Acc':>9}  {'LSTM F1':>8}  {'2DCNN Acc':>9}  {'2DCNN F1':>8}"
    print(hdr)
    print(f"  {'-'*103}")
    for idx, r in enumerate(rows):
        if group_by and idx > 0 and idx % group_by == 0:
            print(f"  {'-'*103}")
        print(f"  {r[0]:<32}  {r[1]:>7.4f}  {r[3]:>7.4f}  {r[2]:>8.4f}  {r[4]:>7.4f}  {r[5]:>9.4f}  {r[6]:>8.4f}  {r[7]:>9.4f}  {r[8]:>8.4f}")


print_section_all("Level 1 - Individual EEG Bands (Unimodal)", final_results[0:4])
print_section_all("Level 2 - Individual fNIRS Signals (Unimodal)", final_results[4:7])
print_section_all("Level 2.6 - Pairwise Multimodal Combinations (CCA-Fused)", final_results[7:19], group_by=3)
print_section_all("Level 4 - Full Multimodal Fusion (Proposed CCA Method)", [final_results[19]])


# =============================================================================
#  SECTION 9 - CCA-BASED TOPOGRAPHICAL BRAIN IMAGES + 2D CNN & ViT
#
#  Projects each CCA-coupled (EEG band, fNIRS signal) pair back onto the 2D
#  scalp layout using canonical-correlation-weighted spatial loadings
#  (U * rho @ x_loadings_.T and V * rho @ y_loadings_.T), interpolated onto a
#  24x24 head grid via thin-plate-spline RBF. Each 3s window becomes a
#  24-channel 2D topographical image (12 EEG + 12 fNIRS maps) classified by
#  CNN2DHead and ViTHead with scalers and CCA fit strictly inside each fold.
# =============================================================================


def load_sensor_2d_coords(eeg_dir=EEG_DIR, fnirs_dir=FNIRS_DIR, n_eeg=30, n_nirs=36):
    """
    Load 2D (x, y) scalp coordinates for the 30 EEG electrodes and 36 fNIRS
    optodes from subject 01's montage file (mnt.mat), normalized inside r <= 0.95.
    Falls back to circular layout if mnt.mat is missing.
    """
    eeg_mnt_path  = os.path.join(eeg_dir,   "subject 01", "mnt.mat")
    nirs_mnt_path = os.path.join(fnirs_dir, "subject 01", "mnt.mat")

    if os.path.exists(eeg_mnt_path):
        em = scipy.io.loadmat(eeg_mnt_path)['mnt'][0, 0]
        eeg_xy = np.column_stack([em['x'][:n_eeg, 0], em['y'][:n_eeg, 0]]).astype(np.float64)
    else:
        angles = np.linspace(0, 2 * np.pi, n_eeg, endpoint=False)
        radii  = np.linspace(0.25, 0.9, n_eeg)
        eeg_xy = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    if os.path.exists(nirs_mnt_path):
        fm = scipy.io.loadmat(nirs_mnt_path)['mnt'][0, 0]
        nirs_xy = np.column_stack([fm['x'][:n_nirs, 0], fm['y'][:n_nirs, 0]]).astype(np.float64)
    else:
        angles  = np.linspace(0, 2 * np.pi, n_nirs, endpoint=False)
        radii   = np.linspace(0.3, 0.92, n_nirs)
        nirs_xy = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    eeg_xy  = eeg_xy  / (np.max(np.linalg.norm(eeg_xy,  axis=1)) + 1e-9) * 0.92
    nirs_xy = nirs_xy / (np.max(np.linalg.norm(nirs_xy, axis=1)) + 1e-9) * 0.92
    return eeg_xy, nirs_xy


def build_topomap_proj_matrix(coords_2d, img_size=TOPO_IMG_SIZE):
    """
    Precompute a linear thin-plate-spline RBF spatial interpolation matrix
    W of shape (n_channels, img_size * img_size) mapping per-channel values
    to a 2D scalp grid (anterior/nose at top, posterior at bottom) masked to
    the unit head circle (x^2 + y^2 <= 1.0).
    """
    n_ch = coords_2d.shape[0]
    gx_1d = np.linspace(-1.05, 1.05, img_size)
    gy_1d = np.linspace( 1.05, -1.05, img_size)   # +y (frontal/nose) at row 0
    gx, gy = np.meshgrid(gx_1d, gy_1d)
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    head_mask = ((gx ** 2 + gy ** 2) <= 1.0).astype(np.float32)

    rbf = RBFInterpolator(coords_2d, np.eye(n_ch), kernel='thin_plate_spline', smoothing=1e-2)
    W = rbf(grid_pts).T.astype(np.float32)        # (n_ch, H*W)
    W *= head_mask.ravel()[None, :]               # zero outside the scalp circle
    return W, head_mask


def compute_cca_sensor_maps(eeg_dict, nirs_dict, pair_defs, train_idx, val_idx,
                            n_components=N_CCA_COMP):
    """
    Leak-free CCA-to-sensor spatial back-projection for one CV fold.
    Fits StandardScaler and CCA(n_components=min(n_eeg_ch, n_nirs_ch)) on
    train_idx only, then reconstructs correlation-weighted scalp sensor maps.
    """
    tr_eeg_raw  = {k: v[train_idx] for k, v in eeg_dict.items()}
    va_eeg_raw  = {k: v[val_idx]   for k, v in eeg_dict.items()}
    tr_nirs_raw = {k: v[train_idx] for k, v in nirs_dict.items()}
    va_nirs_raw = {k: v[val_idx]   for k, v in nirs_dict.items()}

    eeg_scalers  = {k: StandardScaler().fit(v) for k, v in tr_eeg_raw.items()}
    nirs_scalers = {k: StandardScaler().fit(v) for k, v in tr_nirs_raw.items()}
    tr_eeg_s  = {k: eeg_scalers[k].transform(v)  for k, v in tr_eeg_raw.items()}
    va_eeg_s  = {k: eeg_scalers[k].transform(v)  for k, v in va_eeg_raw.items()}
    tr_nirs_s = {k: nirs_scalers[k].transform(v) for k, v in tr_nirs_raw.items()}
    va_nirs_s = {k: nirs_scalers[k].transform(v) for k, v in va_nirs_raw.items()}

    eeg_tr_list, eeg_va_list   = [], []
    nirs_tr_list, nirs_va_list = [], []

    for eeg_key, nirs_key in pair_defs:
        n_comp = resolve_cca_n_components(
            tr_eeg_s[eeg_key].shape[1], tr_nirs_s[nirs_key].shape[1], n_components)
        cca = CCA(n_components=n_comp, max_iter=1000)
        U_tr, V_tr = cca.fit_transform(tr_eeg_s[eeg_key], tr_nirs_s[nirs_key])
        U_va, V_va = cca.transform(va_eeg_s[eeg_key],     va_nirs_s[nirs_key])

        rho = np.zeros(n_comp, dtype=np.float32)
        for k in range(n_comp):
            u_k, v_k = U_tr[:, k], V_tr[:, k]
            denom = (np.std(u_k) * np.std(v_k)) + 1e-9
            c = np.mean((u_k - u_k.mean()) * (v_k - v_k.mean())) / denom
            rho[k] = float(np.clip(c, 0.0, 1.0))

        s_eeg_tr  = (U_tr * rho) @ cca.x_loadings_.T
        s_eeg_va  = (U_va * rho) @ cca.x_loadings_.T
        s_nirs_tr = (V_tr * rho) @ cca.y_loadings_.T
        s_nirs_va = (V_va * rho) @ cca.y_loadings_.T

        sc_e = StandardScaler().fit(s_eeg_tr)
        sc_n = StandardScaler().fit(s_nirs_tr)
        eeg_tr_list.append(sc_e.transform(s_eeg_tr))
        eeg_va_list.append(sc_e.transform(s_eeg_va))
        nirs_tr_list.append(sc_n.transform(s_nirs_tr))
        nirs_va_list.append(sc_n.transform(s_nirs_va))

    S_eeg_tr  = np.stack(eeg_tr_list,  axis=1).astype(np.float32)
    S_eeg_va  = np.stack(eeg_va_list,  axis=1).astype(np.float32)
    S_nirs_tr = np.stack(nirs_tr_list, axis=1).astype(np.float32)
    S_nirs_va = np.stack(nirs_va_list, axis=1).astype(np.float32)
    return S_eeg_tr, S_eeg_va, S_nirs_tr, S_nirs_va


def render_topomap_batch(s_eeg_b, s_nirs_b, W_eeg_t, W_nirs_t, img_size):
    """Project (B, 12, 30) + (B, 12, 36) sensor maps to (B, 24, img_size, img_size)."""
    bsz = s_eeg_b.shape[0]
    n_pairs = s_eeg_b.shape[1]
    img_eeg  = torch.matmul(s_eeg_b,  W_eeg_t).view(bsz, n_pairs, img_size, img_size)
    img_nirs = torch.matmul(s_nirs_b, W_nirs_t).view(bsz, n_pairs, img_size, img_size)
    return torch.cat([img_eeg, img_nirs], dim=1)


def _draw_scalp_outline(ax, coords_2d=None):
    """Draw unit head circle, nose, ears, and optional sensor dots."""
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color='#222', lw=1.2)
    ax.plot([-0.10, 0.0, 0.10], [0.995, 1.12, 0.995], color='#222', lw=1.2)
    ear_t = np.linspace(-np.pi / 2, np.pi / 2, 30)
    ax.plot(-1.0 - 0.06 * np.cos(ear_t), 0.18 * np.sin(ear_t), color='#222', lw=1.0)
    ax.plot( 1.0 + 0.06 * np.cos(ear_t), 0.18 * np.sin(ear_t), color='#222', lw=1.0)
    if coords_2d is not None:
        ax.scatter(coords_2d[:, 0], coords_2d[:, 1], s=8, c='#111', alpha=0.55, zorder=5)
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.12, 1.20)
    ax.set_aspect('equal')
    ax.axis('off')


def save_cca_topomap_figures(S_eeg_va, S_nirs_va, y_va, eeg_xy, nirs_xy,
                             pair_defs, out_dir, task_code=1):
    """Save grand-average and single-window CCA-derived topographical brain maps."""
    W_eeg_vis, mask_vis  = build_topomap_proj_matrix(eeg_xy,  TOPO_VIS_SIZE)
    W_nirs_vis, _        = build_topomap_proj_matrix(nirs_xy, TOPO_VIS_SIZE)
    mask_nan = np.where(mask_vis > 0.5, 1.0, np.nan)

    rest_code = 1 - task_code
    task_idx = np.where(y_va == task_code)[0]
    rest_idx = np.where(y_va == rest_code)[0]
    if len(task_idx) == 0:
        task_idx = np.arange(len(y_va))
    if len(rest_idx) == 0:
        rest_idx = np.arange(len(y_va))

    rep_pairs = [('delta', 'hbo'), ('theta', 'hbo'), ('alpha', 'hbo'), ('beta', 'hbo')]
    rep_indices = [pair_defs.index(p) for p in rep_pairs if p in pair_defs]

    fig, axes = plt.subplots(len(rep_indices), 6, figsize=(16, 3.1 * len(rep_indices)))
    fig.patch.set_facecolor('white')
    col_titles = [
        'EEG-CCA: Task', 'EEG-CCA: Rest', 'EEG-CCA: Task - Rest',
        'fNIRS-CCA: Task', 'fNIRS-CCA: Rest', 'fNIRS-CCA: Task - Rest',
    ]

    for r_i, p_idx in enumerate(rep_indices):
        eeg_name, nirs_name = pair_defs[p_idx]
        e_task = (S_eeg_va[task_idx, p_idx].mean(axis=0) @ W_eeg_vis).reshape(TOPO_VIS_SIZE, TOPO_VIS_SIZE) * mask_nan
        e_rest = (S_eeg_va[rest_idx, p_idx].mean(axis=0) @ W_eeg_vis).reshape(TOPO_VIS_SIZE, TOPO_VIS_SIZE) * mask_nan
        e_diff = e_task - e_rest

        n_task = (S_nirs_va[task_idx, p_idx].mean(axis=0) @ W_nirs_vis).reshape(TOPO_VIS_SIZE, TOPO_VIS_SIZE) * mask_nan
        n_rest = (S_nirs_va[rest_idx, p_idx].mean(axis=0) @ W_nirs_vis).reshape(TOPO_VIS_SIZE, TOPO_VIS_SIZE) * mask_nan
        n_diff = n_task - n_rest

        e_v = max(np.nanmax(np.abs(e_task)), np.nanmax(np.abs(e_rest)), 1e-4)
        e_dv = max(np.nanmax(np.abs(e_diff)), 1e-4)
        n_v = max(np.nanmax(np.abs(n_task)), np.nanmax(np.abs(n_rest)), 1e-4)
        n_dv = max(np.nanmax(np.abs(n_diff)), 1e-4)

        maps = [
            (e_task, e_v, eeg_xy),  (e_rest, e_v, eeg_xy),  (e_diff, e_dv, eeg_xy),
            (n_task, n_v, nirs_xy), (n_rest, n_v, nirs_xy), (n_diff, n_dv, nirs_xy),
        ]
        for c_i, (img, vmax, xy) in enumerate(maps):
            ax = axes[r_i, c_i]
            ax.imshow(img, extent=[-1.05, 1.05, -1.05, 1.05], origin='upper',
                      cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='bilinear')
            _draw_scalp_outline(ax, xy)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=10, fontweight='bold', pad=8)
            if c_i == 0:
                ax.text(-1.45, 0.0, f"{eeg_name.title()}\n+\n{nirs_name.upper()}",
                        va='center', ha='center', fontsize=10, fontweight='bold')

    fig.suptitle("CCA-Derived Topographical Brain Images (Held-Out Validation Windows, Leak-Free)",
                 fontsize=13, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0.04, 0.0, 1.0, 0.97])
    path_grand = os.path.join(out_dir, 'cca_topomap_brain_maps.png')
    plt.savefig(path_grand, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [Saved] CCA Topographical Brain Maps -> {path_grand}")

    sample_t = task_idx[0]
    sample_r = rest_idx[0]
    fig2, axes2 = plt.subplots(2, 4, figsize=(12, 6))
    fig2.patch.set_facecolor('white')
    for c_i, p_idx in enumerate(rep_indices):
        eeg_name, nirs_name = pair_defs[p_idx]
        for row_i, (s_idx, lbl) in enumerate([(sample_t, 'Task'), (sample_r, 'Rest')]):
            ax = axes2[row_i, c_i]
            img_e = (S_eeg_va[s_idx, p_idx] @ W_eeg_vis).reshape(TOPO_VIS_SIZE, TOPO_VIS_SIZE) * mask_nan
            vmax = max(np.nanmax(np.abs(img_e)), 1e-4)
            ax.imshow(img_e, extent=[-1.05, 1.05, -1.05, 1.05], origin='upper',
                      cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='bilinear')
            _draw_scalp_outline(ax, eeg_xy)
            ax.set_title(f"{lbl}: {eeg_name.title()}+{nirs_name.upper()}", fontsize=9.5)
    fig2.suptitle("Single-Window CCA Topographical Brain Inputs (Fed to 2D CNN & ViT)",
                  fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    path_samp = os.path.join(out_dir, 'cca_topomap_samples.png')
    plt.savefig(path_samp, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig2)
    print(f"  [Saved] Sample Single-Window Topomaps -> {path_samp}")


class CNN2DHead(nn.Module):
    """2D Convolutional Neural Network for CCA-derived topographical brain images."""
    def __init__(self, in_channels=24, dropout=0.3):
        super().__init__()
        self.input_norm = nn.BatchNorm2d(in_channels)
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout / 2),

            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),

            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.input_norm(x)
        feat = self.features(x)
        avg_p = feat.mean(dim=(2, 3))
        max_p = feat.amax(dim=(2, 3))
        return self.classifier(torch.cat([avg_p, max_p], dim=1))


class ViTHead(nn.Module):
    """Vision Transformer (ViT) for CCA-derived topographical brain images."""
    def __init__(self, in_channels=24, img_size=TOPO_IMG_SIZE, patch_size=4,
                 embed_dim=96, depth=3, num_heads=4, mlp_ratio=2.0, dropout=0.2):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        num_patches = (img_size // patch_size) ** 2

        self.input_norm = nn.BatchNorm2d(in_channels)
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.pos_drop  = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm    = nn.LayerNorm(embed_dim)
        self.head    = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.input_norm(x)
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        cls_tok = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tok, x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.encoder(x)
        cls_out = self.norm(x[:, 0])
        return self.head(cls_out)


DEFAULT_CNN2D_PARAMS = dict(
    dropout=0.3, epochs=25, batch_size=128, lr=1e-3, weight_decay=1e-3, patience=6)
DEFAULT_VIT_PARAMS   = dict(
    patch_size=4, embed_dim=96, depth=3, num_heads=4, dropout=0.2,
    epochs=25, batch_size=128, lr=1e-3, weight_decay=1e-3, patience=6)


def _train_topo_model(model, S_eeg_tr, S_nirs_tr, y_tr_np,
                      S_eeg_va, S_nirs_va, y_va_np,
                      W_eeg_np, W_nirs_np, img_size=TOPO_IMG_SIZE,
                      epochs=25, batch_size=128, lr=1e-3,
                      weight_decay=1e-3, patience=6):
    """Train 2D CNN or ViT using on-the-fly topomap rendering (memory-efficient)."""
    W_eeg_t  = torch.tensor(W_eeg_np,  dtype=torch.float32, device=DEVICE)
    W_nirs_t = torch.tensor(W_nirs_np, dtype=torch.float32, device=DEVICE)

    tr_ds = TensorDataset(
        torch.tensor(S_eeg_tr,  dtype=torch.float32),
        torch.tensor(S_nirs_tr, dtype=torch.float32),
        torch.tensor(y_tr_np,   dtype=torch.long),
    )
    va_ds = TensorDataset(
        torch.tensor(S_eeg_va,  dtype=torch.float32),
        torch.tensor(S_nirs_va, dtype=torch.float32),
        torch.tensor(y_va_np,   dtype=torch.long),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)

    model     = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_acc   = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        for se_b, sn_b, yb in tr_loader:
            se_b, sn_b, yb = se_b.to(DEVICE), sn_b.to(DEVICE), yb.to(DEVICE)
            xb = render_topomap_batch(se_b, sn_b, W_eeg_t, W_nirs_t, img_size)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        va_preds = []
        with torch.no_grad():
            for se_b, sn_b, _ in va_loader:
                se_b, sn_b = se_b.to(DEVICE), sn_b.to(DEVICE)
                xb = render_topomap_batch(se_b, sn_b, W_eeg_t, W_nirs_t, img_size)
                va_preds.append(model(xb).argmax(dim=1).cpu().numpy())
        va_pred_ep = np.concatenate(va_preds)
        acc = accuracy_score(y_va_np, va_pred_ep)
        if acc > best_acc:
            best_acc   = acc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if patience and no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    va_preds = []
    with torch.no_grad():
        for se_b, sn_b, _ in va_loader:
            se_b, sn_b = se_b.to(DEVICE), sn_b.to(DEVICE)
            xb = render_topomap_batch(se_b, sn_b, W_eeg_t, W_nirs_t, img_size)
            va_preds.append(model(xb).argmax(dim=1).cpu().numpy())
    va_pred = np.concatenate(va_preds)

    return {
        'accuracy' : accuracy_score(y_va_np, va_pred),
        'precision': precision_score(y_va_np, va_pred, average='weighted', zero_division=0),
        'recall'   : recall_score(y_va_np, va_pred, average='weighted', zero_division=0),
        'f1'       : f1_score(y_va_np, va_pred, average='weighted', zero_division=0),
    }


def run_kfold_topo(eeg_dict, nirs_dict, pair_defs, y_encoded,
                   W_eeg_np, W_nirs_np, img_size=TOPO_IMG_SIZE,
                   n_splits=N_SPLITS, model_type='cnn2d',
                   model_params=None, cv_splitter=None, y_for_split=None):
    """
    Leak-free CV for topographical brain image classifiers (2D CNN / ViT).
    Fits StandardScaler and CCA on each training split only.
    """
    if cv_splitter is None:
        cv_splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_for_split = y_for_split if y_for_split is not None else y_encoded

    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    n_total  = len(y_encoded)
    in_ch    = len(pair_defs) * 2

    for fold, (tr_i, va_i) in enumerate(cv_splitter.split(np.arange(n_total), y_for_split), start=1):
        S_eeg_tr, S_eeg_va, S_nirs_tr, S_nirs_va = compute_cca_sensor_maps(
            eeg_dict, nirs_dict, pair_defs, tr_i, va_i)
        y_tr, y_va = y_encoded[tr_i], y_encoded[va_i]

        if model_type == 'cnn2d':
            p = dict(DEFAULT_CNN2D_PARAMS)
            if model_params:
                p.update(model_params)
            model = CNN2DHead(in_channels=in_ch, dropout=p['dropout'])
        else:
            p = dict(DEFAULT_VIT_PARAMS)
            if model_params:
                p.update(model_params)
            model = ViTHead(
                in_channels=in_ch, img_size=img_size, patch_size=p['patch_size'],
                embed_dim=p['embed_dim'], depth=p['depth'],
                num_heads=p['num_heads'], dropout=p['dropout'])

        m = _train_topo_model(
            model, S_eeg_tr, S_nirs_tr, y_tr, S_eeg_va, S_nirs_va, y_va,
            W_eeg_np, W_nirs_np, img_size=img_size,
            epochs=p['epochs'], batch_size=p['batch_size'],
            lr=p['lr'], weight_decay=p['weight_decay'], patience=p['patience'])

        for key in fold_metrics:
            fold_metrics[key].append(m[key])

    return fold_metrics


print(f"\n{'='*90}")
print("  SECTION 9: CCA-BASED TOPOGRAPHICAL BRAIN IMAGES + 2D CNN & ViT")
print(f"{'='*90}")

eeg_xy, nirs_xy = load_sensor_2d_coords(
    EEG_DIR, FNIRS_DIR, n_eeg=all_delta_ch.shape[1], n_nirs=all_hbo_ch.shape[1])
W_eeg_2d, _  = build_topomap_proj_matrix(eeg_xy,  TOPO_IMG_SIZE)
W_nirs_2d, _ = build_topomap_proj_matrix(nirs_xy, TOPO_IMG_SIZE)

print("\n  Generating CCA-derived topographical brain images (Fold 0 validation split) ...")
_, _S_eeg_vis, _, _S_nirs_vis = compute_cca_sensor_maps(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, train_idx, val_idx)
save_cca_topomap_figures(
    _S_eeg_vis, _S_nirs_vis, y_enc[val_idx], eeg_xy, nirs_xy,
    CCA_PAIR_DEFS, out_dir=os.path.dirname(EEG_DIR),
    task_code=int(le.transform(['Task'])[0]))

print(f"\n  Training 2D CNN on CCA Topographical Brain Images ({N_SPLITS}-Fold CV) ...")
cnn2d_metrics = run_kfold_topo(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_enc,
    W_eeg_2d, W_nirs_2d, img_size=TOPO_IMG_SIZE, model_type='cnn2d')

print(f"  Training Vision Transformer (ViT) on CCA Topographical Brain Images ({N_SPLITS}-Fold CV) ...")
vit_metrics = run_kfold_topo(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_enc,
    W_eeg_2d, W_nirs_2d, img_size=TOPO_IMG_SIZE, model_type='vit')

print(f"\n  Topographical Brain Image Classification ({N_SPLITS}-Fold CV Mean +/- Std)")
print(f"  {'Model':<22} {'Accuracy':>14} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
print(f"  {'-'*69}")
for _name, _m in [('2D CNN (CCA Topomap)', cnn2d_metrics), ('ViT (CCA Topomap)', vit_metrics)]:
    print(f"  {_name:<22} "
          f"{np.mean(_m['accuracy']):>7.4f}+/-{np.std(_m['accuracy']):.4f} "
          f"{np.mean(_m['precision']):>10.4f} "
          f"{np.mean(_m['recall']):>10.4f} "
          f"{np.mean(_m['f1']):>10.4f}")

print(f"\n  Running LOSO ({len(np.unique(subject_ids))} folds) for 2D CNN & ViT ...")
cnn2d_loso = run_kfold_topo(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_enc,
    W_eeg_2d, W_nirs_2d, img_size=TOPO_IMG_SIZE, model_type='cnn2d',
    cv_splitter=_LOGOWrapper(subject_ids), y_for_split=subject_ids)
vit_loso = run_kfold_topo(
    eeg_bands_raw, nirs_signals_raw, CCA_PAIR_DEFS, y_enc,
    W_eeg_2d, W_nirs_2d, img_size=TOPO_IMG_SIZE, model_type='vit',
    cv_splitter=_LOGOWrapper(subject_ids), y_for_split=subject_ids)

print(f"\n  LOSO Results - Topographical Brain Image Models ({len(np.unique(subject_ids))} subjects)")
print(f"  {'Model':<22} {'Accuracy':>16} {'F1-Score':>10}")
print(f"  {'-'*50}")
print(f"  {'2D CNN (CCA Topomap)':<22} {np.mean(cnn2d_loso['accuracy']):>8.4f}+/-{np.std(cnn2d_loso['accuracy']):.4f}  "
      f"{np.mean(cnn2d_loso['f1']):>10.4f}")
print(f"  {'ViT (CCA Topomap)':<22} {np.mean(vit_loso['accuracy']):>8.4f}+/-{np.std(vit_loso['accuracy']):.4f}  "
      f"{np.mean(vit_loso['f1']):>10.4f}")

print(f"\n{'='*90}")
print("  FINAL SUMMARY ACROSS ALL 6 MODELS (10-Fold CV & LOSO)")
print(f"{'='*90}")
print(f"  {'Model':<26} {'10-Fold Acc':>14} {'10-Fold F1':>12} {'LOSO Acc':>14} {'LOSO F1':>10}")
print(f"  {'-'*80}")
_all_models = [
    ("Random Forest (CCA)",      rf_metrics,    rf_loso),
    ("XGBoost (CCA)",            xgb_metrics,   xgb_loso),
    ("Bi-LSTM (CCA Seq)",        lstm_metrics,  lstm_loso),
    ("2D CNN (CCA Seq)",         cnn_metrics,   cnn_loso),
    ("2D CNN (CCA Topomap)",     cnn2d_metrics, cnn2d_loso),
    ("ViT (CCA Topomap)",        vit_metrics,   vit_loso),
]
for _label, _cv, _lo in _all_models:
    print(f"  {_label:<26} "
          f"{np.mean(_cv['accuracy']):>7.4f}+/-{np.std(_cv['accuracy']):.4f} "
          f"{np.mean(_cv['f1']):>12.4f} "
          f"{np.mean(_lo['accuracy']):>7.4f}+/-{np.std(_lo['accuracy']):.4f} "
          f"{np.mean(_lo['f1']):>10.4f}")

print(f"\n{'='*105}")
print("  Done.")
print(f"{'='*105}")
