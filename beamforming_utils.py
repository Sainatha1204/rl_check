
import os
import h5py
import cupy as cp
import torch
import numpy as np
import matplotlib.pyplot as plt
import traceback

try:
    from ultraspy.probes.factory import build_probe_from_geometry
    from ultraspy.beamformers.das import DelayAndSum
    from ultraspy.scan import GridScan
    import ultraspy.utils as _u, types
    if not hasattr(_u, "gpu_utils"): _u.gpu_utils = types.SimpleNamespace(asnumpy=cp.asnumpy)
    print("Ultraspy imports successful.")
except ImportError as e:
    print(f"Ultraspy import failed: {e}")
    # Fallbacks to prevent crash before execution check
    build_probe_from_geometry = None
    DelayAndSum = None
    GridScan = None

def calculate_geometry(coeffs, N_elements=32, pitch=0.38e-3, device='cpu'):
    """
    Calculates probe geometry (xm, zm) from polynomial coefficients.
    Returns numpy arrays: xm (meters), zm (meters).
    """
    if not isinstance(coeffs, torch.Tensor):
        coeffs = torch.tensor(coeffs, dtype=torch.float32).to(device)
    if coeffs.dim() == 1:
        coeffs = coeffs.unsqueeze(0)
        
    idx = torch.arange(N_elements, device=device)
    xm_base = (idx - (N_elements - 1) / 2) * pitch
    # Expand for batch size if necessary
    if coeffs.shape[0] > 1:
        xm = xm_base.unsqueeze(0).expand(coeffs.shape[0], N_elements)
    else:
        xm = xm_base.unsqueeze(0)
    
    xm_poly = xm * 1e3 # Convert to mm for polynomial eval
    
    # c3*x^3 + c2*x^2 + c1*x + c0
    X = torch.stack([xm_poly**3, xm_poly**2, xm_poly, torch.ones_like(xm_poly)], dim=2)
    
    # (B, N, 4) @ (B, 4, 1) -> (B, N, 1)
    zm = torch.matmul(X, coeffs.unsqueeze(2)).squeeze(-1)
    
    return xm.cpu().numpy(), (zm * 1e-3).cpu().numpy() # Convert zm back to meters

def txdelay_plane(probe_x, probe_z, c0=1540.0, tilt=0.0):
    """
    Calculates plane wave transmission delays.
    """
    xe = np.asarray(probe_x).reshape(-1)
    ze = np.asarray(probe_z).reshape(-1)
    delays = (xe * np.sin(tilt) + ze * np.cos(tilt)) / c0
    delays -= np.min(delays)
    return delays

def run_das_beamformer(data, probe_x, probe_z, fs, fc, c=1540.0, 
                       grid_size=(512, 512), 
                       scan_width=1.5e-2, scan_depth=5e-2):
    """
    Runs DAS beamforming.
    Args:
        data: RF data (Nt, 32) numpy array (or (1, 32, Nt) or similar)
              Wait, ultraspy expects (Batch, Channels, Time) or (Time, Channels). 
              User logic: data = raw.T[np.newaxis, :, :] -> (1, 32, Nt).
        probe_x, probe_z: Element positions in meters.
        fs: Sampling frequency (Hz).
        fc: Center frequency (Hz).
        grid_size: (Nx, Nz) tuple.
    Returns:
        env_linear: Envelope image (linear scale).
        bmode_log: Log-compressed B-mode image (clipped -60 to 0 dB).
        bmode_normalized: Normalized B-mode image (0 to 1).
    """
    if DelayAndSum is None:
        raise ImportError("Ultraspy not available for beamforming function.")
        
    # Ensure data is (1, 32, Nt) as per user notebook logic
    # User notebook: `raw` (Nt, 32) -> `data = raw.T[np.newaxis, :, :]` -> (1, 32, Nt)
    if data.ndim == 2:
         # Assume (Nt, 32) -> transform to (1, 32, Nt)
         if data.shape[1] == 32:
             data = data.T[np.newaxis, :, :]
         elif data.shape[0] == 32:
             data = data[np.newaxis, :, :]
    
    # Create Probe
    def make_probe(x, z):
        p = build_probe_from_geometry(x, np.zeros_like(x), np.zeros_like(x), fc)
        p._geometry[0,:] = x
        p._geometry[1,:] = z - np.max(z) # Z-normalization
        p._geometry[2,:] = 0
        return p
        
    probe = make_probe(probe_x, probe_z)
    
    # Calculate Delays
    tx_delays = txdelay_plane(probe_x, probe_z, c0=c)
    tx_delays = tx_delays.reshape(1, -1)
    
    beamformer = DelayAndSum()
    acquisition_info = {
        'sampling_freq': fs, 't0': 0, 'prf': 1000,
        'delays': np.asarray(tx_delays),
        'sound_speed': c,
        'signal_duration': None,
        'sequence_elements': {'emitted': np.arange(32)[None, :],
                              'received': np.arange(32)[None, :]},
    }
    beamformer.automatic_setup(acquisition_info, probe)
    beamformer.update_setup('f_number', 0.1)
    beamformer.update_option('rx_apodization', 'boxcar')
    beamformer.update_option('compound', 'True')
    
    N_X, N_Z = grid_size
    x = cp.linspace(-scan_width / 2, scan_width / 2, N_X)
    z = cp.linspace(0, scan_depth, N_Z)
    scan = GridScan(cp.asnumpy(x), cp.asnumpy(z))
    
    out = beamformer.beamform(cp.asnumpy(data), scan)
    
    # Envelope
    env = beamformer.compute_envelope(out, scan)
    env_linear = cp.asarray(env)
    
    # Log Compression for verification/display (optional return)
    env_norm = env_linear / (cp.max(env_linear) + 1e-12)
    bmode = 20 * cp.log10(env_norm + 1e-12)
    bmode_clipped = cp.clip(bmode, -60, 0)
    
    # Normalize 0 to 1
    bmode_normalized = (bmode_clipped + 60) / 60.0
    bmode_normalized = bmode_normalized.T
    return env_linear.get(), bmode_clipped.get(), bmode_normalized.get()
