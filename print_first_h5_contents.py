import os
# Environment setup
os.environ['CUDA_PATH'] = r"C:\anaconda3\envs\usbeam"
os.environ['PATH'] = r"C:\anaconda3\envs\usbeam\bin;" + os.environ['PATH']
import h5py
import numpy as np
import matplotlib.pyplot as plt
import cv2
import glob
from scipy import signal
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec

from beamforming_utils import calculate_geometry, run_das_beamformer

def min_max_normalize(img):
    return (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-12)

def cal_ssim(img1, img2, radius=1.0):
    K, L = [0.01, 0.03], 1.0
    window = (cv2.getGaussianKernel(11, radius) * cv2.getGaussianKernel(11, radius).T)
    img1, img2 = np.float64(img1), np.float64(img2)
    mu1, mu2 = signal.convolve2d(img1, window, 'valid'), signal.convolve2d(img2, window, 'valid')
    sigma1_sq = signal.convolve2d(img1**2, window, 'valid') - mu1**2
    sigma2_sq = signal.convolve2d(img2**2, window, 'valid') - mu2**2
    sigma12 = signal.convolve2d(img1*img2, window, 'valid') - mu1*mu2
    ssim_map = ((2*mu1*mu2 + (K[0]*L)**2)*(2*sigma12 + (K[1]*L)**2)) / \
               ((mu1**2 + mu2**2 + (K[0]*L)**2)*(sigma1_sq + sigma2_sq + (K[1]*L)**2))
    return np.mean(ssim_map), ssim_map

def denormalize_coeffs(coeffs_norm):
    c_min = np.array([-0.009956801389917986, -0.06742312763283612, -0.3786071098004833, 0.6689206720122054])
    c_max = np.array([0.009980172989172881, -0.01273221419905153, 0.3670149825605184, 2.4858517189231795])
    return coeffs_norm * (c_max - c_min) + c_min

def process_files():
    input_folder = "miccal_eval_double_cyst_vessel/h5_files"
    out_ssim_folder = "eval_plots/ssim_plots"
    os.makedirs(out_ssim_folder, exist_ok=True)
    h5_files = glob.glob(os.path.join(input_folder, "*.h5"))

    # --- ADDED: Initialize report data list ---
    report_results = []

    for filepath in h5_files:
        filename_no_ext = os.path.splitext(os.path.basename(filepath))[0]
        with h5py.File(filepath, 'r') as f:
            cases = {
                'Ground Truth': f['GT'][()],
                'FlexSAnet': denormalize_coeffs(f['flexsa_predicted_final'][()]),
                'PolyFlexSAnet': f['Pretrained'][()],
                'RL-refined': f['RL_Refined'][()]
            }
            rf_data, fc, fs = f['rf_data'][()], f['fc'][()], f['fs'][()]
            print(f"\n--- Coefficients for file: {filename_no_ext} ---")
           

        b_imgs, geoms = {}, {}
        for name, coeffs in cases.items():
            xm, zm = calculate_geometry(coeffs)
            geoms[name] = (xm[0] * 1000, zm[0] * 1000)
            _, b_clipped, _ = run_das_beamformer(rf_data, xm[0], zm[0], fs, fc)
            b_imgs[name] = b_clipped.T 

        # --- FIG SETUP ---
        fig = plt.figure(figsize=(18, 9))
        gs = gridspec.GridSpec(2, 4, wspace=0.1, hspace=0.05, left=0.06, right=0.92, bottom=0.08, top=0.92)
        extent = [-7.5, 7.5, 50, 0]
        names = list(cases.keys())
        gt_norm = min_max_normalize(b_imgs['Ground Truth'])

        # Temporary variables to store current file metrics
        s_flex, s_poly, s_rl = 0, 0, 0

        for i, name in enumerate(names):
            # --- ROW 1: B-MODES ---
            ax_b = fig.add_subplot(gs[0, i])
            im_b = ax_b.imshow(b_imgs[name], cmap='gray', extent=extent, aspect='auto', vmin=-60, vmax=0)
            
            ax_b.tick_params(axis='both', which='major', labelsize=12, width=2)
            for label in (ax_b.get_xticklabels() + ax_b.get_yticklabels()):
                label.set_fontweight('bold')

            if i == 0:
                ax_b.set_title("Ground Truth", fontsize=15, fontweight='bold', pad=10)
                ax_b.set_ylabel("Axial (mm)", fontsize=14, fontweight='bold')
            else:
                mssim, _ = cal_ssim(gt_norm, min_max_normalize(b_imgs[name]))
                ax_b.set_title(f"{name}\nSSIM: {mssim:.4f}", fontsize=15, fontweight='bold', pad=10)
                ax_b.set_yticklabels([]) 
                
                # --- ADDED: Capture values for the report ---
                if i == 1: s_flex = mssim
                if i == 2: s_poly = mssim
                if i == 3: s_rl = mssim
            
            ax_b.set_xticklabels([])

            if i == 3: 
                divider = make_axes_locatable(ax_b)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                cbar = fig.colorbar(im_b, cax=cax)
                cbar.set_label('dB', fontweight='bold', fontsize=12)
                for l in cax.get_yticklabels(): l.set_fontweight('bold')

            # --- ROW 2: GEOMETRY / DISSIMILARITY ---
            ax_s = fig.add_subplot(gs[1, i])
            
            if i == 0: 
                colors_g = {'Ground Truth': 'k', 'FlexSAnet': 'g', 'PolyFlexSAnet': 'r', 'RL-refined': 'b'}
                styles_g = {'Ground Truth': '-', 'FlexSAnet': '-.', 'PolyFlexSAnet': '--', 'RL-refined': ':'}
                for n, (x, z) in geoms.items():
                    ax_s.plot(x, z, label=n, color=colors_g[n], linestyle=styles_g[n], linewidth=2.5)
                    ax_s.scatter(x, z, color=colors_g[n], s=12)
                
                ax_s.set_xlabel("Lateral (mm)", fontsize=14, fontweight='bold')
                ax_s.set_ylabel("Axial (mm)", fontsize=14, fontweight='bold')
                ax_s.tick_params(labelsize=12, width=2)
                for label in (ax_s.get_xticklabels() + ax_s.get_yticklabels()):
                    label.set_fontweight('bold')
                ax_s.grid(True, alpha=0.3)
                leg = ax_s.legend(loc='lower center', fontsize=10, ncol=1, frameon=True)
                for text in leg.get_texts():
                    text.set_fontweight('bold')
                leg.get_frame().set_linewidth(1.5)
                leg.get_frame().set_edgecolor('black')
            else:
                _, smap = cal_ssim(gt_norm, min_max_normalize(b_imgs[name]))
                im_s = ax_s.imshow(1.0 - smap, cmap='jet', extent=extent, aspect='auto', vmin=0, vmax=1)
                
                ax_s.set_xlabel("Lateral (mm)", fontsize=14, fontweight='bold')
                ax_s.tick_params(labelsize=12, width=2)
                for label in (ax_s.get_xticklabels()):
                    label.set_fontweight('bold')

                if i == 1: 
                    for label in (ax_s.get_yticklabels()):
                        label.set_fontweight('bold')
                else:
                    ax_s.set_yticklabels([])
                
                if i == 3: 
                    divider = make_axes_locatable(ax_s)
                    cax = divider.append_axes("right", size="5%", pad=0.05)
                    cbar = fig.colorbar(im_s, cax=cax)
                    cbar.set_label('Dissimilarity', fontweight='bold', fontsize=12)
                    for l in cax.get_yticklabels(): l.set_fontweight('bold')

        # --- ADDED: Store the metrics before closing the figure ---
        report_results.append([filename_no_ext, s_flex, s_poly, s_rl])

        fig.savefig(os.path.join(out_ssim_folder, f"{filename_no_ext}_final.png"), dpi=600, bbox_inches='tight')
        plt.close(fig)

    # --- ADDED: Generate the final report table ---
    report_path = os.path.join(out_ssim_folder, "report.txt")
    with open(report_path, "w") as f_rep:
        f_rep.write(f"{'Filename':<30} | {'FlexSAnet':<10} | {'PolyFlexSA':<10} | {'RL-refined':<10}\n")
        f_rep.write("-" * 75 + "\n")
        for r in report_results:
            f_rep.write(f"{r[0]:<30} | {r[1]:.4f}     | {r[2]:.4f}     | {r[3]:.4f}\n")
    print(f"Metrics table saved to: {report_path}")

if __name__ == "__main__":
    process_files()
    print("Batch processing complete.")