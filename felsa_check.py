import torch
import torch.nn as nn
import h5py
import numpy as np
import os
import glob
from scipy.signal import hilbert

# Import your custom model architecture
try:
    from flexsa_model import FlexSANet2D_Poly
except ImportError:
    print("Error: flexa_model.py not found. Please ensure it is in the same folder.")

def denormalize_coeffs(coeffs_norm):
    """Denormalizes the coefficients using the provided Min-Max bounds."""
    # Min-Max values from your research parameters
    c_min = np.array([-0.009956801389917986, -0.06742312763283612, -0.3786071098004833, 0.6689206720122054])
    c_max = np.array([0.009980172989172881, -0.01273221419905153, 0.3670149825605184, 2.4858517189231795])
    return coeffs_norm * (c_max - c_min) + c_min

def run_batch_evaluation():
    # --- Configuration ---
    eval_folder = r"C:\Users\researcher\Desktop\rnn\final_attn_rnet\gemini\eval_best_rmse"
    model_path = r"C:\Users\researcher\Desktop\rnn\final_attn_rnet\gemini\training_results_paper1_100\flexsa_best_model.pth"
    output_folder = r"C:\Users\researcher\Desktop\rnn\final_attn_rnet\gemini\flexsa_predicted"
    
    target_len = 2120
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create output directory if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output folder: {output_folder}")

    # --- Load Model ---
    model = FlexSANet2D_Poly().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # --- Find Files ---
    eval_files = glob.glob(os.path.join(eval_folder, "*.h5"))
    if not eval_files:
        print(f"No .h5 files found in {eval_folder}")
        return

    print(f"Found {len(eval_files)} files to evaluate. Starting batch processing...")

    # Sort files to ensure sample_1, sample_2 order if possible
    eval_files.sort()

    for i, fp in enumerate(eval_files):
        try:
            # --- A. Load and Pre-process Data ---
            with h5py.File(fp, "r") as f:
                # Target the raw RF flex data
                raw = np.array(f["Data/RF_raw_flex"], dtype=np.float32)
                
                # Extract signal envelope
                envelopes = np.abs(hilbert(raw, axis=1)).astype(np.float32) 
                
                # Standardize width to 2120
                Nt = envelopes.shape[1]
                if Nt > target_len:
                    envelopes = envelopes[:, :target_len]
                elif Nt < target_len:
                    pad_len = target_len - Nt
                    envelopes = np.pad(envelopes, ((0, 0), (0, pad_len)), mode="constant")
            
            # --- Prepare Tensor (1, 1, 32, 2120) ---
            input_tensor = torch.from_numpy(envelopes).float().unsqueeze(0).unsqueeze(0).to(device)

            # --- B. Get Prediction ---
            with torch.no_grad():
                pred_norm = model(input_tensor).cpu().numpy().flatten() # (4,)

            # --- C. Save to New H5 File ---
            # Naming format: sample_1.h5, sample_2.h5, etc.
            out_filename = f"sample_{i+1}.h5"
            out_path = os.path.join(output_folder, out_filename)
            
            with h5py.File(out_path, "w") as f_out:
                # Store the predicted normalized coefficients
                f_out.create_dataset("FlexSA_Prediction", data=pred_norm)
                
                # Optional: Store denormalized physical coefficients for easy access
                pred_physical = denormalize_coeffs(pred_norm)
                f_out.create_dataset("FlexSA_Coeffs_Physical", data=pred_physical)

            if (i+1) % 10 == 0 or (i+1) == len(eval_files):
                print(f"Processed [{i+1}/{len(eval_files)}] -> {out_filename}")

        except Exception as e:
            print(f"Error processing file {fp}: {e}")

    print(f"\nBatch processing complete. All files saved to: {output_folder}")

if __name__ == "__main__":
    run_batch_evaluation()