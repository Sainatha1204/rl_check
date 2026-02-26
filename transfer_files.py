import h5py
import os
import numpy as np

# Set environment paths for ultrasound beamforming utilities
os.environ['CUDA_PATH'] = r"C:\anaconda3\envs\usbeam"
os.environ['PATH'] = r"C:\anaconda3\envs\usbeam\bin;" + os.environ['PATH']

# Import the necessary functions from your utility script
from beamforming_utils import calculate_geometry

def denormalize_coeffs(coeffs_norm):
    """Denormalizes the coefficients using SIT research bounds."""
    c_min = np.array([-0.009956801389917986, -0.06742312763283612, -0.3786071098004833, 0.6689206720122054])
    c_max = np.array([0.009980172989172881, -0.01273221419905153, 0.3670149825605184, 2.4858517189231795])
    return coeffs_norm * (c_max - c_min) + c_min

def update_eval_files_in_place(src_folder, dest_folder):
    """
    Updates existing eval files in the destination folder with new predictions 
    and re-computes the flexsa geometry.
    """
    print(f"Directly updating files in: {dest_folder}")
    
    success_count = 0
    
    # Iterate through the expected range (0 to 224)
    for i in range(225):
        # Alignment logic: sample_1 (src) matches eval_sample_0 (dest)
        src_filename = f"sample_{i+1}.h5"
        dest_filename = f"eval_sample_{i}.h5"
        
        src_path = os.path.join(src_folder, src_filename)
        eval_path = os.path.join(dest_folder, dest_filename)
        
        # Check if both files exist before proceeding
        if not os.path.exists(src_path):
            continue
        if not os.path.exists(eval_path):
            print(f"[MISSING] {dest_filename} not found in destination.")
            continue
            
        try:
            # 1. Extract Prediction from the sequential batch results (1-225)
            with h5py.File(src_path, 'r') as f_src:
                flexsa_data = f_src['FlexSA_Prediction'][()]
                
            # 2. Update the evaluation file in-place using 'a' (append/edit) mode
            with h5py.File(eval_path, 'a') as f_dest:
                # Store the prediction under your requested variable name
                if 'flexsa_predicted_final' in f_dest:
                    f_dest['flexsa_predicted_final'][...] = flexsa_data
                else:
                    f_dest.create_dataset('flexsa_predicted_final', data=flexsa_data)
                
                # 3. Compute and Update the specific geometry for this prediction
                flexsa_coeffs_phys = denormalize_coeffs(flexsa_data)
                
                # Calculate new geometry (returns xm, zm arrays of shape (1, 32))
                xm, zm = calculate_geometry(flexsa_coeffs_phys)
                geom_array = np.vstack((xm[0], zm[0])).astype(np.float32) # Shape (2, 32)
                
                # Save as flexsa_geom_final
                if 'flexsa_geom_final' in f_dest:
                    f_dest['flexsa_geom_final'][...] = geom_array
                else:
                    f_dest.create_dataset('flexsa_geom_final', data=geom_array)
                
            success_count += 1
            if success_count % 50 == 0:
                print(f"Updated {success_count} files in-place...")

        except Exception as e:
            print(f"[ERROR] Failed to update index {i}: {e}")

    print(f"\nSuccessfully updated {success_count} files in the destination folder.")

if __name__ == "__main__":
    # Source: The folder where sample_1 to sample_225 are saved
    src = r"C:\Users\researcher\Desktop\rnn\final_attn_rnet\gemini\flexsa_predicted"
    # Destination: The evaluation folder containing eval_sample_0 to eval_sample_224
    dest = r"C:\Users\researcher\Desktop\rl_miccai\analysis_cnn_features\MICCAI\plots_ieee_miccai\miccal_eval_double_cyst_vessel\h5_files"
    
    update_eval_files_in_place(src, dest)