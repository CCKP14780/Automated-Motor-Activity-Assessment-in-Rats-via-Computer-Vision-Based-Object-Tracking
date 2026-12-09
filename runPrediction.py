import subprocess
'''
This Python utility runs prediction on the testing data.
'''

# Store the command directly as a string
import subprocess

def run_prediction(n = 0):
  file_loc = ['ICT68', 'windows']

  powershell_cmd = rf"""
  sleap predict `
    --gui `
    --data_path "C:/Users/{file_loc[n]}/Documents/GitHub/Automated-Motor-Activity-Assessment-in-Rats-via-Computer-Vision-Based-Object-Tracking/sleap-labeling/datasets/test/M15.mov" `
    --video_index 0 `
    --model_paths "C:/Users/{file_loc[n]}/Documents/GitHub/Automated-Motor-Activity-Assessment-in-Rats-via-Computer-Vision-Based-Object-Tracking/sleap-labeling/models/260924_154748.centroid.n=409" `
    --model_paths "C:/Users/{file_loc[n]}/Documents/GitHub/Automated-Motor-Activity-Assessment-in-Rats-via-Computer-Vision-Based-Object-Tracking/sleap-labeling/models/260924_224711.centered_instance.n=409" `
    --max_instances 1 `
    --tracking `
    --track_matching_method hungarian `
    --tracking_window_size 20 `
    --candidates_method local_queues `
    --max_tracks 1 `
    --features centroids `
    --scoring_method euclidean_dist `
    -o "C:/Users/{file_loc[n]}/Documents/GitHub/Automated-Motor-Activity-Assessment-in-Rats-via-Computer-Vision-Based-Object-Tracking/sleap-labeling/predictions/M15.n409.rgb.predictions.slp"
  """

  run_result_cmd = rf"""
    uv run sleap-label "C:/Users/{file_loc[n]}/Documents/GitHub/Automated-Motor-Activity-Assessment-in-Rats-via-Computer-Vision-Based-Object-Tracking/sleap-labeling/predictions/M15.n409.rgb.predictions.slp"
  """
  return powershell_cmd, run_result_cmd

# Execute via PowerShell
powershell_cmd, run_result_cmd = run_prediction(1)
subprocess.run(["powershell", "-Command", powershell_cmd], check=True)
subprocess.run(["powershell", "-Command", run_result_cmd], check=True)