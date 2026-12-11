import subprocess
from pathlib import Path
'''
This Python utility runs prediction on the testing data.
'''

file_loc = ['windows', 'ICT68']
def run_prediction(n = 0):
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
for n in range(len(file_loc)):
  file_path = Path(f'C:/Users/{file_loc[n]}')
  print('Running prediction for:', file_path)
  if file_path.exists():
      powershell_cmd, run_result_cmd = run_prediction(n)

      subprocess.run(["powershell", "-Command", powershell_cmd], check=True)
      subprocess.run(["powershell", "-Command", run_result_cmd], check=True)
  else:
      print(f"Path does not exist: {file_path}\n============================\n")