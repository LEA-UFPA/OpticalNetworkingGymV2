import os
import pandas as pd

results_dir = r"C:\Users\LLM\Documents\Simulador\OpticalNetworkingGymV2\results"
folders = [f for f in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, f))]

for folder in folders:
    episodes_path = os.path.join(results_dir, folder, "episodes.csv")
    eps = None
    reqs = None
    
    if os.path.exists(episodes_path):
        try:
            df = pd.read_csv(episodes_path)
            if not df.empty:
                if 'episode_index' in df.columns:
                    eps = df['episode_index'].nunique()
                if 'steps_requested' in df.columns:
                    reqs = df['steps_requested'].max()
                print(f"{folder}: {eps} episodes, {reqs} requests")
            else:
                print(f"{folder}: Empty episodes.csv")
        except Exception as e:
            print(f"{folder}: Error reading {e}")
    else:
        print(f"{folder}: No episodes.csv found")
