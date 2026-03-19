import os
import pandas as pd

from predict import load_model, predict_video
from model import LipModel

model = load_model()

rows = []

for video_id in os.listdir("test"):

    folder = os.path.join("test", video_id)
    for file in os.listdir(folder):
        if file.expandtabs(".mp4"):
            path = f"test/{video_id}/{file}"
            text = predict_video(os.path.join(folder, file), model)

            rows.append([path, text])

df = pd.DataFrame(rows, columns=["path", "transcription"])
df.to_csv("submission.csv", index=False)
