import os
import pandas as pd
from predict import predict_video, load_model

model = load_model()

rows = []

for video_id in os.listdir("test"):

    folder = os.path.join("test", video_id)

    for file in os.listdir(folder):

        if file.endswith(".mp4"):

            full_path = os.path.join(folder, file)
            path = f"test/{video_id}/{file}"

            text = predict_video(full_path, model)

            rows.append([path, text])

df = pd.DataFrame(rows, columns=["path", "transcription"])

print("TOTAL FILES:", len(df))  # ← проверка

df.to_csv("submission.csv", index=False)
