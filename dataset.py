import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

alphabet = "abcdefghijklmnopqrstuvwxyz "
MAX_FRAMES = 20

def text_to_tensor(text):
    mapping = {c: i for i, c in enumerate(alphabet)}
    return torch.tensor([mapping[c] for c in text if c in mapping], dtype=torch.long)

class LipDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []

        for vidio_id in os.listdir(root_dir):
            folder =os.path.join(root_dir, vidio_id)

            for file in os.listdir(folder):
                if file.endswith(".mp4"):
                    clip = file[:-4]

                    video_path = os.path.join(folder, file)
                    text_path = os.path.join(folder, clip + ".txt")

                    if os.path.exists(text_path):
                        self.samples.append((video_path, text_path))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        video_path, text_path = self.samples[index]

        frames = []
        cap = cv2.VideoCapture(video_path)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (96, 96))
            frame = frame / 255.0
            frames.append(frame)
        
        cap.release()

        frames = np.array(frames)

        if len(frames) > MAX_FRAMES:
            frames = frames[:MAX_FRAMES]

        if len(frames) < MAX_FRAMES:
            pad = np.zeros((MAX_FRAMES - len(frames), 96, 96, 3))
            frames = np.concatenate([frames, pad], axis=0)
        
        frames = torch.tensor(frames).float()
        frames = frames.permute(3, 0, 1, 2)

        with open(text_path) as f:
            text = f.readline().replace("Text:", "").strip()

        text_tensor = text_to_tensor(text)

        return frames, text_tensor

