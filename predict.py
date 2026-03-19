import cv2
from regex import F
import torch

from model import LipModel

alphabet = "abcdefghijklmnopqrstuvwxyz "
blank = len(alphabet)

def beam_search_decode(log_probs, beam_width=5):

    log_probs = log_probs.squeeze(0)  # T, C
    T, C = log_probs.shape

    beams = [("", 0.0)]

    for t in range(T):
        new_beams = []

        for text, score in beams:
            for c in range(C):

                new_score = score + log_probs[t, c].item()

                if c == blank:
                    new_text = text
                else:
                    char = alphabet[c]
                    if len(text) == 0 or text[-1] != char:
                        new_text = text + char
                    else:
                        new_text = text

                new_beams.append((new_text, new_score))
        new_beams = sorted(new_beams, key=lambda x: x[1], reverse=True)
        beams = new_beams[:beam_width]

    return beams[0][0]

def load_model():
    model = LipModel(len(alphabet))
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
    model.eval()
    return model

def predict_video(video_path, model):

    frames = []

    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (96, 96))
        frame = frame / 255.0
        frames.append(frame)

        frames.append(frame)

    frames = torch.tensor(frames).float()
    frames = frames.permute(3, 0, 1, 2).unsqueeze(0)

    with torch.no_grad():
        pred = model(frames)

    log_probs = F.log_softmax(pred, dim=2)

    text = beam_search_decode(log_probs)

    return text