from predict import predict_video, load_model
from dataset import LipDataset
from jiwer import wer

dataset = LipDataset("train")
model = load_model()

total = 0
count = 0

for i in range(10):  # проверяем 10 видео

    frames, text_tensor = dataset[i]

    video_path = dataset.samples[i][0]

    pred = predict_video(video_path, model)

    with open(dataset.samples[i][1]) as f:
        true_text = f.readline().replace("Text:", "").strip()

    print("TRUE:", true_text)
    print("PRED:", pred)
    print()

    total += wer(true_text, pred)
    count += 1

print("WER:", total / count)