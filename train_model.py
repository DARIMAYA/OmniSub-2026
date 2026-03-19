from dataset import LipDataset
from model import LipModel

import torch
from torch.utils.data import DataLoader
import torch.nn as nn

alphabet = "abcdefghijklmnopqrstuvwxyz "
vocab_size = len(alphabet)

dataset = LipDataset("train")
loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=lambda x: x)

model = LipModel(vocab_size)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CTCLoss(blank=vocab_size)

def text_to_tensor(text):
    mapping = {c:i for i, c in enumerate(alphabet)}

    ids = []

    for c in text:
        if c in mapping:
            ids.append(mapping[c])
    
    return torch.tensor(ids)


for epoch in range(5):

    for batch in loader:

        frames = torch.stack([item[0] for item in batch])
        targets = [item[1] for item in batch]

        frames = frames.float()

        print("FRAMES SHAPE:", frames.shape)
        output = model(frames)

        input_lengths = torch.full(
            (frames.size(0),), output.size(1), dtype=torch.long
        )

        target_lengths = torch.tensor([t.size(0) for t in targets])

        targets_concat = torch.cat(targets)

        loss = criterion(
            output.log_softmax(2).permute(1, 0, 2),
            targets_concat,
            input_lengths,
            target_lengths
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print("LOSS:", loss.item())

    print(f"epoch {epoch} done")

torch.save(model.state_dict(), "model.pth")