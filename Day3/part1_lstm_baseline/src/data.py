from collections import Counter
import torch
from torch.utils.data import Dataset

def tokenize(text):
    return str(text).strip().split()  # 교육용 공백 토크나이저

class Vocabulary:
    def __init__(self, max_size=30000, min_freq=1):
        self.itos = ["<pad>", "<unk>"]
        self.stoi = {w:i for i,w in enumerate(self.itos)}
        self.max_size, self.min_freq = max_size, min_freq

    def build(self, texts):
        counts = Counter(t for text in texts for t in tokenize(text))
        words = [w for w,c in counts.most_common() if c >= self.min_freq and w not in self.stoi]
        self.itos += words[:max(0, self.max_size-len(self.itos))]
        self.stoi = {w:i for i,w in enumerate(self.itos)}

    def encode(self, text, max_length):
        ids = [self.stoi.get(w, 1) for w in tokenize(text)][:max_length]
        return ids or [1]

class TextDataset(Dataset):
    def __init__(self, frame, vocab, label_to_id, max_length):
        self.texts = frame["text"].fillna("").astype(str).tolist()
        self.labels = [label_to_id[str(x)] for x in frame["label"]]
        self.vocab, self.max_length = vocab, max_length
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return torch.tensor(self.vocab.encode(self.texts[i], self.max_length)), torch.tensor(self.labels[i])

def collate_batch(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    padded = torch.zeros(len(xs), int(lengths.max()), dtype=torch.long)
    for i,x in enumerate(xs): padded[i,:len(x)] = x
    return padded, lengths, torch.stack(ys)
