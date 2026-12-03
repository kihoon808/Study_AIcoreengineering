import argparse, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd, torch, yaml
from torch.utils.data import DataLoader
from src.data import Vocabulary, TextDataset, collate_batch
from src.model import LSTMClassifier
from src.engine import fit

p=argparse.ArgumentParser()
p.add_argument("--train",required=True); p.add_argument("--valid",required=True)
p.add_argument("--config",default="configs/default.yaml"); p.add_argument("--checkpoint",default="artifacts/best.pt")
a=p.parse_args()
cfg=yaml.safe_load(open(a.config,encoding="utf-8"))
random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
tr,va=pd.read_csv(a.train),pd.read_csv(a.valid)
labels=sorted(tr.label.astype(str).unique()); l2i={v:i for i,v in enumerate(labels)}
tr["label"]=tr.label.astype(str); va["label"]=va.label.astype(str)
if set(va.label)-set(l2i): raise ValueError("검증 데이터에 학습 데이터에 없는 label이 있습니다.")
vocab=Vocabulary(cfg["max_vocab_size"],cfg["min_freq"]); vocab.build(tr.text.fillna("").astype(str))
train=TextDataset(tr,vocab,l2i,cfg["max_length"]); valid=TextDataset(va,vocab,l2i,cfg["max_length"])
tl=DataLoader(train,batch_size=cfg["batch_size"],shuffle=True,collate_fn=collate_batch)
vl=DataLoader(valid,batch_size=cfg["batch_size"],shuffle=False,collate_fn=collate_batch)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=LSTMClassifier(len(vocab.itos),len(labels),cfg["embedding_dim"],cfg["hidden_dim"],cfg["dropout"]).to(device)
Path(a.checkpoint).parent.mkdir(parents=True,exist_ok=True)
fit(model,tl,vl,cfg,device,a.checkpoint)
torch.save({"vocab":vocab.itos,"labels":labels,"config":cfg},str(a.checkpoint)+".meta")
