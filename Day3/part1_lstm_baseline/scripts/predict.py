import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from src.data import Vocabulary
from src.model import LSTMClassifier

p=argparse.ArgumentParser(); p.add_argument("--text",required=True); p.add_argument("--checkpoint",default="artifacts/best.pt")
a=p.parse_args()
meta=torch.load(a.checkpoint+".meta",map_location="cpu",weights_only=False); c=meta["config"]
v=Vocabulary(); v.itos=meta["vocab"]; v.stoi={w:i for i,w in enumerate(v.itos)}
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
m=LSTMClassifier(len(v.itos),len(meta["labels"]),c["embedding_dim"],c["hidden_dim"],c["dropout"]).to(device)
m.load_state_dict(torch.load(a.checkpoint,map_location=device,weights_only=True)); m.eval()
ids=v.encode(a.text,c["max_length"]); x=torch.tensor([ids]).to(device); n=torch.tensor([len(ids)])
with torch.no_grad(): prob=m(x,n).softmax(1)[0]
i=int(prob.argmax()); print({"label":meta["labels"][i],"confidence":round(float(prob[i]),4)})
