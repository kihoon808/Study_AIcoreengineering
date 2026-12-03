import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch, pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from src.data import Vocabulary, TextDataset, collate_batch
from src.model import LSTMClassifier

p=argparse.ArgumentParser(); p.add_argument("--data",required=True); p.add_argument("--checkpoint",default="artifacts/best.pt")
a=p.parse_args()
meta=torch.load(a.checkpoint+".meta",map_location="cpu",weights_only=False); c=meta["config"]
v=Vocabulary(); v.itos=meta["vocab"]; v.stoi={w:i for i,w in enumerate(v.itos)}
labels=meta["labels"]; df=pd.read_csv(a.data); df["label"]=df.label.astype(str)
ds=TextDataset(df,v,{x:i for i,x in enumerate(labels)},c["max_length"])
loader=DataLoader(ds,batch_size=c["batch_size"],collate_fn=collate_batch)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
m=LSTMClassifier(len(v.itos),len(labels),c["embedding_dim"],c["hidden_dim"],c["dropout"]).to(device)
m.load_state_dict(torch.load(a.checkpoint,map_location=device,weights_only=True)); m.eval()
preds=[]; gold=[]
with torch.no_grad():
    for x,n,y in loader:
        preds += m(x.to(device),n.to(device)).argmax(1).cpu().tolist(); gold += y.tolist()
label_ids = list(range(len(labels)))
print(classification_report(gold,preds,labels=label_ids,target_names=labels,zero_division=0))
print(confusion_matrix(gold,preds,labels=label_ids))
