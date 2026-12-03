import torch
from sklearn.metrics import accuracy_score, f1_score

def epoch(model, loader, optimizer, device):
    train = optimizer is not None
    model.train(train)
    losses, preds, gold = [], [], []
    with torch.set_grad_enabled(train):
        for ids, lengths, labels in loader:
            ids, lengths, labels = ids.to(device), lengths.to(device), labels.to(device)
            logits = model(ids, lengths)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            losses.append(loss.item())
            preds.extend(logits.argmax(1).detach().cpu().tolist())
            gold.extend(labels.cpu().tolist())
    return {"loss": sum(losses)/max(1,len(losses)),
            "accuracy": accuracy_score(gold,preds),
            "macro_f1": f1_score(gold,preds,average="macro",zero_division=0)}

def fit(model, train_loader, valid_loader, cfg, device, save_path):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    best = -1
    for e in range(cfg["epochs"]):
        tr = epoch(model, train_loader, opt, device)
        va = epoch(model, valid_loader, None, device)
        print(f"Epoch {e+1}: train={tr} valid={va}")
        if va["macro_f1"] > best:
            best = va["macro_f1"]
            torch.save(model.state_dict(), save_path)
