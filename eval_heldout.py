from pathlib import Path
import torch
from torchvision import datasets, transforms
import predict as p

def evaluate_heldout(heldout_dir: Path = Path("eval_heldout"), ckpt_path: Path = Path("chess_cnn.pt")) -> None:
    if not heldout_dir.exists():
        print(f"Held-out directory '{heldout_dir}' not found.")
        return

    ckpt = torch.load(ckpt_path, map_location="cpu")
    raw_classes = ckpt["idx_to_class"]
    class_names = (
        [raw_classes[i] for i in range(len(raw_classes))]
        if isinstance(raw_classes, dict)
        else list(raw_classes)
    )

    model = p.ChessSquareCNN(num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    ds = datasets.ImageFolder(heldout_dir, transform=tf)
    if len(ds) == 0:
        print("No images found in held-out directory.")
        return

    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False)
    correct = 0
    total = 0
    errors = []

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(loader):
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            for i in range(x.size(0)):
                global_i = batch_idx * 64 + i
                img_path, _ = ds.samples[global_i]
                true_lbl = ds.classes[y[i].item()]
                pred_lbl = class_names[preds[i].item()]
                total += 1
                if pred_lbl == true_lbl:
                    correct += 1
                else:
                    errors.append((img_path, true_lbl, pred_lbl, confs[i].item()))

    acc = 100.0 * correct / max(1, total)
    print(f"Held-out Accuracy: {correct}/{total} ({acc:.2f}%)")
    for path_str, true_lbl, pred_lbl, conf in errors:
        print(f"  MISS: {path_str} | true={true_lbl} pred={pred_lbl} conf={conf:.3f}")

if __name__ == "__main__":
    evaluate_heldout()
