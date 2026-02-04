import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from model import get_model
from dataloader import get_dataloaders
import matplotlib.pyplot as plt


# ---------- helpers ----------
def make_tiles(w, h, tile, stride):
    # yields (x0, y0, x1, y1)
    for y0 in range(0, h, stride):
        for x0 in range(0, w, stride):
            x1, y1 = min(x0 + tile, w), min(y0 + tile, h)
            yield x0, y0, x1, y1

def load_checkpoint(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()
    return model

# ---------- main tiling inference ----------
@torch.no_grad()
def infer_big_image(
    image_path: str,
    model,
    classes: list[str],
    tile_size: int = 512,
    overlap: int = 128,
    sick_threshold: float = 0.5,
):
    device = next(model.parameters()).device
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    stride = tile_size - overlap
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    healthy_idx = [i for i, c in enumerate(classes) if "healthy" in c.lower()]
    results = []

    for (x0, y0, x1, y1) in make_tiles(w, h, tile_size, stride):
        patch = img.crop((x0, y0, x1, y1))

        # pad edge tiles
        if (x1 - x0) != tile_size or (y1 - y0) != tile_size:
            padded = Image.new("RGB", (tile_size, tile_size))
            padded.paste(patch, (0, 0))
            patch = padded

        x = tfm(patch).unsqueeze(0).to(device)   # [1,3,224,224]
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]

        p_healthy = probs[healthy_idx].sum().item() if healthy_idx else 0.0
        p_sick = 1.0 - p_healthy

        results.append({
            "bbox": (x0, y0, x1, y1),
            "p_healthy": p_healthy,
            "p_sick": p_sick,
            "is_sick": p_sick >= sick_threshold,
        })

        # Show the tile and the probabilities
        #plt.imshow(patch)
        #plt.title(f"P(healthy)={p_healthy:.3f}, P(sick)={p_sick:.3f}")
        #plt.show()    

    return {"image_size": (w, h), "tile_size": tile_size, "stride": stride, "results": results}

def render_sick_overlay(image_path, tile_results, out_path="overlay.png",
                        sick_color=(255, 0, 0), healthy_color=(0, 255, 0),
                        alpha_max=140, threshold=0.5):
    """
    tile_results: list of dicts like {"bbox": (x0,y0,x1,y1), "p_sick": float}
    Produces an overlay the same resolution as the input image.
    """
    base = Image.open(image_path).convert("RGBA")
    w, h = base.size

    overlay = np.zeros((h, w, 4), dtype=np.uint8)

    for r in tile_results:
        x0, y0, x1, y1 = r["bbox"]
        p_sick = float(r["p_sick"])

        if p_sick >= threshold:
            color = sick_color
            a = int(min(alpha_max, alpha_max * p_sick))
        else:
            color = healthy_color
            a = int(min(alpha_max, alpha_max * (1.0 - p_sick)))

        overlay[y0:y1, x0:x1, 0] = color[0]
        overlay[y0:y1, x0:x1, 1] = color[1]
        overlay[y0:y1, x0:x1, 2] = color[2]
        overlay[y0:y1, x0:x1, 3] = a

    overlay_img = Image.fromarray(overlay, mode="RGBA")
    out = Image.alpha_composite(base, overlay_img).convert("RGB")
    out.save(out_path)
    return out_path

# ---------- usage ----------
train_loader, val_loader, classes = get_dataloaders(data_dir="data/PlantVillage", batch_size=32)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_model(num_classes=len(classes)).to(device)
model = load_checkpoint(model, "models/disease_classifier/mobilenetv3_stage1.pt", device)
out = infer_big_image("data/big.jpg", model, classes, tile_size=512, overlap=128, sick_threshold=0.98)
sick_tiles = [r for r in out["results"] if r["is_sick"]]
print("Total tiles:", len(out["results"]), "Sick tiles:", len(sick_tiles))
render_sick_overlay("data/big.jpg", out["results"], out_path="big_overlay.png")
