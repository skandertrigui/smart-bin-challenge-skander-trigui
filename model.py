"""The model: which network, how images enter it, how it is saved."""
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 224

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_model(name, pretrained=True, unfreeze_tail=False):
    """Return the network `name` with 5 outputs, one per class."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)

    # TO_DO 1: adapt the network to our 5 classes.
    for param in model.parameters():
        param.requires_grad = False

    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))

    # Levier 2 : dégel ciblé des derniers blocs.
    if unfreeze_tail:
        if name == "resnet18":
            for param in model.layer4.parameters():
                param.requires_grad = True
        elif name == "mobilenet_v3_small":
            for param in model.features[-2:].parameters():
                param.requires_grad = True
        elif name == "efficientnet_b0":
            for param in model.features[-2:].parameters():
                param.requires_grad = True

    return model


@torch.no_grad()
def predict(model, images):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()

    # TO_DO 2: images -> probabilities.
    batch = torch.stack([eval_transform(image.convert("RGB")) for image in images])

    device = next(model.parameters()).device
    batch = batch.to(device)

    logits = model(batch)
    return torch.softmax(logits, dim=1).cpu()


def save_model(model, name, path="model.pt"):
    torch.save({"name": name, "weights": model.state_dict()}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    model = build_model(saved["name"], pretrained=False, unfreeze_tail=False)
    model.load_state_dict(saved["weights"])
    return model.eval()