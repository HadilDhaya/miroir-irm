"""Architectures : CNN from scratch, transfer learning, fine-tuning."""
import timm
import torch
import torch.nn as nn


def bloc(entree, sortie):
    return nn.Sequential(nn.Conv2d(entree, sortie, 3, padding=1, bias=False), nn.BatchNorm2d(sortie),
                         nn.ReLU(), nn.MaxPool2d(2))


class CNN(nn.Module):
    """Approche 1 : 4 blocs convolutifs entraînés à partir de zéro."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(bloc(1, 32), bloc(32, 64), bloc(64, 128), bloc(128, 256))
        self.classifieur = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(256, 4))

    def forward(self, x):
        return self.classifieur(self.features(x))


class Transfer(nn.Module):
    """Approche 2 : EfficientNet-B0 (ImageNet) gelé, seule la tête est entraînée."""

    def __init__(self, preentraine=True):
        super().__init__()
        self.base = timm.create_model('efficientnet_b0', pretrained=preentraine, num_classes=0)
        self.tete = nn.Sequential(nn.Dropout(0.4), nn.Linear(self.base.num_features, 4))
        for p in self.base.parameters():
            p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()                    # la base gelée garde ses statistiques
        return self

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.tete(self.base(x))


class FineTune(Transfer):
    """Approche 3 : on part de l'approche 2 et on dégèle la fin du réseau."""

    def __init__(self, depart=None):
        super().__init__(preentraine=False)
        if depart:
            self.load_state_dict(torch.load(depart, map_location='cpu'))
        for partie in (self.base.blocks[-2:], self.base.conv_head, self.base.bn2):
            for p in partie.parameters():
                p.requires_grad = True
