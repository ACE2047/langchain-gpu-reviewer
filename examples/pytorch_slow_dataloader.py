"""Anti-pattern: single-process DataLoader, no pin_memory, CPU-heavy transforms inline."""
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ImageSet(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.tf = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img)


def make_loader(paths):
    ds = ImageSet(paths)
    return DataLoader(ds, batch_size=64, shuffle=True, num_workers=0)


def consume(loader):
    for batch in loader:
        batch = batch.cuda()
        yield batch
