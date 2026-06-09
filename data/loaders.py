"""
Data loaders
"""
import os
import tarfile
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
import torchvision.datasets as datasets


class PartialDataset(Dataset):
    def __init__(self, dataset, n_items=10):
        self.dataset = dataset
        self.n_items = n_items

    def __getitem__(self, idx):
        return self.dataset[idx]

    def __len__(self):
        return min(self.n_items, len(self.dataset))


def _prepare_local_cifar10(root):
    extracted_dir = os.path.join(root, "cifar-10-batches-py")
    archive_path = os.path.join(root, "cifar-10-python.tar.gz")
    if os.path.isdir(extracted_dir):
        return True
    if os.path.isfile(archive_path):
        try:
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(path=root)
            return os.path.isdir(extracted_dir)
        except (tarfile.TarError, EOFError):
            return False
    return False


def _build_transform(train=False, augment=False):
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616],
    )
    ops = []
    if train and augment:
        ops.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])
    ops.extend([transforms.ToTensor(), normalize])
    return transforms.Compose(ops)


def get_cifar_loader(root='../data/', batch_size=128, train=True, shuffle=True, num_workers=4, n_items=-1, download=None, augment=False):
    data_transforms = _build_transform(train=train, augment=augment)

    local_ready = _prepare_local_cifar10(root)
    if download is None:
        download = not local_ready
    dataset = datasets.CIFAR10(root=root, train=train, download=download, transform=data_transforms)
    if n_items > 0:
        dataset = PartialDataset(dataset, n_items)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    return loader


def get_cifar_loaders(
    root='../data/',
    batch_size=128,
    num_workers=4,
    train_items=-1,
    val_items=-1,
    test_items=-1,
    val_ratio=0.1,
    split_seed=2026,
    download=None,
    augment_train=False,
):
    train_transforms = _build_transform(train=True, augment=augment_train)
    eval_transforms = _build_transform(train=False, augment=False)
    local_ready = _prepare_local_cifar10(root)
    if download is None:
        download = not local_ready

    full_train = datasets.CIFAR10(root=root, train=True, download=download, transform=train_transforms)
    full_eval_train = datasets.CIFAR10(root=root, train=True, download=download, transform=eval_transforms)
    test_dataset = datasets.CIFAR10(root=root, train=False, download=download, transform=eval_transforms)

    val_size = int(len(full_train) * val_ratio)
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(split_seed)
    indices = torch.randperm(len(full_train), generator=generator).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    train_dataset = Subset(full_train, train_indices)
    val_dataset = Subset(full_eval_train, val_indices)

    if train_items > 0:
        train_dataset = PartialDataset(train_dataset, train_items)
    if val_items > 0:
        val_dataset = PartialDataset(val_dataset, val_items)
    if test_items > 0:
        test_dataset = PartialDataset(test_dataset, test_items)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    train_loader, val_loader, test_loader = get_cifar_loaders()
    print(len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
    for X, y in train_loader:
        print(X[0])
        print(y[0])
        print(X[0].shape)
        img = np.transpose(X[0], [1, 2, 0])
        plt.imshow(img * 0.5 + 0.5)
        plt.savefig('sample.png')
        print(X[0].max())
        print(X[0].min())
        break
