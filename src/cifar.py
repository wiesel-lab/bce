"""Image classification with soft labels (Section VI-D): teacher, student, and
the soft-label dataset with test-time augmentation.

The teacher (BasicBlock, Root, Tree, SimpleDLA) is taken from
https://github.com/kuangliu/pytorch-cifar, see LICENSE-pytorch-cifar.txt.
"""
import pickle as pkl

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)

CROPS_TRANSFORM = transforms.Compose([
    transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
    transforms.Lambda(lambda crops: torch.stack([transforms.Normalize(CIFAR_MEAN, CIFAR_STD)(crop) for crop in crops])),
])


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Root(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1):
        super(Root, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=1, padding=(kernel_size - 1) // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, xs):
        x = torch.cat(xs, 1)
        out = F.relu(self.bn(self.conv(x)))
        return out


class Tree(nn.Module):
    def __init__(self, block, in_channels, out_channels, level=1, stride=1):
        super(Tree, self).__init__()
        self.root = Root(2*out_channels, out_channels)
        if level == 1:
            self.left_tree = block(in_channels, out_channels, stride=stride)
            self.right_tree = block(out_channels, out_channels, stride=1)
        else:
            self.left_tree = Tree(block, in_channels,
                                  out_channels, level=level-1, stride=stride)
            self.right_tree = Tree(block, out_channels,
                                   out_channels, level=level-1, stride=1)

    def forward(self, x):
        out1 = self.left_tree(x)
        out2 = self.right_tree(out1)
        out = self.root([out1, out2])
        return out


class SimpleDLA(nn.Module):
    def __init__(self, block=BasicBlock, num_classes=10):
        super(SimpleDLA, self).__init__()
        self.base = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(True)
        )

        self.layer1 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(True)
        )

        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True)
        )

        self.layer3 = Tree(block,  32,  64, level=1, stride=1)
        self.layer4 = Tree(block,  64, 128, level=2, stride=2)
        self.layer5 = Tree(block, 128, 256, level=2, stride=2)
        self.layer6 = Tree(block, 256, 512, level=1, stride=2)
        self.linear = nn.Linear(512, num_classes)

    def forward(self, x):
        out = self.base(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.layer6(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


class Student(nn.Module):
    """Two convolutions (16 and 32 channels) and one fully connected layer.
    Returns logits."""

    def __init__(self):
        super(Student, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1)
        self.fc1 = nn.Linear(6272, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        return self.fc1(torch.flatten(x, 1))


def random_crops(img, num_crops, size=32, padding=4):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(size=size, padding=padding),
    ])
    return [transform(img) for _ in range(num_crops)]


class SoftLabelsDataset(Dataset):
    """num_crops random crops of every image, with its hard and soft label."""

    def __init__(self, path, num_crops=20, size=None):
        with open(path, 'rb') as f:
            images, self.labels, self.soft_labels = pkl.load(f)
        self.images = [torch.from_numpy(image) for image in images[:size]]
        self.num_crops = num_crops

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        crops = CROPS_TRANSFORM(random_crops(self.images[idx], self.num_crops))
        return crops, torch.tensor(self.labels[idx]), torch.tensor(self.soft_labels[idx])


def distillation_loss(output, target, soft_target, num_crops, bce, T=20, lamda_soft=1, lamda_hard=1):
    """Eq. (33)-(34): hard-label cross entropy plus the squared error to the
    teacher's soft labels, averaged over the crops before squaring for BCE and
    after squaring for EMMSE.
    output: [N * num_crops, 10] logits; target: [N]; soft_target: [N, 10] logits."""
    N = len(target)
    target = target.reshape(N, 1).expand(N, num_crops).reshape(-1)
    output_soft = F.log_softmax(output / T, dim=1).reshape(N, num_crops, 10)
    soft_target = F.log_softmax(soft_target / T, dim=1).reshape(N, 1, 10)
    if bce:
        soft = torch.mean(torch.mean(output_soft - soft_target, 1) ** 2)
    else:
        soft = torch.mean((output_soft - soft_target) ** 2)
    hard = F.nll_loss(F.log_softmax(output, dim=1), target)
    return lamda_soft * soft + lamda_hard * hard


def accuracy_over_crops(model, loader, device):
    """Accuracy (in %) when the scores (log-probabilities) are averaged over the crops."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for data, target, _ in loader:
            data, target = data.to(device), target.to(device)
            N, num_crops = data.shape[:2]
            scores = F.log_softmax(model(data.reshape(N * num_crops, *data.shape[2:])), dim=1)
            output = scores.reshape(N, num_crops, 10).mean(1)
            correct += (output.argmax(dim=1) == target).sum().item()
            total += N
    return 100.0 * correct / total
