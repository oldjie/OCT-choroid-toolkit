import random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from tqdm import tqdm
from .annotations import read_annotations
from .imaging import image_files, read_image
from .inference import normalize
from .model import UNet, CombinedLoss

class OCTDataset(Dataset):
    def __init__(self, items, augment=False):
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image_path, label_path = self.items[index]
        image = read_image(image_path)
        original_h, original_w = image.shape
        curves, width, height = read_annotations(label_path)
        if (original_w, original_h) != (width, height):
            raise ValueError('Image and annotation dimensions must match')
        image = cv2.resize(normalize(image), (768, 512))
        xs = np.arange(768) * width / 768
        curves = np.stack([np.interp(xs, np.arange(width), c) * 512 / height for c in curves])
        if self.augment:
            if random.random() < 0.5:
                image, curves = image[:, ::-1].copy(), curves[:, ::-1].copy()
            if random.random() < 0.5:
                image = np.clip(image * random.uniform(0.9, 1.1) + random.uniform(-0.08, 0.08), 0, 1)
            if random.random() < 0.5:
                shift = random.randint(-12, 12)
                image = cv2.warpAffine(image, np.float32([[1, 0, 0], [0, 1, shift]]), (768, 512), borderMode=cv2.BORDER_REFLECT_101)
                curves = np.clip(curves + shift, 0, 511)
        yy = np.arange(512, dtype=np.float32)[None, :, None]
        masks = np.exp(-0.5 * ((yy - curves[:, None, :]) / 3.0) ** 2).astype(np.float32)
        return torch.from_numpy(image[None].astype(np.float32)), torch.from_numpy(masks)

def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    items = []
    for image in image_files(args.images):
        label = Path(args.labels) / (image.stem + '.json')
        if not label.is_file():
            raise ValueError(f'Missing annotation for {image.name}')
        items.append((image, label))
    if not 2 <= args.folds <= len(items):
        raise ValueError('Fold count must be between 2 and the number of paired images')
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError('Epochs, batch size and learning rate must be positive')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    for fold, (tr, va) in enumerate(KFold(args.folds, shuffle=True, random_state=args.seed).split(items)):
        training = DataLoader(OCTDataset([items[i] for i in tr], True), batch_size=args.batch_size, shuffle=True)
        validation = DataLoader(OCTDataset([items[i] for i in va]), batch_size=args.batch_size)
        model = UNet().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        criterion = CombinedLoss()
        best = float('inf')
        for epoch in range(args.epochs):
            model.train()
            for images, targets in tqdm(training, desc=f'Fold {fold}, epoch {epoch + 1}'):
                optimizer.zero_grad()
                loss = criterion(model(images.to(device)), targets.to(device))
                loss.backward()
                optimizer.step()
            model.eval()
            total = 0.0
            with torch.no_grad():
                for images, targets in validation:
                    total += criterion(model(images.to(device)), targets.to(device)).item() * len(images)
            value = total / len(validation.dataset)
            print(f'Fold {fold}, epoch {epoch + 1}: validation_loss={value:.6f}')
            if value < best:
                best = value
                torch.save(model.state_dict(), output / f'best_fold{fold}.pth')
