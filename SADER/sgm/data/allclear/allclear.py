import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from sgm.data.sentinel.utils import process_MS, read_img


class AllClear(Dataset):
    def __init__(self, data_root, mode='train', manifest=None, multi_temporal=3,
                 rescale=True, preprocess=False, load_masks=True,
                 val_fraction=0.1, max_days=30, max_target_coverage=0.0, seed=23):
        self.data_root = Path(data_root)
        self.mode = mode
        self.multi_temporal = multi_temporal
        self.rescale = rescale
        self.preprocess = preprocess and mode == 'train'
        self.load_masks = load_masks
        self.filepair = []
        self.image_name = []
        self.dates = []

        if manifest is not None:
            with open(manifest, encoding='utf-8') as stream:
                samples = json.load(stream)
            for image_name, sample in samples.items():
                inputs = sorted(sample['s2_toa'])
                if len(inputs) != multi_temporal or len(sample['target']) != 1:
                    continue
                paths = [self.image_path(item[1]) for item in inputs]
                target = self.image_path(sample['target'][0][1])
                if target in paths or len(set(paths)) != multi_temporal:
                    continue
                required = paths + [target]
                if self.load_masks:
                    for path in paths + [target]:
                        mask = path.parent.parent / 'cld_shdw' / path.name.replace('s2_toa', 'cld_shdw')
                        required.append(mask)
                if not all(path.is_file() for path in required):
                    continue
                self.filepair.append(paths + [target])
                self.image_name.append(image_name)
                self.dates.append([datetime.fromisoformat(item[0]) for item in inputs])
            print(f'AllClear {mode}: kept {len(self.filepair)} of {len(samples)} manifest samples')
        elif mode in ['train', 'val']:
            self.get_paths(val_fraction, max_days, max_target_coverage, seed)

        if len(self.filepair) == 0:
            print(f'No AllClear {mode} samples found. Check the data root and manifest.')

    def __getitem__(self, index):
        paths = self.filepair[index]
        ret = {}
        ret['target'] = self.image_read(paths[-1])
        ret['S2'] = torch.stack([self.image_read(path) for path in paths[:-1]], dim=0)
        ret['dates'] = torch.tensor([(date - datetime(2014, 4, 3)).days
                                     for date in self.dates[index]], dtype=torch.float32)
        ret['image_path'] = paths[-1].as_posix()
        ret['sample_id'] = self.image_name[index]
        if self.load_masks:
            ret['masks'] = torch.stack([self.image_read(path, mask=True) for path in paths[:-1]])
            ret['target_mask'] = self.image_read(paths[-1], mask=True)
            ret['coverage'] = ret['masks'].mean(dim=(-2, -1))
        if self.preprocess:
            for axis in [-1, -2]:
                if torch.rand(()) < 0.5:
                    for key in ['target', 'S2', 'masks', 'target_mask']:
                        if key in ret:
                            ret[key] = ret[key].flip(axis)
        return ret

    def __len__(self):
        return len(self.filepair)

    def image_read(self, image_path, mask=False):
        if mask:
            image_path = image_path.parent.parent / 'cld_shdw' / image_path.name.replace('s2_toa', 'cld_shdw')
        with rasterio.open(image_path) as source:
            img = source.read([2, 5]) if mask else read_img(source)
        height, width = img.shape[-2:]
        top, left = (height - 256) // 2, (width - 256) // 2
        img = img[:, top:top + 256, left:left + 256]
        if mask:
            return torch.from_numpy(np.any(img > 0, axis=0).astype(np.float32))
        image = torch.from_numpy(process_MS(img, 'default'))
        if self.rescale:
            image = image * 2. - 1.
        return image

    def get_paths(self, val_fraction, max_days, max_target_coverage, seed):
        rois = sorted(path for path in self.data_root.glob('roi*') if path.is_dir())
        if len(rois) < 2:
            return
        # Use the same ROI split for both the training and validation datasets.
        ranked = sorted(rois, key=lambda path: hashlib.sha1(f'{seed}:{path.name}'.encode()).hexdigest())
        n_val = min(len(rois) - 1, max(1, round(len(rois) * val_fraction)))
        val_rois = [path.name for path in ranked[:n_val]]
        for roi in tqdm(rois, desc=f'AllClear {self.mode}'):
            if (roi.name in val_rois) != (self.mode == 'val'):
                continue
            images = sorted((self.capture_date(path), path) for path in roi.glob('*/s2_toa/*.tif'))
            for date, target in images:
                if self.image_read(target, mask=True).mean() > max_target_coverage:
                    continue
                candidates = []
                for time, path in images:
                    days = abs((time - date).total_seconds()) / 86400
                    if path != target and days <= max_days:
                        candidates.append((days, time, path))
                candidates.sort()
                if len(candidates) < self.multi_temporal:
                    continue
                inputs = sorted((time, path) for _, time, path in candidates[:self.multi_temporal])
                self.filepair.append([path for _, path in inputs] + [target])
                self.image_name.append(target.stem)
                self.dates.append([time for time, _ in inputs])

    def capture_date(self, image_path):
        metadata = image_path.with_name(image_path.stem + '_metadata.csv')
        if metadata.is_file():
            with metadata.open(newline='', encoding='utf-8') as stream:
                return datetime.fromisoformat(next(csv.DictReader(stream))['capture_date'])
        year, month, day = image_path.stem.split('_s2_toa_')[1].split('_')[:3]
        return datetime(int(year), int(month), int(day))

    def image_path(self, image_path):
        # Remove the original machine's directory prefix from manifest paths.
        parts = image_path.replace('\\', '/').split('/')
        for index, part in enumerate(parts):
            if part.startswith('roi') and part[3:].isdigit():
                return self.data_root.joinpath(*parts[index:])
        return self.data_root / image_path
