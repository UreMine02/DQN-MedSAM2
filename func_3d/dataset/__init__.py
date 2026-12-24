from .btcv import BTCV
from .amos import AMOS
from .combined import Combined
from .sarcoma import Sarcoma
from .msd import MSD
from .splits import LengthBucketedDistributedSampler
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.data import Subset


def _build_loader(dataset, shuffle, num_workers, rank=None, world_size=None, distributed=False,
                  bucket_by_length=False):
    if distributed:
        if bucket_by_length:
            # n_pos is the number of slices the dataset returns for a row.
            sampler = LengthBucketedDistributedSampler(
                dataset, dataset.n_pos, num_replicas=world_size, rank=rank, shuffle=shuffle)
        else:
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle)
        return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers,
                          pin_memory=True, sampler=sampler)

    return DataLoader(dataset, batch_size=1, shuffle=shuffle, num_workers=num_workers, pin_memory=True)


def get_dataloader(args, rank=None, world_size=None, splits=("train", "val", "test")):
    unknown = set(splits) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"unknown split(s) {sorted(unknown)}; expected any of 'train', 'val', 'test'")

    want_train = "train" in splits
    want_val = "val" in splits and args.fold >= 0
    want_test = "test" in splits

    if args.dataset == 'combined': #nii
        build = lambda mode: Combined(args, mode=mode)
        workers = (4, 4)
    elif args.dataset == 'amos':
        '''amos data'''
        # AMOS predates the manifest CSVs and has no grouped split yet, so it has no
        # val fold to hold out -- an -eval_split val run on it has nothing to score.
        amos_kwargs = dict(transform=None, transform_msk=None, prompt=args.prompt)
        nice_train_loader = DataLoader(
            AMOS(args, args.data_path, mode='Training', **amos_kwargs),
            batch_size=1, shuffle=True, num_workers=8, pin_memory=True,
        ) if want_train else None
        nice_test_loader = DataLoader(
            AMOS(args, args.data_path, mode='Test', **amos_kwargs),
            batch_size=1, shuffle=False, num_workers=1, pin_memory=True,
        ) if want_test else None
        return nice_train_loader, None, nice_test_loader
        '''end'''
    elif args.dataset == 'sarcoma':
        build = lambda mode: Sarcoma(args, subset=mode)
        workers = (4, 4)
    elif args.dataset == 'msd':
        build = lambda mode: MSD(args, mode=mode)
        workers = (4, 4)
    elif args.dataset == 'btcv': #png
        '''btcv data'''
        build = lambda mode: BTCV(args, subset=mode)
        workers = (4, 4)
    else:
        raise ValueError(f"the dataset {args.dataset} is not supported now!!!")

    train_workers, eval_workers = workers

    nice_train_loader = (
        _build_loader(
            build("train"), shuffle=True, num_workers=train_workers,
            rank=rank, world_size=world_size, distributed=args.distributed,
            bucket_by_length=args.bucket_by_length,
        )
        if want_train else None
    )
    # distributed=False on purpose -- see the note in the docstring.
    nice_val_loader = (
        _build_loader(build("val"), shuffle=False, num_workers=eval_workers)
        if want_val else None
    )
    nice_test_loader = (
        _build_loader(build("test"), shuffle=False, num_workers=eval_workers)
        if want_test else None
    )

    return nice_train_loader, nice_val_loader, nice_test_loader
