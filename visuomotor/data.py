"""Episode-aware training windows over a prepared LIBERO virtual-target Zarr."""
import numpy as np
import torch
from torch.utils.data import Dataset
import zarr


def limits(array):
    minimum = torch.from_numpy(array.min(axis=0))
    span = torch.from_numpy(array.max(axis=0)) - minimum
    constant = span < 1e-4
    scale = 2 / torch.where(constant, 2., span)
    offset = torch.where(constant, -minimum, -1 - scale * minimum)
    return scale, offset


class Demonstrations(Dataset):
    def __init__(self, path, demos=50, cache_images=True):
        root = zarr.open_group(str(path), mode="r")
        data, meta = root["data"], root["meta"]
        ends = np.asarray(meta["episode_ends"], dtype=np.int64)
        starts = np.r_[0, ends[:-1]]
        if len(ends) < 2 or np.any(ends <= starts):
            raise ValueError("Expected at least two nonempty demonstrations")
        task_ids = np.asarray(data["task_id"], dtype=np.int64)
        by_task = task_ids[starts]
        chosen = []
        for task in np.unique(by_task):
            episodes = np.flatnonzero(by_task == task)
            if len(episodes) < demos:
                raise ValueError(f"Task {task} contains only {len(episodes)} demonstrations")
            chosen.extend(episodes[:demos])
        chosen.sort()
        if len(chosen) < 2:
            raise ValueError("At least two selected episodes are required")
        self.embeddings = np.asarray(meta["task_emb"], dtype=np.float32)
        self.names = list(root.attrs["task_names"])
        self.instructions = list(root.attrs["task_instructions"])
        if self.embeddings.shape != (len(self.names), 512) or len(self.instructions) != len(self.names):
            raise ValueError("Expected one 512-dimensional instruction embedding per task")
        self.lengths = (ends - starts)[chosen]
        self.starts = np.r_[0, self.lengths.cumsum()[:-1]]
        self.source = np.concatenate([np.arange(starts[i], ends[i]) for i in chosen])
        self.states = np.asarray(data["state"], dtype=np.float32)[self.source]
        self.actions = np.asarray(data["action"], dtype=np.float32)[self.source]
        self.task_ids = task_ids[self.source]
        self.images = data["head_camera"]
        if self.images.shape[1:] != (3, 128, 128):
            raise ValueError("Expected 128 x 128 channel-first agentview images")
        self.cached = cache_images
        if cache_images:
            images = np.empty((len(self.source), *self.images.shape[1:]), dtype=np.uint8)
            for i, start, length in zip(chosen, self.starts, self.lengths):
                images[start:start + length] = self.images[starts[i]:ends[i]]
            self.images = images
        # Training holds out the last selected episode. Each length-L episode
        # yields L-1 windows using 7 steps of padding on either side.
        self.window_ends = np.cumsum(self.lengths[:-1] - 1)

    def __len__(self):
        return int(self.window_ends[-1])

    def __getitem__(self, idx):
        episode = int(self.window_ends.searchsorted(idx, side="right"))
        before = int(self.window_ends[episode - 1]) if episode else 0
        position = np.arange(16) + idx - before - 7
        valid = (position >= 0) & (position < self.lengths[episode])
        rows = self.starts[episode] + position.clip(0, self.lengths[episode] - 1)
        obs_rows = rows[:8]
        if self.cached:
            image = self.images[obs_rows]
        else:
            image_rows = self.source[obs_rows]
            first = image_rows[0]
            image = self.images[first:image_rows[-1] + 1][image_rows - first]
        return (image, self.states[obs_rows], self.embeddings[self.task_ids[obs_rows]],
                self.actions[rows], valid)

    def fit_normalization(self, model):
        for name, data in (("action", self.actions), ("state", self.states)):
            scale, offset = limits(data)
            getattr(model, name + "_scale").copy_(scale)
            getattr(model, name + "_offset").copy_(offset)


class ShuffleBatches:
    """Preserve the reference NumPy epoch permutations and drop partial batches."""
    def __init__(self, count, batch):
        self.count, self.batch = count, batch
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return self.count // self.batch

    def __iter__(self):
        indices = self.rng.permutation(self.count)[:len(self) * self.batch]
        return iter(indices.reshape(-1, self.batch).tolist())
