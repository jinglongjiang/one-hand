import torch
import numpy as np
from torch.utils.data.dataset import Dataset, Subset


class ControlDataset(Dataset):
    def __init__(self, observations, actions, action_stds, values):
        super().__init__()
        self.observations = torch.tensor(np.array(observations)).float()
        self.actions = torch.tensor(np.array(actions)).float()
        self.action_stds = torch.tensor(np.array(action_stds)).float()
        self.values = torch.tensor(np.array(values)).float()
        self.data = [self.observations, self.actions, self.action_stds, self.values]

    def __getitem__(self, index) -> tuple:
        return (self.observations[index], self.actions[index], self.action_stds[index], self.values[index])

    def __len__(self):
        return len(self.observations)


def generate_subdataset(
    dataset: Dataset,
    subset_size=None,
    shuffle=False,
) -> Subset:
    """Return a view of the original dataset."""
    assert isinstance(dataset, Dataset)
    if subset_size is None or len(dataset) < subset_size:
        subset_size = len(dataset)
    indices = torch.randperm(len(dataset)) if shuffle else torch.arange(len(dataset))
    return Subset(dataset=dataset, indices=indices[-subset_size:])


def collate_fn(batch):
    obs, actions, action_stds, values = zip(*batch)
    obs = torch.stack(obs)
    actions = torch.stack(actions)
    action_stds = torch.stack(action_stds)
    values = torch.stack(values)
    return obs, (actions, action_stds, values)
