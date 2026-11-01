import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=4096, alpha=.6, seed=42):
        self.capacity, self.alpha = capacity, alpha
        self.rng = np.random.default_rng(seed)
        self.data = []
        self.priorities = np.zeros(capacity, np.float64)
        self.cursor = 0

    def __len__(self):
        return len(self.data)

    def add(self, transition):
        priority = self.priorities[:len(self.data)].max() if self.data else 1.
        if len(self.data) < self.capacity:
            self.data.append(transition)
        else:
            self.data[self.cursor] = transition
        self.priorities[self.cursor] = max(priority, 1e-6)
        self.cursor = (self.cursor+1) % self.capacity

    def sample(self, batch_size, beta):
        probabilities = self.priorities[:len(self.data)] ** self.alpha
        probabilities /= probabilities.sum()
        indices = self.rng.choice(len(self.data), batch_size, replace=True, p=probabilities)
        weights = (len(self.data)*probabilities[indices]) ** (-beta)
        weights /= weights.max()
        fields = tuple(np.stack(x) for x in zip(*(self.data[i] for i in indices)))
        return fields, indices, weights.astype(np.float32)

    def update(self, indices, errors):
        # Repeated samples get the maximum error, independent of sample order.
        for index in np.unique(indices):
            self.priorities[index] = float(np.max(np.abs(errors[indices == index]))) + 1e-6
