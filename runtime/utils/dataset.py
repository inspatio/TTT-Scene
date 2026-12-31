from torch.utils.data import DistributedSampler
import torch


class StatefulDistributedSampler(DistributedSampler):
    """DistributedSampler with a resumable cursor for worker recovery."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_index = 0

    def __iter__(self):
        indices = list(super().__iter__())
        return iter(indices[int(self.start_index):])

    def __len__(self):
        return max(0, self.num_samples - int(self.start_index))


class SynchronizedMixedSampler(StatefulDistributedSampler):
    """Same dataset kind per global step, independent source indices per rank.

    The kind schedule depends only on seed/epoch/logical position, so worker
    prefetch, rank-local RNG and timeout recovery cannot change the schedule.
    Marginal UE/V2V/I2V probabilities remain the MixedDataset probabilities.
    """

    def __iter__(self):
        indices = list(super().__iter__())
        choices = self.dataset.sampling_weights()
        kinds, weights = zip(*choices)
        generator = torch.Generator().manual_seed(self.seed + self.epoch + 104729)
        draws = torch.multinomial(torch.tensor(weights, dtype=torch.float64),
                                 self.num_samples, replacement=True, generator=generator)
        start = int(self.start_index)
        return iter((index, kinds[int(choice)])
                    for index, choice in zip(indices, draws[start:]))


class ResettableDataIterator:
    """Recreate DataLoader workers after a timeout without rewinding the sampler."""

    def __init__(
        self,
        dataloader,
        sampler,
        start_epoch=0,
        start_batch=0,
        local_batch_size=1,
    ):
        self.dataloader = dataloader
        self.sampler = sampler
        self.local_batch_size = int(local_batch_size)
        self.batches_per_epoch = len(dataloader)
        if self.batches_per_epoch <= 0:
            raise ValueError("DataLoader must contain at least one batch")
        self.epoch = int(start_epoch)
        self.batch_index = int(start_batch)
        self._iterator = None
        self._normalize_position()

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            if self.batch_index >= self.batches_per_epoch:
                self._normalize_position()
                self._shutdown_iterator()
            if self._iterator is None:
                self.sampler.set_epoch(self.epoch)
                self.sampler.start_index = self.batch_index * self.local_batch_size
                self._iterator = iter(self.dataloader)
            try:
                batch = next(self._iterator)
            except StopIteration:
                self.epoch += 1
                self.batch_index = 0
                self._shutdown_iterator()
                continue
            except Exception:
                # The failed logical batch is discarded on every rank.
                self.batch_index += 1
                raise
            self.batch_index += 1
            return batch

    def reset_workers(self):
        """Drop prefetched data and start at the next logical batch."""
        self._normalize_position()
        self._shutdown_iterator()
        self.sampler.set_epoch(self.epoch)
        self.sampler.start_index = self.batch_index * self.local_batch_size
        self._iterator = iter(self.dataloader)

    def _normalize_position(self):
        if self.batch_index >= self.batches_per_epoch:
            self.epoch += self.batch_index // self.batches_per_epoch
            self.batch_index %= self.batches_per_epoch

    def _shutdown_iterator(self):
        iterator = self._iterator
        self._iterator = None
        if iterator is not None and hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
        if getattr(self.dataloader, "_iterator", None) is iterator:
            self.dataloader._iterator = None
