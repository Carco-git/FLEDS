# -*- coding: utf-8 -*-
import math
import functools

import numpy as np

import torch
import torch.distributed as dist


class Partition(object):
    """Dataset-like object, but only access a subset of it."""

    def __init__(self, data, indices):
        self.data = data
        self.indices = indices
        self.replaced_targets = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        data_idx = self.indices[index]
        if self.replaced_targets is None:
            return self.data[data_idx]
        else:
            return (self.data[data_idx][0], self.replaced_targets[index])

    def update_replaced_targets(self, replaced_targets):
        self.replaced_targets = replaced_targets

        # evaluate the the difference between original labels and the simulated labels.
        count = 0
        for index in range(len(replaced_targets)):
            data_idx = self.indices[index]

            if self.replaced_targets[index] == self.data[data_idx][1]:
                count += 1
        return count / len(replaced_targets)

    def clean_replaced_targets(self):
        self.replaced_targets = None


class ConcatPartition(object):
    """
    This class is to handle the concat process of trainset and partial testset
    Arguments:
        datasets (sequence): List of datasets(Partitions) to be concatenated
    """

    @staticmethod
    def cumsum(sequence):
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r

    def __init__(self, datasets):
        assert (
            len(datasets) == 2
        ), "we only consider concatenation of two partitions for now"
        self.datasets = list(datasets)
        self.cumulative_sizes = self.cumsum(self.datasets)
        self.data = torch.utils.data.ConcatDataset(self.datasets)
        self.data.targets = self._get_targets()
        self.indices = np.concatenate(
            self._shift_indices(), axis=None
        )  # Warning: check the dimension
        self.replaced_targets = None

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, index):
        data_idx = self.indices[index]
        if self.replaced_targets is None:
            return self.data[data_idx]
        else:
            return (self.data[data_idx][0], self.replaced_targets[index])

    def _shift_indices(self):
        indices_a = self.datasets[0].indices
        indices_b_with_shift = self.datasets[1].indices + len(self.datasets[0])
        return (indices_a, indices_b_with_shift)

    def _get_targets(self):
        # targets_a = torch.Tensor(self.datasets[0].data.targets.float())
        # targets_b = torch.Tensor(self.datasets[1].data.targets.float())
        targets_a = torch.Tensor(self.datasets[0].data.targets)
        targets_b = torch.Tensor(self.datasets[1].data.targets)
        return torch.cat((targets_a, targets_b), 0)

    def update_replaced_targets(self, replaced_targets):
        self.replaced_targets = replaced_targets

        # evaluate the the difference between original labels and the simulated labels.
        count = 0
        for index in range(len(replaced_targets)):
            data_idx = self.indices[index]

            if self.replaced_targets[index] == self.data[data_idx][1]:
                count += 1
        return count / len(replaced_targets)

    def clean_replaced_targets(self):
        self.replaced_targets = None


class DataSampler(object):
    def __init__(
        self,
        dataset,
        data_scheme,
        random_state,
        data_percentage=None,
        selected_classes=None,
    ):
        # init.
        self.data = dataset
        self.random_state = random_state
        self.data_size = len(self.dataset)
        self.data_scheme = data_scheme
        self.data_percentage = data_percentage
        self.selected_classes = selected_classes

        # get unshuffled indices.
        self.indices = np.array([x for x in range(0, self.data_size)])
        self.sampled_indices = None

    def sample_indices(self):
        if self.data_scheme == "random_sampling":
            self.sampled_indices = self.random_state.choice(
                self.indices,
                size=int(self.data_size * self.data_percentage),
                replace=False,
            )
        elif self.data_scheme == "class_selection":
            self.sampled_indices = [
                index
                for index, target in enumerate(self.data.targets)
                if target in self.selected_classes
            ]
            if self.data_percentage is not None:
                self.sampled_indices = self.random_state.choice(
                    self.sampled_indices,
                    size=int(len(self.sampled_indices) * self.data_percentage),
                    replace=False,
                )
        else:
            raise NotImplementedError(
                "this sampling scheme has not been supported yet."
            )

    def use_indices(self, sampled_indices=None):
        assert sampled_indices is not None or self.sampled_indices is not None
        return Partition(
            self.data,
            indices=sampled_indices
            if sampled_indices is not None
            else self.sampled_indices,
        )


class DataPartitioner(object):
    """Partitions a dataset into different chuncks."""

    def __init__(
        self,
        dataset,
        partition_sizes,
        partition_type,
        partition_alphas,
        random_state,
        graph,
        logger,
        consistent_indices=True,
    ):
        # prepare info.
        self.partition_sizes = partition_sizes
        self.partition_type = partition_type
        self.partition_alphas = partition_alphas
        self.consistent_indices = consistent_indices
        self.partitions = []

        # get data, data_size, indices of the data.
        self.random_state = random_state
        self.graph = graph
        self.logger = logger
        self.data_size = len(dataset)
        if type(dataset) is not Partition and type(dataset) is not ConcatPartition:
            self.data = dataset
            indices = np.array([x for x in range(0, self.data_size)])
            if type(dataset) is torch.utils.data.Subset:
                self.original_indices = dataset.indices
        else:
            self.data = dataset.data
            indices = dataset.indices

        # apply partition function.
        self.partition_indices(indices)

    def partition_indices(self, indices):
        if self.graph.rank == 0 or len(self.partitions) == 0:
            indices = self._create_indices(indices)
        if self.consistent_indices:
            indices = self._get_consistent_indices(indices)

        # partition indices.
        from_index = 0
        for partition_size in self.partition_sizes:
            to_index = from_index + int(partition_size * self.data_size)
            self.partitions.append(indices[from_index:to_index])
            from_index = to_index

        # display the class distribution over the partitions.
        if self.graph.rank == 0:
            record_class_distribution(
                self.partitions, self.data.targets, print_fn=self.logger.log
            )

    def _create_indices(self, indices):
        if self.partition_type == "origin":
            pass
        elif self.partition_type == "label_propotion_based":
            # "random" mode will lead to an inaccurate split.
            # this should guarantee an accurate split of every class, if needed.
            assert len(self.partition_sizes) == 2
            idx_target = np.array(
                [
                    (idx, target)
                    for idx, target in enumerate(self.data.targets)
                    if idx in indices
                ]
            )
            targets, counts = torch.unique(
                torch.from_numpy(idx_target[:, 1]), return_counts=True
            )
            counts = torch.ceil(counts * self.partition_sizes[0])
            train_list, test_list = list(), list()
            counts_curr = [0 for i in range(len(targets))]
            for idx, target in idx_target:
                i = int(target.item())
                if counts_curr[i] < counts[i]:
                    train_list.append(idx.item())
                    counts_curr[i] += 1
                else:
                    test_list.append(idx.item())
            indices = train_list + test_list
        elif self.partition_type == "random":
            # it will randomly shuffle the indices.
            self.random_state.shuffle(indices)
        elif self.partition_type == "sorted":
            # it will sort the indices based on the data label.
            indices = [
                i[0]
                for i in sorted(
                    [
                        (idx, target)
                        for idx, target in enumerate(self.data.targets)
                        if idx in indices
                    ],
                    key=lambda x: x[1],
                )
            ]
        elif self.partition_type == "non_iid_dirichlet":
            num_classes = len(np.unique(self.data.targets))
            num_indices = len(indices)
            n_workers = len(self.partition_sizes)
            indices2targets = np.array(
                [
                    (idx, target)
                    for idx, target in enumerate(self.data.targets)
                    if idx in indices
                ]
            )
            non_iid_alphas = (
                [float(x) for x in self.partition_alphas.split(":")]
                if type(self.partition_alphas) is not float
                else [self.partition_alphas]
            )

            # partition.
            list_of_indices = []
            assert n_workers % len(non_iid_alphas) == 0
            assert num_indices % len(non_iid_alphas) == 0
            num_sub_indices = int(num_indices / len(non_iid_alphas))

            for idx, non_iid_alpha in enumerate(non_iid_alphas):
                _list_of_indices = build_non_iid_by_dirichlet(
                    random_state=self.random_state,
                    indices2targets=indices2targets[
                        int(idx * num_sub_indices) : int((idx + 1) * num_sub_indices)
                    ],
                    non_iid_alpha=non_iid_alpha,
                    num_classes=num_classes,
                    num_indices=num_sub_indices,
                    n_workers=int(n_workers / len(non_iid_alphas)),
                )
                list_of_indices += _list_of_indices
            indices = functools.reduce(lambda a, b: a + b, list_of_indices)
        else:
            raise NotImplementedError(
                f"The partition scheme={self.partition_type} is not implemented yet"
            )
        return indices

    def _get_consistent_indices(self, indices):
        if dist.is_initialized():
            # sync the indices over clients.
            indices = torch.IntTensor(indices)
            dist.broadcast(indices, src=0)
            return list(indices)
        else:
            return indices

    def use(self, partition_ind):
        return Partition(self.data, self.partitions[partition_ind])


def build_non_iid_by_dirichlet(
    random_state, indices2targets, non_iid_alpha, num_classes, num_indices, n_workers
):
    n_auxi_workers = 10

    # random shuffle targets indices.
    random_state.shuffle(indices2targets)

    # partition indices.
    from_index = 0
    splitted_targets = []
    num_splits = math.ceil(n_workers / n_auxi_workers)
    split_n_workers = [
        n_auxi_workers
        if idx < num_splits - 1
        else n_workers - n_auxi_workers * (num_splits - 1)
        for idx in range(num_splits)
    ]
    split_ratios = [_n_workers / n_workers for _n_workers in split_n_workers]
    for idx, ratio in enumerate(split_ratios):
        to_index = from_index + int(n_auxi_workers / n_workers * num_indices)
        splitted_targets.append(
            indices2targets[
                from_index : (num_indices if idx == num_splits - 1 else to_index)
            ]
        )
        from_index = to_index

    #
    idx_batch = []
    for _targets in splitted_targets:
        # rebuild _targets.
        _targets = np.array(_targets)
        _targets_size = len(_targets)

        # use auxi_workers for this subset targets.
        _n_workers = min(n_auxi_workers, n_workers)
        n_workers = n_workers - n_auxi_workers

        # get the corresponding idx_batch.
        min_size = 0
        while min_size < int(0.50 * _targets_size / _n_workers):
            _idx_batch = [[] for _ in range(_n_workers)]
            for _class in range(num_classes):
                # get the corresponding indices in the original 'targets' list.
                idx_class = np.where(_targets[:, 1] == _class)[0]
                idx_class = _targets[idx_class, 0]

                # sampling.
                try:
                    proportions = random_state.dirichlet(
                        np.repeat(non_iid_alpha, _n_workers)
                    )
                    # balance
                    proportions = np.array(
                        [
                            p * (len(idx_j) < _targets_size / _n_workers)
                            for p, idx_j in zip(proportions, _idx_batch)
                        ]
                    )
                    proportions = proportions / proportions.sum()
                    proportions = (np.cumsum(proportions) * len(idx_class)).astype(int)[
                        :-1
                    ]
                    _idx_batch = [
                        idx_j + idx.tolist()
                        for idx_j, idx in zip(
                            _idx_batch, np.split(idx_class, proportions)
                        )
                    ]
                    sizes = [len(idx_j) for idx_j in _idx_batch]
                    min_size = min([_size for _size in sizes])
                except ZeroDivisionError:
                    pass
        idx_batch += _idx_batch
    return idx_batch


def record_class_distribution(partitions, targets, print_fn=None):
    targets_of_partitions_w_labels = {}
    targets_of_partitions = []

    targets_np = np.array(targets)
    # compute unique values here
    num_cls = len(np.unique(targets_np))
    for idx, partition in enumerate(partitions):
        unique_elements, counts_elements = np.unique(
            targets_np[partition], return_counts=True
        )
        targets_of_partitions_w_labels[idx] = list(
            zip(unique_elements, counts_elements)
        )
        temp = np.zeros(num_cls, dtype=int)
        temp[unique_elements] = counts_elements
        targets_of_partitions.append(list(temp))
    if print_fn is not None:
        print_fn(
            f"the histogram of the targets in the partitions: {targets_of_partitions_w_labels.items()}\n"
        )
    return targets_of_partitions_w_labels, targets_of_partitions


def partition_by_other_histogram(hist_list, dataset):
    num_classes = len(hist_list[0])
    partitions, split_point = [], []
    targets_np = np.array(dataset.targets)
    indices = np.argsort(targets_np)
    targets_np = targets_np[indices]
    last = targets_np[0]
    for i, target in enumerate(targets_np):
        if target != last:
            split_point.append(i)
            last = target
    indices = np.array_split(indices, split_point)
    # convert the dict to array, for every class indices, partition it by count_array
    count_array = np.floor(
        np.array(hist_list)
        * (len(dataset) / num_classes)
        / np.sum(np.array(hist_list), axis=0)
    ).T
    count_array = np.cumsum(count_array, axis=1).astype(int)
    # get partitioned indices
    per_class_client_indices = np.array_split(indices[0], count_array[0])
    partitioned_indices = per_class_client_indices
    for i in range(num_classes - 1):
        per_class_client_indices = np.array_split(indices[i + 1], count_array[i + 1])
        partitioned_indices = [
            np.concatenate([sub_arr, per_class_client_indices[j]])
            for j, sub_arr in enumerate(partitioned_indices)
        ]
    # generate partitions
    for ind in partitioned_indices:
        partitions.append(Partition(dataset, ind))
    return partitions
