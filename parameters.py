# -*- coding: utf-8 -*-
"""define all global parameters here."""
from os.path import join
import argparse

import pcode.models as models
from pcode.utils.param_parser import str2bool


def get_args():
    ROOT_DIRECTORY = "./"
    RAW_DATA_DIRECTORY = join(ROOT_DIRECTORY, "data/")
    TRAINING_DIRECTORY = join(RAW_DATA_DIRECTORY, "checkpoint")

    model_names = sorted(
        name for name in models.__dict__ if name.islower() and not name.startswith("__")
    )

    # feed them to the parser.
    parser = argparse.ArgumentParser(description="PyTorch Training for ConvNet")

    parser.add_argument(
        "--script_path", default=None, type=str
    )
    # add arguments.
    parser.add_argument("--work_dir", default=None, type=str)
    parser.add_argument("--remote_exec", default=False, type=str2bool)

    # dataset.
    parser.add_argument("--data", default="mnist", help="a specific dataset name")
    parser.add_argument("--data_dir", default="data2")
    parser.add_argument("--val_data_ratio", type=float, default=0)
    parser.add_argument(
        "--train_data_ratio", type=float, default=1, help="after the train/val split."
    )

    parser.add_argument(
        "--partition_data_conf",
        default=None,
        type=str,
        help="decide if each worker will access to all data.",
    )
    parser.add_argument("--pin_memory", default=True, type=str2bool)
    parser.add_argument(
        "-j",
        "--num_workers",
        default=4,
        type=int,
        help="number of data loading workers (default: 4)",
    )

    parser.add_argument(
        "--test_partition_ratio",
        default=0,
        type=float,
        help="this indicates the ratio of testset that merges with trainset",
    )
    parser.add_argument(
        "--local_train_ratio",
        default=0.6,
        type=float,
        help="the ratio of local training set, i.e. 0.6 means 3:2 for local train:(validation & test) on clients",
    )
    parser.add_argument(
        "--eval_dataset",
        default="test_loader",
        type=str,
        help="use test_loader or val_loader",
    )

    # model
    parser.add_argument(
        "--arch",
        default="simple_cnn",
        help="model architecture: " + " | ".join(model_names) + " (default: simple_cnn)",
    )
    parser.add_argument("--group_norm_num_groups", default=None, type=int)
    parser.add_argument(
        "--complex_arch", type=str, default="master=resnet20,worker=resnet8:resnet14"
    )
    parser.add_argument("--w_conv_bias", default=False, type=str2bool)
    parser.add_argument("--w_fc_bias", default=False, type=str2bool)

    parser.add_argument("--is_personalized", default=True, type=str2bool)
    parser.add_argument("--corr_severity", default=5, type=int, help="from 1 to 5")
    parser.add_argument("--corr_seed", default=5, type=int)
    parser.add_argument("--training_method", default=None, type=str)
    parser.add_argument("--is_in_childworker", default=None, type=str2bool)
    parser.add_argument("--n_personalized_epochs", default=1, type=int)
    parser.add_argument("--personal_lr", default=0.01, type=float)
    parser.add_argument("--with_BN", default=False, type=str2bool)

    
    parser.add_argument("--comm_buffer_size", type=int, default=100)
    parser.add_argument("--n_comm_rounds", type=int, default=100)
    parser.add_argument(
        "--target_perf", type=float, default=None, help="it is between [0, 100]."
    )
    parser.add_argument("--early_stopping_rounds", type=int, default=0)
    parser.add_argument("--local_n_epochs", type=float, default=1)
    parser.add_argument("--min_local_epochs", type=float, default=None)
    parser.add_argument("--random_reinit_local_model", default=None, type=str)
    parser.add_argument(
        "--batch_size",
        "-b",
        default=32,
        type=int,
        help="mini-batch size (default: 256)",
    )
    parser.add_argument("--min_batch_size", default=None, type=int)
    parser.add_argument("--base_batch_size", default=None, type=int)
    parser.add_argument(
        "--n_clients",
        default=1,
        type=int,
        help="# of the clients for federated learning.",
    )
    parser.add_argument(
        "--participation_ratio",
        default=0.1,
        type=float,
        help="number of participated ratio per communication rounds",
    )
    parser.add_argument(
        "--n_participated",
        default=None,
        type=int,
        help="it will be determined by n_clients * participation_ratio",
    )

    parser.add_argument("--fl_aggregate", default="scheme=federated_average", type=str)
    parser.add_argument("--non_iid_alpha", default=None, type=str)
    parser.add_argument("--train_fast", type=str2bool, default=False)

    # learning rate scheme
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--global_lr", type=float, default=1)
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="MultiStepLR",
        choices=["MultiStepLR", "ExponentialLR", "ReduceLROnPlateau"],
    )
    parser.add_argument("--lr_milestones", type=str, default=None)
    parser.add_argument("--lr_milestone_ratios", type=str, default=None)
    parser.add_argument("--round_milestones_ratios", type=str, default=None)
    parser.add_argument("--lr_decay", type=float, default=0.1)
    parser.add_argument("--lr_patience", type=int, default=10)
    parser.add_argument("--lr_scaleup", type=str2bool, default=False)
    parser.add_argument("--lr_scaleup_init_lr", type=float, default=None)
    parser.add_argument("--lr_scaleup_factor", type=int, default=None)
    parser.add_argument("--lr_warmup", type=str2bool, default=False)
    parser.add_argument("--lr_warmup_epochs", type=int, default=5)
    parser.add_argument("--lr_warmup_epochs_upper_bound", type=int, default=150)

    parser.add_argument("--adam_beta_1", default=0.9, type=float)
    parser.add_argument("--adam_beta_2", default=0.999, type=float)
    parser.add_argument("--adam_eps", default=1e-8, type=float)

    # optimizer
    parser.add_argument("--optimizer", type=str, default="sgd")

    # momentum scheme
    parser.add_argument("--momentum_factor", default=0, type=float)
    parser.add_argument("--use_nesterov", default=False, type=str2bool)

    # regularization
    parser.add_argument(
        "--weight_decay", default=5e-4, type=float, help="weight decay (default: 1e-4)"
    )
    parser.add_argument("--drop_rate", default=0.5, type=float)

    # miscs
    parser.add_argument("--same_seed_process", type=str2bool, default=True)
    parser.add_argument("--manual_seed", type=int, default=6, help="manual seed")
    parser.add_argument(
        "--evaluate",
        "-e",
        dest="evaluate",
        type=str2bool,
        default=False,
        help="evaluate model on validation set",
    )
    parser.add_argument("--display_log", default=False, type=str2bool)
    parser.add_argument("--summary_freq", default=256, type=int)
    parser.add_argument("--timestamp", default=None, type=str)
    parser.add_argument("--track_time", default=False, type=str2bool)
    parser.add_argument("--track_detailed_time", default=False, type=str2bool)
    parser.add_argument("--display_tracked_time", default=False, type=str2bool)

    # checkpoint
    parser.add_argument("--resume", default=None, type=str)
    parser.add_argument("--checkpoint", default=TRAINING_DIRECTORY, type=str)
    parser.add_argument("--save_every_n_round", type=int, default=None)
    parser.add_argument("--checkpoint_index", type=str, default=None)
    parser.add_argument("--save_all_models", type=str2bool, default=False)
    parser.add_argument("--save_some_models", type=str, default=None)

    # device
    parser.add_argument("--python_path", type=str, default='python')
    parser.add_argument("--world", default=None, type=str)
    parser.add_argument("--world_conf", default=None, type=str)
    parser.add_argument("--on_cuda", type=str2bool, default=True)
    parser.add_argument("--hostfile", type=str, default=None)
    parser.add_argument("--mpi_path", type=str, default=None)
    parser.add_argument("--mpi_env", type=str, default=None)

    """meta info."""
    parser.add_argument("--experiment", type=str, default="debug")
    parser.add_argument("--job_name", type=str, default="default")
    parser.add_argument("--job_id", type=str, default="/tmp/jobrun_logs")
    parser.add_argument("--script_class_name", default=None, type=str)
    parser.add_argument("--num_jobs_per_node", default=1, type=int)
    parser.add_argument("--evolving", type=str2bool, default=True)
    parser.add_argument("--num_domains", default=10, type=int)
    parser.add_argument("--start_domain", default=0, type=int)
    parser.add_argument("--test_domain_bias", default=1, type=int)
    parser.add_argument("--degree_increase", default=10, type=int)
    parser.add_argument("--domain_gap", default=10, type=int)
    parser.add_argument("--use_subset", type=str2bool, default=False)
    parser.add_argument("--num_subset", type=int, default=-1)
    parser.add_argument("--local_ratio", default=-1, type=float) 
    parser.add_argument("--straggler", default=0, type=float)

    # parse conf.
    conf = parser.parse_args()
    return conf


if __name__ == "__main__":
    args = get_args()
