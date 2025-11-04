# -*- coding: utf-8 -*-
import functools

import torch

import pcode.create_dataset as create_dataset
import pcode.utils.checkpoint as checkpoint
from pcode.utils.stat_tracker import RuntimeTracker
from pcode.utils.logging import display_general_stat, display_best_test_stat
from pcode.utils.mathdict import MathDict
import math


def inference(model, criterion, metrics, data_batch, conf, tracker=None, is_training=True):
    """Inference on the given model and get loss and accuracy."""
    # do the forward pass and get the output.
    if("FedEvp" in conf.training_method["method"]):
    
        feat = model.feature(data_batch["input"])
        # output = model.cosine_next(feat)
        output = model.feature_foward(feat)
    else:    
        output = model(data_batch["input"])
    

    # evaluate the output and get the loss, performance.
    loss = criterion(output, data_batch["target"])
    performance = metrics.evaluate(loss, output, data_batch["target"])

    # update tracker.
    if tracker is not None:
        tracker.update_metrics(
            [loss.item()] + performance, n_samples=data_batch["input"].size(0)
        )
    return loss, output


def do_validation(
    conf,
    coordinator,
    model,
    criterion,
    metrics,
    data_loaders,
    split,
    label,
    comm_round,
    performance=None,
):
    """Evaluate the model on the test dataset and save to the checkpoint."""
    # wait until the whole group enters this function, and then evaluate.
    conf.logger.log("Master enters the validation phase.")
    if performance is None:
        performance = get_avg_perf_on_dataloaders(
            conf,
            model=model,
            criterion=criterion,
            metrics=metrics,
            data_loaders=data_loaders,
            split=split,
            label=label,
            comm_round=comm_round,
        )

    # remember best performance and display the val info.
    coordinator.update_perf(performance, comm_round)
    display_best_test_stat(conf, coordinator, comm_round)

    # save to the checkpoint.
    if label == "global_model":
        # add this because personalized model logging hasn't been implemented
        conf.logger.log("Master finished the validation.")
        if not conf.train_fast:
            checkpoint.save_to_checkpoint(
                conf,
                {
                    "arch": conf.arch,
                    "current_comm_round": comm_round,
                    "best_perf": coordinator.best_trackers["top1"].best_perf,
                    "state_dict": model.state_dict(),  # models here would be a single model
                },
                coordinator.best_trackers["top1"].is_best,
                dirname=conf.checkpoint_root,
                filename="checkpoint.pth.tar",
                save_all=conf.save_all_models,
            )
            conf.logger.log("Master saved to checkpoint.")

    return performance


def get_avg_perf_on_dataloaders(
    conf, model, criterion, metrics, data_loaders, split, label, comm_round
):
    print(f"\tGet averaged performance from {len(data_loaders)} data_loaders")
    performance = []
    for client_id, data_loader in data_loaders.items():
        _performance = validate(
            conf,
            model,
            criterion,
            metrics,
            data_loader,
            split,
            label=f"{label}-{client_id}",
            comm_round=comm_round,
            display=True,
        )
        performance.append(MathDict(_performance))
    performance = functools.reduce(lambda a, b: a + b, performance) / len(performance)
    return performance


def validate(
    conf, model, criterion, metrics, data_loader, split, label, comm_round, display=True
):
    """A function for model evaluation."""
    if data_loader is None:
        return None

    # switch to evaluation mode.
    model.eval()

    # place the model to the device.
    if conf.graph.on_cuda:
        model = model.cuda()

    # determine the number of batches
    num_batches = math.ceil(len(data_loader) / conf.n_participated)
    num = 1

    # evaluate on test_loader.
    tracker_te = RuntimeTracker(metrics_to_track=metrics.metric_names)

    for _input, _target in data_loader:
        if conf.evolving:
            degree = (conf.num_domains+ conf.test_domain_bias + conf.start_domain) * conf.degree_increase
            data_batch = create_dataset.load_data_batch_evolving(
                conf, _input, _target,degree, is_training=False
            )
            data_batch = {"input":data_batch["input"], "target": data_batch["target"]}
        else:
            data_batch = create_dataset.load_data_batch(
                conf, _input, _target, is_training=False
            )

        with torch.no_grad():
            inference(
                model, criterion, metrics, data_batch, conf, tracker_te, is_training=False
            )

        if num >= num_batches:
            break
        else:
            num += 1

    # place back model to the cpu.
    if conf.graph.on_cuda:
        model = model.cpu()

    return tracker_te()
