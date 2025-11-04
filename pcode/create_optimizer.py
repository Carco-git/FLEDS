# -*- coding: utf-8 -*-
import torch


def define_optimizer(conf, model, optimizer_name, lr=None):
    # define the param to optimize.
    params = [
        {
            "params": [value],
            "name": key,
            "weight_decay": conf.weight_decay if "bn" not in key else 0.0,
            "param_size": value.size(),
            "nelement": value.nelement(),
        }
        for key, value in model.named_parameters()
    ]

    # define the optimizer.
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            params,
            lr=conf.lr if lr is None else lr,
            momentum=conf.momentum_factor,
            nesterov=conf.use_nesterov,
        )
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            params,
            lr=conf.lr if lr is None else lr,
            betas=(conf.adam_beta_1, conf.adam_beta_2),
            eps=conf.adam_eps,
        )
    else:
        raise NotImplementedError
    return optimizer

def define_optimizer_two_models(conf, model_phi, model_psi, optimizer_name, lr=None):
    # define the param to optimize.
    params1 = [
        {
            "params": [value],
            "name": key,
            "weight_decay": conf.weight_decay if "bn" not in key else 0.0,
            "param_size": value.size(),
            "nelement": value.nelement(),
        }
        for key, value in model_phi.named_parameters()
    ]
    params2= [
        {
            "params": [value],
            "name": key,
            "weight_decay": conf.weight_decay if "bn" not in key else 0.0,
            "param_size": value.size(),
            "nelement": value.nelement(),
        }
        for key, value in model_psi.named_parameters()
    ]

    # define the optimizer.
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            params1+params2,
            lr=conf.lr if lr is None else lr,
            momentum=conf.momentum_factor,
            nesterov=conf.use_nesterov,
        )
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            params1+params2,
            lr=conf.lr if lr is None else lr,
            betas=(conf.adam_beta_1, conf.adam_beta_2),
            eps=conf.adam_eps,
        )
    else:
        raise NotImplementedError
    return optimizer
