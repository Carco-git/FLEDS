# -*- coding: utf-8 -*-
from pcode.local_training.FedEvolve_worker import FedEvolveWorker
from pcode.local_training.FedEvp_worker import FedEvpWorker

def get_worker_class(conf):
    if conf.training_method["method"] == "FedEvolve":
        return FedEvolveWorker(conf)
    if conf.training_method["method"] == "FedEvp":
        return FedEvpWorker(conf)

