# -*- coding: utf-8 -*-

import numpy as np
import math
from pcode.local_training.base_worker import BaseWorker
import pcode.create_dataset as create_dataset
import pcode.create_optimizer as create_optimizer
from pcode.utils.stat_tracker import RuntimeTracker
import torch.nn as nn
import copy
import torch
from PIL import Image
import pcode.local_training.utils as utils
import torchvision.transforms as trn
from typing import List, Dict
import torch.distributed as dist
import pcode.create_model as create_model
import pcode.create_metrics as create_metrics
from pcode.utils.tensor_buffer import TensorBuffer
import torch.nn.functional as F
import pcode.create_scheduler as create_scheduler
import functools
from pcode.datasets.partition_data import DataPartitioner
import time
from pcode.local_training.utils import get_proto,get_num_classes
from pcode.local_training.utils import euclidean_dist

"""
Implementation of 
    "Evp"
"""

import copy
from pcode.local_training.base_worker import BaseWorker

class FedEvpWorker(BaseWorker):
    def __init__(self, conf):
        super(FedEvpWorker, self).__init__(conf)
        self.conf = conf
        self.n_personalized_epochs = conf.n_personalized_epochs
        self.eval_dataset = conf.eval_dataset  # can be test_loader or val_loader
        self.is_in_childworker = True

        self.criterion = nn.CrossEntropyLoss(reduction="mean")
        self.local_data_loaders = None
        self.last_layer_empty = True
    def run(self):
        while True:
            self._listen_to_master()
            # check if we need to terminate the training or not.
            if self._terminate_by_early_stopping():
                return

            # receive the perform standard local training.
            self._recv_model_from_master()

            
            model = copy.deepcopy(self.model) 
            state = self._init_train_process(model=model)
            
            state = self.train(state)

            params_to_send = [copy.deepcopy(state['model'].state_dict())]
            
            
            p_state = self._personalized_train(model=self.model)
           
            # evaluate the model.
            perf = self._evaluate_all_test_sets(p_state, is_order_sensitive=False)

            # display the info and sync the model & perf.
            self._display_info(p_state, perf)
            self._send_model_to_master(params_to_send, perf)
            del state, p_state

            if self._terminate_by_complete_training():
                return


        pass
    def _init_train_process(self, model):
        model = copy.deepcopy(model)
        model.to(self.graph.device)
        model.train()

        if self.local_data_loaders == None:
            self.local_data_loaders = self.fl_data_cls.intra_client_data_partition_and_create_dataloaders(
                localdata_id=self.client_id - 1,  # localdata_id starts from 0 while client_id starts from 1.
                is_in_childworker=self.is_in_childworker,
                local_train_ratio=self.conf.local_train_ratio,
                batch_size=self.local_batch_size,
            )
        local_data_loaders = self.local_data_loaders

        # initialize train and test set
        train_loader = local_data_loaders["train"]
        val_loader = local_data_loaders["validation"]
        test_loader = local_data_loaders["test"]
        
        lr = self._get_round_lr()
        
        
        optimizer = create_optimizer.define_optimizer(
            self.conf, model=model, optimizer_name=self.conf.optimizer, lr=lr
        )
        scheduler = create_scheduler.Scheduler(
            self.conf,
            optimizer=optimizer,
            lr=lr,
            num_batches_per_device_per_epoch=local_data_loaders[
                "num_batches_per_device_per_epoch"
            ],
            display_status=False,
        )
        tracker = RuntimeTracker(metrics_to_track=self.metrics.metric_names)

        # return the state
        return {
            "model": model,
            "model_state_dict": copy.deepcopy(model.state_dict()),
            "train_loader": train_loader,
            "val_loader": val_loader,
            "test_loader": test_loader,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "tracker": tracker,
        }
    
    def _is_finished_one_comm_round(self, state):
        return True if state["scheduler"].epoch_ >= self.n_local_epochs else False
    

    def _terminate_comm_round(self, state):
        state["scheduler"].clean()
        # state["scheduler2"].clean()
        self.logger.save_json()
      
    def train(self, state):
        loss = 0
                        
        early_stop_epoch = self.n_local_epochs
        if(not self.is_in_personalized_training):        
            if torch.rand(1, device=self.graph.device) < self.conf.straggler:
                early_stop_epoch = int(torch.torch.rand(1) * self.n_local_epochs)
                while early_stop_epoch == 0:
                    early_stop_epoch = int(torch.torch.rand(1) * self.n_local_epochs)
        
         
        data = [item for batch in state["train_loader"] for item in zip(*batch)]
        if(self.conf.use_subset): # Just to see the results faster, wouldn't skip specific data
            data = data[:self.conf.num_subset]
        batchsize = self.local_batch_size
        num_domains= self.conf.num_domains
        num_sample_each_domain = len(data) // num_domains
        domains = [data[i*num_sample_each_domain:(i+1)*num_sample_each_domain] for i in range(num_domains)] 
                                
        for _ in range(int(self.n_local_epochs)):
            
            acc_vals = []
            for j in range(0, num_sample_each_domain, batchsize):
                time_prototypes = None
                for i in range(len(domains)):
                    x_i, y_i = zip(*domains[i][j:j+batchsize])
                    x_i = torch.stack(x_i).squeeze()
                    y_i = torch.stack(y_i).squeeze()
                    
                    # load data.
                    with self.timer("load_data", epoch=state["scheduler"].epoch_):
                        degree = (i + self.conf.start_domain) * self.conf.degree_increase  

                        data_batch_current = create_dataset.load_data_batch_evolving(
                            self.conf, x_i, y_i, degree, is_training=True
                        )
                    # inference 
                    with self.timer("forward_pass", epoch=state["scheduler"].epoch_):
                        state["optimizer"].zero_grad()
                        feature = state["model"].feature(data_batch_current["input"])
                        logits = state["model"].feature_foward(feature.detach())

                        if(i==0):
                            loss = self.criterion(logits, data_batch_current["target"])
                        else:
                            loss_c = self.criterion(logits, data_batch_current["target"])
                            dists = euclidean_dist(feature, time_prototypes/(i+1)) # [batchsize, n_class]
                            log_p_y = F.log_softmax(-dists, dim=1) # [batchsize, n_class]
                            loss_s = -log_p_y.gather(1, data_batch_current["target"].unsqueeze(1)).squeeze().view(-1).mean()
                            loss = loss_c + self.conf.local_ratio * loss_s
                            
                        prototype = get_proto(feature, data_batch_current["target"],get_num_classes(self.conf.data))
                        if(time_prototypes==None):
                            time_prototypes = prototype.detach()
                        else:
                            time_prototypes += prototype.detach()

                        
                        
                    with self.timer("backward_pass", epoch=state["scheduler"].epoch_):
                        loss.backward()
                        state["optimizer"].step()
                        state["scheduler"].step()
                        
                    performance = self.metrics.evaluate(0, logits, data_batch_current["target"])

                    # update tracker.
                    if state["tracker"] is not None:
                        state["tracker"].update_metrics([loss.item()] + performance, n_samples=data_batch_current["input"].size(0))
                    if self.conf.display_log:
                        self._display_logging(state)
                    if self._is_diverge(state):
                        self._terminate_comm_round(state)
                        return state

            # refresh the logging cache at the end of each epoch.
            state["tracker"].reset()
            if self.logger.meet_cache_limit():
                self.logger.save_json()

        # terminate
        self._terminate_comm_round(state)

        return state

    def _listen_to_master(self):
        # listen to master, related to the function `_activate_selected_clients` in `master.py`.
        msg = torch.zeros((5, self.conf.n_participated))
        
        dist.broadcast(tensor=msg, src=0)
        (
            self.client_id,
            self.client_prob,
            self.comm_round,
            self.n_local_epochs,
            self.local_batch_size,
        ) = (msg[:, self.graph.rank - 1].cpu().numpy().tolist())
        self.client_id = int(self.client_id)
        self.local_batch_size = int(self.local_batch_size)
        self.arch, self.model = create_model.define_model(
            self.conf, to_consistent_model=False, client_id=self.client_id
        )
        self.model_state_dict = self.model.state_dict()
        self.model_tb = TensorBuffer(list(self.model_state_dict.values()))
        self.metrics = create_metrics.Metrics(self.model)
        dist.barrier()
    
    def _recv_model_from_master(self):
        # related to the function `_send_model_to_selected_clients` in `master.py`
        first_time = time.time()
        old_buffer = copy.deepcopy(self.model_tb.buffer)
        start_time = time.time()
        dist.recv(self.model_tb.buffer, src=0)
        dist.barrier()
        end_time = time.time()
        if(self.client_id==1):
            self.logger.log(
            f"Local : {end_time - (start_time - first_time)}."
            )
        new_buffer = copy.deepcopy(self.model_tb.buffer)

        self.model_tb.unpack(self.model_state_dict.values())
        self.model.load_state_dict(self.model_state_dict)
        self.model_state_dict = copy.deepcopy(self.model.state_dict())
        self.logger.log(
            f"Worker-{self.graph.worker_id} (client-{self.client_id}) received the model ({self.arch}) from Master. The model 1 status {'is updated' if old_buffer.norm() != new_buffer.norm() else 'is not updated'}."
        )

    def _send_model_to_master(self, params_to_send: Dict, message: List):
        dist.barrier()
        self.logger.log(
            f"Worker-{self.graph.worker_id} (client-{self.client_id}) sending the model: ({self.arch}) and prototypes back to Master."
        )
        
        if message is not None:
            message = torch.FloatTensor(
                message + [0.0] * (self.conf.comm_buffer_size - len(message))
            )
        else:
            message = torch.FloatTensor([0.0] * self.conf.comm_buffer_size)

        # init the model.
        flatten_model = list(params_to_send[0].values())
        params_to_send = flatten_model
        flatten_model = TensorBuffer(params_to_send)
        to_be_sent = torch.cat([flatten_model.buffer.cpu(), message])
        dist.send(tensor=to_be_sent, dst=0)
        dist.barrier()
    

    def _personalized_train(self, model):
        self.is_in_personalized_training = True
        self.n_local_epochs = self.n_personalized_epochs
        state = self._init_train_process(model=model)
        for param in state["model"].parameters():
            param.requires_grad = False
        state["model"].fc2.requires_grad_(True)
        state["model"].fc1.requires_grad_(True)
        state["model"].conv4.requires_grad_(True)

        state = self.train(state)
        self.is_in_personalized_training = False
        return state
        
    def _inference(self, data_batch, model,  tracker=None):
        """Inference on the given model and get loss and accuracy."""
        # do the forward pass and get the output.
        
        feat = model.feature(data_batch["input"])
        logits = model.feature_foward(feat)
        
        # # evaluate the output and get the loss, performance.
        loss = self.criterion(logits, data_batch["target"])
        performance = self.metrics.evaluate(0, logits, data_batch["target"])

        # update tracker.
        if tracker is not None:
            tracker.update_metrics(
                [loss.item()] + performance, n_samples=data_batch["input"].size(0)
            )
        return logits

    def _validate(self, state, dataset_name):
        # switch to evaluation mode.
        state["model"].eval()
        # evaluate on test_loader.
        tracker_te = RuntimeTracker(metrics_to_track=self.metrics.metric_names)
        num = 1
        num_batches = self.get_num_batches(state, dataset_name)
        for _input, _target in state[dataset_name]:
            # load data and check performance.
            
            degree = (self.conf.num_domains + self.conf.start_domain + self.conf.test_domain_bias) * self.conf.degree_increase  
            data_batch2 = create_dataset.load_data_batch_evolving(
                self.conf, _input, _target,degree, is_training=False
            )
            
            with torch.no_grad():
                _ = self._inference(data_batch2, state["model"], tracker_te)
            if num >= num_batches:
                break
            else:
                num += 1
        # print(ccc/sum)
        return tracker_te()

    def _evaluate_model(self, state, dataset_name):
        return [list(self._validate(state, dataset_name).values())[1]]

    def _evaluate_all_test_sets(self, p_state, is_order_sensitive=False):
        perf = self._evaluate_model(p_state, "test_loader")
        return perf
