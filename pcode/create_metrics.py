# -*- coding: utf-8 -*-
import math

import torch
import torch.nn.functional as F

class Metrics(object):
    """ """

    def __init__(self, model):
        self.model = model
        self.metric_names = None
        self.metrics_fn = self._infer()

    def evaluate(self, loss, output, target, **kwargs):
        return self.metrics_fn(loss, output, target, **kwargs)

    def _infer(self):
        self.topks = (
            (1, 5)
            if getattr(self.model, "num_classes", None) is not None
            and self.model.num_classes >= 50
            else (1,)
        )
        self.metric_names = ["top{}".format(topk) for topk in self.topks]
        return self._accuracy
    def _accuracy(self, loss, output, target):
        """Computes the precision@k for the specified values of k"""
        res = []

        if len(self.topks) > 0:
            maxk = max(self.topks)
            batch_size = target.size(0)

            _, pred = output.topk(maxk, 1, True, True)
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))

            for topk in self.topks:
                correct_k = correct[:topk].reshape(-1).float().sum(0, keepdim=True)
                res.append(correct_k.mul_(100.0 / batch_size).item())
        else:
            res += [0]
        return res

    def _ppl(self, loss, output, target):
        return [math.exp(loss)]

    def _transformer_nmt(self, loss, output, target, **kwargs):
        pred = output.max(1)[1]
        n_correct = pred.eq(target)
        n_correct = n_correct.masked_select(kwargs["non_pad_mask"]).sum().item()
        return [math.exp(loss), n_correct / kwargs["n_samples"]]



class Metrics_evolve(Metrics):



    def euclidean_dist(self, x, y):
        # x: N x D
        # y: M x D
        n = x.size(0)
        m = y.size(0)
        d = x.size(1)
        assert d == y.size(1)

        x = x.unsqueeze(1).expand(n, m, d)
        y = y.unsqueeze(0).expand(n, m, d)

        return torch.pow(x - y, 2).sum(2) # [n, m]
    
    def _accuracy(self, output, prototypes, target):
        """Computes the precision@k for the specified values of k"""
        res = []
        
        correct = 0
        if len(self.topks) > 0:
            maxk = max(self.topks)
            batch_size = target.size(0)
            
            dists = self.euclidean_dist(output, prototypes)
            log_p_y = F.log_softmax(-dists, dim=1) # [batchsize, n_class]
            p = log_p_y
            y = target
            
            if p.size(1) == 1:
                correct += (p.gt(0).eq(y).float()).sum().item()
            else:
                correct += (p.argmax(1).eq(y).float()).sum().item()
            res.append(correct*(100.0 / batch_size))

        else:
            res += [0]
        return res
