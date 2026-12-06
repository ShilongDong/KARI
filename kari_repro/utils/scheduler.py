"""
CosineAnnealingWarmupRestarts scheduler.
内置实现，消除对 cosine-annealing-warmup 包的依赖。
"""

import math
from torch.optim.lr_scheduler import _LRScheduler


class CosineAnnealingWarmupRestarts(_LRScheduler):
    """Cosine annealing scheduler with warmup and restarts.

    Args:
        optimizer: Wrapped optimizer.
        first_cycle_steps: Number of steps for the first cycle.
        cycle_mult: Multiplier for subsequent cycle lengths.
        max_lr: Maximum learning rate.
        min_lr: Minimum learning rate.
        warmup_steps: Number of warmup steps in each cycle.
        gamma: Max LR decay factor per cycle.
        last_epoch: Last epoch index.
    """

    def __init__(
        self,
        optimizer,
        first_cycle_steps,
        cycle_mult=1.0,
        max_lr=0.1,
        min_lr=1e-8,
        warmup_steps=0,
        gamma=1.0,
        last_epoch=-1,
    ):
        assert warmup_steps < first_cycle_steps
        self.first_cycle_steps = first_cycle_steps
        self.cycle_mult = cycle_mult
        self.base_max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.gamma = gamma

        self.cur_cycle_steps = first_cycle_steps
        self.cycle = 0
        self.step_in_cycle = last_epoch

        # 必须在 super().__init__() 之前初始化 group_max_lrs，
        # 因为 _LRScheduler.__init__() 会调用 self.step() → self.get_lr()
        self.group_max_lrs = []
        for param_group in optimizer.param_groups:
            group_lr = param_group["lr"]
            self.group_max_lrs.append(group_lr if group_lr > min_lr else max_lr)

        super().__init__(optimizer, last_epoch)

        self.init_lr()

    def init_lr(self):
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.min_lr
            self.base_lrs.append(self.min_lr)

    def get_lr(self):
        if self.step_in_cycle == -1:
            return self.base_lrs
        elif self.step_in_cycle < self.warmup_steps:
            return [
                (max_lr * (self.gamma ** self.cycle) - base_lr)
                * self.step_in_cycle / self.warmup_steps + base_lr
                for base_lr, max_lr in zip(self.base_lrs, self.group_max_lrs)
            ]
        else:
            return [
                base_lr
                + (max_lr * (self.gamma ** self.cycle) - base_lr)
                * (
                    1
                    + math.cos(
                        math.pi
                        * (self.step_in_cycle - self.warmup_steps)
                        / (self.cur_cycle_steps - self.warmup_steps)
                    )
                )
                / 2
                for base_lr, max_lr in zip(self.base_lrs, self.group_max_lrs)
            ]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.step_in_cycle = self.step_in_cycle + 1
            if self.step_in_cycle >= self.cur_cycle_steps:
                self.cycle += 1
                self.step_in_cycle = self.step_in_cycle - self.cur_cycle_steps
                self.cur_cycle_steps = (
                    int((self.cur_cycle_steps - self.warmup_steps) * self.cycle_mult)
                    + self.warmup_steps
                )
        else:
            if epoch >= self.first_cycle_steps:
                if self.cycle_mult == 1.0:
                    self.step_in_cycle = epoch % self.first_cycle_steps
                    self.cycle = epoch // self.first_cycle_steps
                else:
                    n = int(
                        math.log(
                            (epoch / self.first_cycle_steps * (self.cycle_mult - 1) + 1),
                            self.cycle_mult,
                        )
                    )
                    self.cycle = n
                    self.step_in_cycle = epoch - int(
                        self.first_cycle_steps * (self.cycle_mult**n - 1) / (self.cycle_mult - 1)
                    )
                    self.cur_cycle_steps = self.first_cycle_steps * self.cycle_mult ** n
            else:
                self.cur_cycle_steps = self.first_cycle_steps
                self.step_in_cycle = epoch

        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group["lr"] = lr
