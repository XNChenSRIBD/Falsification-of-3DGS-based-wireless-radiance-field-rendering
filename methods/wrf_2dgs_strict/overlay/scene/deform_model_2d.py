import os

import torch

from utils.general_utils import get_expon_lr_func
from utils.pos_utils_2d import DeformNetwork2D
from utils.system_utils import searchForMaxIteration


class DeformModel2D:
    """WRF-GS+ query model with only Gaussian geometry dimensions changed."""

    def __init__(self, device="cuda"):
        self.deform = DeformNetwork2D().to(device)
        self.optimizer = None
        self.spatial_lr_scale = 5

    def step(self, xy, tx_position):
        return self.deform(xy, tx_position)

    def train_setting(self, training_args):
        groups = [
            {
                "params": list(self.deform.parameters()),
                "lr": training_args.position_lr_init * self.spatial_lr_scale,
                "name": "deform",
            }
        ]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
        self.deform_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.deform_lr_max_steps,
        )

    def save_weights(self, model_path, iteration):
        output_dir = os.path.join(model_path, f"deform/iteration_{iteration}")
        os.makedirs(output_dir, exist_ok=True)
        torch.save(self.deform.state_dict(), os.path.join(output_dir, "deform.pth"))

    def load_weights(self, model_path, iteration=-1):
        loaded_iter = (
            searchForMaxIteration(os.path.join(model_path, "deform"))
            if iteration == -1
            else iteration
        )
        weights_path = os.path.join(
            model_path, f"deform/iteration_{loaded_iter}/deform.pth"
        )
        self.deform.load_state_dict(torch.load(weights_path, map_location="cuda"))

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "deform":
                learning_rate = self.deform_scheduler_args(iteration)
                param_group["lr"] = learning_rate
                return learning_rate
        return None
