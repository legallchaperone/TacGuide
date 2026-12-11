"""Hydra entry point for OPSD on UniVTAC (SimpleTouch's train_vla_sft.py with the OPSD worker).

SimpleTouch's examples/sft/train_vla_sft.py chooses its worker from a fixed list,
so this mirrors its main() and differs only in the worker and the validation.
Launch through train_univtac.sh. With OPSD_PREFLIGHT=1 it checks the configuration and
the data on the CPU and exits without starting Ray or loading a model.
"""

import json
import logging
import os

import hydra
import torch.multiprocessing as mp
from omegaconf.omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.tactile_cache_policy import validate_training_future_cache_config

mp.set_start_method("spawn", force=True)

_CONFIG_DIR = os.path.join(os.environ.get("SIMPLETOUCH_ROOT", "."), "examples", "sft", "config")


@hydra.main(version_base="1.1", config_path=os.path.abspath(_CONFIG_DIR), config_name="simpletac_univtac")
def main(cfg) -> None:
    from scripts.opsd.settings import validate_training_config
    from scripts.opsd.training import OPSDSftWorker, preflight

    if os.environ.get("OPSD_PREFLIGHT") == "1":
        # Same command line and composition as a launch, but stops before the cluster is
        # created (validate_cfg starts it): the OPSD checks and one real batch, on the CPU.
        OmegaConf.set_struct(cfg, True)
        validate_training_future_cache_config(cfg)
        validate_training_config(cfg)
        print("OPSD_PREFLIGHT_OK " + json.dumps(preflight(cfg), indent=2))
        return

    cfg = validate_cfg(cfg)
    validate_training_future_cache_config(cfg)
    validate_training_config(cfg)
    logging.info(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)
    actor_placement = component_placement.get_strategy("actor")
    if cfg.actor.training_backend not in ("fsdp", "fsdp2"):
        raise ValueError(f"{cfg.actor.training_backend} backend is not supported")
    actor_group = OPSDSftWorker.create_group(cfg).launch(
        cluster, name=cfg.actor.group_name, placement_strategy=actor_placement
    )
    runner = SFTRunner(cfg=cfg, actor=actor_group)
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
