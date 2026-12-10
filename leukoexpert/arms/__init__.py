"""Learning arms. Each arm is an independent module with ``run_fold(ctx)``."""

from leukoexpert.arms import federated, local_leipzig, sequential

ARM_REGISTRY = {
    "local_leipzig": local_leipzig.run_fold,
    "sequential_finetune": sequential.run_finetune,
    "sequential_prox": sequential.run_prox,
    "federated": federated.run_fold,
}
