"""quickstart_xgboost: A Flower / XGBoost app."""


import numpy as np
import xgboost as xgb
from flwr.app import ArrayRecord, Context
from flwr.common.config import unflatten_dict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedXgbBagging
from flwr.server.strategy import FedXgbCyclic




from quickstart_xgboost.task import replace_keys


# Create ServerApp
app = ServerApp()




@app.main()
def main(grid: Grid, context: Context) -> None:
    # Read run config
    num_rounds = context.run_config["num-server-rounds"]
    fraction_train = context.run_config["fraction-train"]
    fraction_evaluate = context.run_config["fraction-evaluate"]


    cfg = replace_keys(unflatten_dict(context.run_config))
    params = cfg["params"]


    # Init global model (empty)
    arrays = ArrayRecord([np.frombuffer(b"", dtype=np.uint8)])


    # Initialize FedXgbBagging strategy
    strategy = FedXgbBagging(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
    )


    # Run FL
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        num_rounds=num_rounds,
    )


    # ==============================
    # PRINT CLIENT + GLOBAL MAE
    # ==============================


    # ==============================
    # SAVE FINAL MODEL (ONCE)
    # ==============================
    bst = xgb.Booster(params=params)
    global_model = bytearray(result.arrays["0"].numpy().tobytes())
    bst.load_model(global_model)


    print("\nSaving final model to disk...")
    bst.save_model("final_model.json")
