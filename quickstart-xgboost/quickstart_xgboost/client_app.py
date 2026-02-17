"""quickstart-xgboost: A Flower / XGBoost app."""

import warnings
import numpy as np
import xgboost as xgb
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.common.config import unflatten_dict

from quickstart_xgboost.task import load_data, replace_keys

warnings.filterwarnings("ignore", category=UserWarning)

app = ClientApp()

def _local_boost(bst_input, num_local_round, train_dmatrix):
    """Update trees based on local training data."""
    for i in range(num_local_round):
        bst_input.update(train_dmatrix, bst_input.num_boosted_rounds())

    # Bagging: extract the last N=num_local_round trees for server aggregation
    bst = bst_input[
        bst_input.num_boosted_rounds()
        - num_local_round : bst_input.num_boosted_rounds()
    ]
    return bst

@app.train()
def train(msg: Message, context: Context) -> Message:
    partition_id = context.node_config["partition-id"]

    # Load training data
    train_dmatrix, _, y_train_orig, _, num_train, _ = load_data(partition_id)

    # Get config and params
    num_local_round = context.run_config["local-epochs"]
    cfg = replace_keys(unflatten_dict(context.run_config))
    params = cfg["params"]

    global_round = msg.content["config"]["server-round"]

    # Train or update model
    if global_round == 1:
        # First round: train from scratch
        bst = xgb.train(params, train_dmatrix, num_boost_round=num_local_round)
    else:
        # Subsequent rounds: load global model and boost
        bst = xgb.Booster(params=params)
        bst.load_model(bytearray(msg.content["arrays"]["0"].numpy().tobytes()))
        bst = _local_boost(bst, num_local_round, train_dmatrix)

    # 🔹 Training MAE (original scale)
    train_pred = np.expm1(bst.predict(train_dmatrix))
    train_mae = float(np.mean(np.abs(train_pred - y_train_orig)))

    # Save model to byte buffer for transmission
    model_np = np.frombuffer(bst.save_raw("json"), dtype=np.uint8)

    # Print local metrics
    print(
        f"[Client {partition_id}] "
        f"Round {global_round} | "
        f"Train MAE = {train_mae:.2f} | "
        f"n = {num_train}"
    )

    return Message(
        content=RecordDict({
            "arrays": ArrayRecord([model_np]),
            "metrics": MetricRecord({
                "num-examples": num_train,
                # Passing this ensures it appears in "Aggregated ClientApp-side Train Metrics"
                "train_mae": train_mae 
            })
        }),
        reply_to=msg
    )

@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    partition_id = context.node_config["partition-id"]

    # Load validation data
    _, valid_dmatrix, _, y_val_orig, _, num_val = load_data(partition_id)

    # Load global model
    cfg = replace_keys(unflatten_dict(context.run_config))
    bst = xgb.Booster(params=cfg["params"])
    bst.load_model(bytearray(msg.content["arrays"]["0"].numpy().tobytes()))

    # Calculate Validation MAE
    val_pred = np.expm1(bst.predict(valid_dmatrix))
    val_mae = float(np.mean(np.abs(val_pred - y_val_orig)))

    server_round = msg.content["config"]["server-round"]
    
    # Print local metrics
    print(
        f"[Client {partition_id}] "
        f"Round {server_round} | "
        f"Val MAE = {val_mae:.2f} | "
        f"n = {num_val}"
    )

    return Message(
        content=RecordDict({
            "metrics": MetricRecord({
                # Passing this ensures it appears in "Aggregated ClientApp-side Evaluate Metrics"
                "val_mae": val_mae, 
                "num-examples": num_val
            })
        }),
        reply_to=msg
    )