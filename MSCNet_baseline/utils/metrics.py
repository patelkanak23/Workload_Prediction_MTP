import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe


def sla_metric(pred, true, alpha=2.0):
    """Cloud provisioning SLA evaluation metrics.

    Args:
        pred: numpy array of predicted workload
        true: numpy array of ground-truth workload
        alpha: asymmetric penalty multiplier for under-prediction

    Returns:
        svr: SLA Violation Rate (%) -- percentage of timesteps with pred < true
        mup: Conditional Mean Under-Prediction -- mean(true - pred | pred < true)
        opr: Mean Over-Provisioning Ratio -- mean(max(0, pred - true))
        shortfall: Unconditional Mean Shortfall -- mean(max(0, true - pred))
        sla_cost: Asymmetric SLA squared cost using penalty weight alpha
    """
    diff = pred - true
    under_mask = diff < 0
    svr = float(np.mean(under_mask) * 100.0)
    shortfall = float(np.mean(np.maximum(0.0, -diff)))
    mup = float(np.mean(-diff[under_mask])) if np.any(under_mask) else 0.0
    opr = float(np.mean(np.maximum(0.0, diff)))
    weight = np.where(under_mask, alpha, 1.0)
    sla_cost = float(np.mean(weight * (diff ** 2)))
    return svr, mup, opr, shortfall, sla_cost
