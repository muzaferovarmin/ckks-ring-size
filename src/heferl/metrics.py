"""Regression and classification metrics plus the primary-metric quality rule."""
import numpy as np


def regression_metrics(target, prediction):
    residual = np.asarray(prediction) - target
    total = np.sum((target - np.mean(target)) ** 2)
    return dict(rmse=float(np.sqrt(np.mean(residual ** 2))),
                mae=float(np.mean(np.abs(residual))),
                r2=float(1 - np.sum(residual ** 2) / total) if total else None)


def classification_metrics(labels, scores, n_classes, probabilities=True, confusion=False):
    """Metrics from integer labels and per-class scores.

    ``scores`` has one column per class, or a single positive-class column for
    a binary sigmoid. Log-loss is reported only for real probabilities, not for
    one-hot MSE outputs.
    """
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
    labels = np.asarray(labels).astype(int).reshape(-1)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        scores = scores[:, None]
    if scores.shape[1] == 1:
        predicted = (scores[:, 0] > (.5 if probabilities else 0)).astype(int)
        positive = scores[:, 0]
    else:
        predicted = np.argmax(scores, axis=1)
        positive = scores[:, 1] if n_classes == 2 else None
    result = dict(accuracy=float(np.mean(predicted == labels)),
                  balanced_accuracy=float(balanced_accuracy_score(labels, predicted)),
                  macro_f1=float(f1_score(labels, predicted, average='macro',
                                          labels=np.arange(n_classes), zero_division=0)),
                  log_loss=None, roc_auc=None)
    if probabilities:
        eps = 1e-15
        if scores.shape[1] == 1:
            p = np.clip(scores[:, 0], eps, 1 - eps)
            result['log_loss'] = float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))
        else:
            result['log_loss'] = float(-np.mean(np.log(np.clip(scores[np.arange(len(labels)), labels], eps, 1))))
    if positive is not None and len(np.unique(labels)) == 2:
        result['roc_auc'] = float(roc_auc_score(labels, positive))
    if confusion:
        result['confusion_matrix'] = confusion_matrix(labels, predicted, labels=np.arange(n_classes)).tolist()
    return result


GREATER_IS_BETTER = {'accuracy': True, 'balanced_accuracy': True, 'macro_f1': True, 'roc_auc': True,
                     'r2': True, 'rmse': False, 'mae': False, 'log_loss': False}


def quality_rule(config, task='regression'):
    """(metric, target, greater_is_better) from ``quality`` or the legacy ``quality_rmse``.

    The target is optional for classification: without one, the metric only
    ranks epochs and activations, and no time-to-quality is recorded.
    """
    if 'quality' in config:
        quality = config['quality']
        metric = quality.get('metric', 'accuracy' if task == 'classification' else 'rmse')
        if metric not in GREATER_IS_BETTER:
            raise ValueError(f'Unsupported quality metric {metric!r}')
        target = quality.get('target')
        greater = quality.get('greater_is_better', GREATER_IS_BETTER[metric])
    elif 'quality_rmse' in config:
        if task != 'regression':
            raise ValueError('quality_rmse applies to regression; use quality: {metric} for classification')
        metric, target, greater = 'rmse', config['quality_rmse'], False
    elif task == 'classification':
        metric, target, greater = 'accuracy', None, True
    else:
        raise ValueError('Config needs quality: {metric, target} (or quality_rmse for regression)')
    if target is None:
        if task == 'regression':
            raise ValueError('Regression needs a quality target')
        return metric, None, bool(greater)
    if not np.isfinite(target):
        raise ValueError('quality target must be finite')
    return metric, float(target), bool(greater)


def meets(value, rule):
    _, target, greater = rule
    if target is None:
        return False
    return value >= target if greater else value <= target


def improves(value, best, rule, margin=0.0):
    """True when value beats best by more than margin in the rule's direction."""
    return value > best + margin if rule[2] else value < best - margin


def worst(rule):
    return -np.inf if rule[2] else np.inf
