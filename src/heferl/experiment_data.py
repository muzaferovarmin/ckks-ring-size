"""Auditable regression/classification splits and training-only preprocessing."""
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Metrics live in heferl.metrics; this re-export keeps older imports working.
from .metrics import regression_metrics  # noqa: F401


def file_hash(path):
    with open(path, 'rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def id_hash(ids):
    return hashlib.sha256(json.dumps(np.asarray(ids).tolist(), separators=(',', ':')).encode()).hexdigest()


CLASSIFICATION_KINDS = ('mnist', 'synthetic_classification')
MNIST_FILES = ('train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
               't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz')


def dataset_task(spec):
    """'classification' or 'regression'; MNIST and synthetic classification imply it."""
    task = spec.get('task', 'classification' if spec.get('kind') in CLASSIFICATION_KINDS else 'regression')
    if task not in ('regression', 'classification'):
        raise ValueError(f'Unsupported dataset task {task!r}')
    return task


def _mnist_frame(spec):
    """Official MNIST IDX files as pixels in [0, 1], optionally average-pooled.

    Returns features, labels, source paths and the official training row count.
    """
    from .mnist_paper_benchmark import _read_idx, _read_labels
    root = Path(spec['path'])
    paths = [root / name for name in MNIST_FILES]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f'Missing MNIST files {missing}; run '
                                f'python -m heferl.nn_benchmark download --datasets mnist')
    train_images = _read_idx(paths[0])
    images = np.concatenate([train_images, _read_idx(paths[2])]).astype(float) / 255.0
    labels = np.concatenate([_read_labels(paths[1]), _read_labels(paths[3])]).astype(int)
    pool = spec.get('downsample', 1)
    if pool not in (1, 2, 4, 7):
        raise ValueError('MNIST downsample must be 1, 2, 4 or 7')
    side = 28 // pool
    images = images.reshape(len(images), side, pool, side, pool).mean(axis=(2, 4))
    X = pd.DataFrame(images.reshape(len(images), -1), columns=[f'px{i}' for i in range(side * side)])
    return X, labels, paths, len(train_images)


@dataclass
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    metadata: dict
    split_ids: dict
    forecast_baselines: dict = field(default_factory=dict)

    @property
    def task(self):
        return self.metadata.get('task_type', 'regression')

    @property
    def n_classes(self):
        return self.metadata.get('n_classes')

    def metrics(self, split, weights, bias):
        if self.task != 'regression':
            raise ValueError('Linear regression metrics require a regression dataset')
        scale, mean = self.metadata['target_std'], self.metadata['target_mean']
        return regression_metrics(getattr(self, 'y_' + split) * scale + mean,
                                  (getattr(self, 'X_' + split) @ weights + bias) * scale + mean)

    def baseline_metrics(self, split, weights, bias):
        result = {}
        prediction = ((getattr(self, 'X_' + split) @ weights + bias)
                      * self.metadata['target_std'] + self.metadata['target_mean'])
        target = getattr(self, 'y_' + split) * self.metadata['target_std'] + self.metadata['target_mean']
        for name, forecast in self.forecast_baselines.get(split, {}).items():
            paired = np.isfinite(forecast)
            if paired.any():
                result[name] = dict(rows=int(paired.sum()), model=regression_metrics(target[paired], prediction[paired]),
                                    baseline=regression_metrics(target[paired], forecast[paired]))
        return result


def prepare_data(spec):
    spec = dict(spec)
    kind = spec['kind']
    rng = np.random.default_rng(spec.get('seed', 42))
    task = dataset_task(spec)
    metadata = dict(dataset_spec=spec, file_sha256=None, task_type=task, target=spec.get('target') or ('Appliances' if kind == 'appliances' else 'net_load' if kind in ('h8','h8_pooled') else 'year' if kind == 'yearprediction' else 'digit' if kind == 'mnist' else 'y'))
    baselines = {}
    if kind == 'synthetic_classification':
        from sklearn.datasets import make_classification
        n_classes = spec.get('n_classes', 3)
        values, y = make_classification(n_samples=spec.get('n_rows', 300), n_features=spec.get('n_features', 4),
            n_informative=min(spec.get('n_features', 4), max(2, n_classes)), n_redundant=0,
            n_classes=n_classes, n_clusters_per_class=1, random_state=spec.get('seed', 42))
        X = pd.DataFrame(values, columns=[f'x{i}' for i in range(values.shape[1])])
        ids = np.arange(len(X))
    elif kind == 'mnist':
        X, y, paths, mnist_train_rows = _mnist_frame(spec)
        metadata['file_sha256'] = hashlib.sha256(''.join(file_hash(path) for path in paths).encode()).hexdigest()
        ids = np.arange(len(X))
    elif kind == 'synthetic':
        X = pd.DataFrame(rng.normal(size=(spec.get('n_rows', 256), spec.get('n_features', 4))))
        X.columns = [f'x{i}' for i in X.columns]
        y = X.to_numpy() @ rng.normal(size=X.shape[1]) + rng.normal(scale=spec.get('noise', .1), size=len(X))
        ids = np.arange(len(X))
    else:
        paths = [Path(p) for p in spec['paths']] if kind == 'h8_pooled' else [Path(spec['path'])]
        hashes = [file_hash(path) for path in paths]
        metadata['file_sha256'] = hashes[0] if len(hashes) == 1 else hashlib.sha256(''.join(hashes).encode()).hexdigest()
        if kind == 'h8_pooled':
            metadata['source_files'] = [dict(name=p.name, sha256=h) for p,h in zip(paths,hashes)]
            pieces, targets, row_ids, baseline_parts = [], [], [], []
            for path in paths:
                household = path.stem.removesuffix('_W')
                frame = pd.read_csv(path, skipinitialspace=True)
                target = spec.get('target') or 'net_load'
                frame[target] = frame['Consumption(W)'] - frame['Production(W)']
                timestamp = spec.get('timestamp') or 'date'
                frame[timestamp] = pd.to_datetime(frame[timestamp], utc=True, errors='raise')
                if frame[timestamp].duplicated().any():
                    raise ValueError(f'Duplicate timestamps in {path}')
                frame = frame.sort_values(timestamp).set_index(timestamp)
                origin = frame.index
                target_time = origin + pd.Timedelta(minutes=spec.get('horizon_minutes', 0))
                future = frame[target].reindex(target_time).to_numpy(dtype=float)
                valid = np.isfinite(future)
                drop = [target, 'Consumption(W)', 'Production(W)'] + [c for c in frame if 'Wh' in c]
                drop += [c for c in frame if c.startswith('H') and c.endswith('_W')]
                Xh = frame.drop(columns=drop + spec.get('drop_columns', []), errors='ignore').copy()
                for lag in spec.get('lags_minutes', []):
                    Xh[f'target_lag_{lag}m'] = frame[target].reindex(origin-pd.Timedelta(minutes=lag)).to_numpy()
                hour=target_time.hour+target_time.minute/60
                Xh['hour_sin'],Xh['hour_cos']=np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24)
                Xh['weekday_sin'],Xh['weekday_cos']=np.sin(2*np.pi*target_time.dayofweek/7),np.cos(2*np.pi*target_time.dayofweek/7)
                Xh['month']=target_time.month
                Xh['household_'+household]=1.0
                pieces.append(Xh.loc[valid]); targets.append(future[valid])
                row_ids.extend([f'{household}@{t}' for t in target_time[valid].astype(str)])
                baseline_parts.append({'persistence':frame[target].to_numpy(dtype=float)[valid],
                    'same_time_yesterday':frame[target].reindex(target_time-pd.Timedelta(days=1)).to_numpy(dtype=float)[valid]})
            X=pd.concat(pieces,ignore_index=True)
            household_features=[c for c in X if c.startswith('household_')]
            X[household_features]=X[household_features].fillna(0)
            y=np.concatenate(targets); ids=np.asarray(row_ids)
            baselines={name:np.concatenate([part[name] for part in baseline_parts]) for name in baseline_parts[0]}
            metadata.update(task='forecast' if spec.get('horizon_minutes',0) else 'contemporaneous regression',
                            dropped_targets=sum(len(pd.read_csv(p))-len(t) for p,t in zip(paths,targets)),target=target,
                            pooled_households=[p.stem.removesuffix('_W') for p in paths])
        else:
            path=paths[0]
        if kind == 'yearprediction':
            frame = pd.read_csv(path, header=None)
            if frame.shape != (515345, 91):
                raise ValueError('YearPrediction requires the complete 515345 x 91 official file')
            y = frame.iloc[:, 0].to_numpy(dtype=float)
            X = frame.iloc[:, 1:].copy()
            X.columns = [f'x{i}' for i in range(90)]
        elif kind == 'h8_pooled':
            pass
        else:
            frame = pd.read_csv(path, skipinitialspace=True)
            target = spec.get('target') or ('Appliances' if kind == 'appliances' else 'From Grid (W)')
            if kind == 'h8':
                frame[target] = frame['Consumption(W)'] - frame['Production(W)']
            if kind in ('h8', 'appliances'):
                timestamp = spec.get('timestamp') or 'date'
                frame[timestamp] = pd.to_datetime(frame[timestamp], utc=True, errors='raise')
                if frame[timestamp].duplicated().any():
                    raise ValueError('Duplicate timestamps')
                frame = frame.sort_values(timestamp).set_index(timestamp)
                horizon = spec.get('horizon_minutes', 0)
                lags = spec.get('lags_minutes', [])
                if 0 in lags and horizon == 0:
                    raise ValueError('Lag zero requires a future target')
                origin = frame.index
                target_time = origin + pd.Timedelta(minutes=horizon)
                future = frame[target].reindex(target_time).to_numpy(dtype=float)
                valid = np.isfinite(future)
                metadata.update(task='forecast' if horizon else 'contemporaneous regression',
                                dropped_targets=int((~valid).sum()), target=target)
                drop = [target, 'rv1', 'rv2'] if kind == 'appliances' else [target, 'Consumption(W)', 'Production(W)']
                drop += [c for c in frame if 'Wh' in c] + spec.get('drop_columns', [])
                X = frame.drop(columns=drop, errors='ignore').copy()
                for lag in lags:
                    X[f'target_lag_{lag}m'] = frame[target].reindex(origin - pd.Timedelta(minutes=lag)).to_numpy()
                hour = target_time.hour + target_time.minute / 60
                X['hour_sin'], X['hour_cos'] = np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)
                X['weekday_sin'], X['weekday_cos'] = np.sin(2*np.pi*target_time.dayofweek/7), np.cos(2*np.pi*target_time.dayofweek/7)
                X['month'] = target_time.month
                baselines = {'persistence': frame[target].to_numpy(dtype=float),
                             'same_time_yesterday': frame[target].reindex(target_time - pd.Timedelta(days=1)).to_numpy(dtype=float)}
                baselines = {k: v[valid] for k, v in baselines.items()}
                X, y, ids = X.loc[valid], future[valid], target_time[valid].astype(str).to_numpy()
            else:
                y = frame[target].to_numpy() if task == 'classification' else frame[target].to_numpy(dtype=float)
                X = frame.drop(columns=[target, *spec.get('drop_columns', [])])
        if kind not in ('h8', 'h8_pooled', 'appliances'):
            ids = np.arange(len(X))
    if task == 'classification':
        if pd.isna(pd.Series(y)).any():
            raise ValueError('Class labels must not be missing')
    elif not np.isfinite(y).all():
        raise ValueError('Targets must be finite')
    if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X):
        raise ValueError('Features must be numeric')
    indices = np.arange(len(X))
    policy = spec.get('split', 'chronological' if kind in ('h8', 'h8_pooled', 'appliances') else 'random')
    if kind in ('yearprediction', 'mnist'):
        # Official test rows are fixed; validation is drawn from the training part only.
        official_train = 463715 if kind == 'yearprediction' else mnist_train_rows
        official = rng.permutation(indices[:official_train])
        validation_size = int(len(official) * spec.get('validation_fraction', .15))
        groups = [official[validation_size:], official[:validation_size], indices[official_train:]]
        policy = 'official'
    elif spec.get('validation_start'):
        times = pd.to_datetime([str(value).rsplit('@',1)[-1] for value in ids], utc=True)
        val, test = pd.Timestamp(spec['validation_start']), pd.Timestamp(spec['test_start'])
        val = val.tz_localize('UTC') if val.tzinfo is None else val
        test = test.tz_localize('UTC') if test.tzinfo is None else test
        groups = [indices[times < val], indices[(times >= val) & (times < test)], indices[times >= test]]
        policy = 'target_timestamp_cutoffs'
    elif kind == 'h8_pooled':
        times = pd.to_datetime([str(value).rsplit('@',1)[-1] for value in ids], utc=True)
        unique_times = times.unique().sort_values()
        val_time = unique_times[int(.7*len(unique_times))]
        test_time = unique_times[int(.85*len(unique_times))]
        groups = [indices[times < val_time], indices[(times >= val_time) & (times < test_time)], indices[times >= test_time]]
        policy = 'pooled_chronological_70_15_15'
    else:
        if task == 'classification' and 'split' not in spec:
            policy = 'stratified'
        train_fraction = spec.get('train_fraction', .7)
        validation_fraction = spec.get('validation_fraction', .15)
        if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 - train_fraction):
            raise ValueError('Invalid train/validation fractions')
        if policy == 'stratified':
            if task != 'classification':
                raise ValueError('Stratified splits require a classification task')
            groups = [[], [], []]
            for label in np.unique(np.asarray(y).astype(str)):
                members = rng.permutation(indices[np.asarray(y).astype(str) == label])
                for group, part in zip(groups, np.split(members, [int(train_fraction * len(members)),
                                                                int((train_fraction + validation_fraction) * len(members))])):
                    group.extend(part)
            groups = [rng.permutation(np.asarray(group, dtype=int)) for group in groups]
        else:
            if policy == 'random':
                indices = rng.permutation(indices)
            groups = list(np.split(indices, [int(train_fraction * len(X)),
                                            int((train_fraction + validation_fraction) * len(X))]))
    limit = spec.get('max_train_rows')
    if limit and len(groups[0]) > limit:
        groups[0] = np.sort(rng.choice(groups[0], limit, replace=False))
    if min(map(len, groups)) == 0:
        raise ValueError('Nonempty train/validation/test splits required')
    degree = spec.get('degree', 1)
    d = X.shape[1]
    expanded = math.comb(d + degree, degree) - 1
    if expanded > spec.get('max_expanded_features', 2048):
        raise ValueError(f'Expanded feature count {expanded} exceeds safety limit')
    imputer = SimpleImputer(strategy='mean', keep_empty_features=True)
    raw = StandardScaler()
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    post = StandardScaler()
    train = post.fit_transform(poly.fit_transform(raw.fit_transform(imputer.fit_transform(X.iloc[groups[0]]))))
    features = [train] + [post.transform(poly.transform(raw.transform(imputer.transform(X.iloc[g])))) for g in groups[1:]]
    clip = spec.get('feature_clip')
    if clip is not None:
        if not np.isfinite(clip) or clip <= 0:
            raise ValueError('feature_clip must be positive and finite')
        metadata['feature_clip'] = float(clip)
        metadata['feature_clipped_fractions'] = [float(np.mean(np.abs(part) > clip)) for part in features]
        features = [np.clip(part, -clip, clip) for part in features]
    names = ('train', 'validation', 'test')
    if task == 'classification':
        # Classes come from the training split; labels are integer codes, never scaled.
        labels = np.asarray(y)
        classes = np.unique(labels[groups[0]])
        if len(classes) < 2:
            raise ValueError('Classification needs at least two classes in the training split')
        unseen = set(np.unique(labels[np.concatenate(groups[1:])]).tolist()) - set(classes.tolist())
        if unseen:
            raise ValueError(f'Validation/test classes {sorted(unseen)} are absent from training')
        targets = [np.searchsorted(classes, labels[g]) for g in groups]
        metadata.update(classes=classes.tolist(), n_classes=len(classes),
                        class_counts={name: np.bincount(t, minlength=len(classes)).tolist()
                                      for name, t in zip(names, targets)})
        target_statistics = {}
    else:
        mean, std = float(y[groups[0]].mean()), float(y[groups[0]].std()) or 1.
        targets = [(y[g]-mean)/std for g in groups]
        target_statistics = dict(target_mean=mean, target_std=std)
    split_ids = dict(zip(names, [ids[g] for g in groups]))
    metadata.update(split_policy=policy, feature_names=list(X.columns), expanded_feature_names=poly.get_feature_names_out(X.columns).tolist(),
                    **target_statistics, imputer_statistics=imputer.statistics_.tolist(),
                    raw_mean=raw.mean_.tolist(), raw_scale=raw.scale_.tolist(), post_mean=post.mean_.tolist(), post_scale=post.scale_.tolist(),
                    splits={k: dict(size=len(v), minimum=str(min(v)), maximum=str(max(v)), sha256=id_hash(v)) for k,v in split_ids.items()})
    return Dataset(features[0], targets[0], features[1], targets[1], features[2], targets[2], metadata, split_ids,
                          {name: {k: v[g] for k,v in baselines.items()} for name,g in zip(names,groups)})


# Linear-regression code and archived artifacts refer to the original name.
RegressionData = Dataset
