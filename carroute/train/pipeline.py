"""Stage orchestrator. Each completed stage is immutable and independently evaluable."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import numpy as np

import torch
from torch.utils.data import DataLoader, ConcatDataset

from carroute.data.drives import fingerprint, split_rows
from carroute.data.trajectory import TrajectorySpec
from carroute.eval.report import load_controller
from carroute.model.steering import SteeringCNN
from carroute.train import ppo, steering, trajectory
from carroute.train.algorithms import PIPELINES
from carroute.train.dagger import collect_round
from carroute.train.figures import write_figures


def runtime():
    from importlib.metadata import version, PackageNotFoundError

    info = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        device="cpu",
        threads=torch.get_num_threads(),
    )
    for dist in ("gymnasium", "stable-baselines3"):
        try:
            info[dist] = version(dist)
        except PackageNotFoundError:
            pass
    return info


def write_json(file, payload):
    with file.open("x", encoding="utf8") as f:
        json.dump(payload, f, allow_nan=False, ensure_ascii=False)


def fit_angles(cfg, sets, source, transfer, args, epochs, extra, holdout, on_row, check):
    train, val, test = sets
    torch.manual_seed(args["seed"])
    net = SteeringCNN(cfg, TrajectorySpec())
    if source:
        if transfer:
            net.encoder.load_state_dict(load_controller(cfg, source).encoder.state_dict())
        else:
            net.restore(source)
    opt = getattr(torch.optim, args["optimizer_name"])(net.parameters(), lr=args["learning_rate"])
    batch = ConcatDataset([train, extra]) if extra else train
    loader = DataLoader(batch, batch_size=args["batch_size"], shuffle=True)
    history = []
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for bev, motion, prior, label in loader:
            check()
            value = steering.loss(net, net(bev, motion, prior), label, prior)
            if not torch.isfinite(value):
                raise ValueError("转向损失非有限值")
            opt.zero_grad()
            value.backward()
            opt.step()
            total += value.item() * len(label)
        metrics = steering.validate(net, val)
        row = dict(
            epoch=epoch + 1,
            train_loss=total / len(batch),
            validation_loss=metrics["loss"],
            **{k: v for k, v in metrics["steering"].items() if k.endswith("_deg")},
        )
        history.append(row)
        on_row(row)
    metrics.update(history=history, train_windows=len(batch), validation_windows=len(val), test_windows=0)
    if holdout and test:
        metrics.update(test=steering.validate(net, test), test_windows=len(test))
    return net, metrics


def run_pipeline(
    cfg,
    drives,
    selection,
    directory,
    pipeline,
    settings,
    epochs,
    *,
    source=None,
    parent=None,
    on_event=lambda **x: None,
    check=lambda: None,
    publish=lambda *args: None,
):
    if selection["fingerprint"] != fingerprint(drives):
        raise ValueError("数据集指纹已变化")
    train, valid, test = (selection.get(k, []) for k in ("train", "validation", "holdout"))
    split_rows(drives, train, valid, test)
    methods = PIPELINES[pipeline.method]
    steps = [
        (method, i) for method in methods for i in range(pipeline.dagger.rounds if method == "dagger" else 1)
    ]
    hashes = {
        k: fingerprint({key: drives[key] for key in keys})
        for k, keys in (("train", train), ("validation", valid), ("holdout", test))
        if keys
    }
    direct = pipeline.target == "steering"
    angle_data = None
    used = set()
    extra = []
    previous = []
    for index, (method, iteration) in enumerate(steps):
        check()
        args = dict(settings)
        if direct:
            args["architecture"] = SteeringCNN.architecture
        rounds = epochs
        last = index == len(steps) - 1
        # PPO freezes its parent. Report test error once, after the last supervised fit.
        final_fit = last or steps[index + 1][0] == "ppo"
        here = Path(directory) if last else Path(str(directory) + f"-s{index + 1}")
        here.mkdir(parents=True, exist_ok=False)
        on_event(
            phase=method,
            phase_index=index + 1,
            phase_count=len(steps),
            epoch=0,
            losses=[],
            validation_losses=[],
            phase_progress=None,
        )
        detail = {}
        if method == "dagger":
            d = pipeline.dagger
            first = d.first + iteration * d.pairs
            beta = d.beta * d.decay**iteration
            additions, replay, stats = collect_round(
                cfg,
                load_controller(cfg, source),
                first,
                d.pairs,
                beta,
                settings["seed"] + iteration,
                check,
                lambda i, n: on_event(phase_progress=[i, n]),
            )
            write_json(here / "corrections.json", replay)
            if not additions:
                raise ValueError("本轮没有可恢复样本，已保留上一阶段模型")
            extra.extend(additions)
            used.update(range(first, first + d.pairs))
            args["learning_rate"] = d.learning_rate
            rounds = d.epochs
            detail = dict(stats, beta=beta, aggregate=len(extra), iteration=iteration + 1)
            previous.append(
                dict(path=here.name, sha256=sha256((here / "corrections.json").read_bytes()).hexdigest())
            )

        def epoch(row):
            check()
            on_event(row=row, epochs=rounds, phase_progress=None)

        if method == "ppo":
            p = pipeline.ppo
            metrics, seeds = ppo.train(
                cfg,
                source,
                p.model_dump(),
                here,
                settings["seed"],
                check,
                lambda i, n: on_event(phase_progress=[i, n]),
            )
            used.update(seeds)
            args.update(
                architecture=ppo.ARCH,
                learning_rate=p.learning_rate,
                batch_size=p.batch,
                objective="PPO",
                optimizer_name="Adam",
            )
            rounds = p.steps // p.rollout
            metrics.update(validation_windows=0, train_drives=0, validation_drives=0, test_drives=0)
        else:
            if direct:
                if angle_data is None:
                    angle_data = [
                        steering.SteeringWindows(cfg, drives, k, augment=i == 0) if k else None
                        for i, k in enumerate((train, valid, test))
                    ]
                    write_json(here / "expert-labels.json", angle_data[0].labels)
                net, metrics = fit_angles(
                    cfg,
                    angle_data,
                    source,
                    pipeline.transfer_encoder and index == 0,
                    args,
                    rounds,
                    extra,
                    last,
                    epoch,
                    check,
                )
            else:
                data = split_rows(drives, train, valid, test)
                net, metrics = trajectory.fit(
                    *data[:2],
                    cfg["sensor"],
                    TrajectorySpec(),
                    epochs=rounds,
                    initialize=source,
                    holdout_rows=data[2] if final_fit and test else None,
                    corrections=extra,
                    on_metrics=epoch,
                    **args,
                )
                write_figures(here, metrics, args)
            metrics.update(
                train_drives=len(train),
                validation_drives=len(valid),
                test_drives=len(test) if final_fit else 0,
            )
            net.save(here / "trajectory.npz")
        if direct or method == "ppo":
            with (here / "history.csv").open("x", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=metrics["history"][0].keys())
                writer.writeheader()
                writer.writerows(metrics["history"])
        source = here / "trajectory.npz"
        summary = dict(
            format="carroute-stage-v2",
            runtime=runtime(),
            selection=selection,
            training=args,
            parent=parent,
            epochs=rounds,
            vehicle=cfg["vehicle"],
            scenario=cfg["scenario"],
            sensor=cfg["sensor"],
            metrics=metrics,
            split_hashes=hashes,
            pipeline=pipeline.model_dump(),
            algorithm=method,
            extra_seeds=sorted(used),
            corrections=previous,
            detail=detail,
            sha256=sha256(source.read_bytes()).hexdigest(),
        )
        write_json(here / "run.json", summary)
        publish(here, summary, last)
        parent = dict(id=here.name, sha256=summary["sha256"], lineage=(parent or {}).get("lineage", {}))
    return metrics
