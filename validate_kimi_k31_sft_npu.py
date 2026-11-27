#!/usr/bin/env python3
"""Validate Kimi K3.1 text SFT on one 16-NPU node using the repository's Swift entry point.

Run from the repository in the same environment as scripts/runs/kimi_k31/swift_sft.sh:

    python validate_kimi_k31_sft_npu.py \
        --model /path/to/text-checkpoint --dataset /path/to/messages.jsonl \
        --output-dir /path/to/new-validation-run

The default two-step run saves native model/optimizer/scheduler state and the
final HF export. The reference, resume, reload, and indexer cases each run one
optimizer step without saving more weights. Allow about 180 GiB of storage for
the two checkpoints. A 16-card launch is used for each case; --cases limits the
run to selected cases. Each case writes its result.json, rank metrics, and log.

Reference compares the first optimizer step with the eager SiTU-GLU, AttnRes
and KDA output norm. Resume compares the final step with uninterrupted
training, including the input batches, LR, and a probe of AdamW state. The indexer case uses a separate
config with a positive KL coefficient and symlinks to the input checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ENTRY = ROOT / "scripts/runs/run_swift.py"
WORLD_SIZE = 16
CASES = ("train", "reference", "resume", "reload", "indexer")
INDEX = "model.safetensors.index.json"


def read_json(path: Path) -> dict:
    with path.open() as stream:
        return json.load(stream)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def weight_map(model: Path) -> dict[str, str]:
    weights = read_json(model / INDEX)["weight_map"]
    check(bool(weights), f"Empty weight map in {model}")
    for shard in set(weights.values()):
        check((model / shard).is_file(), f"Missing shard {model / shard}")
    return weights


def indexer_model(model: Path, destination: Path) -> None:
    destination.mkdir()
    for source in model.iterdir():
        if source.name != "config.json":
            (destination / source.name).symlink_to(source, target_is_directory=source.is_dir())
    config = read_json(model / "config.json")
    config["dsa_indexer_loss_coeff"] = 0.01
    write_json(destination / "config.json", config)


def verify_export(original: Path, exported: Path) -> dict:
    from safetensors import safe_open
    import torch

    config = read_json(exported / "config.json")
    check(config["model_type"] == "kimi_k31_text", f"Wrong model type in {exported}")
    original_weights = weight_map(original)
    exported_weights = weight_map(exported)
    by_shard: dict[str, set[str]] = {}
    for name, shard in exported_weights.items():
        by_shard.setdefault(shard, set()).add(name)
    for shard, names in by_shard.items():
        with safe_open(exported / shard, framework="pt", device="cpu") as handle:
            check(names <= set(handle.keys()), f"Index points to missing tensors in {shard}")
    probes = [name for name in original_weights if ".indexer." in name]
    check(bool(probes), "Source checkpoint has no DSA indexer weights")
    proj = "model.output_attn_res_proj.weight"
    for name in [*probes, proj]:
        with safe_open(original / original_weights[name], framework="pt", device="cpu") as handle:
            before = handle.get_tensor(name)
        with safe_open(exported / exported_weights[name], framework="pt", device="cpu") as handle:
            after = handle.get_tensor(name)
        check(before.shape == after.shape, f"Export changed shape of {name}")
        check(after.dtype == before.dtype, f"Export changed dtype of {name}: {before.dtype} to {after.dtype}")
        same = torch.equal(before, after)
        if name == proj:
            check(not same and bool(after.isfinite().all()), f"Expected a finite update to {proj}")
        else:
            check(same, f"Frozen indexer weight changed: {name}")
    return {"export_shards": len(by_shard), "frozen_indexer_tensors": len(probes)}


def verify_checkpoint(checkpoint: Path, step: int) -> None:
    state = read_json(checkpoint / "trainer_state.json")
    check(state["global_step"] == step, f"Wrong global_step in {checkpoint}")
    for component in ("model_distcp", "optimizer_distcp"):
        folder = checkpoint / component
        check(any(folder.glob("*.distcp")), f"Missing {component} data in {checkpoint}")
        check(any(folder.glob("*.metadata")), f"Missing {component} metadata in {checkpoint}")
    check((checkpoint / "scheduler.pt").is_file(), f"Missing scheduler state in {checkpoint}")


def worker(case: str, metrics: Path, swift_args: list[str]) -> None:
    import torch
    from torch import nn
    from torch.distributed.tensor import DTensor
    from torchturbo.adapters.msswift.trainer import TurboTrainerMixin

    rank = int(os.environ["RANK"])
    log_path = metrics / f"rank-{rank}.jsonl"

    def record(entry: dict) -> None:
        with log_path.open("a") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")

    def install_eager_reference() -> None:
        from fla.modules import fused_norm_gate
        from fla.ops import attnres

        def eager_gate(x, g, weight, bias, activation, *, eps, **kwargs):
            normalized = nn.functional.rms_norm(x.float(), (x.size(-1),), weight.float(), eps)
            return (normalized * torch.sigmoid(g.float())).to(x.dtype)

        def eager_attnres(*, query, residuals, rms_weight, rms_eps, **kwargs):
            states = torch.stack(residuals, dim=-2).float()
            inv_rms = (states.square().mean(dim=-1) + rms_eps).rsqrt()
            scores = (states * (query * rms_weight)).sum(dim=-1) * inv_rms
            return (states * scores.softmax(dim=-1).unsqueeze(-1)).sum(dim=-2).to(residuals[-1].dtype)

        fused_norm_gate.rms_norm_gated = eager_gate
        attnres.fused_attnres = eager_attnres

    original_compute_loss = TurboTrainerMixin.compute_loss
    original_training_step = TurboTrainerMixin.training_step
    original_log = TurboTrainerMixin.log
    indexer_checked = False
    reference_pending = case == "reference"

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        nonlocal reference_pending
        if reference_pending:
            install_eager_reference()
            reference_pending = False
        boundaries = inputs["cu_seq_lens_q"].detach().cpu()
        labels = inputs["labels"].detach().cpu()
        token_ids = inputs["input_ids"].detach().cpu()
        digest = hashlib.sha256()
        for tensor in (boundaries, labels, token_ids):
            digest.update(tensor.contiguous().numpy().tobytes())
        loss, outputs = original_compute_loss(self, model, inputs, True, num_items_in_batch)
        kl = getattr(outputs, "indexer_loss", None)
        record({
            "kind": "batch",
            "step": self.state.global_step + 1,
            "digest": digest.hexdigest(),
            "lengths": boundaries.diff().tolist(),
            "supervised": int(labels.ne(-100).sum()),
            "loss": float(loss.detach()),
            "indexer_kl": float(kl) if kl is not None else None,
        })
        return (loss, outputs) if return_outputs else loss

    def training_step(self, model, inputs, *args, **kwargs):
        nonlocal indexer_checked
        loss = original_training_step(self, model, inputs, *args, **kwargs)
        if not indexer_checked or case == "indexer":
            params = [p for name, p in model.named_parameters() if ".indexer." in name]
            check(bool(params), "Kimi DSA indexer parameters were not found")
            check(all(p.requires_grad == (case == "indexer") for p in params), "Unexpected indexer trainability")
            if case == "indexer":
                grads = [p.grad for p in params if p.grad is not None]
                local_grads = [g.to_local() if isinstance(g, DTensor) else g for g in grads]
                check(all(bool(g.isfinite().all()) for g in local_grads), "Non-finite indexer gradient")
                nonzero = any(bool(g.count_nonzero()) for g in local_grads)
            else:
                check(all(p.grad is None for p in params), "Frozen indexer received a gradient")
                nonzero = False
            record({"kind": "indexer", "nonzero_grad": nonzero})
            indexer_checked = True
        return loss

    def log(self, logs, *args, **kwargs):
        if rank == 0 and "loss" in logs:
            # A loss logged before the update can match even if AdamW restored no moments.
            probe = self.model.model.output_attn_res_proj.weight
            optimizer_state = self.optimizer.state[probe]
            moment_norms = {}
            for name in ("exp_avg", "exp_avg_sq"):
                moment = optimizer_state[name]
                local = moment.to_local() if isinstance(moment, DTensor) else moment
                moment_norms[name] = float(local.float().norm())
            record({
                "kind": "step",
                "step": self.state.global_step,
                "loss": float(logs["loss"]),
                "grad_norm": float(logs["grad_norm"]),
                "lr": float(logs["learning_rate"]),
                "adamw_step": int(optimizer_state["step"]),
                **moment_norms,
            })
        return original_log(self, logs, *args, **kwargs)

    TurboTrainerMixin.compute_loss = compute_loss
    TurboTrainerMixin.training_step = training_step
    TurboTrainerMixin.log = log
    sys.argv = [str(ENTRY), *swift_args]
    runpy.run_path(str(ENTRY), run_name="__main__")


def read_metrics(folder: Path) -> list[list[dict]]:
    return [
        [json.loads(line) for line in (folder / "metrics" / f"rank-{rank}.jsonl").read_text().splitlines()]
        for rank in range(WORLD_SIZE)
    ]


def validate_metrics(records: list[list[dict]], case: str, args: argparse.Namespace, topk: int) -> dict:
    expected = list(range(1, args.steps + 1)) if case == "train" else [args.steps if case == "resume" else 1]
    steps = [row for row in records[0] if row["kind"] == "step"]
    check([row["step"] for row in steps] == expected, f"{case}: missing optimizer steps {expected}")
    check([row["adamw_step"] for row in steps] == expected, f"{case}: AdamW steps did not match {expected}")
    check(all(row["grad_norm"] > 0 for row in steps), f"{case}: expected positive training gradient norm")

    batches = [row for rank in records for row in rank if row["kind"] == "batch"]
    for rank, rows in enumerate(records):
        check(sorted({row["step"] for row in rows if row["kind"] == "batch"}) == expected,
              f"{case}: rank {rank} did not process the expected steps")
        check(any(row["kind"] == "indexer" for row in rows), f"{case}: missing rank {rank} freeze check")
    check(any(row["supervised"] for row in batches), f"{case}: no supervised tokens after preprocessing")
    max_length = max(max(row["lengths"]) for row in batches)
    packed = any(len(row["lengths"]) > 1 for row in batches)
    if case in ("train", "indexer"):
        check(max_length > topk,
              f"{case}: longest document entering training was {max_length}, expected more than topk={topk}")
    if case == "train":
        check(packed, "No actual batch packed multiple documents together")
    if case == "indexer":
        check(all(row["indexer_kl"] is not None for row in batches), "Missing indexer KL")
        check(any(row["indexer_kl"] > 0 for row in batches), "No positive indexer KL")
        check(any(row.get("nonzero_grad") for rank in records for row in rank), "No nonzero indexer gradient")
    else:
        check(all(row["indexer_kl"] is None for row in batches), f"{case}: unexpectedly trained the indexer")
    return {
        "steps": steps,
        "max_document_tokens": max_length,
        "packed_multi_document": packed,
        "needs_sp_tail_padding": any(sum(row["lengths"]) % args.sp_size for row in batches),
    }


def compare(reference: list[list[dict]], test: list[list[dict]], step: int, case: str) -> dict:
    resume = case == "resume"
    loss_rel, loss_abs = (0.002, 0.003) if resume else (0.005, 0.01)
    grad_rel = 0.02 if resume else 0.10
    max_loss_delta = 0.0
    for rank, (expected, actual) in enumerate(zip(reference, test, strict=True)):
        left = [row for row in expected if row["kind"] == "batch" and row["step"] == step]
        right = [row for row in actual if row["kind"] == "batch" and row["step"] == step]
        check(bool(left) and [row["digest"] for row in left] == [row["digest"] for row in right],
              f"{case}: step {step} rank {rank} input order or packed labels differ")
        for a, b in zip(left, right, strict=True):
            max_loss_delta = max(max_loss_delta, abs(a["loss"] - b["loss"]))
            check(math.isclose(a["loss"], b["loss"], rel_tol=loss_rel, abs_tol=loss_abs),
                  f"{case}: step {step} rank {rank} loss {b['loss']} vs {a['loss']}")
    a, b = (
        next(row for row in rows[0] if row["kind"] == "step" and row["step"] == step)
        for rows in (reference, test)
    )
    check(math.isclose(a["grad_norm"], b["grad_norm"], rel_tol=grad_rel),
          f"{case}: step {step} grad norm {b['grad_norm']} vs {a['grad_norm']}")
    if resume:
        check(math.isclose(a["lr"], b["lr"], rel_tol=1e-9), "Resume learning rate differed")
        for name in ("exp_avg", "exp_avg_sq"):
            check(math.isclose(a[name], b[name], rel_tol=0.05),
                  f"Resume AdamW {name} norm {b[name]} vs {a[name]}")
    return {"max_batch_loss_delta": max_loss_delta, "grad_norm_delta": abs(a["grad_norm"] - b["grad_norm"])}


def launch_command(args: argparse.Namespace, case: str, model: Path, folder: Path) -> list[str]:
    save_steps = args.steps - 1
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(WORLD_SIZE),
        str(Path(__file__).resolve()), "_worker", case, str(folder / "metrics"), "sft",
        "--model", str(model), "--model_type", "turbo_kimi_k31_text", "--template", "turbo_kimi_k31",
        "--dataset", str(args.dataset), "--output_dir", str(folder / "sft"), "--add_version", "false",
        "--tuner_type", "full", "--optim", "adamw_torch", "--attn_impl", "flash_attn", "--bf16", "true",
        "--packing", "true", "--packing_length", str(args.seq_len), "--max_length", str(args.seq_len),
        "--truncation_strategy", "left", "--split_dataset_ratio", "0",
        "--dataset_shuffle", "false", "--train_dataloader_shuffle", "false",
        "--per_device_train_batch_size", "1", "--dataloader_drop_last", "false", "--dataloader_num_workers", "0",
        "--max_steps", str(args.steps if case in ("train", "resume") else 1), "--save_steps", str(save_steps),
        "--save_strategy", "steps" if case == "train" else "no", "--eval_strategy", "no", "--report_to", "none",
        "--seed", "42", "--data_seed", "42", "--logging_steps", "1", "--logging_nan_inf_filter", "false",
        "--check_model", "false",
        "--learning_rate", str(args.learning_rate), "--ignore_data_skip", "false", "--load_args", "false",
        "--tt_config", str(folder / "engine.yaml"),
        "--tt_sp_size", str(args.sp_size), "--tt_ep_size", str(args.ep_size), "--tt_gbs", str(WORLD_SIZE),
    ]
    if case == "resume":
        command.extend(["--resume_from_checkpoint", str(args.output_dir / "train/sft" / f"checkpoint-{save_steps}")])
    return command


def run_suite(args: argparse.Namespace) -> None:
    from shlex import join

    parent = args.output_dir
    checkpoint_dir = parent / "train/sft"
    exported = checkpoint_dir / f"checkpoint-{args.steps}" / "huggingface"
    models = {"reload": exported, "indexer": parent / "indexer/model"}
    settings = {
        "model": str(args.model), "dataset": str(args.dataset), "sp_size": args.sp_size, "ep_size": args.ep_size,
        "steps": args.steps, "seq_len": args.seq_len, "learning_rate": args.learning_rate,
    }
    if not args.dry_run:
        validate_inputs(args)
        parent.mkdir(parents=True, exist_ok=True)
        manifest = parent / "plan.json"
        if manifest.exists():
            check(read_json(manifest) == settings, f"Options differ from {manifest}; use a new output directory")
        else:
            write_json(manifest, settings)
        topk = int(read_json(args.model / "config.json")["dsa_config"]["index_topk"])
        check(args.seq_len > topk, f"--seq-len must exceed the model's DSA topk={topk}")
    for case in CASES:
        if case not in args.cases:
            continue
        folder = parent / case
        model = models.get(case, args.model)
        command = launch_command(args, case, model, folder)
        print(f"[{case}] {join(command)}", flush=True)
        if args.dry_run:
            continue
        if case in ("reference", "resume"):
            check((parent / "train/result.json").is_file(), f"{case} requires a successful train case")
        if case == "reload":
            weight_map(model)
        if case == "resume":
            verify_checkpoint(checkpoint_dir / f"checkpoint-{args.steps - 1}", args.steps - 1)
        (folder / "metrics").mkdir(parents=True, exist_ok=False)
        if case == "indexer":
            indexer_model(args.model, model)
        impl_name = "torch_weighted_situ_glu" if case == "reference" else "triton_ascend_weighted_situ_glu"
        write_json(folder / "engine.yaml", {
            "engine_config": {
                "mixed_precision": "bf16",
                "activation_checkpointing": {"enabled": True, "use_reentrant": False},
                "loss_chunk": {"enabled": True, "chunk_size": 512},
                "checkpoint": {"hf_export": "final"},
                "ops": {"overrides": {
                    "weighted_situ_glu": impl_name, "kda": "ascendc_kda",
                    "sparse_flash_attention": "npu_sparse_flash_attention",
                    "lightning_indexer": "npu_lightning_indexer",
                    "lightning_indexer_metadata": "npu_lightning_indexer_metadata",
                }},
            },
        })
        env = os.environ.copy()
        python_paths = [str(ROOT / "src"), env.get("SWIFT_SRC_DIR"), env.get("PYTHONPATH")]
        env["PYTHONPATH"] = os.pathsep.join(path for path in python_paths if path)
        with (folder / "train.log").open("w") as log:
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
            check(proc.wait() == 0, f"{case}: torchrun failed; see {folder / 'train.log'}")

        records = read_metrics(folder)
        result = validate_metrics(records, case, args, topk)
        if case == "train":
            verify_checkpoint(checkpoint_dir / f"checkpoint-{args.steps - 1}", args.steps - 1)
            verify_checkpoint(checkpoint_dir / f"checkpoint-{args.steps}", args.steps)
            result.update(verify_export(args.model, exported))
        if case in ("reference", "resume"):
            result.update(compare(read_metrics(parent / "train"), records, 1 if case == "reference" else args.steps, case))
        write_json(folder / "result.json", result)
        print(f"[{case}] PASS {json.dumps(result)}", flush=True)


def validate_inputs(args: argparse.Namespace) -> None:
    config = read_json(args.model / "config.json")
    check(config["model_type"] == "kimi_k31_text", "Use the text-only Kimi checkpoint")
    check(not config.get("dsa_indexer_loss_coeff", 0), "Start with the frozen-indexer checkpoint")
    check(config["num_experts"] % args.ep_size == 0, "EP must divide the number of routed experts")
    check(config["linear_attn_config"]["num_heads"] % args.sp_size == 0, "SP must divide the KDA heads")
    weights = weight_map(args.model)
    check(not any(name.startswith("language_model.") for name in weights), "Expected standalone text checkpoint keys")
    with args.dataset.open() as stream:
        check(any("messages" in json.loads(line) for line in stream if line.strip()), "Expected a messages JSONL dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--sp-size", type=int, default=2)
    parser.add_argument("--ep-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.model = args.model.resolve()
    args.dataset = args.dataset.resolve()
    args.output_dir = args.output_dir.resolve()
    if any(size <= 0 or WORLD_SIZE % size for size in (args.sp_size, args.ep_size)):
        parser.error("--sp-size and --ep-size must divide 16")
    if args.steps < 2 or args.seq_len <= 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Require at least two train steps, a positive sequence length, and a positive learning rate")
    if args.output_dir.is_relative_to(args.model):
        parser.error("--output-dir must be outside the checkpoint directory")
    run_suite(args)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
    else:
        main()
