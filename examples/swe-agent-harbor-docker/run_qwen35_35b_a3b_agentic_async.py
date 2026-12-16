"""Qwen3.5-35B-A3B fully-async agentic training with SWE-bench data.

Disaggregated fully-async variant for agentic tasks, derived from
run-glm47-flash-agentic-async.py: training and rollout run on separate nodes
concurrently, through train_async.py, and agent tasks are dispatched to a
Harbor-based agent server. Needs two or more nodes: training takes
--train-num-nodes of them and the rollout engines take the rest.

Qwen3.5-35B-A3B architecture (scripts/models/qwen3.5-35B-A3B.py): 40 layers,
hidden_size=2048, 256 routed experts. The trainer runs TP=1 with EP=8 (or 4),
the layout scripts/run_qwen3_5_35b_a3b_mtp.py calls tp1-ep8. Each rollout
engine is one node wide, with SGLang TP and EP equal to its GPU count.

Data preparation (run separately before training):
    python download_and_process_data.py \\
        --input SWE-bench/SWE-bench_Verified \\
        --output /root/datasets/swe_train.jsonl \\
        --agent-name mini-swe-agent --split test

What must already exist:
    * a Harbor agent server the trainer can reach (--agent-server-url), with
      the Harbor task directories at --harbor-tasks-dir and room for
      --async-max-concurrent-samples sandboxes
    * the model at <--model-dir>/Qwen3.5-35B-A3B (prepare() converts it to
      torch_dist next to it, once)
    * --model-dir, --output-dir and the prompt data on storage every node mounts

Args:
    --num-nodes / --train-num-nodes / --num-gpus-per-node: the node split.
    --context-length: token cap of a trajectory (--max-seq-len).
    --max-tokens-per-gpu: trainer micro-batch token cap, default --context-length.
    --async-max-concurrent-samples: trajectories in flight, default twice the batch.
    --use-kl-loss / --use-tis: reference-model KL pass (off) and truncated
        importance sampling for samples from older weights (on).
    --enable-spec: EAGLE speculative decoding from the model's MTP head.
    --check-weight-update-equal: compare each weight sync with the trainer's weights.
    --extra-args: appended to the train_async.py arguments.
    --print-only: print the train_async.py arguments and launch nothing.

Usage:
    python run_qwen35_35b_a3b_agentic_async.py \\
        --cluster-backend kubernetes \\
        --num-nodes 2 --train-num-nodes 1 --num-gpus-per-node 8 \\
        --num-rollout 10 \\
        --agent-server-url http://<agent-server-host>:<port> \\
        --harbor-tasks-dir <harbor tasks dir> \\
        --context-length 40960 --max-tokens-per-gpu 40960 \\
        --rollout-batch-size 8 --n-samples-per-prompt 8 --global-batch-size 64 \\
        --async-max-concurrent-samples 128 \\
        --no-use-kl-loss --use-tis \\
        --enable-spec \\
        --extra-args "--train-env-vars '{\\"PYTORCH_CUDA_ALLOC_CONF\\":\\"expandable_segments:True\\"}'" \\
        --check-weight-update-equal
    python run_qwen35_35b_a3b_agentic_async.py --cluster-backend ray ...  # same options
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import typer

from miles.utils.external_utils import command_utils

SCRIPT_DIR = Path(__file__).resolve().parent

NUM_EXPERTS = 256  # scripts/models/qwen3.5-35B-A3B.py
# At EP 2 the grad clip exceeds TransformerEngine's tensor-handle pool
# (tests/e2e/megatron/test_qwen3_5_35B_A3B/test_nospec_r3_bf16_sgl_dpattn1x4_meg_tp1cp1_fullyasync.py).
MIN_TRAIN_EP = 4


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    mode: Literal["normal", "debug_rollout_only"] = "normal"
    run_id: str = command_utils.create_run_id()
    megatron_model_type: str = "qwen3.5-35B-A3B"
    num_gpus_per_node: int = 8
    megatron_path: str = "/root/Megatron-LM"

    # Paths
    skip_prepare: bool = False
    print_only: bool = False
    model_name: str = "Qwen3.5-35B-A3B"
    model_dir: str = "/root/models"
    prompt_data: str = "/root/datasets/swe_train.jsonl"
    # A full checkpoint of this model is several hundred GB, so nothing is saved unless asked.
    # Saved under <output_dir>/<run_id>/ckpt, and resumed from there.
    save_checkpoints: bool = False
    save_interval: int = 1000
    # Directory to dump rollout + training traces. Empty means default to
    # ``<output_dir>/<run_id>/traces``; set to ``"disabled"`` to skip.
    save_traces_dir: str = ""

    # Trajectory token cap (--max-seq-len): the prompt plus every completion and environment response.
    context_length: int = 40960
    rollout_max_response_len: int = 8192
    # Engine-side hard cap on prompt + generation per request. Defaults to context_length +
    # rollout_max_response_len: a session at the context_length budget can still take one more turn,
    # so the trial ends on max_seq_len rather than on an engine-side context error.
    sglang_context_length: int | None = None

    # Rollout / training batch sizing (overridable for smoke tests)
    num_rollout: int = 3000
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    global_batch_size: int = 64
    over_sampling_batch_size: int | None = None  # None: 2 * rollout_batch_size
    # Trajectories in flight. None: twice the train batch, so the buffer is not empty when a step
    # starts. The agent server must allow at least this many sandboxes (its --max-concurrent).
    async_max_concurrent_samples: int | None = None

    # Loss. --use-kl-loss builds a reference model and runs a forward pass with it on every step,
    # also at coefficient 0, so it is off while the coefficient is 0.
    use_kl_loss: bool = False
    use_tis: bool = True

    # Trainer
    train_num_nodes: int = 1
    max_tokens_per_gpu: int | None = None  # None: context_length
    optimizer_cpu_offload: bool = True
    use_precision_aware_optimizer: bool = True

    # Rollout engines
    sglang_mem_fraction_static: float = 0.7
    sglang_max_running_requests: int | None = None
    rollout_health_check_first_wait: int = 1800
    enable_spec: bool = False

    # Weight transfer and async
    pause_generation_mode: Literal["in_place", "retract"] = "in_place"
    update_weight_transfer_mode: Literal["broadcast", "broadcast_packed", "p2p"] = "broadcast"
    check_weight_update_equal: bool = False

    # Agent settings
    agent_server_url: str = os.environ.get("AGENT_SERVER_URL", "http://localhost:8080")
    agent_model_name: str = os.environ.get("AGENT_MODEL_NAME", "model")
    harbor_tasks_dir: str = os.environ.get("HARBOR_TASKS_DIR", "/root/harbor_tasks")
    # The host agents outside the cluster reach every session server on; passed as
    # --session-server-external-host, which also keeps the session servers on the head node.
    session_server_external_host: str = ""

    # W&B settings
    wandb_key: str = os.environ.get("WANDB_KEY", os.environ.get("WANDB_API_KEY", ""))
    wandb_project: str = os.environ.get("WANDB_PROJECT", "my-wandb-project")
    wandb_team: str = os.environ.get("WANDB_TEAM", "")
    wandb_run_name: str = "qwen35-35b-a3b-swe-async"
    disable_wandb_random_suffix: bool = True

    # Prometheus settings (the Kubernetes backend skips Prometheus with a warning)
    use_prometheus: bool = False
    prometheus_port: int = 9090
    prometheus_run_name: str = "qwen35-35b-a3b-swe-async"

    extra_args: str = ""

    def __post_init__(self):
        if self.over_sampling_batch_size is None:
            self.over_sampling_batch_size = 2 * self.rollout_batch_size
        if self.async_max_concurrent_samples is None:
            self.async_max_concurrent_samples = 2 * self.rollout_batch_size * self.n_samples_per_prompt
        if self.max_tokens_per_gpu is None:
            self.max_tokens_per_gpu = self.context_length
        if self.sglang_context_length is None:
            self.sglang_context_length = self.context_length + self.rollout_max_response_len

    @property
    def hf_checkpoint(self) -> str:
        return f"{self.model_dir.rstrip('/')}/{self.model_name}"

    @property
    def ref_load(self) -> str:
        return f"{self.hf_checkpoint}_torch_dist"

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir.rstrip('/')}/{self.run_id}"

    @property
    def rollout_num_nodes(self) -> int:
        return self.num_nodes - self.train_num_nodes

    @property
    def train_gpus(self) -> int:
        return self.train_num_nodes * self.num_gpus_per_node

    @property
    def rollout_gpus(self) -> int:
        return self.rollout_num_nodes * self.num_gpus_per_node


def _train_ep_size(args: ScriptArgs) -> int:
    # Expert-TP is 1, so EP must divide the trainer's GPUs and the experts.
    fitting = [ep for ep in (8, 4) if args.train_gpus % ep == 0]
    assert fitting, f"no EP of 8 or {MIN_TRAIN_EP} divides {args.train_gpus} training GPUs"
    assert NUM_EXPERTS % fitting[0] == 0
    return fitting[0]


def _validate(args: ScriptArgs) -> None:
    assert args.train_num_nodes >= 1 and args.rollout_num_nodes >= 1, (
        f"train_num_nodes ({args.train_num_nodes}) must be less than "
        f"num_nodes ({args.num_nodes}) to leave room for inference"
    )
    if args.pause_generation_mode == "in_place" and args.update_weight_transfer_mode == "p2p":
        raise ValueError(
            "in_place + p2p is not supported: P2P transfer engine conflicts with "
            "active NCCL inference. Use broadcast with in_place, or retract with p2p."
        )
    assert args.global_batch_size <= args.rollout_batch_size * args.n_samples_per_prompt, (
        f"global batch {args.global_batch_size} is larger than one rollout step "
        f"({args.rollout_batch_size} x {args.n_samples_per_prompt})"
    )
    assert args.async_max_concurrent_samples >= args.n_samples_per_prompt, "in-flight cap is below one group"


def prepare(args: ScriptArgs):
    """Convert HF checkpoint to torch_dist format."""
    U = args.create_backend()
    U.convert_checkpoint(
        model_name=args.model_name,
        megatron_model_type=args.megatron_model_type,
        num_gpus_per_node=args.num_gpus_per_node,
        dir_dst=args.model_dir,
        hf_checkpoint=args.hf_checkpoint,
        megatron_path=args.megatron_path,
    )


def _train_args(args: ScriptArgs) -> str:
    ckpt_args = f"--hf-checkpoint {args.hf_checkpoint} --ref-load {args.ref_load} "
    if args.save_checkpoints:
        # Resume from the save dir when it holds a checkpoint; miles falls back to ref_load otherwise.
        ckpt_args += f"--load {args.run_dir}/ckpt --save {args.run_dir}/ckpt --save-interval {args.save_interval} "

    rollout_args = (
        "--fully-async "
        f"--prompt-data {args.prompt_data} "
        "--input-key prompt "
        "--metadata-key metadata "
        "--rollout-shuffle "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        "--rollout-temperature 0.8 "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
        f"--max-seq-len {args.context_length} "
        f"--over-sampling-batch-size {args.over_sampling_batch_size} "
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted "
        f"--global-batch-size {args.global_batch_size} "
        "--balance-data "
        f"--pause-generation-mode {args.pause_generation_mode} "
        f"--async-max-concurrent-samples {args.async_max_concurrent_samples} "
        "--rollout-submission-granularity sample "
    )

    # Disaggregated split: training on train_num_nodes, inference on the rest.
    print(
        f"Disagg split: {args.train_num_nodes} nodes ({args.train_gpus} GPUs) training, "
        f"{args.rollout_num_nodes} nodes ({args.rollout_gpus} GPUs) inference"
    )

    # Training parallelism: TP=1, CP=1, EP=8 (or 4), DP = the training GPUs.
    ep = _train_ep_size(args)
    perf_args = (
        "--tensor-model-parallel-size 1 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        f"--expert-model-parallel-size {ep} "
        "--expert-tensor-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu} "
        # the vocabulary is 248320, so unchunked fp32 logits are 1 MB per token
        "--log-probs-chunk-size 4096 "
    )

    grpo_args = (
        "--advantage-estimator grpo "
        f"{'--use-kl-loss ' if args.use_kl_loss else ''}"
        "--kl-loss-coef 0.00 "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
    )
    if args.use_tis:
        grpo_args += "--use-tis --tis-clip 2.0 --tis-clip-low 0.0 "

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )
    if args.optimizer_cpu_offload:
        optimizer_args += "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d "
    if args.use_precision_aware_optimizer:
        optimizer_args += "--use-precision-aware-optimizer "

    # SGLang: one engine per rollout node, TP = EP = the node's GPUs.
    sglang_world_size = args.num_gpus_per_node
    print(f"Inference: {args.rollout_num_nodes} engines x {sglang_world_size} GPUs/engine")
    sglang_args = (
        f"--rollout-num-gpus-per-engine {sglang_world_size} "
        f"--sglang-mem-fraction-static {args.sglang_mem_fraction_static} "
        f"--sglang-context-length {args.sglang_context_length} "
        # GatedDeltaNet state with the radix cache
        "--sglang-mamba-radix-cache-strategy extra_buffer "
        "--sglang-tool-call-parser qwen3_coder "
        "--sglang-reasoning-parser qwen3 "
        "--sglang-router-port 31000 "
        f"--sglang-ep-size {sglang_world_size} "
    )
    max_running_requests = args.sglang_max_running_requests
    if args.enable_spec:
        # the values of scripts/run_qwen3_5_35b_a3b_mtp.py
        sglang_args += (
            "--sglang-speculative-algorithm EAGLE "
            "--sglang-speculative-num-steps 2 "
            "--sglang-speculative-eagle-topk 1 "
            "--sglang-speculative-num-draft-tokens 3 "
        )
        if max_running_requests is None:
            # SGLang lowers the cap to 48 under speculative decoding unless it is set.
            max_running_requests = max(256, args.async_max_concurrent_samples)
    if max_running_requests is not None:
        sglang_args += f"--sglang-max-running-requests {max_running_requests} "
    if args.update_weight_transfer_mode == "p2p":
        sglang_args += "--sglang-remote-instance-weight-loader-start-seed-via-transfer-engine "

    external_host_arg = (
        f"--session-server-external-host {args.session_server_external_host} "
        if args.session_server_external_host
        else ""
    )

    agent_args = (
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate "
        "--custom-agent-function-path swe_agent_function.run "
        "--custom-rm-path generate.reward_func "
        "--tito-model qwen35 "
        # in_place pausing under --fully-async partitions the radix cache, which only the v2 server supports
        "--use-session-server v2 "
        "--session-server-port 30000 "
        "--session-server-workers 32 "
        f"{external_host_arg}"
    )

    misc_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        f"--update-weight-transfer-mode {args.update_weight_transfer_mode} "
        f"--update-weight-buffer-size {2 * 1024 ** 3} "
        f"--actor-num-nodes {args.train_num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"--rollout-num-gpus {args.rollout_gpus} "
        f"--rollout-health-check-first-wait {args.rollout_health_check_first_wait} "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--moe-token-dispatcher-type alltoall "
        "--grad-reduce-in-bf16 "
    )
    if args.check_weight_update_equal:
        # the trainer has no vision tower, so vision weights are never synced
        misc_args += "--check-weight-update-equal --check-weight-update-skip-list visual "

    traces_dir = args.save_traces_dir or f"{args.run_dir}/traces"
    if traces_dir != "disabled":
        misc_args += f"--dump-details {traces_dir} "

    debug_args = "--debug-rollout-only " if args.mode == "debug_rollout_only" else ""

    wandb_args = ""
    if args.wandb_key:
        wandb_args = (
            "--use-wandb "
            f"--wandb-project {args.wandb_project} "
            f"--wandb-group {args.wandb_run_name} "
            f"--wandb-key {args.wandb_key} "
        )
        if args.wandb_team:
            wandb_args += f"--wandb-team {args.wandb_team} "
        if args.disable_wandb_random_suffix:
            wandb_args += "--disable-wandb-random-suffix "

    prometheus_args = ""
    if args.use_prometheus:
        prometheus_args = (
            "--use-prometheus "
            f"--prometheus-port {args.prometheus_port} "
            f"--prometheus-run-name {args.prometheus_run_name} "
        )

    return (
        f"{ckpt_args}"
        f"{rollout_args}"
        f"{optimizer_args}"
        f"{grpo_args}"
        f"{wandb_args}"
        f"{prometheus_args}"
        f"{perf_args}"
        f"{sglang_args}"
        f"{agent_args}"
        f"{misc_args}"
        f"{debug_args}"
        f"{args.extra_args} "
    )


def execute(args: ScriptArgs):
    train_args = _train_args(args)

    extra_env_vars = {
        "NCCL_NVLS_ENABLE": os.environ.get("HAS_NVLINK", "0"),
        "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "true",
        "AGENT_SERVER_URL": args.agent_server_url,
        "AGENT_MODEL_NAME": args.agent_model_name,
        "HARBOR_TASKS_DIR": args.harbor_tasks_dir,
    }
    if args.enable_spec:
        extra_env_vars["SGLANG_ENABLE_SPEC_V2"] = "1"

    print(f"megatron model type: {args.megatron_model_type}")
    print(f"train_args: {train_args}")
    print(f"extra_env_vars: {extra_env_vars}")
    if args.print_only:
        return

    U = args.create_backend()
    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.megatron_model_type,
        train_script="train_async.py",
        megatron_path=args.megatron_path,
        extra_env_vars=extra_env_vars,
        # swe_agent_function and generate, which the custom function paths name
        extra_python_paths=[str(SCRIPT_DIR)],
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    _validate(args)
    if not args.skip_prepare and not args.print_only:
        prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
