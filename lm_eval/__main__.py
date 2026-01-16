import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Union


def try_parse_json(value: str) -> Union[str, dict, None]:
    if value is None:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        if "{" in value:
            raise argparse.ArgumentTypeError(
                f"Invalid JSON: {value}. Hint: Use double quotes for JSON strings."
            )
        return value


def _int_or_none_list_arg_type(
    min_len: int, max_len: int, defaults: str, value: str, split_char: str = ","
):
    def parse_value(item):
        item = item.strip().lower()
        if item == "none":
            return None
        try:
            return int(item)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{item} is not an integer or None")

    items = [parse_value(v) for v in value.split(split_char)]
    num_items = len(items)

    if num_items == 1:
        # Makes downstream handling the same for single and multiple values
        items = items * max_len
    elif num_items < min_len or num_items > max_len:
        raise argparse.ArgumentTypeError(
            f"Argument requires {max_len} integers or None, separated by '{split_char}'"
        )
    elif num_items != max_len:
        logging.warning(
            f"Argument requires {max_len} integers or None, separated by '{split_char}'. "
            "Missing values will be filled with defaults."
        )
        default_items = [parse_value(v) for v in defaults.split(split_char)]
        items.extend(
            default_items[num_items:]
        )  # extend items list with missing defaults

    return items


def check_argument_types(parser: argparse.ArgumentParser):
    """
    Check to make sure all CLI args are typed, raises error if not
    """
    for action in parser._actions:
        if action.dest != "help" and not action.const:
            if action.type is None:
                raise ValueError(
                    f"Argument '{action.dest}' doesn't have a type specified."
                )
            else:
                continue


def setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "--model", "-m", type=str, default="hf", help="Name of model e.g. `hf`"
    )
    parser.add_argument(
        "--tasks",
        "-t",
        default=None,
        type=str,
        metavar="task1,task2",
        help="Comma-separated list of task names or task groupings to evaluate on.\nTo get full list of tasks, use one of the commands `lm-eval --tasks {{list_groups,list_subtasks,list_tags,list}}` to list out all available names for task groupings; only (sub)tasks; tags; or all of the above",
    )
    parser.add_argument(
        "--model_args",
        "-a",
        default="",
        type=try_parse_json,
        help="""Comma separated string or JSON formatted arguments for model, e.g. `pretrained=EleutherAI/pythia-160m,dtype=float32` or '{"pretrained":"EleutherAI/pythia-160m","dtype":"float32"}'""",
    )
    parser.add_argument(
        "--num_fewshot",
        "-f",
        type=int,
        default=None,
        metavar="N",
        help="Number of examples in few-shot context",
    )
    parser.add_argument(
        "--batch_size",
        "-b",
        type=str,
        default=1,
        metavar="auto|auto:N|N",
        help="Acceptable values are 'auto', 'auto:N' or N, where N is an integer. Default 1.",
    )
    parser.add_argument(
        "--max_batch_size",
        type=int,
        default=None,
        metavar="N",
        help="Maximal batch size to try with --batch_size auto.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (e.g. cuda, cuda:0, cpu).",
    )
    parser.add_argument(
        "--output_path",
        "-o",
        default=None,
        type=str,
        metavar="DIR|DIR/file.json",
        help="Path where result metrics will be saved. Can be either a directory or a .json file. If the path is a directory and log_samples is true, the results will be saved in the directory. Else the parent directory will be used.",
    )
    parser.add_argument(
        "--limit",
        "-L",
        type=float,
        default=None,
        metavar="N|0<N<1",
        help="Limit the number of examples per task. "
        "If <1, limit is a percentage of the total number of examples.",
    )
    parser.add_argument(
        "--samples",
        "-E",
        default=None,
        type=str,
        metavar="/path/to/json",
        help='JSON string or path to JSON file containing doc indices of selected examples to test. Format: {"task_name":[indices],...}',
    )
    parser.add_argument(
        "--use_cache",
        "-c",
        type=str,
        default=None,
        metavar="DIR",
        help="A path to a sqlite db file for caching model responses. `None` if not caching.",
    )
    parser.add_argument(
        "--cache_requests",
        type=str,
        default=None,
        choices=["true", "refresh", "delete"],
        help="Speed up evaluation by caching the building of dataset requests. `None` if not caching.",
    )
    parser.add_argument(
        "--check_integrity",
        action="store_true",
        help="Whether to run the relevant part of the test suite for the tasks.",
    )
    parser.add_argument(
        "--write_out",
        "-w",
        action="store_true",
        default=False,
        help="Prints the prompt for the first few documents.",
    )
    parser.add_argument(
        "--log_samples",
        "-s",
        action="store_true",
        default=False,
        help="If True, write out all model outputs and documents for per-sample measurement and post-hoc analysis. Use with --output_path.",
    )
    parser.add_argument(
        "--system_instruction",
        type=str,
        default=None,
        help="System instruction to be used in the prompt",
    )
    parser.add_argument(
        "--apply_chat_template",
        type=str,
        nargs="?",
        const=True,
        default=False,
        help=(
            "If True, apply chat template to the prompt. "
            "Providing `--apply_chat_template` without an argument will apply the default chat template to the prompt. "
            "To apply a specific template from the available list of templates, provide the template name as an argument. "
            "E.g. `--apply_chat_template template_name`"
        ),
    )
    parser.add_argument(
        "--fewshot_as_multiturn",
        action="store_true",
        default=False,
        help="If True, uses the fewshot as a multi-turn conversation",
    )
    parser.add_argument(
        "--show_config",
        action="store_true",
        default=False,
        help="If True, shows the the full config of all tasks at the end of the evaluation.",
    )
    parser.add_argument(
        "--include_path",
        type=str,
        default=None,
        metavar="DIR",
        help="Additional path to include if there are external tasks to include.",
    )
    parser.add_argument(
        "--gen_kwargs",
        type=try_parse_json,
        default=None,
        help=(
            "Either comma delimited string or JSON formatted arguments for model generation on greedy_until tasks,"
            """ e.g. '{"temperature":0.7,"until":["hello"]}' or temperature=0,top_p=0.1."""
        ),
    )
    parser.add_argument(
        "--verbosity",
        "-v",
        type=str.upper,
        default=None,
        metavar="CRITICAL|ERROR|WARNING|INFO|DEBUG",
        help="(Deprecated) Controls logging verbosity level. Use the `LOGLEVEL` environment variable instead. Set to DEBUG for detailed output when testing or adding new task configurations.",
    )
    parser.add_argument(
        "--wandb_args",
        type=str,
        default="",
        help="Comma separated string arguments passed to wandb.init, e.g. `project=lm-eval,job_type=eval",
    )
    parser.add_argument(
        "--wandb_config_args",
        type=str,
        default="",
        help="Comma separated string arguments passed to wandb.config.update. Use this to trace parameters that aren't already traced by default. eg. `lr=0.01,repeats=3",
    )
    parser.add_argument(
        "--hf_hub_log_args",
        type=str,
        default="",
        help="Comma separated string arguments passed to Hugging Face Hub's log function, e.g. `hub_results_org=EleutherAI,hub_repo_name=lm-eval-results`",
    )
    parser.add_argument(
        "--predict_only",
        "-x",
        action="store_true",
        default=False,
        help="Use with --log_samples. Only model outputs will be saved and metrics will not be evaluated.",
    )
    default_seed_string = "0,1234,1234,1234"
    parser.add_argument(
        "--seed",
        type=partial(_int_or_none_list_arg_type, 3, 4, default_seed_string),
        default=default_seed_string,  # for backward compatibility
        help=(
            "Set seed for python's random, numpy, torch, and fewshot sampling.\n"
            "Accepts a comma-separated list of 4 values for python's random, numpy, torch, and fewshot sampling seeds, "
            "respectively, or a single integer to set the same seed for all four.\n"
            f"The values are either an integer or 'None' to not set the seed. Default is `{default_seed_string}` "
            "(for backward compatibility).\n"
            "E.g. `--seed 0,None,8,52` sets `random.seed(0)`, `torch.manual_seed(8)`, and fewshot sampling seed to 52. "
            "Here numpy's seed is not set since the second value is `None`.\n"
            "E.g, `--seed 42` sets all four seeds to 42."
        ),
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Sets trust_remote_code to True to execute code to create HF Datasets from the Hub",
    )
    parser.add_argument(
        "--confirm_run_unsafe_code",
        action="store_true",
        help="Confirm that you understand the risks of running unsafe code for tasks that require it",
    )
    parser.add_argument(
        "--metadata",
        type=json.loads,
        default=None,
        help="""JSON string metadata to pass to task configs, for example '{"max_seq_lengths":[4096,8192]}'. Will be merged with model_args. Can also be set in task config.""",
    )
    parser.add_argument(
        "--predictions_file",
        type=str,
        default=None,
        metavar="/path/to/predictions.json",
        help="Path to JSON file containing pre-generated model predictions. Format: {\"task_name\": [{\"doc_id\": ..., \"prediction\": ...}, ...], ...}. If provided, the model will not be called and predictions will be loaded from this file instead.",
    )
    return parser


def parse_eval_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    check_argument_types(parser)
    return parser.parse_args()


def _create_predictions_lm_class():
    """Create PredictionsLM class that inherits from LM."""
    from lm_eval.api.model import LM
    
    class PredictionsLM(LM):
        """A fake LM class that loads predictions from a file instead of calling a model."""
        
        def __init__(self, predictions_file: str):
            """Initialize with predictions from a JSON file.
            
            Expected format (option 1 - by task and index):
            {
                "task_name": ["prediction1", "prediction2", ...],
                ...
            }
            
            Expected format (option 2 - by task and doc_id):
            {
                "task_name": [
                    {"doc_id": 0, "prediction": "answer1"},
                    {"doc_id": 1, "prediction": "answer2"},
                    ...
                ],
                ...
            }
            """
            super().__init__()
            self.predictions_file = predictions_file
            with open(predictions_file, 'r', encoding='utf-8') as f:
                self.predictions = json.load(f)
            
            # Store predictions by task name and index
            self.predictions_by_task = {}
            # Also create a mapping from (task_name, doc_id) to prediction for doc_id-based lookup
            self.prediction_map = {}
            
            for task_name, pred_list in self.predictions.items():
                # Store as list for index-based access
                if isinstance(pred_list, list) and len(pred_list) > 0:
                    if isinstance(pred_list[0], dict):
                        # Format 2: list of dicts with doc_id
                        self.predictions_by_task[task_name] = [
                            item.get("prediction", item.get("output", item.get("response", "")))
                            for item in pred_list
                        ]
                        # Also build doc_id mapping
                        for idx, pred_item in enumerate(pred_list):
                            doc_id = pred_item.get("doc_id", pred_item.get("id", idx))
                            prediction = pred_item.get("prediction", pred_item.get("output", pred_item.get("response", "")))
                            self.prediction_map[(task_name, doc_id)] = prediction
                    else:
                        # Format 1: simple list of strings
                        self.predictions_by_task[task_name] = pred_list
            
            # Track current index per task for sequential access
            self.task_indices = defaultdict(int)
            self.batch_sizes = {}
        
        def loglikelihood(self, requests):
            """Not supported when using pre-generated predictions."""
            raise NotImplementedError(
                "loglikelihood is not supported when using --predictions_file. "
                "Only generate_until tasks are supported."
            )
        
        def loglikelihood_rolling(self, requests):
            """Not supported when using pre-generated predictions."""
            raise NotImplementedError(
                "loglikelihood_rolling is not supported when using --predictions_file. "
                "Only generate_until tasks are supported."
            )
        
        def _normalize_task_name(self, task_name: str) -> str:
            """Normalize task name for matching (lowercase, handle variations)."""
            if not task_name:
                return ""
            # Convert to lowercase and strip
            normalized = task_name.lower().strip()
            return normalized
        
        def _find_task_match(self, task_name: str) -> str:
            """Find matching task name in predictions, handling variations."""
            if not task_name:
                return None
            
            normalized = self._normalize_task_name(task_name)
            
            # Direct match
            if normalized in self.predictions_by_task:
                return normalized
            
            # Try exact match (case-insensitive)
            for pred_task_name in self.predictions_by_task.keys():
                if self._normalize_task_name(pred_task_name) == normalized:
                    return pred_task_name
            
            # Try partial match (e.g., "gsm8k_cot" matches "gsm8k-cot")
            for pred_task_name in self.predictions_by_task.keys():
                pred_normalized = self._normalize_task_name(pred_task_name)
                # Replace common separators and compare
                pred_clean = pred_normalized.replace('-', '_').replace(' ', '_')
                task_clean = normalized.replace('-', '_').replace(' ', '_')
                if pred_clean == task_clean:
                    return pred_task_name
            
            return None
        
        def generate_until(self, requests):
            """Return pre-generated predictions for the given requests."""
            results = []
            
            # Log available tasks on first call
            if not hasattr(self, '_logged_tasks'):
                logging.info(f"Available tasks in predictions file: {list(self.predictions_by_task.keys())}")
                self._logged_tasks = True
            
            for req_idx, req in enumerate(requests):
                # Get task_name and doc_id directly from Instance (set in __post_init__ from metadata)
                task_name = getattr(req, 'task_name', None)
                doc_id = getattr(req, 'doc_id', None)
                
                # Fallback: extract from metadata tuple if attributes are None
                if task_name is None or doc_id is None:
                    if hasattr(req, 'metadata') and isinstance(req.metadata, tuple) and len(req.metadata) >= 2:
                        task_name = req.metadata[0] if task_name is None else task_name
                        doc_id = req.metadata[1] if doc_id is None else doc_id
                
                # Fallback: try to get from task object if still None
                if task_name is None and hasattr(req, 'task'):
                    task = req.task
                    if hasattr(task, 'config') and isinstance(task.config, dict):
                        task_name = task.config.get('task')
                    if task_name is None and hasattr(task, 'EVAL_HARNESS_NAME'):
                        task_name = task.EVAL_HARNESS_NAME
                
                # Fallback: try to get doc_id from doc dict if still None
                if doc_id is None and hasattr(req, 'doc'):
                    doc = req.doc
                    if isinstance(doc, dict):
                        doc_id = doc.get('doc_id', doc.get('id', doc.get('_id')))
                
                # Debug log for first few requests
                if req_idx < 3:
                    logging.info(
                        f"Request {req_idx}: task_name={task_name!r}, doc_id={doc_id}, "
                        f"metadata={getattr(req, 'metadata', None)}"
                    )
                
                # Try to find prediction using task_name (most accurate)
                prediction = None
                if task_name:
                    # Find matching task name (handling variations)
                    matched_task_name = self._find_task_match(task_name)
                    
                    if matched_task_name:
                        # First try by (task_name, doc_id) if doc_id is available - most accurate
                        if doc_id is not None and (matched_task_name, doc_id) in self.prediction_map:
                            prediction = self.prediction_map[(matched_task_name, doc_id)]
                            if req_idx < 3:
                                logging.info(f"Matched by (task={matched_task_name}, doc_id={doc_id})")
                        # Otherwise try by sequential index within the task
                        elif matched_task_name in self.predictions_by_task:
                            task_predictions = self.predictions_by_task[matched_task_name]
                            idx = self.task_indices[matched_task_name]
                            if idx < len(task_predictions):
                                prediction = task_predictions[idx]
                                self.task_indices[matched_task_name] += 1
                                if req_idx < 3:
                                    logging.info(f"Matched by sequential index {idx-1} for task {matched_task_name}")
                            else:
                                logging.warning(
                                    f"Index {idx} out of range for task {matched_task_name} "
                                    f"(has {len(task_predictions)} predictions)"
                                )
                    else:
                        if req_idx < 3:
                            logging.warning(
                                f"Task name '{task_name}' not found in predictions. "
                                f"Available: {list(self.predictions_by_task.keys())}"
                            )
                
                if prediction is None:
                    logging.warning(
                        f"Could not find prediction for task={task_name!r}, doc_id={doc_id}. "
                        f"Available tasks: {list(self.predictions_by_task.keys())}. "
                        f"Using empty string."
                    )
                    prediction = ""
                
                results.append(prediction)
            
            return results
        
        def apply_chat_template(self, chat_history, add_generation_prompt=True):
            """Not needed for predictions-only mode."""
            return ""
    
    return PredictionsLM


def cli_evaluate(args: Union[argparse.Namespace, None] = None) -> None:
    if not args:
        # we allow for args to be passed externally, else we parse them ourselves
        parser = setup_parser()
        args = parse_eval_args(parser)

    # defer loading `lm_eval` submodules for faster CLI load
    from lm_eval import evaluator, utils
    from lm_eval.evaluator import request_caching_arg_to_dict
    from lm_eval.loggers import EvaluationTracker, WandbLogger
    from lm_eval.tasks import TaskManager
    from lm_eval.utils import (
        handle_non_serializable,
        make_table,
        simple_parse_args_string,
    )

    if args.wandb_args:
        wandb_args_dict = simple_parse_args_string(args.wandb_args)
        wandb_config_args_dict = simple_parse_args_string(args.wandb_config_args)
        wandb_logger = WandbLogger(wandb_args_dict, wandb_config_args_dict)

    utils.setup_logging(args.verbosity)
    eval_logger = logging.getLogger(__name__)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # update the evaluation tracker args with the output path and the HF token
    if args.output_path:
        args.hf_hub_log_args += f",output_path={args.output_path}"
    if os.environ.get("HF_TOKEN", None):
        args.hf_hub_log_args += f",token={os.environ.get('HF_TOKEN')}"
    evaluation_tracker_args = simple_parse_args_string(args.hf_hub_log_args)
    evaluation_tracker = EvaluationTracker(**evaluation_tracker_args)

    if args.predict_only:
        args.log_samples = True
    if (args.log_samples or args.predict_only) and not args.output_path:
        raise ValueError(
            "Specify --output_path if providing --log_samples or --predict_only"
        )

    if args.fewshot_as_multiturn and args.apply_chat_template is False:
        raise ValueError(
            "When `fewshot_as_multiturn` is selected, `apply_chat_template` must be set (either to `True` or to the chosen template name)."
        )

    if args.include_path is not None:
        eval_logger.info(f"Including path: {args.include_path}")
    metadata = (
        simple_parse_args_string(args.model_args)
        if isinstance(args.model_args, str)
        else args.model_args
        if isinstance(args.model_args, dict)
        else {}
    ) | (
        args.metadata
        if isinstance(args.metadata, dict)
        else simple_parse_args_string(args.metadata)
    )

    task_manager = TaskManager(include_path=args.include_path, metadata=metadata)

    if "push_samples_to_hub" in evaluation_tracker_args and not args.log_samples:
        eval_logger.warning(
            "Pushing samples to the Hub requires --log_samples to be set. Samples will not be pushed to the Hub."
        )

    if args.limit:
        eval_logger.warning(
            " --limit SHOULD ONLY BE USED FOR TESTING."
            "REAL METRICS SHOULD NOT BE COMPUTED USING LIMIT."
        )
    if args.samples:
        assert args.limit is None, (
            "If --samples is not None, then --limit must be None."
        )
        if (samples := Path(args.samples)).is_file():
            args.samples = json.loads(samples.read_text())
        else:
            args.samples = json.loads(args.samples)

    if args.tasks is None:
        eval_logger.error("Need to specify task to evaluate.")
        sys.exit()
    elif args.tasks == "list":
        print(task_manager.list_all_tasks())
        sys.exit()
    elif args.tasks == "list_groups":
        print(task_manager.list_all_tasks(list_subtasks=False, list_tags=False))
        sys.exit()
    elif args.tasks == "list_tags":
        print(task_manager.list_all_tasks(list_groups=False, list_subtasks=False))
        sys.exit()
    elif args.tasks == "list_subtasks":
        print(task_manager.list_all_tasks(list_groups=False, list_tags=False))
        sys.exit()
    else:
        if os.path.isdir(args.tasks):
            import glob

            task_names = []
            yaml_path = os.path.join(args.tasks, "*.yaml")
            for yaml_file in glob.glob(yaml_path):
                config = utils.load_yaml_config(yaml_file)
                task_names.append(config)
        else:
            task_list = args.tasks.split(",")
            task_names = task_manager.match_tasks(task_list)
            for task in [task for task in task_list if task not in task_names]:
                if os.path.isfile(task):
                    config = utils.load_yaml_config(task)
                    task_names.append(config)
            task_missing = [
                task for task in task_list if task not in task_names and "*" not in task
            ]  # we don't want errors if a wildcard ("*") task name was used

            if task_missing:
                missing = ", ".join(task_missing)
                eval_logger.error(
                    f"Tasks were not found: {missing}\n"
                    f"{utils.SPACING}Try `lm-eval --tasks list` for list of available tasks",
                )
                raise ValueError(
                    f"Tasks not found: {missing}. Try `lm-eval --tasks {{list_groups,list_subtasks,list_tags,list}}` to list out all available names for task groupings; only (sub)tasks; tags; or all of the above, or pass '--verbosity DEBUG' to troubleshoot task registration issues."
                )

    # Respect user's value passed in via CLI, otherwise default to True and add to comma-separated model args
    if args.trust_remote_code:
        eval_logger.info(
            "Passed `--trust_remote_code`, setting environment variable `HF_DATASETS_TRUST_REMOTE_CODE=true`"
        )
        # HACK: import datasets and override its HF_DATASETS_TRUST_REMOTE_CODE value internally,
        # because it's already been determined based on the prior env var before launching our
        # script--`datasets` gets imported by lm_eval internally before these lines can update the env.
        import datasets
        from packaging.version import parse as vparse

        if vparse(datasets.__version__) < vparse("4.0.0"):
            datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
        else:
            eval_logger.warning(
                "trust_remote_code and datasets scripts are no longer supported on datasets>=4.0.0. Skipping. If your task still requires this, please downgrade to datasets==3.6.0 or earlier."
            )

        if isinstance(args.model_args, dict):
            args.model_args["trust_remote_code"] = True
        else:
            args.model_args = args.model_args + ",trust_remote_code=True"
    (
        eval_logger.info(f"Selected Tasks: {task_names}")
        if eval_logger.getEffectiveLevel() >= logging.INFO
        else print(f"Selected Tasks: {task_names}")
    )

    request_caching_args = request_caching_arg_to_dict(
        cache_requests=args.cache_requests
    )

    # Check if predictions file is provided
    if args.predictions_file:
        if not os.path.exists(args.predictions_file):
            raise FileNotFoundError(
                f"Predictions file not found: {args.predictions_file}"
            )
        eval_logger.info(f"Loading predictions from {args.predictions_file}")
        PredictionsLM = _create_predictions_lm_class()
        predictions_lm = PredictionsLM(args.predictions_file)
        eval_logger.info("Using pre-generated predictions. Model will not be called.")
        model_to_use = predictions_lm
        # Provide a dummy model_args for evaluation tracker compatibility
        model_args_to_use = {"predictions_file": args.predictions_file}
    else:
        model_to_use = args.model
        model_args_to_use = args.model_args

    results = evaluator.simple_evaluate(
        model=model_to_use,
        model_args=model_args_to_use,
        tasks=task_names,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        max_batch_size=args.max_batch_size,
        device=args.device,
        use_cache=args.use_cache,
        limit=args.limit,
        samples=args.samples,
        check_integrity=args.check_integrity,
        write_out=args.write_out,
        log_samples=args.log_samples,
        evaluation_tracker=evaluation_tracker,
        system_instruction=args.system_instruction,
        apply_chat_template=args.apply_chat_template,
        fewshot_as_multiturn=args.fewshot_as_multiturn,
        gen_kwargs=args.gen_kwargs,
        task_manager=task_manager,
        predict_only=args.predict_only,
        random_seed=args.seed[0],
        numpy_random_seed=args.seed[1],
        torch_random_seed=args.seed[2],
        fewshot_random_seed=args.seed[3],
        confirm_run_unsafe_code=args.confirm_run_unsafe_code,
        metadata=metadata,
        **request_caching_args,
    )

    if results is not None:
        if args.log_samples:
            samples = results.pop("samples")
        dumped = json.dumps(
            results, indent=2, default=handle_non_serializable, ensure_ascii=False
        )
        if args.show_config:
            print(dumped)

        batch_sizes = ",".join(map(str, results["config"]["batch_sizes"]))

        # Add W&B logging
        if args.wandb_args:
            try:
                wandb_logger.post_init(results)
                wandb_logger.log_eval_result()
                if args.log_samples:
                    wandb_logger.log_eval_samples(samples)
            except Exception as e:
                eval_logger.info(f"Logging to Weights and Biases failed due to {e}")

        evaluation_tracker.save_results_aggregated(
            results=results, samples=samples if args.log_samples else None
        )

        if args.log_samples:
            for task_name, config in results["configs"].items():
                evaluation_tracker.save_results_samples(
                    task_name=task_name, samples=samples[task_name]
                )

        if (
            evaluation_tracker.push_results_to_hub
            or evaluation_tracker.push_samples_to_hub
        ):
            evaluation_tracker.recreate_metadata_card()

        print(
            f"{args.model} ({args.model_args}), gen_kwargs: ({args.gen_kwargs}), limit: {args.limit}, num_fewshot: {args.num_fewshot}, "
            f"batch_size: {args.batch_size}{f' ({batch_sizes})' if batch_sizes else ''}"
        )
        print(make_table(results))
        if "groups" in results:
            print(make_table(results, "groups"))

        if args.wandb_args:
            # Tear down wandb run once all the logging is done.
            wandb_logger.run.finish()


if __name__ == "__main__":
    cli_evaluate()
