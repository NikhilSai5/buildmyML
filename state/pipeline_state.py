# state/pipeline_state.py
from dataclasses import dataclass, field

@dataclass
class PipelineState:
    dataset_path: str = ""
    eda_summary: dict = field(default_factory=dict)
    cleaning_plan: dict = field(default_factory=dict)
    feature_plan: dict = field(default_factory=dict)
    model_plan: dict = field(default_factory=dict)
    evaluation_report: dict = field(default_factory=dict)
    run_config_path: str = "configs/current_run.yaml"
