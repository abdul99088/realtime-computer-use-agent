"""All tunable knobs in one place. Defaults are what the benchmark uses."""
from dataclasses import dataclass


@dataclass
class AgentConfig:
    # Perception
    capture_fps: float = 30.0          # how often the screen is grabbed
    diff_size: tuple = (160, 90)       # thumbnail used for cheap change detection
    pixel_change: int = 12             # grey-level delta that counts as a changed pixel
    change_threshold: float = 0.002    # fraction of thumbnail pixels that must change

    # What the model sees
    max_image_width: int = 1024        # downscale before encoding (fewer image tokens)
    jpeg_quality: int = 60

    # Voice
    partial_stable_s: float = 0.35     # start speculative inference once a partial
                                       # transcript has not changed for this long

    # Inference budget
    min_infer_interval_s: float = 0.20  # never start two calls closer than this
    max_calls_per_minute: int = 60      # hard budget cap
    max_tokens: int = 200

    # Execution safety
    max_action_age_s: float = 2.5      # drop actions planned on very old frames
    target_patch_px: int = 28          # half-size of the region checked around a click
    stale_patch_delta: float = 10.0    # mean grey-level change that marks a target stale
    inter_action_s: float = 0.03       # gap between consecutive actions of one plan

    # Switches used by the ablation benchmark
    stream_actions: bool = True        # run each action as soon as its line arrives
