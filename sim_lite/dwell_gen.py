import numpy as np


def sample_dwell_times(num_clips: int, dist: str = "lognormal", seed: int = 0) -> np.ndarray:
    """
    Draw a list of dwell times (seconds) for short video clips.
    Returns an array clipped to a reasonable range to avoid extremes.
    """
    rng = np.random.default_rng(seed)
    if dist == "lognormal":
        mean = 1.0
        sigma = 0.7
        raw = rng.lognormal(mean=mean, sigma=sigma, size=num_clips)
    elif dist == "weibull":
        k = 1.5
        lam = 6.0
        raw = rng.weibull(k, size=num_clips) * lam
    else:
        raise ValueError("unknown dwell distribution")

    return np.clip(raw, 2.0, 18.0)
