def schedule(warmup_ratio, max_lr, min_lr):
    def _schedule(progress_remaining: float) -> float:
        """
        :param progress_remaining: progress remaining from (1.0 to 0.0)
        """
        warmup_threshold = 1.0 - warmup_ratio
        if progress_remaining > warmup_threshold:
            return (1 - progress_remaining) / warmup_ratio * max_lr
        else:
            return max(max_lr * (progress_remaining / warmup_threshold), min_lr)

    return _schedule
