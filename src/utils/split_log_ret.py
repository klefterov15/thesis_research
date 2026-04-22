import numpy as np


def split_log_returns(raw, t_star, window_days):
    log_ret = np.log(raw / raw.shift(1)).dropna()
    pre  = log_ret[log_ret.index < t_star].tail(window_days)
    post = log_ret[log_ret.index >= t_star].head(window_days)

    if len(pre) < 30 or len(post) < 30:
        raise ValueError(
            f"Not enough data around the event date. "
            f"Pre={len(pre)} days, Post={len(post)} days."
        )

    print(f"Pre-inclusion:  {len(pre)} days  ({pre.index[0].date()} → {pre.index[-1].date()})")
    print(f"Post-inclusion: {len(post)} days ({post.index[0].date()} → {post.index[-1].date()})")
    return pre, post