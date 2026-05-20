import numpy as np
from scipy import stats
import statsmodels.api as sm


def chow_test(pre_x, pre_y, post_x, post_y):
    def rss(x, y):
        X = sm.add_constant(x)
        return sm.OLS(y, X).fit().ssr

    pre_x, pre_y   = np.asarray(pre_x), np.asarray(pre_y)
    post_x, post_y = np.asarray(post_x), np.asarray(post_y)

    full_x = np.concatenate([pre_x, post_x])
    full_y = np.concatenate([pre_y, post_y])

    rss_full = rss(full_x, full_y)
    rss_pre  = rss(pre_x, pre_y)
    rss_post = rss(post_x, post_y)

    k = 2
    n = len(full_x)
    denominator_df = n - 2 * k

    if denominator_df <= 0:
        raise ValueError("Not enough observations for Chow test.")

    F = ((rss_full - rss_pre - rss_post) / k) / ((rss_pre + rss_post) / denominator_df)
    p = 1 - stats.f.cdf(F, k, denominator_df)
    return float(F), float(p)
