"""A fixed training-only SNR scale changes time density, not the flow path."""


def balanced_time(uniform, source_sigma, target_scale):
    """t/(1-t) * target_scale/source_sigma = u/(1-u), including both endpoints.

    This intentionally changes objective weighting. No importance correction is
    applied. Sampling still integrates physical t from zero to one.
    """
    assert source_sigma > 0 and target_scale > 0
    return source_sigma*uniform/(target_scale*(1-uniform)+source_sigma*uniform)


def balanced_cdf(time, source_sigma, target_scale):
    return target_scale*time/(source_sigma*(1-time)+target_scale*time)
