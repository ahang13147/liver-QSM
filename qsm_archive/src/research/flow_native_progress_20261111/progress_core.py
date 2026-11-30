"""Trust completed arms, never a partially written current prediction set."""


SUCCESS = 'native_response_complete_pending_visual_and_repeat_review'


def completed_arms(status, arms, actual_command, expected_script):
    if actual_command:
        assert expected_script in actual_command, 'Unexpected producer process'
        assert status['state'] == 'running', status
        if status.get('arm') is None:
            return []
        assert status['arm'] in arms
        return arms[:arms.index(status['arm'])]
    assert status['state'] == SUCCESS, 'Producer ended without successful completion'
    return list(arms)


def require_complete_files(actual_names, variants, draws):
    expected = {f'{variant}_draw{draw}.npy' for variant in variants for draw in range(draws)}
    assert set(actual_names) == expected, ('Incomplete or unexpected prediction set', sorted(expected-set(actual_names)),
                                           sorted(set(actual_names)-expected))
    return sorted(expected)


def mean_increment(read_array, variant, draws):
    import numpy as np
    total = None
    for draw in range(draws):
        baseline = read_array('baseline', draw)
        current = read_array(variant, draw)
        assert baseline.shape == current.shape and baseline.dtype == current.dtype == np.float32
        assert np.isfinite(baseline).all() and np.isfinite(current).all()
        delta = current-baseline
        if variant == 'zero':
            assert not delta.any(), 'Zero control differs from the matching baseline'
        if total is None:
            total = np.zeros(delta.shape, dtype='float64')
        total += delta.astype('float64')/draws
    return total
