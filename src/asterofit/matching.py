"""Pairing observed modes with model modes of the same angular degree."""

import numpy as np

__all__ = ["match_modes", "match_sorted"]


def match_sorted(obs, mod):
    """Order-preserving closest-frequency matching, for many models at once.

    Minimises ``sum(|obs - mod|)`` over the pairings that keep both sequences in
    ascending order. That minimum equals the unconstrained one, but with an
    absolute-difference cost the unconstrained problem can also have equally
    cheap solutions in which neighbouring modes are swapped; those are excluded.

    Parameters
    ----------
    obs : (Nobs,) array, ascending
    mod : (Nmodel, Nmode) array, each row ascending and padded with +inf.
        Every row needs at least Nobs finite entries.

    Returns
    -------
    (Nmodel, Nobs) int array: the column of ``mod`` paired with each ``obs``.
    """
    n_model, n_mode = mod.shape
    # costs[i][:, j]: cheapest way to pair obs[:i+1] with obs[i] on mod[:, j]
    costs = []
    previous = np.zeros((n_model, n_mode))  # cheapest pairing of obs[:i] within mod[:, :j]
    for freq in obs:
        cost = previous + np.abs(mod - freq)
        costs.append(cost)
        previous = np.full((n_model, n_mode), np.inf)
        previous[:, 1:] = np.minimum.accumulate(cost[:, :-1], axis=1)

    index = np.empty((n_model, len(obs)), dtype=np.intp)
    upper = np.full((n_model, 1), n_mode)
    columns = np.arange(n_mode)
    for i in reversed(range(len(obs))):
        index[:, i] = np.argmin(np.where(columns < upper, costs[i], np.inf), axis=1)
        upper = index[:, i : i + 1]
    return index


def match_modes(obs_freq, obs_efreq, obs_l, mod_freq, mod_l, *modargs):
    """Pair each observed mode with a mode of one model, by closest frequency.

    Each angular degree is matched on its own. If a degree has more observed
    than model modes, the observed modes left over are dropped.

    Parameters
    ----------
    obs_freq, obs_efreq, obs_l : (Nobs,) arrays
    mod_freq, mod_l : (Nmod,) arrays
    *modargs : (Nmod,) arrays
        Further per-mode arrays (radial order, inertia, ...) to subset alongside.

    Returns
    -------
    obs_freq, obs_efreq, obs_l, mod_freq, mod_l, *modargs
        The matched modes, aligned one to one and grouped by ascending degree.
    """
    obs_arrays = [np.asarray(a) for a in (obs_freq, obs_efreq, obs_l)]
    mod_arrays = [np.asarray(a) for a in (mod_freq, mod_l, *modargs)]
    obs_freq, obs_l = obs_arrays[0], obs_arrays[2]
    mod_freq, mod_l = mod_arrays[:2]

    obs_index, mod_index = [np.empty(0, dtype=np.intp)], [np.empty(0, dtype=np.intp)]
    for l in np.unique(obs_l):
        obs = np.flatnonzero(obs_l == l)
        mod = np.flatnonzero(mod_l == l)
        obs = obs[np.argsort(obs_freq[obs], kind="stable")]
        mod = mod[np.argsort(mod_freq[mod], kind="stable")]
        if len(obs) <= len(mod):
            mod = mod[match_sorted(obs_freq[obs], mod_freq[mod][None])[0]]
        else:
            obs = obs[match_sorted(mod_freq[mod], obs_freq[obs][None])[0]]
        order = np.argsort(obs)  # back to the input order within the degree
        obs_index.append(obs[order])
        mod_index.append(mod[order])

    obs_index, mod_index = np.concatenate(obs_index), np.concatenate(mod_index)
    return (*(a[obs_index] for a in obs_arrays), *(a[mod_index] for a in mod_arrays))
