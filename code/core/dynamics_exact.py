"""
Flow Equations for Many-Body Quantum Systems
S. J. Thomson
Dahlem Centre for Complex Quantum Systems, FU Berlin
steven.thomson@fu-berlin.de
steventhomson.co.uk
https://orcid.org/0000-0001-9065-9842
---------------------------------------------

This work is licensed under a Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International License. This work may
be edited and shared by others, provided the author of this work is credited
and any future authors also freely share and make their work available. This work
may not be used or modified by authors who do not make any derivative work
available under the same conditions. This work may not be modified and used for
any commercial purpose, in whole or in part. For further information, see the
license details at https://creativecommons.org/licenses/by-nc-sa/4.0/.

This work is distributed without any form of warranty or committment to provide technical
support, nor the guarantee that it is free from bugs or technical incompatibilities
with all possible computer systems. Use, modify and troubleshoot at your own risk.

---------------------------------------------

The original CPU dyn_exact implementation from core.dynamics, isolated so it
can be used without QuSpin, Cython extensions, or the other dynamics solvers.
Its quadratic cosine and quartic evolution formulas are retained.
"""

import numpy as np

__all__ = ["dyn_exact"]


def _phase_integral(omega, t):
    """Evaluate (1 - exp(-1j * omega * t)) / omega, including its limit."""
    if omega == 0:
        return 1j * t
    return -np.expm1(-1j * omega * t) / omega


def dyn_exact(n, num, y, tlist):
    """Compute the original analytical CPU evolution in the diagonal basis.

    Parameters
    ----------
    n : int
        Number of sites.
    num : array
        Flattened quadratic operator, optionally followed by its quartic part.
    y : array
        Flattened diagonal-basis Hamiltonian in the same quadratic/quartic layout.
    tlist : array
        Nonempty time list whose first entry represents the initial state at zero.
        Later entries are absolute physical times relative to that initial state.

    Returns
    -------
    array
        Shape ``(len(tlist), len(y))`` with the original complex64 storage.

    Notes
    -----
    This retains the original quadratic cosine evolution, quartic phase, and
    quartic source coefficients (including the factor 1/2). It applies no extra
    operator or observable normalization. It is not a GPU evolution replacement.
    Degenerate energy differences use the removable-singularity limit ``1j*t``;
    other differences use expm1 to avoid subtracting nearly equal numbers.
    """
    # Keep the original storage precision and initial-state convention.
    num_t_list = np.zeros((len(tlist), len(y)), dtype=np.complex64)
    num_t_list[0] = num

    H = y[:n**2].reshape(n, n)
    if len(y) > n**2:
        Hint = y[n**2:].reshape(n, n, n, n)

    for t0, t in enumerate(tlist[1:], start=1):
        n2 = num.copy()[:n**2].reshape(n, n)
        # Match the input layout for both interacting and non-interacting cases.
        sol0 = np.zeros(len(y), dtype=np.complex64)

        if len(y) > n**2:
            n4 = np.zeros(n**4, dtype=np.complex64)
            n4[:] = num.copy()[n**2:]
            n4 = n4.reshape(n, n, n, n)

        if len(y) == n**2:
            for i in range(n):
                for j in range(i, n):
                    n2[i, j] *= np.cos((H[i, i] - H[j, j]) * t)
                    n2[j, i] *= np.cos((H[i, i] - H[j, j]) * t)
            sol0[:n**2] = n2.reshape(n**2)
        else:
            matb = num[:n**2].reshape(n, n)
            for i in range(n):
                for j in range(n):
                    phase = -(H[i, i] - H[j, j])
                    n2[i, j] *= np.cos(phase * t)

                    for k in range(n):
                        for q in range(n):
                            n4[i, j, k, q] *= np.exp(
                                -1j * (H[i, i] + H[k, k] - H[j, j] - H[q, q]) * t
                            )
                            if k == q and i != j:
                                n4[i, j, k, q] += (
                                    -1j * (Hint[i, i, k, k] - Hint[j, j, k, k])
                                    * matb[i, j] * _phase_integral(H[i, i] - H[j, j], t)
                                    / 2.
                                )
                            if i == j and k != q:
                                n4[i, j, k, q] += (
                                    -1j * (Hint[k, k, i, i] - Hint[q, q, i, i])
                                    * matb[k, q] * _phase_integral(H[k, k] - H[q, q], t)
                                    / 2.
                                )

            sol0[:n**2] = n2.reshape(n**2)
            sol0[n**2:] = n4.reshape(n**4)

        num_t_list[t0] = sol0

    return num_t_list
