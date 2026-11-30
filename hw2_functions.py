"""
hw2_functions.py

NEW functions written for Homework Assignment 2 (ASVAR, Fall 2026):
impulse responses and forecast error variance decompositions in
Bjørnland's (2009) structural VAR for Sweden.

Course functions (IRF, FEVD, FEVD_irf, VARlsExog, vec) are imported from the
course master file s_master.py and are not part of this submission.

Variable ordering (Bjørnland, eq. 1):  x_t = (i*_t, y_t, pi_t, i_t, De_t)'
    index 0: rfor    foreign interest rate
    index 1: lgdp    100 x log real GDP
    index 2: pi      CPI inflation
    index 3: rdom    domestic interest rate            <- monetary policy shock
    index 4: dlrexc  100 x change in log real exchange rate <- exchange rate shock
"""

import random

import numpy as np
from scipy.optimize import least_squares
from statsmodels.tsa.tsatools import vech

from s_master import IRF, FEVD, FEVD_irf, VARlsExog, vec

# Positions in Bjørnland's ordering (Python indices)
I_RATE, I_EXR = 3, 4          # interest rate, exchange rate (variables)
S_MP, S_ER = 3, 4             # monetary policy shock, exchange rate shock


# ----------------------------------------------------------------------
# 1. Reduced-form VAR
# ----------------------------------------------------------------------
def companion(B):
    """
    Companion matrix of a VAR(p) from the lag coefficients B = [A1 ... Ap]
    (K x Kp), with deterministic terms removed.
    """
    K = B.shape[0]
    p = B.shape[1] // K
    if p == 1:
        return B.copy()
    lower = np.hstack((np.identity(K * (p - 1)), np.zeros((K * (p - 1), K))))
    return np.vstack((B, lower))


def max_eigenvalue(A):
    """Largest eigenvalue modulus of a companion matrix."""
    return np.max(np.abs(np.linalg.eigvals(A)))


def estimate_var(y, p, exog=None, con=1, tr=1):
    """
    LS estimates of the VAR(p) using the course function VARlsExog
    (regressors: lags, constant, trend, exog).

    Returns
    -------
    A      : companion matrix (Kp x Kp)
    Sigma  : residual covariance matrix (divisor T, as VARlsExog)
    u      : residuals, K x T
    V      : coefficients on deterministic terms, K x ndet
             (columns: constant, trend, dummies)
    B      : lag coefficients [A1 ... Ap], K x Kp
    """
    K = y.shape[1]
    exog_est = exog[p:, :] if exog is not None else 0
    Beta, _, _, residuals, _, SIGMA = VARlsExog(y, p, con, tr, exog_est)
    Beta = Beta.T                                  # K x (Kp + ndet)
    B = Beta[:, :K * p]
    V = Beta[:, K * p:]
    return companion(B), SIGMA, residuals.T, V, B


def deterministic_matrix(t, p, exog=None, con=1, tr=1):
    """
    Deterministic regressors for each period of the full sample (t x ndet), in
    the VARlsExog order: constant, trend, dummies. VARlsExog's trend is 1 at
    the first estimation observation (index p), so the trend at index i is
    i - p + 1, exactly as determ in VARBootTestDelta.py.
    """
    cols = []
    if con == 1:
        cols.append(np.ones(t))
    if tr == 1:
        cols.append(np.arange(-p + 1, t - p + 1))
    determ = np.column_stack(cols) if cols else np.zeros((t, 0))
    if exog is not None:
        determ = np.column_stack((determ, exog))
    return determ


def longrun_matrix(A, K, p):
    """
    A(1)^{-1} = (I_K - A1 - ... - Ap)^{-1}, the long-run (cumulative) multiplier
    of the reduced-form VAR, so that Theta(1) = A(1)^{-1} B0inv.
    """
    Asum = np.zeros((K, K))
    for j in range(p):
        Asum = Asum + A[0:K, j * K:(j + 1) * K]
    return np.linalg.inv(np.identity(K) - Asum)


# ----------------------------------------------------------------------
# 2. Identification
# ----------------------------------------------------------------------
def normalize_signs(B0inv):
    """Flip the sign of each structural shock so that diag(B0inv) > 0."""
    s = np.sign(np.diag(B0inv))
    s[s == 0] = 1.0
    return B0inv * s


def B0inv_chol_S45(Sigma):
    """
    Recursive identification with S45 = 0 (Bjørnland, Figure 1, 'i-exc'): the
    interest rate does not react on impact to the exchange rate shock.
    This is the Cholesky factor in the ordering (i*, y, pi, i, De).
    """
    return np.linalg.cholesky(Sigma)


def B0inv_chol_S54(Sigma):
    """
    Recursive identification with S54 = 0 (Bjørnland, Figure 1, 'exc-i'): the
    exchange rate does not react on impact to the monetary policy shock.
    Swap i and De, take the Cholesky factor, swap back so rows and columns
    keep the ordering (i*, y, pi, i, De).
    """
    K = Sigma.shape[0]
    P = np.identity(K)
    P[[I_RATE, I_EXR]] = P[[I_EXR, I_RATE]]       # permutation matrix
    L = np.linalg.cholesky(P @ Sigma @ P.T)
    return P.T @ L @ P


def restrictions(b0invflat, Sigma, LR, zero_short, zero_long):
    """
    System of equations for the solver (as rec_ols in Lectures 12-15):
      vech(B0inv B0inv' - Sigma) = 0                K(K+1)/2 equations
      B0inv[i, j] = 0     for (i, j) in zero_short  short-run restrictions
      Theta1[i, j] = 0    for (i, j) in zero_long   long-run restrictions
    with Theta1 = A(1)^{-1} B0inv.
    """
    K = Sigma.shape[0]
    B0inv = b0invflat.reshape(K, K)
    Theta1 = LR @ B0inv
    block_free = vech(B0inv @ B0inv.T - Sigma).flatten()
    block_short = np.array([B0inv[i, j] for (i, j) in zero_short])
    block_long = np.array([Theta1[i, j] for (i, j) in zero_long])
    return np.hstack([block_free, block_short, block_long])


def solve_B0inv(Sigma, LR, zero_short, zero_long, guess=None, tol=1e-8):
    """
    Solve for B0inv with the least-squares solver (Lectures 12-15, slide 38).

    Returns B0inv (signs normalised so diag > 0), a validity flag and the
    largest absolute violation of the equations. The identification is 'valid'
    when the solver converged and every equation holds (max |f| < tol).
    """
    K = Sigma.shape[0]
    # The variables have very different scales, which makes the solver slow.
    # Solve in standardised units: B0inv = D @ B0inv_t with D = diag(std),
    # Sigma_t = D^-1 Sigma D^-1, Theta1 = (LR D) B0inv_t. Zero restrictions
    # are unaffected by this rescaling of the rows.
    Dg = np.diag(np.sqrt(np.diag(Sigma)))
    Di = np.linalg.inv(Dg)
    Sigma_t, LR_t = Di @ Sigma @ Di, LR @ Dg
    guess_t = np.linalg.cholesky(Sigma_t) if guess is None else Di @ guess
    obj = lambda x: restrictions(x, Sigma_t, LR_t, zero_short, zero_long)
    result = least_squares(obj, guess_t.flatten(), xtol=1e-12, ftol=1e-12,
                           gtol=1e-12)
    B0inv = Dg @ result.x.reshape(K, K)
    # Validity: check every equation in the ORIGINAL units
    max_violation = np.max(np.abs(
        restrictions(B0inv.flatten(), Sigma, LR, zero_short, zero_long)))
    valid = bool(result.success and max_violation < tol
                 and abs(np.linalg.det(B0inv)) > 1e-12)
    return normalize_signs(B0inv), valid, max_violation


# Short-run zero restrictions in equation (3): i*, y and pi form a recursive
# block and do not respond on impact to the MP and ER shocks,
# S12=S13=S14=S15=S23=S24=S25=S34=S35=0 (1-based)
ZERO_SHORT_BLOCK = [(0, 1), (0, 2), (0, 3), (0, 4),
                    (1, 2), (1, 3), (1, 4),
                    (2, 3), (2, 4)]
ZERO_S45 = ZERO_SHORT_BLOCK + [(I_RATE, S_ER)]     # S45 = 0
ZERO_S54 = ZERO_SHORT_BLOCK + [(I_EXR, S_MP)]      # S54 = 0
# Long-run restriction, eqs. (4)-(5): the MP shock has no long-run effect on
# the LEVEL of the real exchange rate, Theta1[5,4] = 0 (1-based).
ZERO_LONG_BJ = [(I_EXR, S_MP)]


def identify(model, Sigma, A, K, p):
    """
    B0inv for Bjørnland's three structural models. Returns (B0inv, valid).
      'S45' : Cholesky, interest rate before exchange rate
      'S54' : Cholesky, exchange rate before interest rate
      'LR'  : short-run block + long-run neutrality (eqs. 3-5), solver
    """
    if model in ('S45', 'S54'):
        try:   # Cholesky is valid if Sigma is positive definite
            B0inv = B0inv_chol_S45(Sigma) if model == 'S45' else B0inv_chol_S54(Sigma)
            return B0inv, True
        except np.linalg.LinAlgError:
            return np.full((K, K), np.nan), False
    LR = longrun_matrix(A, K, p)
    B0inv, valid, _ = solve_B0inv(Sigma, LR, ZERO_SHORT_BLOCK, ZERO_LONG_BJ)
    return B0inv, valid


# ----------------------------------------------------------------------
# 3. Impulse responses and FEVD with the exchange rate in levels
# ----------------------------------------------------------------------
def scale_shocks(B0inv):
    """
    Normalise as in Bjørnland: the MP shock raises the interest rate by 1 pp on
    impact; the ER shock raises the exchange rate by 1 % on impact.
    Other shocks are one standard deviation.
    """
    B = B0inv.copy()
    B[:, S_MP] = B[:, S_MP] / B[I_RATE, S_MP]
    B[:, S_ER] = B[:, S_ER] / B[I_EXR, S_ER]
    return B


def cumulate_irf(irf, K, variables=(I_EXR,)):
    """
    Cumulate the responses of the listed variables to all shocks. The VAR has
    De_t = 100 x change in log real exchange rate, so the cumulated response is
    the response of the LEVEL of the real exchange rate in percent.
    IRF layout (course IRF): column i*K + j = variable i, shock j.
    """
    out = irf.copy()
    for i in variables:
        for j in range(K):
            out[:, i * K + j] = np.cumsum(irf[:, i * K + j])
    return out


def svar_results(A, B0inv, K, p, h):
    """
    Point estimates for one identified model.
      irf    : (h+1) x K^2 responses to normalised shocks, De cumulated
      fevd   : h x K^2 FEVD (horizons 1..h) with the exchange rate in LEVELS,
               computed with the course function FEVD_irf on cumulated IRFs
      fevd_d : h x K^2 FEVD from the course function FEVD (De in differences)
      irf_sd : (h+1) x K^2 responses to one-standard-deviation shocks, De cumulated
    FEVD column j*K + i = share of variable i explained by shock j.
    """
    irf_sd = cumulate_irf(IRF(A, K, p, h, B0inv), K)
    irf = cumulate_irf(IRF(A, K, p, h, scale_shocks(B0inv)), K)
    fevd = FEVD_irf(irf_sd, K, h - 1)
    fevd_d = FEVD(A, B0inv, K, p, h)
    return irf, fevd, fevd_d, irf_sd


# ----------------------------------------------------------------------
# 4. VEC model -> companion matrix (Question 3)
# ----------------------------------------------------------------------
def vectovar_own(Gammas, Pi):
    """
    Companion matrix of the levels VAR implied by VEC estimates
    (Lectures 12-15, slide 39). The first block row is

      [ I+Pi+Gamma1,  Gamma2-Gamma1,  ...,  Gamma_{p-1}-Gamma_{p-2},  -Gamma_{p-1} ]

    since y_t = (I+Pi+G1) y_{t-1} + sum_{j=2}^{p-1} (Gj - G_{j-1}) y_{t-j}
                - G_{p-1} y_{t-p} + ...
    Gammas = [Gamma_1 ... Gamma_{p-1}] (K x K(p-1)), Pi = alpha beta' (K x K).
    """
    K = Pi.shape[0]
    q = Gammas.shape[1] // K                      # lagged differences, p-1
    A = []
    if q == 0:
        A.append(np.identity(K) + Pi)
    else:
        G = [Gammas[:, j * K:(j + 1) * K] for j in range(q)]
        A.append(np.identity(K) + Pi + G[0])
        for j in range(1, q):
            A.append(G[j] - G[j - 1])
        A.append(-G[q - 1])
    return companion(np.hstack(A))


# ----------------------------------------------------------------------
# 5. Bootstrap (standard residual-based recursive design, Lectures 16-17)
# ----------------------------------------------------------------------
def bootstrap_svar(y, exog, p, h, ntrials=500, boot=1, BS_type=0,
                   models=('S45', 'S54', 'LR'), seed=2026, con=1, tr=1):
    """
    Bootstrap Bjørnland's three structural VARs, following VARBootTestDelta.py.

    Each replication: draw residuals with replacement, draw initial conditions
    as a block of p observations (boot=1), simulate the VAR recursively with the
    estimated deterministic terms (constant, trend, dummies), re-estimate, check
    that the VAR is stable and that each identification is valid. A replication
    is discarded if the VAR is unstable or any identification fails; we keep
    drawing until ntrials valid replications are obtained.

    Returns dict with
      IRFmat[model]  : ntrials x (h+1) x K^2  normalised IRFs (De in levels)
      IRFsd[model]   : ntrials x (h+1) x K^2  IRFs to one-s.d. shocks
      FEVDmat[model] : ntrials x h x K^2      FEVDs (De in levels)
      fail_stab, fail_id[model], tottrials
    """
    np.random.seed(seed)
    random.seed(seed)
    t, K = y.shape
    A, Sigma, u, V, B = estimate_var(y, p, exog, con, tr)
    a = A[0:K, :]
    determ = deterministic_matrix(t, p, exog, con, tr)

    IRFmat = {m: np.zeros((ntrials, h + 1, K * K)) for m in models}
    IRFsd = {m: np.zeros((ntrials, h + 1, K * K)) for m in models}
    FEVDmat = {m: np.zeros((ntrials, h, K * K)) for m in models}
    fail_stab, tottrials = 0, 0
    fail_id = {m: 0 for m in models}

    trial = 1
    while trial <= ntrials:
        tottrials += 1
        # Prepare initial conditions
        if boot == 0:
            y0p = y[:p, :K]
        else:
            pos = random.randint(p + 1, t - 1)   # as in the lecture code
            y0p = y[(pos - p + 1):(pos + 1), :]

        Tbig = t - p
        indexur = np.random.randint(0, Tbig, size=Tbig)
        ur = u[:, indexur]
        ur = np.hstack((np.zeros((K, p)), ur))

        i = p
        j = 0
        yr = np.zeros((K, Tbig))
        yr = np.hstack((y0p.T, yr))
        while i < Tbig + p:
            index = np.flip(np.arange(j, j + p))
            ylags = vec(yr[:, index])
            ylags = np.reshape(ylags, (K, p))
            ylags = vec(ylags.T)
            if BS_type == 0:     # standard residual-based recursive design
                yr[:, i] = (V @ determ[i, :].reshape(-1, 1) + a @ ylags
                            + ur[:, i].reshape(-1, 1)).ravel()
            else:                # wild bootstrap
                yr[:, i] = (V @ determ[i, :].reshape(-1, 1) + a @ ylags
                            + np.random.randn() * ur[:, i].reshape(-1, 1)).ravel()
            i += 1
            j += 1
        yr = yr.T

        # Re-estimate and check stability
        Ar, Sigmar, _, _, _ = estimate_var(yr, p, exog, con, tr)
        if max_eigenvalue(Ar) > 0.999999999999:
            fail_stab += 1
            continue

        # Identify every model and check validity
        draws, ok = {}, True
        for m in models:
            B0invr, valid = identify(m, Sigmar, Ar, K, p)
            if not valid:
                fail_id[m] += 1
                ok = False
            draws[m] = B0invr
        if not ok:
            continue

        for m in models:
            irfr, fevdr, _, irfsdr = svar_results(Ar, draws[m], K, p, h)
            IRFmat[m][trial - 1] = irfr
            IRFsd[m][trial - 1] = irfsdr
            FEVDmat[m][trial - 1] = fevdr
        trial += 1

    return dict(IRFmat=IRFmat, IRFsd=IRFsd, FEVDmat=FEVDmat, fail_stab=fail_stab,
                fail_id=fail_id, tottrials=tottrials)


def delta_bands(point, draws, sign=1.0):
    """Delta method: point estimate +/- sign x bootstrap standard deviation."""
    sd = np.std(draws, axis=0)
    return point - sign * sd, point + sign * sd, sd


def delta_bands_irf(irf_sd, IRFsd_draws, B0inv, K, sign=1.0):
    """
    Delta-method bands for the NORMALISED impulse responses. The bootstrap
    standard deviation is computed for responses to one-s.d. shocks and then
    scaled with the normalisation of the point estimate (1 pp interest rate
    for the MP shock, 1 % exchange rate for the ER shock). Normalising each
    bootstrap draw by its own impact effect would divide by numbers close to
    zero in draws where the shock is weakly identified.
    """
    scale = np.ones(K)
    scale[S_MP] = 1.0 / B0inv[I_RATE, S_MP]
    scale[S_ER] = 1.0 / B0inv[I_EXR, S_ER]
    col_scale = np.tile(scale, K)            # column i*K + j -> shock j
    sd = np.std(IRFsd_draws, axis=0) * col_scale
    point = irf_sd * col_scale
    return point - sign * sd, point + sign * sd, sd


def efron_bands(draws, level=68):
    """Efron's percentile interval (as in VARBootTestEfron.py)."""
    q = (100 - level) / 2
    CI = np.percentile(draws, [q, 100 - q], axis=0, method='nearest')
    return CI[0], CI[1]
