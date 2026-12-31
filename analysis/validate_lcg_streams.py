import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

A = 1664525
C = 1013904223
M = 2**32
MASK = M - 1

SEED = 513516025
STREAM_LENGTH = 1_000_000
N = 10_000
ALPHA = 0.05

NAMES = [
    "Arrival", "Fuel type", "Gasoline", "LPG",
    "Payment type", "Cashier", "POS", "Setup",
    "Finish", "Walk", "Departure"
]

OUT = Path("results/anylogic_v2/rng_validation")
OUT.mkdir(parents=True, exist_ok=True)


def jump_ahead(state, steps):
    a, c = A, C
    acc_a, acc_c = 1, 0

    while steps > 0:
        if steps & 1:
            acc_c = (a * acc_c + c) & MASK
            acc_a = (a * acc_a) & MASK

        c = ((a + 1) * c) & MASK
        a = (a * a) & MASK
        steps >>= 1

    return (acc_a * state + acc_c) & MASK


def generate_uniform(state, n):
    values = np.empty(n)

    for i in range(n):
        state = (A * state + C) & MASK
        values[i] = (state + 0.5) / M

    return values


def runs_test(x):
    binary = x >= 0.5
    n1 = int(binary.sum())
    n0 = len(x) - n1
    n = len(x)

    runs = 1 + np.count_nonzero(
        binary[1:] != binary[:-1]
    )

    mean = 1 + 2 * n0 * n1 / n

    variance = (
        2 * n0 * n1 * (2 * n0 * n1 - n)
        / (n**2 * (n - 1))
    )

    z = (runs - mean) / np.sqrt(variance)
    p = 2 * stats.norm.sf(abs(z))

    return runs, z, p


def ljung_box(x, lags=20):
    n = len(x)
    centered = x - x.mean()
    denominator = np.dot(centered, centered)

    acf = np.array([
        np.dot(centered[:-k], centered[k:])
        / denominator
        for k in range(1, lags + 1)
    ])

    q = n * (n + 2) * np.sum(
        acf**2 / (n - np.arange(1, lags + 1))
    )

    return q, stats.chi2.sf(q, lags)


streams = {}
records = []

for i, name in enumerate(NAMES):
    initial_state = jump_ahead(
        SEED, i * STREAM_LENGTH
    )

    x = generate_uniform(initial_state, N)
    streams[name] = x

    ks = stats.kstest(x, "uniform")

    counts, _ = np.histogram(
        x, bins=20, range=(0, 1)
    )

    chi = stats.chisquare(counts)

    runs, runs_z, runs_p = runs_test(x)

    lag1 = stats.pearsonr(x[:-1], x[1:])

    lb_q, lb_p = ljung_box(x)

    records.append({
        "stream": name,
        "initial_state": initial_state,
        "n": N,
        "mean": x.mean(),
        "variance": x.var(ddof=1),
        "ks_D": ks.statistic,
        "ks_p": ks.pvalue,
        "chi_square": chi.statistic,
        "chi_p": chi.pvalue,
        "runs": runs,
        "runs_z": runs_z,
        "runs_p": runs_p,
        "lag1_r": lag1.statistic,
        "lag1_p": lag1.pvalue,
        "ljung_box_Q": lb_q,
        "ljung_box_p": lb_p
    })


summary = pd.DataFrame(records)
uniforms = pd.DataFrame(streams)
correlation = uniforms.corr()

pairs = []

for i in range(len(NAMES)):
    for j in range(i + 1, len(NAMES)):
        result = stats.pearsonr(
            streams[NAMES[i]],
            streams[NAMES[j]]
        )

        pairs.append({
            "stream_1": NAMES[i],
            "stream_2": NAMES[j],
            "r": result.statistic,
            "p": result.pvalue
        })

cross = pd.DataFrame(pairs)

p_columns = [
    "ks_p", "chi_p", "runs_p",
    "lag1_p", "ljung_box_p"
]

all_p = np.concatenate([
    summary[p_columns].to_numpy().ravel(),
    cross["p"].to_numpy()
])

test_count = len(all_p)
adjusted_alpha = ALPHA / test_count

summary.to_csv(
    OUT / "stream_tests.csv", index=False
)

uniforms.to_csv(
    OUT / "uniform_samples.csv", index=False
)

correlation.to_csv(
    OUT / "correlation_matrix.csv"
)

cross.to_csv(
    OUT / "cross_correlation_tests.csv",
    index=False
)

print("\n===== LCG VALIDATION =====")
print("Seed:", SEED)
print("Streams:", len(NAMES))
print("Samples per stream:", N)
print("Total samples:", N * len(NAMES))
print("Theoretical mean:", 0.5)
print("Theoretical variance:", 1 / 12)

print("\n===== INITIAL STATES =====")
print(summary[
    ["stream", "initial_state"]
].to_string(index=False))

print("\n===== STATISTICAL TESTS =====")
print(summary[
    ["stream", "mean", "variance",
     "ks_p", "chi_p", "runs_p",
     "lag1_r", "lag1_p", "ljung_box_p"]
].round(6).to_string(index=False))

print("\n===== CROSS CORRELATION =====")
print(correlation.round(4).to_string())

print("\n===== MULTIPLE TESTING =====")
print("Total statistical tests:", test_count)
print("Nominal alpha:", ALPHA)
print("Bonferroni alpha:", adjusted_alpha)
print("Nominal rejections:", int(
    np.sum(all_p < ALPHA)
))
print("Bonferroni rejections:", int(
    np.sum(all_p < adjusted_alpha)
))

print("Maximum absolute cross correlation:",
      cross["r"].abs().max())

print("\nResults saved to:", OUT)
