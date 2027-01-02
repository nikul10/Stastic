"""Chapter 19 | Linear and logistic regression."""

import numpy as np

times = np.array([[16, 19, 21, 32],
                  [22, 25, 31, 34],
                  [29, 33, 35, 39]], dtype=float)
d = np.repeat([2., 4., 6.], 4)
t = times.ravel()
y = (t > 30).astype(int)
x = (d - 4) / 2
A = np.column_stack([np.ones(len(t)), x])
print("Dimensions", A.shape, t.shape, y.shape)
print("Group times", times.mean(axis=1))
print("Late rates", y.reshape(3, 4).mean(axis=1))
print("Baselines", t.mean(), y.mean())


def fit_line(values, target):
    dx = values - values.mean()
    dt = target - target.mean()
    sxx = dx @ dx
    if sxx == 0:
        raise ValueError("A slope needs distinct inputs")
    b = (dx @ dt) / sxx
    a = target.mean() - b * values.mean()
    return np.array([a, b])

line_km = fit_line(d, t)
line_x = fit_line(x, t)
fitted = A @ line_x
resid = t - fitted
sse = resid @ resid
total = np.sum((t - t.mean())**2)
print("Lines", line_km, line_x)
print("Residual checks", A.T @ resid)
print("SSE, RMSE, R2", sse, np.sqrt(sse/len(t)), 1-sse/total)
assert np.allclose(fitted, line_km[0] + line_km[1]*d)


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    small = np.exp(-np.abs(z))
    return np.where(z >= 0, 1/(1+small), small/(1+small))

def mean_loss(z, labels):
    sign = 1 - 2*np.asarray(labels, dtype=float)
    return np.logaddexp(0, sign*z).mean()

extreme = np.array([-1000., 0., 1000.])
print("Probabilities", sigmoid(extreme))
print("Loss", mean_loss(extreme, [1, 0, 0]))
print("Constant loss", mean_loss(np.zeros(len(y)), y))


def gradient(design, labels, theta):
    pred = sigmoid(design @ theta)
    return design.T @ (pred - labels) / len(labels)

probe = np.array([0.2, -0.4])
h = 1e-5
num = []
for step in h * np.eye(len(probe)):
    up = mean_loss(A @ (probe + step), y)
    down = mean_loss(A @ (probe - step), y)
    num.append((up - down) / (2*h))

analytic = gradient(A, y, probe)
print("Gradients", analytic, np.array(num))
print("Max difference", np.max(np.abs(analytic - num)))
assert np.allclose(analytic, num, atol=1e-8, rtol=0)


def train_logistic(design, labels, rate=3., tol=1e-10,
                   max_steps=2000):
    theta = np.zeros(design.shape[1])
    history = []
    for step in range(max_steps + 1):
        loss = mean_loss(design @ theta, labels)
        history.append((step, *theta, loss))
        grad = gradient(design, labels, theta)
        if np.max(np.abs(grad)) < tol:
            return theta, np.array(history)
        if step == max_steps:
            break
        candidate = theta - rate*grad
        if mean_loss(design @ candidate, labels) > loss + 1e-12:
            raise ValueError("Loss rose. Try a smaller rate.")
        theta = candidate
    raise RuntimeError("Check step size and separation")

theta, path = train_logistic(A, y)
print("Early steps", path[:4])
print("Final", path[-1])
assert np.allclose(theta, [0, np.log(3)], atol=1e-8, rtol=0)


def score_routes(km):
    inputs = (np.asarray(km) - 4) / 2
    minutes = line_x[0] + line_x[1]*inputs
    risk = sigmoid(theta[0] + theta[1]*inputs)
    return minutes, risk

minutes19, probs19 = score_routes([2, 4, 5, 6])
print("Minutes", minutes19)
print("Risk", probs19)
print("Warn", probs19 > 0.20)
print("Odds", probs19 / (1 - probs19))
print("Raw coefficients",
      theta[0] - 2*theta[1], theta[1]/2)


rng = np.random.default_rng(1910)
R = 100_000
sim_t = 16 + 3*d + rng.normal(0, 4, (R, len(d)))
center = d - d.mean()
sim_b = (sim_t @ center) / (center @ center)
sim_at5 = sim_t.mean(axis=1) + sim_b*(5 - d.mean())
future = 31 + rng.normal(0, 4, R)
var_mean = 16*(1/12 + 1/32)
print("Slope", sim_b.mean(), sim_b.std(ddof=1))
print("Mean variance", sim_at5.var(ddof=1))
print("New error variance", (future-sim_at5).var(ddof=1))
for truth, var in [(31, var_mean), (future, 16+var_mean),
                   (future, var_mean)]:
    hit = np.abs(sim_at5-truth) <= 1.96*np.sqrt(var)
    print("Coverage", hit.mean())


rng2 = np.random.default_rng(1911)
u = rng2.integers(0, 3, size=R)
j = rng2.integers(0, 4, size=R)
fresh_t = times[u, j]
fresh_y = (fresh_t > 30).astype(int)
fresh_x = u - 1
fresh_z = theta[0] + theta[1]*fresh_x
fresh_fit = line_x[0] + line_x[1]*fresh_x

for guess, z in [(t.mean(), np.zeros(R)),
                 (fresh_fit, fresh_z)]:
    mse = np.mean((fresh_t - guess)**2)
    print("Fresh MSE, log loss", mse, mean_loss(z, fresh_y))
for warn in [fresh_fit > 30, sigmoid(fresh_z) > 0.20]:
    cost = np.where(warn, 1-fresh_y, 4*fresh_y)
    print("Fresh cost", cost.mean(), cost.std(ddof=1)/np.sqrt(R))


synth_rng = np.random.default_rng(1912)
large_x = synth_rng.uniform(-1.5, 1.5, 20_000)
large_A = np.column_stack([np.ones(len(large_x)), large_x])
true_theta = np.array([-0.4, 1.2])
true_risk = sigmoid(large_A @ true_theta)
large_y = (synth_rng.random(len(large_x)) < true_risk).astype(int)
recovered, recovery_path = train_logistic(large_A, large_y)
print("Recovered", recovered, "Steps", len(recovery_path)-1)
print("Mean risk and rate",
      sigmoid(large_A @ recovered).mean(), large_y.mean())
print("Largest gradient",
      np.max(np.abs(gradient(large_A, large_y, recovered))))


from sklearn.linear_model import LinearRegression

linear_ref = LinearRegression().fit(d[:, None], t)
print("Library line", linear_ref.intercept_, linear_ref.coef_)
print("Library R2", linear_ref.score(d[:, None], t))
assert np.allclose(linear_ref.predict(d[:, None]), fitted)

weather = np.array([[2, 0], [4, 0], [2, 1], [4, 1]])
elapsed = np.array([21, 29, 27, 31])
weather_A = np.column_stack([np.ones(4), weather])
beta, _, rank, _ = np.linalg.lstsq(weather_A, elapsed, rcond=None)
weather_ref = LinearRegression().fit(weather, elapsed)
print("Two features", beta, "Rank", rank)
assert np.allclose(weather_A @ beta, weather_ref.predict(weather))


import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

def logistic_reference(feature, labels):
    model = LogisticRegression(C=np.inf, tol=1e-10, max_iter=500)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Setting penalty=None will ignore the C",
            category=UserWarning
        )
        return model.fit(feature[:, None], labels)

risk_ref = logistic_reference(x, y)
library_p = risk_ref.predict_proba(x[:, None])[:, 1]
print("Classes", risk_ref.classes_)
print("Library fit", risk_ref.intercept_, risk_ref.coef_)
print("Library loss", log_loss(y, library_p))
assert np.allclose(library_p, sigmoid(A @ theta), atol=1e-8,
                   rtol=0)


from scipy.special import expit

large_ref = logistic_reference(large_x, large_y)
ref_theta = np.r_[large_ref.intercept_, large_ref.coef_[0]]
print("Library simulation fit", ref_theta)
print("Fit difference", np.max(np.abs(ref_theta - recovered)))
ref_p = large_ref.predict_proba(large_x[:, None])[:, 1]
ref_loss = log_loss(large_y, ref_p)
own_loss = mean_loss(large_A @ recovered, large_y)
print("Loss comparison", ref_loss, own_loss)
assert np.allclose(ref_theta, recovered, atol=1e-6, rtol=0)
assert np.isclose(ref_loss, own_loss, atol=1e-10, rtol=0)
assert np.allclose(expit(extreme), sigmoid(extreme))


import warnings
import numpy as np
from sklearn.linear_model import (
    LinearRegression, LogisticRegression
)

def dispatches(seed, n):
    rng = np.random.default_rng(seed)
    km = rng.integers(1, 8, size=n)
    rain = rng.binomial(1, 0.25, size=n)
    typical = 16 + 3*km + 4*rain
    minutes = typical + rng.uniform(-10, 10, size=n)
    return np.column_stack([km, rain]), minutes

route_x, route_t = dispatches(1901, 8400)
route_y = (route_t > 30).astype(int)


route_cut = 5600
dispatch_train = route_x[:route_cut]
dispatch_test = route_x[route_cut:]
time_train, time_test = route_t[:route_cut], route_t[route_cut:]
late_train, late_test = route_y[:route_cut], route_y[route_cut:]

base_time = time_train.mean()
base_risk = late_train.mean()
print(dispatch_train.shape, dispatch_test.shape)
print("Baseline", base_time, late_train.sum(), base_risk)


clock_fit = LinearRegression().fit(dispatch_train, time_train)
risk_fit = LogisticRegression(C=np.inf, tol=1e-10, max_iter=500)
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message="Setting penalty=None will ignore the C",
        category=UserWarning
    )
    risk_fit.fit(dispatch_train, late_train)
print("Time", clock_fit.intercept_, clock_fit.coef_)
print("Risk", risk_fit.intercept_, risk_fit.coef_)
print("Classes", risk_fit.classes_)

dispatch_cases = np.array([[3, 0], [3, 1], [5, 0]])
print("Minutes", clock_fit.predict(dispatch_cases))
print("Risk", risk_fit.predict_proba(dispatch_cases)[:, 1])


def dispatch_scores(t, y, minutes, risk):
    rmse = np.sqrt(np.mean((t - minutes)**2))
    loss = -np.mean(y*np.log(risk) + (1-y)*np.log1p(-risk))
    return rmse, loss

time_hat = clock_fit.predict(dispatch_test)
late_hat = risk_fit.predict_proba(dispatch_test)[:, 1]
print("Baseline", dispatch_scores(
    time_test, late_test, base_time, base_risk
))
print("Fitted", dispatch_scores(
    time_test, late_test, time_hat, late_hat
))


def route_truth(x):
    m = 16 + 3*x[:, 0] + 4*x[:, 1]
    return m, np.clip((m-20)/20, 0, 1)

route_grid = np.array([[d, r] for r in [0, 1]
                       for d in range(1, 8)])
grid_time, grid_late = route_truth(route_grid)
grid_risk = risk_fit.predict_proba(route_grid)[:, 1]
grid_minutes = clock_fit.predict(route_grid)
print("Largest time error", abs(grid_time-grid_minutes).max())
print("Largest risk error", abs(grid_late-grid_risk).max())


def dispatch_groups():
    rows = []
    for km, rain in route_grid:
        mask = (dispatch_test == [km, rain]).all(axis=1)
        rows.append([mask.sum(), time_test[mask].mean(),
                     late_test[mask].mean()])
    return np.array(rows)

dispatch_rows = dispatch_groups()
print(dispatch_rows)


def dispatch_cost(alert, y):
    return np.where(alert, 1-y, 4*y)

dispatch_alerts = {
    "No alerts": False,
    "All alerts": True,
    "Mean over 30": time_hat > 30,
    "Risk over 20%": late_hat > 0.20,
}
for route_rule, route_alert in dispatch_alerts.items():
    costs = dispatch_cost(route_alert, late_test)
    print(route_rule, (costs == 1).sum(), (costs == 4).sum(),
          costs.sum(), costs.mean())


route_saving = (dispatch_cost(time_hat > 30, late_test)
                - dispatch_cost(late_hat > 0.20, late_test))
route_se = route_saving.std(ddof=1) / np.sqrt(len(route_saving))
route_ci = route_saving.mean() + np.array([-1, 1])*1.96*route_se
print("Savings", route_saving.mean(), route_se, route_ci)


def route_expected(alert, p):
    return np.where(alert, 1-p, 4*p)

grid_weights = np.where(route_grid[:, 1] == 1, 0.25, 0.75) / 7
for grid_alert in [grid_minutes > 30, grid_risk > 0.20,
                   grid_late > 0.20]:
    grid_costs = route_expected(grid_alert, grid_late)
    print("Population cost", np.sum(grid_weights * grid_costs))


def dispatch_policy(miss_cost):
    cutoff = 1 / (1 + miss_cost)
    send = grid_risk > cutoff
    cost = np.where(send, 1-grid_late, miss_cost*grid_late)
    return cutoff, route_grid[send], np.sum(grid_weights * cost)

print(dispatch_policy(2))
