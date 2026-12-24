# MATLAB SDE Fitting Source Documentation

## 1. Scope

This folder contains documentation-enhanced copies of nine MATLAB functions used to fit and compare one-dimensional stochastic tumor-growth models. Only comments and help text were added; executable statements were preserved.

The suite assumes a one-dimensional Itô SDE

\[
dX_t=b(X_t,\theta)\,dt+\sigma(X_t,\theta)\,dW_t,
\]

with project diffusion family

\[
\sigma(x,\theta)=\tau x^\gamma, \qquad \tfrac12\le \gamma\le 1,
\]

and model-specific drift functions supplied through a model registry.

## 2. File map

| File | Role | Called by / calls |
|---|---|---|
| `fitAllModels.m` | Fits every candidate model and creates the model-comparison table. | Calls `fitOneModel`. |
| `fitOneModel.m` | Bounded multistart optimizer and likelihood dispatcher for one model. | Calls all likelihood functions, `transformParameters`, and `computeInformationCriteria`. |
| `transformParameters.m` | Maps bounded parameters to unconstrained coordinates and back; enforces ordered pairs. | Used by the `fminsearch` path and start generation. |
| `negLogLikEuler.m` | Euler-Maruyama Gaussian pseudo-likelihood. | Called by `fitOneModel`. |
| `negLogLikOzaki.m` | Ozaki local-linearization Gaussian pseudo-likelihood. | Called by `fitOneModel`. |
| `lampertiTransform.m` | Converts `tau*x^gamma` diffusion to unit diffusion. | Called by log-domain and Ait-Sahalia likelihoods. |
| `negLogLikLogDomain.m` | Gaussian likelihood in Lamperti coordinates, with Jacobian back to X. | Calls `lampertiTransform`. |
| `negLogLikAitSahalia.m` | Order-1/2 Hermite transition-density expansion. | Calls `lampertiTransform`; requires Symbolic Math Toolbox. |
| `computeInformationCriteria.m` | Computes AIC, AICc, and BIC. | Called by `fitOneModel`. |

## 3. End-to-end control flow

```text
fitAllModels(models, trans, options)
  |
  +-- for each model --> fitOneModel(model, trans, options)
                           |
                           +-- build/repair start points
                           |     +-- transformParameters
                           |
                           +-- optimize each start
                           |     +-- fmincon, or
                           |     +-- fminsearch in transformed coordinates
                           |
                           +-- selected likelihood
                           |     +-- negLogLikEuler
                           |     +-- negLogLikOzaki
                           |     +-- negLogLikLogDomain
                           |     |     +-- lampertiTransform
                           |     +-- negLogLikAitSahalia
                           |           +-- lampertiTransform
                           |           +-- symbolic derivatives/cache
                           |
                           +-- computeInformationCriteria
```

## 4. Transition-data contract

Every likelihood accepts a scalar structure `trans` containing equal-length transition vectors. The preferred fields are:

```matlab
trans.x_from   % X(t_i), conditioning state
trans.x_to     % X(t_{i+1}), destination state
trans.dt_hours % t_{i+1}-t_i, strictly positive
```

Compact aliases are also accepted:

```matlab
trans.xfrom
trans.xto
trans.dt
```

All fields are converted to column vectors of type `double`. States and time intervals must be finite; all intervals must be positive.

The likelihood is a sum over the supplied rows. Thus, each row is treated as a one-step conditional transition. The code does not itself verify subject/trajectory boundaries; transition construction must avoid linking the end of one replicate to the beginning of another.

## 5. Common nonpositive-endpoint policy

All four likelihoods expose the same `zero_policy` interface:

- **`'exclude'` (default):** remove a transition when either endpoint is nonpositive.
- **`'error'`:** stop with an assertion if any endpoint is nonpositive.
- **`'floor'`:** retain the transition after replacing each endpoint by at least `state_floor` (default `0.5`).

The returned `details` structure records:

- `n_total`
- `n_used`
- `n_nonpositive_endpoints`
- `n_excluded_nonpositive`
- `zero_policy`
- `original_index`

For valid information-criterion comparisons, every model in a candidate set must use the same policy and effective transition set.

## 6. Model-registry contract

`fitOneModel` explicitly validates these fields:

```matlab
model.model_id
model.model_name
model.parameter_names
model.lower_bounds
model.upper_bounds
model.default_initial_guess
model.number_of_parameters
model.drift_handle
model.diffusion_handle
model.drift_derivative_handle
model.gamma_mode
model.logistic_parameterization
model.allee_type
```

The Lamperti and Ait-Sahalia paths additionally use:

```matlab
model.diffusion_derivative_handle
model.fixed_gamma
model.growth_type
```

Parameter names are semantically important. Depending on the model, the code looks up names such as `r`, `tau`, `gamma`, `c`, `K`, `A`, `a`, `A1`, and `A2`.

Expected coefficient interfaces are vectorized:

```matlab
b      = model.drift_handle(x,theta);
sigma  = model.diffusion_handle(x,theta);
bx     = model.drift_derivative_handle(x,theta);
sigmax = model.diffusion_derivative_handle(x,theta);
```

A handle may return either one scalar or one value per element of `x`.

## 7. Likelihood choices

### 7.1 Euler pseudo-likelihood

For a transition from `x0` to `x1` over `dt`,

\[
X_{t+\Delta}\mid X_t=x_0 \approx
N\!\left(x_0+b(x_0,\theta)\Delta,\;\sigma^2(x_0,\theta)\Delta\right).
\]

This is the simplest and usually fastest approximation. Its accuracy depends strongly on observation spacing and nonlinearity.

### 7.2 Ozaki pseudo-likelihood

The drift is locally linearized using `J = b_x(x0,theta)` while diffusion is frozen at `x0`:

\[
m=x_0+b\Delta\,\operatorname{exprel}(J\Delta),
\qquad
v=\sigma^2\Delta\,\operatorname{exprel}(2J\Delta),
\]

where `exprel(z)=expm1(z)/z`. A Taylor series is used near zero to avoid cancellation.

### 7.3 Lamperti/log-domain likelihood

For `sigma(x)=tau*x^gamma`, define a unit-diffusion coordinate:

\[
Y=g(X)=
\begin{cases}
\log(X)/\tau, & \gamma=1,\\
X^{1-\gamma}/[\tau(1-\gamma)], & \gamma\ne1.
\end{cases}
\]

The transformed drift is

\[
\mu_Y=b/\sigma-\tfrac12\sigma_x.
\]

The code applies a Gaussian Euler step in Y and subtracts `log(sigma(x_to))` for the change-of-variable Jacobian. It is flagged exact only for model `M01` with `gamma=1`.

### 7.4 Ait-Sahalia Hermite expansion

This method also works in Lamperti coordinates but adds signed-Hermite corrections through order `dt` or `dt^2`. The transformed drift derivatives are generated symbolically and cached. The implementation rejects parameter evaluations when the standardized drift is too large or when too many Hermite corrections become nonpositive.

## 8. Optimization and constraints

### 8.1 Bound handling

When Optimization Toolbox is available and `use_fmincon=true`, `fitOneModel` uses `fmincon` with SQP and explicit finite bounds.

Otherwise it uses `fminsearch` on unconstrained coordinates. `transformParameters` maps every real vector into the admissible box.

### 8.2 Hyper-Allee ordering

For `model.allee_type='hyper'`, parameter names `A1` and `A2` are located and the constraint

```text
A1 + ordering_gap < A2
```

is enforced:

- by a linear inequality under `fmincon`, or
- by a conditional parameter transform under `fminsearch`.

### 8.3 Multistart construction

Unless `options.start_points` is supplied, starts are generated in unconstrained coordinates:

1. transformed initial guess;
2. half the transformed initial guess;
3. zero (the transformed-box center);
4. random perturbations `z0 + 2*randn(...)`.

`rng(options.seed,'twister')` makes this reproducible.

User start points are passed through a bounded-to-unbounded-to-bounded round trip. This clips exact boundaries slightly inward and repairs ordered pairs into the feasible parameterization.

## 9. Main options reference

| Option | Default | Used by | Meaning |
|---|---:|---|---|
| `likelihood` | `'aitsahalia'` | `fitOneModel` | Likelihood selector. |
| `ait_order` | `2` | Ait-Sahalia | Expansion order 1 or 2. |
| `n_starts` | `8` | optimizer | Number of local starts. |
| `seed` | `1` | start generation | Reproducible random seed. |
| `start_points` | absent | optimizer | Explicit start rows. |
| `initial_guess` | model default | optimizer | Single base guess override. |
| `use_fmincon` | `true` | optimizer | Prefer constrained toolbox solver. |
| `fallback_on_error` | `true` | optimizer | Fall back to transformed `fminsearch`. |
| `max_iterations` | `1500` | optimizer | Iteration cap. |
| `max_function_evaluations` | `10000` | optimizer | Objective-call cap. |
| `ordering_gap` | `1e-8` | hyper models | Strict A1/A2 separation. |
| `penalty` | `1e100` | all likelihoods | Invalid-evaluation objective. |
| `zero_policy` | `'exclude'` | all likelihoods | Nonpositive endpoint policy. |
| `state_floor` | `0.5` | all likelihoods | Replacement under floor policy. |
| `variance_floor` | `1e-12` | Euler/Ozaki | Numerical transition-variance floor. |
| `trim_floor` | `1e-12` | Ait-Sahalia | Minimum Hermite correction. |
| `max_trim_fraction` | `0.01` | Ait-Sahalia | Maximum corrected fraction. |
| `max_standardized_drift` | `1` | Ait-Sahalia | Local expansion validity threshold. |
| `sort_by` | `'AICc'` | `fitAllModels` | Summary-table ordering. |
| `tag` | `''` | `fitAllModels` | Optional console heading. |

## 10. Reading a fit result

The most important fields are:

```matlab
fit.parameters             % selected parameter estimate
fit.nll                    % minimized negative log-likelihood
fit.logLik                 % -fit.nll
fit.AIC, fit.AICc, fit.BIC % information criteria
fit.converged              % positive solver exit and non-penalty objective
fit.bound_hits             % parameters at/near lower or upper bounds
fit.likelihood_details     % transition-level likelihood diagnostics
fit.all_nll                % result from every start
fit.all_parameters         % estimate from every start
fit.best_start_index       % selected start
```

A good numerical fit should generally have:

- `converged=true`;
- no unexplained bound hits;
- several starts reaching similar low NLL values;
- empty `failure_reason` for the selected evaluation;
- acceptable Ait-Sahalia standardized drift and trimming diagnostics;
- stable estimates under reasonable changes in starts and tolerances.

## 11. Model comparison

`fitAllModels` reports raw criteria, deltas, and weights. For criterion `IC`,

\[
\Delta_i=IC_i-\min_j IC_j,
\qquad
w_i=\frac{e^{-\Delta_i/2}}{\sum_j e^{-\Delta_j/2}}.
\]

Lower AIC/AICc/BIC is better. `AICc` is returned as `Inf` when `n <= k+1` because the small-sample correction denominator is not positive.

Do not compare rows generated with different likelihood methods, different endpoint treatment, or different effective transition counts.

## 12. Minimal usage pattern

```matlab
% trans must already contain within-trajectory transitions.
trans.x_from   = x0;
trans.x_to     = x1;
trans.dt_hours = dt;

options = struct();
options.likelihood = 'aitsahalia';
options.ait_order = 2;
options.n_starts = 12;
options.seed = 2026;
options.zero_policy = 'exclude';
options.sort_by = 'AICc';
options.tag = 'BT-474 model comparison';

[fits,summary] = fitAllModels(models,trans,options);
disp(summary)

% Inspect the first row's model by ID rather than assuming fits was sorted.
bestID = summary.model_id(1);
bestIndex = find(strcmp({fits.model_id},bestID),1);
bestFit = fits(bestIndex);
```

`fits` remains in registry order; only `summary` is sorted.

## 13. Practical caveats supported by the code

1. **Positive-domain methods:** Lamperti and Ait-Sahalia require positive states. Euler and Ozaki currently apply the same nonpositive policy for comparability, even though their Gaussian formulas are not intrinsically log-domain formulas.
2. **Penalty-based optimization:** exceptions inside objective evaluation are intentionally hidden from the optimizer and converted to a large finite penalty. Use the final `likelihood_details.failure_reason` and multistart audit fields when debugging.
3. **Toolboxes:** Ait-Sahalia requires Symbolic Math Toolbox. `fmincon` is optional because a transformed `fminsearch` fallback is provided.
4. **Exact likelihood labeling:** the log-domain function uses the registry identifier `M01` plus `gamma=1` to label the exact special case. Registry IDs must remain consistent with this convention.
5. **Sorted table versus fit array:** sorting the summary does not reorder `fits`.
6. **Data independence:** the likelihood sum treats rows as supplied transitions. Any replicate clustering, measurement error, or random effects must be handled outside this suite.

## 14. Documentation-enhanced source files

Each `.m` file now includes MATLAB-compatible help text accessible with, for example:

```matlab
help fitOneModel
doc fitOneModel
```

The expanded headers describe syntax, assumptions, options, outputs, equations, numerical safeguards, and dependencies. Section comments inside the main functions mark the major algorithmic stages without changing execution.
