function [paths, diagnostics] = eulerMaruyama1D( ...
    b, sigma, x0, t, theta, dW, boundaryTreatment)
%EULERMARUYAMA1D Simulate one-dimensional SDE paths by Euler--Maruyama.
%
%   [paths, diagnostics] = eulerMaruyama1D( ...
%       b, sigma, x0, t, theta, dW, boundaryTreatment)
%
%   This function simulates one or more sample paths of the scalar Itô SDE
%
%       dX_t = b(X_t, theta) dt + sigma(X_t, theta) dW_t
%
%   on a user-supplied time grid. It uses the Euler--Maruyama update
%
%       X_{n+1} = X_n
%                 + b(X_n, theta) Delta_t_n
%                 + sigma(X_n, theta) Delta_W_n,
%
%   where
%
%       Delta_t_n = t(n+1) - t(n)
%
%   and Delta_W_n is the Brownian-motion increment over the same time
%   interval.
%
%   The implementation is vectorized across sample paths. If dW has M
%   columns, the function advances all M paths simultaneously at each time
%   step.
%
% -------------------------------------------------------------------------
% INPUTS
% -------------------------------------------------------------------------
%
%   b
%       Function handle for the drift coefficient.
%
%       Required calling form:
%
%           driftValues = b(x, theta)
%
%       Here x is a row vector containing the current states of all paths.
%       The function may return either:
%
%         1. one scalar, which is applied to every path; or
%         2. one value per path, with numel(driftValues) = numel(x).
%
%       The returned values must be numeric, real, and finite.
%
%       Example:
%
%           b = @(x,theta) theta(1).*x.*(1 - x./theta(2));
%
%       This represents logistic drift with
%
%           theta(1) = r,    theta(2) = K.
%
%   sigma
%       Function handle for the diffusion coefficient.
%
%       Required calling form:
%
%           diffusionValues = sigma(x, theta)
%
%       As with b, the function may return one scalar or one value per path.
%       The returned values must be numeric, real, and finite.
%
%       Example for a CEV diffusion:
%
%           sigma = @(x,theta) theta(3).*max(x,0).^theta(4);
%
%       where theta(3) is the noise intensity tau and theta(4) is gamma.
%
%   x0
%       Initial state or initial states.
%
%       x0 may be:
%
%         1. a scalar, in which case every simulated path begins from the
%            same initial value; or
%
%         2. a vector with exactly M entries, in which case each path begins
%            from its corresponding initial value.
%
%       x0 must be numeric, real, and finite.
%
%   t
%       Strictly increasing vector of observation or simulation times:
%
%           t = [t0, t1, ..., tN].
%
%       The time steps do not have to be equal. The function uses
%
%           dt = t(n+1) - t(n)
%
%       separately at each step.
%
%       If t contains N+1 entries, then the simulation has N time steps.
%
%   theta
%       Numeric parameter vector passed unchanged to b and sigma.
%
%       Internally, theta is converted to a row vector:
%
%           theta = theta(:).'
%
%       Therefore, the coefficient functions can use theta(1), theta(2),
%       and so on without depending on whether the caller supplied a row or
%       column vector.
%
%   dW
%       Matrix of Brownian-motion increments.
%
%       Required size:
%
%           size(dW) = [numel(t)-1, M].
%
%       Each row corresponds to one time step, and each column corresponds
%       to one simulated path:
%
%           dW(n,j) = W_j(t(n+1)) - W_j(t(n)).
%
%       The function does not generate dW internally. The caller must supply
%       increments with the desired stochastic structure. For independent
%       standard Brownian paths, one common construction is
%
%           dt = diff(t);
%           dW = sqrt(dt(:)).*randn(numel(dt), M);
%
%       This works for both uniform and nonuniform time grids because each
%       row is scaled by the square root of its own time-step length.
%
%   boundaryTreatment
%       Boundary convention passed to applyBoundaryTreatment.
%
%       Supported values are determined by that function. In this project,
%       the available treatments are:
%
%           'none'
%               Keep raw numerical proposals, including negative values.
%
%           'absorb_zero'
%               Set proposals at or below zero to zero and keep those paths
%               at zero in all later steps.
%
%           'truncate_zero'
%               Replace negative proposals by zero without persistent
%               absorption.
%
%           'reflect_zero'
%               Replace negative proposals by their absolute values.
%
%       For tumor-growth SDEs with an absorbing extinction boundary,
%       'absorb_zero' is usually the treatment most consistent with the
%       mathematical model.
%
% -------------------------------------------------------------------------
% OUTPUTS
% -------------------------------------------------------------------------
%
%   paths
%       Matrix containing the simulated sample paths.
%
%       Size:
%
%           size(paths) = [numel(t), M].
%
%       Interpretation:
%
%           paths(n,j)
%
%       is the simulated state of path j at time t(n).
%
%       The first row contains the boundary-adjusted initial states.
%
%   diagnostics
%       Structure summarizing numerical and boundary events over the full
%       simulation.
%
%       Fields:
%
%           diagnostics.method
%               Name of the numerical method. For this function it is 'EM'.
%
%           diagnostics.number_negative_proposals
%               Total number of raw Euler--Maruyama proposals below zero.
%
%           diagnostics.number_nonpositive_proposals
%               Total number of raw proposals at or below zero.
%
%           diagnostics.number_boundary_adjustments
%               Total number of state values changed by the selected
%               boundary treatment.
%
%           diagnostics.number_new_absorptions
%               Total number of paths newly absorbed at zero during the
%               simulation.
%
%           diagnostics.number_absorbed_at_end
%               Number of paths in the persistent absorbed state after the
%               final step.
%
%           diagnostics.maximum_absolute_state
%               Largest absolute adjusted state encountered over all times
%               and all paths.
%
% -------------------------------------------------------------------------
% EXAMPLE 1: GEOMETRIC BROWNIAN MOTION
% -------------------------------------------------------------------------
%
%   Simulate
%
%       dX_t = r X_t dt + tau X_t dW_t
%
%   for M = 1000 independent paths:
%
%       rng(1);
%       r = 0.1;
%       tau = 0.25;
%       theta = [r, tau];
%
%       b = @(x,theta) theta(1).*x;
%       sigma = @(x,theta) theta(2).*x;
%
%       t = 0:0.01:5;
%       M = 1000;
%       dt = diff(t);
%       dW = sqrt(dt(:)).*randn(numel(dt), M);
%
%       [paths, diagnostics] = eulerMaruyama1D( ...
%           b, sigma, 1, t, theta, dW, 'none');
%
%       plot(t, paths(:,1:10));
%       xlabel('Time');
%       ylabel('X_t');
%
% -------------------------------------------------------------------------
% EXAMPLE 2: LOGISTIC CEV TUMOR-GROWTH MODEL
% -------------------------------------------------------------------------
%
%   Simulate
%
%       dX_t = r X_t(1-X_t/K) dt + tau X_t^gamma dW_t
%
%   with an absorbing extinction boundary:
%
%       rng(2);
%       r = 0.08;
%       K = 500;
%       tau = 0.35;
%       gamma = 0.75;
%       theta = [r, K, tau, gamma];
%
%       b = @(x,theta) ...
%           theta(1).*x.*(1 - x./theta(2));
%
%       sigma = @(x,theta) ...
%           theta(3).*max(x,0).^theta(4);
%
%       t = 0:0.05:100;
%       M = 500;
%       dt = diff(t);
%       dW = sqrt(dt(:)).*randn(numel(dt), M);
%
%       [paths, diagnostics] = eulerMaruyama1D( ...
%           b, sigma, 10, t, theta, dW, 'absorb_zero');
%
%       fprintf('Absorbed paths: %d of %d\n', ...
%           diagnostics.number_absorbed_at_end, M);
%
% -------------------------------------------------------------------------
% NUMERICAL AND MODELING NOTES
% -------------------------------------------------------------------------
%
%   1. Euler--Maruyama has strong convergence order 1/2 under standard
%      regularity assumptions. Reducing the time-step size generally
%      improves pathwise accuracy.
%
%   2. The function accepts nonuniform time grids, but dW must correspond to
%      the same intervals. The variance of dW(n,j) should equal
%      t(n+1)-t(n) for a standard Brownian increment.
%
%   3. Boundary treatment is part of the numerical model. Different choices
%      can change extinction probabilities and hitting times.
%
%   4. A finite proposal is required at every step. If the drift, diffusion,
%      or numerical update produces NaN or Inf, the function stops with a
%      descriptive error.
%
%   5. For explosive or strongly nonlinear drifts, a finite Euler proposal
%      does not guarantee that the chosen time step is accurate. Step-size
%      convergence and overflow diagnostics should be checked separately.
%
% DEPENDENCY
%
%   This function requires applyBoundaryTreatment.m to be available on the
%   MATLAB path.
%
% See also APPLYBOUNDARYTREATMENT, RANDN, DIFF, CUMSUM.

    % Validate and standardize all inputs. This helper also:
    %   * determines the number M of simulated paths from the columns of dW;
    %   * expands a scalar initial condition to all M paths;
    %   * applies the selected boundary rule to the initial state;
    %   * allocates the paths matrix; and
    %   * initializes the persistent absorption mask.
    [t, theta, dW, paths, absorbed] = initializeInputs( ...
        b, sigma, x0, t, theta, dW, boundaryTreatment);

    % Create counters for numerical and boundary events. The first row of
    % paths has already been initialized, so it is used to initialize the
    % maximum-state diagnostic.
    diagnostics = initializeDiagnostics('EM', paths(1,:));

    % Advance the solution one time interval at a time.
    for n = 1:numel(t)-1

        % Length of the current interval [t(n), t(n+1)]. The grid may be
        % nonuniform, so dt is recalculated at every step.
        dt = t(n+1) - t(n);

        % Current states of all M paths, stored as one row vector.
        x = paths(n,:);

        % Evaluate drift and diffusion at the current states. Each helper
        % call returns a row vector with one coefficient value per path.
        bn = evaluateHandle(b, x, theta, 'drift');
        sn = evaluateHandle(sigma, x, theta, 'diffusion');

        % Vectorized Euler--Maruyama proposal:
        %
        %   proposal_j = x_j
        %                + b(x_j,theta)*dt
        %                + sigma(x_j,theta)*dW(n,j).
        %
        % The operators .* are elementwise because each path has its own
        % state, coefficient values, and Brownian increment.
        proposal = x + bn.*dt + sn.*dW(n,:);

        % Stop immediately if numerical overflow or an invalid coefficient
        % has created NaN, Inf, or -Inf.
        requireFiniteProposal(proposal, n, 'EM');

        % Apply the chosen zero-boundary convention and store the resulting
        % states as the next row of the path matrix.
        %
        % The output "step" contains diagnostic counts for this time step.
        [paths(n+1,:), absorbed, step] = ...
            applyBoundaryTreatment( ...
                proposal, absorbed, boundaryTreatment);

        % Add this step's boundary counts to the full-simulation totals and
        % update the largest absolute state encountered.
        diagnostics = accumulateDiagnostics( ...
            diagnostics, step, paths(n+1,:));
    end

    % Record how many paths remain persistently absorbed after the final
    % simulation step. This is nonzero only when the boundary function uses
    % persistent absorption, such as 'absorb_zero'.
    diagnostics.number_absorbed_at_end = nnz(absorbed);
end


function [t, theta, dW, paths, absorbed] = initializeInputs( ...
        b, sigma, x0, t, theta, dW, boundaryTreatment)
%INITIALIZEINPUTS Validate inputs and allocate simulation arrays.
%
%   This local helper converts the time grid, parameter vector, and Brownian
%   increments to a consistent double-precision representation. It also
%   determines the number of paths, prepares the initial states, applies the
%   requested boundary treatment at time t(1), and allocates the output
%   matrix.

    % Both SDE coefficients must be scalar function handles. "Scalar" here
    % means that b and sigma themselves must each be one function handle,
    % rather than an array of handles.
    validateattributes( ...
        b, {'function_handle'}, {'scalar'}, mfilename, 'b');
    validateattributes( ...
        sigma, {'function_handle'}, {'scalar'}, mfilename, 'sigma');

    % Store time as a column vector, theta as a row vector, and dW as a
    % double-precision numeric matrix. These fixed orientations simplify all
    % later vectorized operations.
    t = double(t(:));
    theta = double(theta(:).');
    dW = double(dW);

    % Require a real, finite, strictly increasing time vector.
    validateattributes( ...
        t, {'numeric'}, {'vector', 'real', 'finite', 'increasing'});

    % Require one dW row per time step. The number of columns is unrestricted
    % here because it determines how many paths will be simulated.
    validateattributes( ...
        dW, {'numeric'}, ...
        {'2d', 'real', 'finite', 'nrows', numel(t)-1});

    % Each column of dW corresponds to one sample path.
    M = size(dW, 2);

    % Convert x0 into a 1-by-M row vector. A scalar x0 is copied to all paths;
    % otherwise x0 must contain exactly one value per path.
    xInitial = expandInitialState(x0, M);

    % Apply the same boundary convention to the initial states that will be
    % used during later Euler--Maruyama steps. Initially, no path has a prior
    % absorption history.
    [xInitial, absorbed] = applyBoundaryTreatment( ...
        xInitial, false(1,M), boundaryTreatment);

    % Allocate one row per time and one column per path, then place the
    % adjusted initial states in the first row.
    paths = zeros(numel(t), M);
    paths(1,:) = xInitial;
end


function x = expandInitialState(x0, M)
%EXPANDINITIALSTATE Return the initial states as a 1-by-M row vector.
%
%   If x0 is scalar, every path receives the same starting value.
%   Otherwise, x0 must contain exactly M values.

    % x0 must be a finite real numeric scalar or vector.
    validateattributes( ...
        x0, {'numeric'}, {'vector', 'real', 'finite'}, ...
        mfilename, 'x0');

    if isscalar(x0)

        % Copy one common initial value to all M sample paths.
        x = repmat(double(x0), 1, M);

    else

        % When separate initial values are supplied, there must be exactly
        % one for each column of dW.
        assert( ...
            numel(x0) == M, ...
            'eulerMaruyama1D:badInitialState', ...
            'x0 must be scalar or contain one initial value per path.');

        % Convert either a row or column input to a 1-by-M row vector.
        x = double(x0(:).');
    end
end


function value = evaluateHandle(f, x, theta, label)
%EVALUATEHANDLE Evaluate and validate a drift or diffusion function.
%
%   The coefficient handle may return either one scalar or one value per
%   simulated path. A scalar is expanded automatically to match x.

    % Evaluate the supplied coefficient function at all current states.
    value = f(x, theta);

    % A scalar coefficient is interpreted as applying equally to every path.
    if isscalar(value)
        value = repmat(value, size(x));
    end

    % The result must be numeric, real, and contain exactly one value per
    % current path.
    assert( ...
        isnumeric(value) && isreal(value) && numel(value) == numel(x), ...
        'eulerMaruyama1D:badCoefficientSize', ...
        'The %s handle must return a scalar or one value per path.', ...
        label);

    % Convert to double precision and force the same shape as x.
    value = reshape(double(value), size(x));

    % Reject NaN and infinite coefficient values before they enter the
    % Euler--Maruyama update.
    assert( ...
        all(isfinite(value), 'all'), ...
        'eulerMaruyama1D:nonfiniteCoefficient', ...
        'The %s handle returned a nonfinite value.', ...
        label);
end


function diagnostics = initializeDiagnostics(method, x)
%INITIALIZEDIAGNOSTICS Create the diagnostic structure.
%
%   All event counters start at zero. The maximum-state diagnostic begins
%   with the largest absolute value among the adjusted initial states.

    diagnostics = struct( ...
        'method', method, ...
        'number_negative_proposals', 0, ...
        'number_nonpositive_proposals', 0, ...
        'number_boundary_adjustments', 0, ...
        'number_new_absorptions', 0, ...
        'number_absorbed_at_end', 0, ...
        'maximum_absolute_state', max(abs(x)));
end


function diagnostics = accumulateDiagnostics(diagnostics, step, x)
%ACCUMULATEDIAGNOSTICS Add one time step's statistics to the running totals.
%
%   step is the diagnostic structure returned by
%   applyBoundaryTreatment for the current proposal.

    % Add the number of raw proposals below zero.
    diagnostics.number_negative_proposals = ...
        diagnostics.number_negative_proposals + ...
        step.number_negative_proposals;

    % Add the number of raw proposals at or below zero.
    diagnostics.number_nonpositive_proposals = ...
        diagnostics.number_nonpositive_proposals + ...
        step.number_nonpositive_proposals;

    % Add the number of values modified by boundary handling.
    diagnostics.number_boundary_adjustments = ...
        diagnostics.number_boundary_adjustments + ...
        step.number_adjusted;

    % Add the number of paths newly entering persistent absorption.
    diagnostics.number_new_absorptions = ...
        diagnostics.number_new_absorptions + ...
        step.number_newly_absorbed;

    % Compare the previous maximum with the largest magnitude in the newly
    % adjusted state vector.
    diagnostics.maximum_absolute_state = max( ...
        diagnostics.maximum_absolute_state, max(abs(x)));
end


function requireFiniteProposal(x, n, method)
%REQUIREFINITEPROPOSAL Stop if a numerical step produces NaN or infinity.
%
%   n identifies the failed time-step index and method is included in the
%   error message.

    assert( ...
        all(isfinite(x), 'all'), ...
        'eulerMaruyama1D:nonfiniteProposal', ...
        '%s produced a nonfinite proposal at step %d.', ...
        method, n);
end
