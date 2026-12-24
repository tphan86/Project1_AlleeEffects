function [paths, diagnostics] = milstein1D( ...
    b, sigma, sigmax, x0, t, theta, dW, boundaryTreatment)
%MILSTEIN1D Simulate one-dimensional SDE paths with the Milstein method.
%
%   [paths, diagnostics] = milstein1D( ...
%       b, sigma, sigmax, x0, t, theta, dW, boundaryTreatment)
%
%   This function simulates one or more sample paths of the scalar Itô SDE
%
%       dX_t = b(X_t,theta) dt + sigma(X_t,theta) dW_t
%
%   with the scalar Milstein update
%
%       X_{n+1} = X_n
%                 + b(X_n,theta) Delta_t_n
%                 + sigma(X_n,theta) Delta_W_n
%                 + 0.5 sigma(X_n,theta) sigma_x(X_n,theta)
%                   ((Delta_W_n)^2 - Delta_t_n).
%
%   Here sigma_x is the derivative of sigma with respect to the state x.
%   The Milstein correction accounts for the local change of the diffusion
%   coefficient. Under standard scalar smoothness assumptions, Milstein has
%   strong convergence order 1, compared with order 1/2 for
%   Euler--Maruyama.
%
%   The implementation is vectorized across sample paths. If dW has M
%   columns, all M paths are advanced simultaneously at each time step.
%
% -------------------------------------------------------------------------
% INPUTS
% -------------------------------------------------------------------------
%
%   b
%       Drift function handle, called as
%
%           driftValues = b(x,theta).
%
%       The current states x are supplied as a row vector. The handle may
%       return either one scalar or one value per path. Its output must be
%       numeric, real, and finite.
%
%       Example: logistic drift
%
%           b = @(x,theta) ...
%               theta(1).*x.*(1 - x./theta(2));
%
%   sigma
%       Diffusion function handle, called as
%
%           diffusionValues = sigma(x,theta).
%
%       The handle may return one scalar or one value per path.
%
%       Example: CEV diffusion
%
%           sigma = @(x,theta) ...
%               theta(3).*max(x,0).^theta(4);
%
%   sigmax
%       Function handle for the state derivative of sigma:
%
%           derivativeValues = sigmax(x,theta).
%
%       For sigma(x)=tau*x^gamma,
%
%           sigma_x(x)=tau*gamma*x^(gamma-1).
%
%       When gamma<1, this derivative is singular at x=0. The code therefore
%       does not evaluate sigmax where x=0 and sigma(x)=0. Instead, the
%       Milstein product sigma*sigma_x is set to its continuous value zero at
%       the absorbing boundary. This avoids the indeterminate numerical
%       product 0*Inf for square-root noise.
%
%   x0
%       Initial state. It may be one scalar shared by all paths or a vector
%       containing exactly one value per path.
%
%   t
%       Strictly increasing vector of simulation times. The grid may be
%       nonuniform.
%
%   theta
%       Real finite parameter vector passed to b, sigma, and sigmax. It is
%       internally converted to a row vector.
%
%   dW
%       Brownian-increment matrix with size
%
%           [numel(t)-1, M].
%
%       Row n corresponds to the interval [t(n),t(n+1)], and column j
%       corresponds to path j. For independent Brownian paths, a common
%       construction is
%
%           dt = diff(t);
%           dW = sqrt(dt(:)).*randn(numel(dt),M);
%
%   boundaryTreatment
%       Zero-boundary rule passed to applyBoundaryTreatment:
%
%           'none'
%           'absorb_zero'
%           'truncate_zero'
%           'reflect_zero'
%
%       For tumor-growth models with permanent extinction at zero,
%       'absorb_zero' is normally the most faithful convention.
%
% -------------------------------------------------------------------------
% OUTPUTS
% -------------------------------------------------------------------------
%
%   paths
%       Simulated path matrix of size [numel(t),M]. The entry paths(n,j) is
%       the state of path j at time t(n).
%
%   diagnostics
%       Structure with the following fields:
%
%           method
%               'Milstein'.
%
%           number_negative_proposals
%               Total number of raw proposals below zero.
%
%           number_nonpositive_proposals
%               Total number of raw proposals at or below zero.
%
%           number_boundary_adjustments
%               Total number of values changed by boundary treatment.
%
%           number_new_absorptions
%               Total number of paths newly absorbed at zero.
%
%           number_absorbed_at_end
%               Number of paths persistently absorbed after the last step.
%
%           maximum_absolute_state
%               Largest absolute adjusted state encountered.
%
% -------------------------------------------------------------------------
% EXAMPLE: LOGISTIC CEV TUMOR-GROWTH MODEL
% -------------------------------------------------------------------------
%
%       rng(10);
%
%       r = 0.08;
%       K = 500;
%       tau = 0.30;
%       gamma = 0.75;
%       theta = [r,K,tau,gamma];
%
%       b = @(x,theta) ...
%           theta(1).*x.*(1 - x./theta(2));
%
%       sigma = @(x,theta) ...
%           theta(3).*max(x,0).^theta(4);
%
%       sigmax = @(x,theta) ...
%           theta(3).*theta(4).*x.^(theta(4)-1);
%
%       t = 0:0.02:100;
%       M = 500;
%       dt = diff(t);
%       dW = sqrt(dt(:)).*randn(numel(dt),M);
%
%       [paths,diagnostics] = milstein1D( ...
%           b,sigma,sigmax,10,t,theta,dW,'absorb_zero');
%
%       plot(t,paths(:,1:10));
%       xlabel('Time');
%       ylabel('Tumor population');
%
% -------------------------------------------------------------------------
% NUMERICAL NOTES
% -------------------------------------------------------------------------
%
%   1. The special treatment at x=0 handles the Milstein product
%      sigma*sigma_x by continuity. A step-size study is still required.
%
%   2. Boundary treatment can materially change estimated extinction
%      probabilities and hitting times.
%
%   3. A finite numerical proposal is not automatically accurate. Highly
%      nonlinear or explosive drifts may require a much smaller time step.
%
% DEPENDENCY
%
%   applyBoundaryTreatment.m must be available on the MATLAB path.
%
% See also APPLYBOUNDARYTREATMENT, EULERMARUYAMA1D, SIMULATESDE.

    % Validate the coefficient handles.
    validateattributes(b,{'function_handle'},{'scalar'},mfilename,'b');
    validateattributes(sigma,{'function_handle'},{'scalar'},mfilename,'sigma');
    validateattributes(sigmax,{'function_handle'},{'scalar'},mfilename,'sigmax');

    % Standardize time, parameters, and increments.
    t = double(t(:));
    theta = double(theta(:).');
    dW = double(dW);

    % Require a real, finite, strictly increasing time vector.
    validateattributes(t,{'numeric'}, ...
        {'vector','real','finite','increasing'});

    % Require one Brownian-increment row per time interval.
    validateattributes(dW,{'numeric'}, ...
        {'2d','real','finite','nrows',numel(t)-1});

    % The number of paths is determined by the columns of dW.
    M = size(dW,2);

    % Convert x0 to one initial value per path.
    xInitial = expandInitialState(x0,M);

    % Apply the boundary rule at the initial time.
    [xInitial,absorbed] = applyBoundaryTreatment( ...
        xInitial,false(1,M),boundaryTreatment);

    % Allocate the path matrix and store the initial states.
    paths = zeros(numel(t),M);
    paths(1,:) = xInitial;

    % Initialize simulation diagnostics.
    diagnostics = initializeDiagnostics(paths(1,:));

    % Advance all paths one interval at a time.
    for n = 1:numel(t)-1

        % Length of the current time interval.
        dt = t(n+1)-t(n);

        % Current state of every path.
        x = paths(n,:);

        % Drift and diffusion at the current states.
        bn = evaluateHandle(b,x,theta,'drift');
        sn = evaluateHandle(sigma,x,theta,'diffusion');

        % Build sigma(x)*sigma_x(x) without evaluating a singular derivative
        % at the zero boundary.
        sigmaSigmaX = zeros(size(x));
        active = (x~=0) & (sn~=0);

        if any(active)
            sx = evaluateHandle( ...
                sigmax,x(active),theta,'diffusion derivative');
            sigmaSigmaX(active) = sn(active).*sx;
        end

        % Stop if the correction is invalid away from zero.
        assert(all(isfinite(sigmaSigmaX),'all'), ...
            'milstein1D:nonfiniteCorrection', ...
            'sigma*sigma_x is nonfinite away from the zero boundary.');

        % Vectorized Milstein proposal for all paths.
        proposal = x + bn.*dt + sn.*dW(n,:) + ...
            0.5.*sigmaSigmaX.*(dW(n,:).^2-dt);

        % Stop immediately on numerical overflow or NaN.
        assert(all(isfinite(proposal),'all'), ...
            'milstein1D:nonfiniteProposal', ...
            'Milstein produced a nonfinite proposal at step %d.',n);

        % Apply the selected zero-boundary rule.
        [paths(n+1,:),absorbed,step] = ...
            applyBoundaryTreatment( ...
                proposal,absorbed,boundaryTreatment);

        % Add this step's event counts to the running totals.
        diagnostics = accumulateDiagnostics( ...
            diagnostics,step,paths(n+1,:));
    end

    % Record the number of persistently absorbed paths at the final time.
    diagnostics.number_absorbed_at_end = nnz(absorbed);
end


function x = expandInitialState(x0,M)
%EXPANDINITIALSTATE Convert x0 into a 1-by-M row vector.

    validateattributes(x0,{'numeric'}, ...
        {'vector','real','finite'},mfilename,'x0');

    if isscalar(x0)
        % Use one common initial value for every path.
        x = repmat(double(x0),1,M);
    else
        % Require exactly one initial value per path.
        assert(numel(x0)==M,'milstein1D:badInitialState', ...
            'x0 must be scalar or contain one initial value per path.');

        % Convert row or column input to a row vector.
        x = double(x0(:).');
    end
end


function value = evaluateHandle(f,x,theta,label)
%EVALUATEHANDLE Evaluate and validate a model coefficient.

    value = f(x,theta);

    % Apply a scalar coefficient equally to all paths.
    if isscalar(value), value = repmat(value,size(x)); end

    % Require one real numeric value per path.
    assert(isnumeric(value) && isreal(value) && ...
        numel(value)==numel(x), ...
        'milstein1D:badCoefficientSize', ...
        'The %s handle must return a scalar or one value per path.',label);

    % Match the shape and precision of x.
    value = reshape(double(value),size(x));

    % Reject NaN and infinite values.
    assert(all(isfinite(value),'all'), ...
        'milstein1D:nonfiniteCoefficient', ...
        'The %s handle returned a nonfinite value.',label);
end


function diagnostics = initializeDiagnostics(x)
%INITIALIZEDIAGNOSTICS Create event counters and the initial state maximum.

    diagnostics = struct('method','Milstein', ...
        'number_negative_proposals',0, ...
        'number_nonpositive_proposals',0, ...
        'number_boundary_adjustments',0, ...
        'number_new_absorptions',0, ...
        'number_absorbed_at_end',0, ...
        'maximum_absolute_state',max(abs(x)));
end


function diagnostics = accumulateDiagnostics(diagnostics,step,x)
%ACCUMULATEDIAGNOSTICS Add one time step's statistics to the totals.

    diagnostics.number_negative_proposals = ...
        diagnostics.number_negative_proposals + ...
        step.number_negative_proposals;

    diagnostics.number_nonpositive_proposals = ...
        diagnostics.number_nonpositive_proposals + ...
        step.number_nonpositive_proposals;

    diagnostics.number_boundary_adjustments = ...
        diagnostics.number_boundary_adjustments + ...
        step.number_adjusted;

    diagnostics.number_new_absorptions = ...
        diagnostics.number_new_absorptions + ...
        step.number_newly_absorbed;

    diagnostics.maximum_absolute_state = max( ...
        diagnostics.maximum_absolute_state,max(abs(x)));
end
