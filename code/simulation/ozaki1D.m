function [paths, diagnostics] = ozaki1D( ...
    b, sigma, bx, x0, t, theta, dW, boundaryTreatment)
%OZAKI1D Simulate scalar SDE paths by local drift linearization.
%
%   [paths, diagnostics] = ozaki1D( ...
%       b, sigma, bx, x0, t, theta, dW, boundaryTreatment)
%
%   This function implements an Ozaki-style local-linearization method for
%   the scalar Itô SDE
%
%       dX_t = b(X_t,theta) dt + sigma(X_t,theta) dW_t.
%
%   At the beginning of each time step, the drift is linearized around the
%   current state x:
%
%       b(Y,theta) approximately
%           b(x,theta) + b_x(x,theta)(Y-x),
%
%   while the diffusion coefficient is frozen at sigma(x,theta).
%
%   The corresponding local Gaussian approximation has
%
%       mean =
%           x + b(x,theta) dt exprel(b_x(x,theta)dt),
%
%       variance =
%           sigma(x,theta)^2 dt exprel(2 b_x(x,theta)dt),
%
%   where
%
%       exprel(z) = (exp(z)-1)/z
%
%   and exprel(0)=1 by continuity.
%
%   IMPORTANT:
%
%   This routine is exact for an affine drift with additive,
%   state-independent noise. When sigma depends on x, the code freezes the
%   diffusion at the left endpoint. It is therefore an Ozaki-style
%   approximation, not the exact transition of the original
%   state-dependent-diffusion SDE.
%
%   This routine is also different from a full Shoji--Ozaki method that first
%   applies a Lamperti transformation to make the diffusion constant.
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
%       The handle may return one scalar or one value per path. Its output
%       must be numeric, real, and finite.
%
%   sigma
%       Diffusion function handle, called as
%
%           diffusionValues = sigma(x,theta).
%
%       The diffusion is evaluated at the current state and then frozen over
%       the local step.
%
%   bx
%       Function handle for the derivative of the drift with respect to x:
%
%           derivativeValues = bx(x,theta).
%
%       Example: if
%
%           b(x)=r*x*(1-x/K),
%
%       then
%
%           b_x(x)=r*(1-2*x/K).
%
%   x0
%       Initial state. It may be one scalar shared by all paths or a vector
%       containing exactly one initial value per path.
%
%   t
%       Strictly increasing simulation-time vector. Nonuniform grids are
%       allowed.
%
%   theta
%       Real finite parameter vector passed to b, sigma, and bx. It is
%       internally converted to a row vector.
%
%   dW
%       Brownian-increment matrix with size
%
%           [numel(t)-1,M].
%
%       The code forms
%
%           Z_n = dW(n,:)/sqrt(dt),
%
%       so dW(n,j) should have variance dt.
%
%   boundaryTreatment
%       Zero-boundary convention passed to applyBoundaryTreatment:
%
%           'none'
%           'absorb_zero'
%           'truncate_zero'
%           'reflect_zero'
%
% -------------------------------------------------------------------------
% OUTPUTS
% -------------------------------------------------------------------------
%
%   paths
%       Matrix of size [numel(t),M]. Time runs down rows and Monte Carlo paths
%       run across columns.
%
%   diagnostics
%       Structure containing the standard boundary diagnostics plus:
%
%           maximum_linearization_exponent
%               Largest value of b_x(x,theta)*dt encountered.
%
%           minimum_linearization_exponent
%               Smallest value of b_x(x,theta)*dt encountered.
%
%       Large positive values indicate strong local exponential growth and
%       possible instability of the local Gaussian approximation.
%
% -------------------------------------------------------------------------
% WHY EXPREL IS NEEDED
% -------------------------------------------------------------------------
%
%   Directly computing
%
%       (exp(z)-1)/z
%
%   is inaccurate when z is close to zero because exp(z)-1 suffers
%   cancellation. The helper exprelStable uses
%
%       1 + z/2 + z^2/6 + z^3/24
%
%   for |z|<1e-6, and otherwise uses MATLAB's expm1(z), which evaluates
%   exp(z)-1 more accurately.
%
% -------------------------------------------------------------------------
% EXAMPLE: STOCHASTIC LOGISTIC MODEL
% -------------------------------------------------------------------------
%
%       rng(11);
%
%       r = 0.08;
%       K = 500;
%       tau = 0.25;
%       gamma = 0.75;
%       theta = [r,K,tau,gamma];
%
%       b = @(x,theta) ...
%           theta(1).*x.*(1-x./theta(2));
%
%       bx = @(x,theta) ...
%           theta(1).*(1-2*x./theta(2));
%
%       sigma = @(x,theta) ...
%           theta(3).*max(x,0).^theta(4);
%
%       t = 0:0.05:100;
%       M = 500;
%       dt = diff(t);
%       dW = sqrt(dt(:)).*randn(numel(dt),M);
%
%       [paths,diagnostics] = ozaki1D( ...
%           b,sigma,bx,10,t,theta,dW,'absorb_zero');
%
%       plot(t,paths(:,1:10));
%       xlabel('Time');
%       ylabel('Tumor population');
%
%       disp(diagnostics);
%
% -------------------------------------------------------------------------
% NUMERICAL NOTES
% -------------------------------------------------------------------------
%
%   1. When b_x*dt is strongly positive, the local linear model grows
%      exponentially over one step. The code stops when b_x*dt>350 to avoid
%      overflow.
%
%   2. Tiny negative local variances caused by floating-point roundoff are
%      clipped to zero.
%
%   3. For state-dependent diffusion, this routine freezes sigma at the left
%      endpoint. It should not be described as an exact transition method.
%
%   4. Cubic or quartic drifts can make the local linearization unstable.
%      Reducing the step size or using Euler--Maruyama or Milstein may be
%      necessary.
%
% DEPENDENCY
%
%   applyBoundaryTreatment.m must be available on the MATLAB path.
%
% See also APPLYBOUNDARYTREATMENT, MILSTEIN1D, SIMULATESDE, EXPM1.

    % Validate the coefficient handles.
    validateattributes(b,{'function_handle'},{'scalar'},mfilename,'b');
    validateattributes(sigma,{'function_handle'},{'scalar'},mfilename,'sigma');
    validateattributes(bx,{'function_handle'},{'scalar'},mfilename,'bx');

    % Standardize orientation and precision.
    t = double(t(:));
    theta = double(theta(:).');
    dW = double(dW);

    % Require a valid increasing time grid.
    validateattributes(t,{'numeric'}, ...
        {'vector','real','finite','increasing'});

    % Require one Brownian-increment row per interval.
    validateattributes(dW,{'numeric'}, ...
        {'2d','real','finite','nrows',numel(t)-1});

    % Number of simulated paths.
    M = size(dW,2);

    % Convert x0 to one initial value per path.
    xInitial = expandInitialState(x0,M);

    % Apply the selected boundary rule at the initial time.
    [xInitial,absorbed] = applyBoundaryTreatment( ...
        xInitial,false(1,M),boundaryTreatment);

    % Allocate and initialize the path matrix.
    paths = zeros(numel(t),M);
    paths(1,:) = xInitial;

    % Initialize diagnostic counters and exponent ranges.
    diagnostics = initializeDiagnostics(paths(1,:));

    % Advance all paths one time interval at a time.
    for n = 1:numel(t)-1

        % Current time-step size.
        dt = t(n+1)-t(n);

        % Current state vector.
        x = paths(n,:);

        % Drift, diffusion, and drift derivative at the current states.
        bn = evaluateHandle(b,x,theta,'drift');
        sn = evaluateHandle(sigma,x,theta,'diffusion');
        jn = evaluateHandle(bx,x,theta,'drift derivative');

        % Dimensionless local linearization exponent.
        z = jn.*dt;

        % Track its largest and smallest values over the simulation.
        diagnostics.maximum_linearization_exponent = max( ...
            diagnostics.maximum_linearization_exponent,max(z));

        diagnostics.minimum_linearization_exponent = min( ...
            diagnostics.minimum_linearization_exponent,min(z));

        % Prevent exponential overflow and flag an unstable local model.
        if any(z>350)
            error('ozaki1D:unstableLinearization', ...
                ['Positive b_x*dt exceeded 350 at step %d. The local Gaussian ', ...
                 'would overflow; reduce the time step or use EM/Milstein.'],n);
        end

        % Mean of the locally linearized process.
        localMean = x + bn.*dt.*exprelStable(z);

        % Variance with diffusion frozen at the current state.
        localVariance = sn.^2.*dt.*exprelStable(2.*z);

        % Remove tiny negative values caused only by roundoff.
        localVariance = max(localVariance,0);

        % Convert Brownian increments to standard-normal variables.
        standardNormal = dW(n,:)./sqrt(dt);

        % Draw the local Gaussian proposal.
        proposal = localMean + ...
            sqrt(localVariance).*standardNormal;

        % Reject NaN and infinite proposals.
        assert(all(isfinite(proposal),'all'), ...
            'ozaki1D:nonfiniteProposal', ...
            'Ozaki produced a nonfinite proposal at step %d.',n);

        % Apply the chosen zero-boundary convention.
        [paths(n+1,:),absorbed,step] = ...
            applyBoundaryTreatment( ...
                proposal,absorbed,boundaryTreatment);

        % Accumulate boundary and state diagnostics.
        diagnostics = accumulateDiagnostics( ...
            diagnostics,step,paths(n+1,:));
    end

    % Number of persistently absorbed paths at the final time.
    diagnostics.number_absorbed_at_end = nnz(absorbed);
end


function value = exprelStable(z)
%EXPRELSTABLE Evaluate (exp(z)-1)/z accurately, including z=0.
%
%   A Taylor expansion is used near zero. Elsewhere, expm1(z)/z is used.

    % Exact limiting value at z=0.
    value = ones(size(z));

    % Entries requiring the Taylor expansion.
    small = abs(z)<1e-6;

    if any(small)
        zs = z(small);
        value(small) = ...
            1 + zs./2 + zs.^2./6 + zs.^3./24;
    end

    % Entries for which expm1 is stable.
    regular = ~small;

    if any(regular)
        value(regular) = expm1(z(regular))./z(regular);
    end
end


function x = expandInitialState(x0,M)
%EXPANDINITIALSTATE Convert x0 to a 1-by-M row vector.

    validateattributes(x0,{'numeric'}, ...
        {'vector','real','finite'},mfilename,'x0');

    if isscalar(x0)
        % Use one common starting value for all paths.
        x = repmat(double(x0),1,M);
    else
        % Require one starting value per path.
        assert(numel(x0)==M,'ozaki1D:badInitialState', ...
            'x0 must be scalar or contain one initial value per path.');

        x = double(x0(:).');
    end
end


function value = evaluateHandle(f,x,theta,label)
%EVALUATEHANDLE Evaluate and validate one model coefficient.

    value = f(x,theta);

    % Expand a scalar result across all paths.
    if isscalar(value), value = repmat(value,size(x)); end

    % Require one real numeric value per path.
    assert(isnumeric(value) && isreal(value) && ...
        numel(value)==numel(x), ...
        'ozaki1D:badCoefficientSize', ...
        'The %s handle must return a scalar or one value per path.',label);

    value = reshape(double(value),size(x));

    % Reject NaN and infinity.
    assert(all(isfinite(value),'all'), ...
        'ozaki1D:nonfiniteCoefficient', ...
        'The %s handle returned a nonfinite value.',label);
end


function diagnostics = initializeDiagnostics(x)
%INITIALIZEDIAGNOSTICS Create counters and exponent-range diagnostics.

    diagnostics = struct('method','Ozaki', ...
        'number_negative_proposals',0, ...
        'number_nonpositive_proposals',0, ...
        'number_boundary_adjustments',0, ...
        'number_new_absorptions',0, ...
        'number_absorbed_at_end',0, ...
        'maximum_absolute_state',max(abs(x)), ...
        'maximum_linearization_exponent',-Inf, ...
        'minimum_linearization_exponent',Inf);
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
