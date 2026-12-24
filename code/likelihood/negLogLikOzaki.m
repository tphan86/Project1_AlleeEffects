function [nll,details] = negLogLikOzaki(theta,trans,driftHandle, ...
        diffusionHandle,driftDerivativeHandle,options)
%NEGLOGLIKOZAKI Evaluate the Ozaki local-linearization pseudo-likelihood.
%
%   [NLL,DETAILS] = NEGLOGLIKOZAKI(THETA,TRANS,DRIFTHANDLE,
%                                  DIFFUSIONHANDLE,DRIFTDERIVATIVEHANDLE)
%   [NLL,DETAILS] = NEGLOGLIKOZAKI(...,OPTIONS)
%
% LOCAL-LINEARIZATION APPROXIMATION
%   Around each conditioning state x0, the drift is linearized with
%       J = partial b(x0,theta)/partial x.
%   Freezing the diffusion at x0 gives the Gaussian approximation
%       mean = x0 + b(x0,theta)*dt*exprel(J*dt),
%       var  = sigma(x0,theta)^2*dt*exprel(2*J*dt),
%   where exprel(z)=expm1(z)/z and exprel(0)=1.
%
%   The method is exact for affine drift with additive noise under the stated
%   local model, but it remains a pseudo-likelihood for this project's
%   state-dependent diffusion functions.
%
% INPUTS
%   theta                  Finite real parameter vector.
%   trans                  Scalar transition structure; see negLogLikEuler.
%   driftHandle            b(x,theta).
%   diffusionHandle        sigma(x,theta).
%   driftDerivativeHandle  partial b(x,theta)/partial x.
%                          Coefficient handles may return a scalar or one value
%                          per conditioning state.
%   options                Optional structure:
%                            zero_policy    'exclude' (default), 'error', 'floor'
%                            state_floor    0.5
%                            variance_floor 1e-12
%                            penalty        1e100
%
% NUMERICAL SAFEGUARDS
%   * exprel is evaluated by a fourth-order Taylor series for |z|<1e-6,
%     avoiding cancellation in expm1(z)/z.
%   * Evaluations with nonfinite J*dt or J*dt>350 are penalized to prevent
%     exponential overflow. Very negative finite values are allowed.
%   * Transition variances must be positive and are then floored numerically.
%
% OUTPUTS
%   nll      Scalar pseudo negative log-likelihood or options.penalty.
%   details  Structure containing transition accounting plus mean, variance,
%            J, J_dt, log_density, density, and failure_reason.
%
% ENDPOINT HANDLING
%   The zero_policy meanings and accepted transition aliases are the same as
%   in negLogLikEuler. Keep this policy fixed across model comparisons.
%
% EXAMPLE
%   [nll,d] = negLogLikOzaki(theta,trans,model.drift_handle, ...
%       model.diffusion_handle,model.drift_derivative_handle,options);
%
% SEE ALSO
%   negLogLikEuler, fitOneModel.

    if nargin < 6 || isempty(options), options = struct(); end
    options = defaults(options);
    validateattributes(theta,{'numeric'},{'vector','real','finite'},mfilename,'theta');
    validateattributes(driftHandle,{'function_handle'},{'scalar'});
    validateattributes(diffusionHandle,{'function_handle'},{'scalar'});
    validateattributes(driftDerivativeHandle,{'function_handle'},{'scalar'});

% --- Apply endpoint handling and initialize diagnostic output.
    [x0,x1,dt,prep] = prepareTransitions(trans,options);
    details = baseDetails(prep);
    if isempty(x0)
        nll = options.penalty;
        details.failure_reason = 'No transitions remain after endpoint handling.';
        return
    end
% --- Evaluate drift, diffusion, and the local drift slope J.
    try
        b = expandValue(driftHandle(x0,theta),x0,'drift');
        sigma = expandValue(diffusionHandle(x0,theta),x0,'diffusion');
        J = expandValue(driftDerivativeHandle(x0,theta),x0,'drift derivative');
    catch ME
        nll = options.penalty; details.failure_reason = ME.message; return
    end
    z = J.*dt;
    if any(~isfinite(z) | z>350)
        nll = options.penalty;
        details.failure_reason = 'Unstable or nonfinite Ozaki exponent J*dt.';
        return
    end
% --- Compute exact moments of the locally linearized frozen-diffusion model.
    transitionMean = x0+b.*dt.*exprelStable(z);
    transitionVariance = sigma.^2.*dt.*exprelStable(2.*z);
    if any(~isfinite(transitionMean) | ~isfinite(transitionVariance) | ...
            transitionVariance<=0)
        nll = options.penalty;
        details.failure_reason = 'Nonfinite mean or nonpositive transition variance.';
        return
    end
    transitionVariance = max(transitionVariance,options.variance_floor);
    residual = x1-transitionMean;
    logDensity = -0.5.*(log(2*pi.*transitionVariance)+ ...
        residual.^2./transitionVariance);
    nll = -sum(logDensity);
    if ~isfinite(nll)
        nll = options.penalty; details.failure_reason = 'The summed likelihood was nonfinite.';
        return
    end
    details.mean = transitionMean;
    details.variance = transitionVariance;
    details.J = J;
    details.J_dt = z;
    details.log_density = logDensity;
    details.density = exp(logDensity);
end

function value = exprelStable(z)
    value = ones(size(z));
    small = abs(z)<1e-6;
    zs = z(small);
    value(small) = 1+zs./2+zs.^2./6+zs.^3./24+zs.^4./120;
    regular = ~small;
    value(regular) = expm1(z(regular))./z(regular);
end

function options = defaults(options)
    if ~isfield(options,'zero_policy'), options.zero_policy = 'exclude'; end
    if ~isfield(options,'state_floor'), options.state_floor = 0.5; end
    if ~isfield(options,'variance_floor'), options.variance_floor = 1e-12; end
    if ~isfield(options,'penalty'), options.penalty = 1e100; end
end

function [x0,x1,dt,info] = prepareTransitions(trans,options)
    assert(isstruct(trans) && isscalar(trans),'negLogLikOzaki:badTransitions', ...
        'trans must be a scalar structure.');
    x0 = getField(trans,{'x_from','xfrom'});
    x1 = getField(trans,{'x_to','xto'});
    dt = getField(trans,{'dt_hours','dt'});
    x0 = double(x0(:)); x1 = double(x1(:)); dt = double(dt(:));
    assert(isequal(numel(x0),numel(x1),numel(dt)));
    assert(all(isfinite(x0)) && all(isfinite(x1)) && all(isfinite(dt)) && all(dt>0));
    nTotal = numel(x0); nonpositive = x0<=0 | x1<=0;
    policy = lower(char(string(options.zero_policy)));
    switch policy
        case 'exclude'
            keep = ~nonpositive;
            x0=x0(keep); x1=x1(keep); dt=dt(keep);
        case 'error'
            assert(~any(nonpositive),'negLogLikOzaki:nonpositiveEndpoint', ...
                'The likelihood contains a nonpositive endpoint.');
            keep=true(nTotal,1);
        case 'floor'
            keep=true(nTotal,1);
            x0=max(x0,options.state_floor); x1=max(x1,options.state_floor);
        otherwise
            error('negLogLikOzaki:badZeroPolicy', ...
                'zero_policy must be exclude, error, or floor.');
    end
    info=struct('n_total',nTotal,'n_used',numel(x0), ...
        'n_nonpositive_endpoints',nnz(nonpositive), ...
        'n_excluded_nonpositive',nTotal-numel(x0), ...
        'zero_policy',policy,'original_index',find(keep));
end

function value=getField(s,names)
    for k=1:numel(names)
        if isfield(s,names{k}), value=s.(names{k}); return; end
    end
    error('negLogLikOzaki:missingField','Missing transition field %s.',strjoin(names,'/'));
end

function value=expandValue(value,x,label)
    if isscalar(value), value=repmat(value,size(x)); end
    assert(isnumeric(value) && isreal(value) && numel(value)==numel(x), ...
        'negLogLikOzaki:coefficientSize', ...
        'The %s must be scalar or one value per transition.',label);
    value=double(value(:));
end

function details=baseDetails(prep)
    details=prep;
    details.method='Ozaki local-linearization pseudo-likelihood';
    details.mean=[]; details.variance=[]; details.J=[]; details.J_dt=[];
    details.log_density=[]; details.density=[]; details.failure_reason='';
end
