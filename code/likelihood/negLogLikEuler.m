function [nll,details] = negLogLikEuler(theta,trans,driftHandle,diffusionHandle,options)
%NEGLOGLIKEULER Evaluate the Euler Gaussian pseudo negative log-likelihood.
%
%   [NLL,DETAILS] = NEGLOGLIKEULER(THETA,TRANS,DRIFTHANDLE,
%                                  DIFFUSIONHANDLE)
%   [NLL,DETAILS] = NEGLOGLIKEULER(...,OPTIONS)
%
% MODEL APPROXIMATION
%   For each observed transition x0 -> x1 over dt, Euler-Maruyama gives
%       X(t+dt) | X(t)=x0  approximately Normal(m,v),
%       m = x0 + b(x0,theta)*dt,
%       v = sigma(x0,theta)^2*dt.
%   The returned NLL is minus the sum of the corresponding Gaussian log
%   densities. This is generally a finite-step pseudo-likelihood, not the
%   exact transition likelihood.
%
% INPUTS
%   theta            Finite real parameter vector.
%   trans            Scalar structure with equal-length fields:
%                      x_from or xfrom : conditioning states x0,
%                      x_to   or xto   : observed next states x1,
%                      dt_hours or dt  : positive transition intervals.
%   driftHandle      Function handle b(x,theta).
%   diffusionHandle  Function handle sigma(x,theta).
%                    Each handle may return a scalar or one value per x.
%   options          Optional structure:
%                      zero_policy    'exclude' (default), 'error', 'floor'
%                      state_floor    0.5; used only by 'floor'
%                      variance_floor 1e-12; numerical lower bound on v
%                      penalty        1e100; returned for invalid evaluations
%
% ENDPOINT POLICY
%   'exclude' removes every transition with x0<=0 or x1<=0.
%   'error'   throws an assertion if any nonpositive endpoint is present.
%   'floor'   retains all transitions after replacing endpoints below
%             state_floor. The policy is applied before coefficient evaluation.
%
% OUTPUTS
%   nll      Scalar negative log-likelihood or options.penalty when coefficient
%            evaluation/transition moments are invalid.
%   details  Structure containing data-accounting and diagnostics:
%              n_total, n_used, n_nonpositive_endpoints,
%              n_excluded_nonpositive, zero_policy, original_index,
%              method, mean, variance, log_density, density, failure_reason.
%            density may underflow to zero for very small probabilities; use
%            log_density for numerical work.
%
% IMPORTANT
%   Use the same endpoint policy and resulting transition set across candidate
%   models when comparing information criteria.
%
% EXAMPLE
%   [nll,d] = negLogLikEuler(theta,trans,model.drift_handle, ...
%                            model.diffusion_handle,options);
%
% SEE ALSO
%   negLogLikOzaki, negLogLikLogDomain, negLogLikAitSahalia.

    if nargin < 5 || isempty(options), options = struct(); end
    options = defaults(options);
    validateattributes(theta,{'numeric'},{'vector','real','finite'},mfilename,'theta');
    validateattributes(driftHandle,{'function_handle'},{'scalar'},mfilename,'driftHandle');
    validateattributes(diffusionHandle,{'function_handle'},{'scalar'},mfilename,'diffusionHandle');

% --- Apply the common endpoint policy and initialize diagnostics.
    [x0,x1,dt,prep] = prepareTransitions(trans,options);
    details = baseDetails('Euler Gaussian pseudo-likelihood',prep);
    if isempty(x0)
        nll = options.penalty;
        details.failure_reason = 'No transitions remain after endpoint handling.';
        return
    end

% --- Evaluate local coefficients and Euler transition moments.
    try
        b = expandValue(driftHandle(x0,theta),x0,'drift');
        sigma = expandValue(diffusionHandle(x0,theta),x0,'diffusion');
    catch ME
        nll = options.penalty;
        details.failure_reason = ME.message;
        return
    end
    transitionMean = x0+b.*dt;
    transitionVariance = sigma.^2.*dt;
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
        nll = options.penalty;
        details.failure_reason = 'The summed likelihood was nonfinite.';
        return
    end

% --- Store transition-by-transition diagnostics for later inspection.
    details.mean = transitionMean;
    details.variance = transitionVariance;
    details.log_density = logDensity;
    details.density = exp(logDensity);
    details.failure_reason = '';
end

function options = defaults(options)
    if ~isfield(options,'zero_policy'), options.zero_policy = 'exclude'; end
    if ~isfield(options,'state_floor'), options.state_floor = 0.5; end
    if ~isfield(options,'variance_floor'), options.variance_floor = 1e-12; end
    if ~isfield(options,'penalty'), options.penalty = 1e100; end
    validateattributes(options.state_floor,{'numeric'},{'scalar','positive','finite'});
    validateattributes(options.variance_floor,{'numeric'},{'scalar','positive','finite'});
    validateattributes(options.penalty,{'numeric'},{'scalar','positive','finite'});
end

function [x0,x1,dt,info] = prepareTransitions(trans,options)
    assert(isstruct(trans) && isscalar(trans),'negLogLikEuler:badTransitions', ...
        'trans must be a scalar structure.');
    x0 = getField(trans,{'x_from','xfrom'});
    x1 = getField(trans,{'x_to','xto'});
    dt = getField(trans,{'dt_hours','dt'});
    x0 = double(x0(:)); x1 = double(x1(:)); dt = double(dt(:));
    assert(isequal(numel(x0),numel(x1),numel(dt)), ...
        'negLogLikEuler:transitionSize','Transition fields must have equal lengths.');
    assert(all(isfinite(x0)) && all(isfinite(x1)) && all(isfinite(dt)) && all(dt>0), ...
        'negLogLikEuler:transitionValues', ...
        'States must be finite and time steps finite and positive.');
    nTotal = numel(x0);
    nonpositive = x0<=0 | x1<=0;
    policy = lower(char(string(options.zero_policy)));
    switch policy
        case 'exclude'
            keep = ~nonpositive;
            x0 = x0(keep); x1 = x1(keep); dt = dt(keep);
        case 'error'
            assert(~any(nonpositive),'negLogLikEuler:nonpositiveEndpoint', ...
                'The likelihood contains a nonpositive endpoint.');
            keep = true(nTotal,1);
        case 'floor'
            keep = true(nTotal,1);
            x0 = max(x0,options.state_floor);
            x1 = max(x1,options.state_floor);
        otherwise
            error('negLogLikEuler:badZeroPolicy', ...
                'zero_policy must be exclude, error, or floor.');
    end
    info = struct('n_total',nTotal,'n_used',numel(x0), ...
        'n_nonpositive_endpoints',nnz(nonpositive), ...
        'n_excluded_nonpositive',nTotal-numel(x0), ...
        'zero_policy',policy,'original_index',find(keep));
end

function value = getField(s,names)
    for k = 1:numel(names)
        if isfield(s,names{k}), value = s.(names{k}); return; end
    end
    error('negLogLikEuler:missingField','Missing transition field %s.',strjoin(names,'/'));
end

function value = expandValue(value,x,label)
    if isscalar(value), value = repmat(value,size(x)); end
    assert(isnumeric(value) && isreal(value) && numel(value)==numel(x), ...
        'negLogLikEuler:coefficientSize', ...
        'The %s must be scalar or one value per transition.',label);
    value = double(value(:));
end

function details = baseDetails(method,prep)
    details = prep;
    details.method = method;
    details.mean = [];
    details.variance = [];
    details.log_density = [];
    details.density = [];
    details.failure_reason = '';
end
