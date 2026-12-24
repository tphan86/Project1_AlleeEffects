function [nll,details] = negLogLikLogDomain(theta,trans,model,options)
%NEGLOGLIKLOGDOMAIN Evaluate a Gaussian likelihood in Lamperti coordinates.
%
%   [NLL,DETAILS] = NEGLOGLIKLOGDOMAIN(THETA,TRANS,MODEL)
%   [NLL,DETAILS] = NEGLOGLIKLOGDOMAIN(...,OPTIONS)
%
% METHOD
%   For sigma(x)=tau*x^gamma, lampertiTransform maps X to a unit-diffusion
%   process Y. Over one observation interval, this routine approximates
%       Delta Y = Y(t+dt)-Y(t)
%               approximately Normal(mu_Y(X(t),theta)*dt, dt).
%   It then changes variables back to the original state:
%       log p_X(x1|x0) = log p_Y(y1|y0) - log sigma(x1,theta).
%
%   The Jacobian is evaluated at the destination state because
%       dY/dX = 1/sigma(X).
%
% EXACT VERSUS APPROXIMATE
%   The code marks details.exact_transition=true only when model_id is 'M01'
%   and gamma=1. In that geometric-Brownian case the transformed drift is
%   constant and the resulting transition is the exact lognormal likelihood.
%   For nonlinear transformed drift, this is a transformed Euler
%   pseudo-likelihood.
%
% INPUTS
%   theta    Finite real model-parameter vector.
%   trans    Scalar structure with x_from/x_to/dt_hours or xfrom/xto/dt.
%   model    Registry element accepted by lampertiTransform.
%   options  Optional structure:
%              zero_policy 'exclude' (default), 'error', or 'floor'
%              state_floor 0.5
%              penalty     1e100
%
% POSITIVITY
%   The Lamperti family implemented here requires positive endpoints. The
%   zero_policy is applied before transformation. Under 'floor', both start
%   and end states are replaced by at least state_floor.
%
% NUMERICAL DETAIL
%   Delta Y is computed directly rather than subtracting two large transformed
%   values. For gamma<1, expm1 is used to retain accuracy when x1 is close to
%   x0 or gamma is close to one.
%
% OUTPUTS
%   nll      Negative sum of original-domain log transition densities, or the
%            configured penalty for an invalid evaluation.
%   details  Structure with transition accounting and fields:
%              method, delta_y, mu_y, log_density_y, log_jacobian,
%              log_density, density, exact_transition, failure_reason.
%
% EXAMPLE
%   [nll,d] = negLogLikLogDomain(theta,trans,model,options);
%
% SEE ALSO
%   lampertiTransform, negLogLikAitSahalia, fitOneModel.

    if nargin<4 || isempty(options), options=struct(); end
    options=defaults(options);
    validateattributes(theta,{'numeric'},{'vector','real','finite'});
% --- Enforce positive-domain endpoint handling.
    [x0,x1,dt,prep]=prepareTransitions(trans,options);
    details=baseDetails(prep);
    if isempty(x0)
        nll=options.penalty;
        details.failure_reason='No transitions remain after endpoint handling.';
        return
    end
% --- Transform both endpoints and compute a stable transformed increment.
    try
        from=lampertiTransform(x0,theta,model);
        to=lampertiTransform(x1,theta,model);
        deltaY=stableDeltaY(x0,x1,from.tau,from.gamma);
    catch ME
        nll=options.penalty; details.failure_reason=ME.message; return
    end
% --- Gaussian transformed density followed by change-of-variable Jacobian.
    residual=deltaY-from.mu_y.*dt;
    logDensityY=-0.5.*(log(2*pi.*dt)+residual.^2./dt);
    logDensityX=logDensityY-log(to.sigma);
    nll=-sum(logDensityX);
    if ~isfinite(nll)
        nll=options.penalty; details.failure_reason='The summed likelihood was nonfinite.';
        return
    end
    details.delta_y=deltaY;
    details.mu_y=from.mu_y;
    details.log_density_y=logDensityY;
    details.log_jacobian=-log(to.sigma);
    details.log_density=logDensityX;
    details.density=exp(logDensityX);
    details.exact_transition=isfield(model,'model_id') && ...
        strcmp(model.model_id,'M01') && from.is_log_case;
end

function delta=stableDeltaY(x0,x1,tau,gamma)
    if abs(gamma-1)<=10*eps(max(1,abs(gamma)))
        delta=(log(x1)-log(x0))./tau;
    else
        q=1-gamma;
        log0=log(x0);
        delta=exp(q.*log0).*expm1(q.*(log(x1)-log0))./(tau.*q);
    end
end

function options=defaults(options)
    if ~isfield(options,'zero_policy'), options.zero_policy='exclude'; end
    if ~isfield(options,'state_floor'), options.state_floor=0.5; end
    if ~isfield(options,'penalty'), options.penalty=1e100; end
end

function [x0,x1,dt,info]=prepareTransitions(trans,options)
    assert(isstruct(trans) && isscalar(trans));
    x0=getField(trans,{'x_from','xfrom'}); x1=getField(trans,{'x_to','xto'});
    dt=getField(trans,{'dt_hours','dt'});
    x0=double(x0(:)); x1=double(x1(:)); dt=double(dt(:));
    assert(isequal(numel(x0),numel(x1),numel(dt)));
    assert(all(isfinite(x0)) && all(isfinite(x1)) && all(isfinite(dt)) && all(dt>0));
    nTotal=numel(x0); nonpositive=x0<=0 | x1<=0;
    policy=lower(char(string(options.zero_policy)));
    switch policy
        case 'exclude'
            keep=~nonpositive; x0=x0(keep); x1=x1(keep); dt=dt(keep);
        case 'error'
            assert(~any(nonpositive),'negLogLikLogDomain:nonpositiveEndpoint', ...
                'The transformed likelihood requires positive endpoints.');
            keep=true(nTotal,1);
        case 'floor'
            keep=true(nTotal,1);
            x0=max(x0,options.state_floor); x1=max(x1,options.state_floor);
        otherwise
            error('negLogLikLogDomain:badZeroPolicy', ...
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
    error('negLogLikLogDomain:missingField','Missing transition field %s.',strjoin(names,'/'));
end

function details=baseDetails(prep)
    details=prep;
    details.method='Lamperti/log-domain likelihood';
    details.delta_y=[]; details.mu_y=[]; details.log_density_y=[];
    details.log_jacobian=[]; details.log_density=[]; details.density=[];
    details.exact_transition=false; details.failure_reason='';
end
