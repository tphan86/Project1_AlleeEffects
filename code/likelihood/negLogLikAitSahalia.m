function [nll,details] = negLogLikAitSahalia(theta,trans,model,order,options)
%NEGLOGLIKAITSAHALIA Evaluate an Ait-Sahalia Hermite density expansion.
%
%   [NLL,DETAILS] = NEGLOGLIKAITSAHALIA(THETA,TRANS,MODEL,ORDER)
%   [NLL,DETAILS] = NEGLOGLIKAITSAHALIA(...,OPTIONS)
%
% PURPOSE
%   Approximates one-step transition densities for a one-dimensional diffusion
%   with sigma(x)=tau*x^gamma. The state is first transformed to unit diffusion
%   by the Lamperti map, and the transformed transition density is expanded
%   around a standard Gaussian density using signed Hermite polynomials.
%
% EXPANSION
%   Define
%       DeltaY = Y_to-Y_from,       z = DeltaY/sqrt(dt),
%       mu0 = mu_Y,
%       mu1 = d mu_Y/dy,
%       mu2 = d^2 mu_Y/dy^2,
%       mu3 = d^3 mu_Y/dy^3.
%   Derivatives with respect to y are formed recursively from x derivatives:
%       d/dy = sigma(x)*d/dx.
%
%   Signed Hermite polynomials used by the implementation are
%       H1=-z,  H2=z^2-1,  H3=3z-z^3,  H4=z^4-6z^2+3.
%   ORDER=1 keeps terms through dt; ORDER=2 keeps terms through dt^2.
%   The original-domain density is recovered through
%       p_X(x_to|x_from) = p_Y(y_to|y_from)/sigma(x_to).
%
% INPUTS
%   theta    Finite real parameter vector in model.parameter_names order.
%   trans    Scalar transition structure with x_from/x_to/dt_hours or aliases.
%   model    Scalar registry element. Besides Lamperti fields, symbolic model
%            construction uses model_id, gamma_mode, growth_type,
%            logistic_parameterization, allee_type, fixed_gamma, and named
%            parameters such as r, tau, gamma, c/K, A, a, A1, A2 as required.
%   order    Integer 1 or 2.
%   options  Optional structure:
%              zero_policy            'exclude' (default), 'error', 'floor'
%              state_floor            0.5
%              trim_floor             1e-12
%              max_trim_fraction      0.01
%              max_standardized_drift 1
%              penalty                1e100
%
% SYMBOLIC TOOLBOX AND CACHE
%   Symbolic Math Toolbox is required the first time a model form is used.
%   The transformed drift and its first three y-derivatives are converted to
%   numeric handles and stored in a persistent cache. The cache key uses the
%   model ID, gamma mode, logistic parameterization, and parameter-name list;
%   model IDs should therefore uniquely identify mathematical model forms.
%
% VALIDITY SAFEGUARDS
%   * If max(|mu_Y|*sqrt(dt)) exceeds max_standardized_drift, the expansion is
%     treated as locally unreliable and the evaluation is penalized.
%   * A truncated Hermite series can become nonpositive. Corrections that are
%     nonfinite or <=trim_floor are replaced by trim_floor only when their
%     fraction does not exceed max_trim_fraction. Otherwise the entire
%     parameter evaluation is penalized.
%   * Positive endpoints are required by the Lamperti transformation; apply a
%     consistent zero_policy across all models.
%
% OUTPUTS
%   nll      Negative sum of approximated original-domain log densities, or
%            options.penalty for an invalid/unreliable evaluation.
%   details  Rich diagnostic structure containing transition accounting,
%            expansion_order, delta_y, z, mu_y, max_standardized_drift,
%            mu_y_derivatives, eta coefficients, correction, trimming counts,
%            transformed/original log densities, Jacobian, density,
%            derivative_source, and failure_reason.
%
% EXAMPLE
%   options = struct('zero_policy','exclude','max_trim_fraction',0.01);
%   [nll,d] = negLogLikAitSahalia(theta,trans,model,2,options);
%
% SEE ALSO
%   lampertiTransform, negLogLikLogDomain, fitOneModel.

    if nargin<5 || isempty(options), options=struct(); end
    options=defaults(options);
    validateattributes(theta,{'numeric'},{'vector','real','finite'},mfilename,'theta');
    validateattributes(order,{'numeric'},{'scalar','integer'},mfilename,'order');
    assert(order==1 || order==2,'negLogLikAitSahalia:badOrder', ...
        'Expansion order must be 1 or 2.');
    assert(isstruct(model) && isscalar(model),'negLogLikAitSahalia:badModel', ...
        'model must be one Phase 2 registry element.');

% --- Prepare positive transitions and initialize detailed diagnostics.
    [x0,x1,dt,prep]=prepareTransitions(trans,options);
    details=baseDetails(prep,order);
    if isempty(x0)
        nll=options.penalty;
        details.failure_reason='No transitions remain after endpoint handling.';
        return
    end

% --- Lamperti transform and evaluate cached transformed-drift derivatives.
    try
        from=lampertiTransform(x0,theta,model);
        to=lampertiTransform(x1,theta,model);
        deltaY=stableDeltaY(x0,x1,from.tau,from.gamma);
        derivativeHandles=symbolicDerivativeHandles(model);
        mu0=evaluateSymbolic(derivativeHandles{1},x0,theta);
        mu1=evaluateSymbolic(derivativeHandles{2},x0,theta);
        mu2=evaluateSymbolic(derivativeHandles{3},x0,theta);
        if order==2
            mu3=evaluateSymbolic(derivativeHandles{4},x0,theta);
        else
            mu3=zeros(size(x0));
        end
    catch ME
        nll=options.penalty;
        details.failure_reason=ME.message;
        return
    end

% --- Build order-1 or order-2 Hermite correction terms.
    z=deltaY./sqrt(dt);
    standardizedDrift=abs(mu0).*sqrt(dt);
    if any(standardizedDrift>options.max_standardized_drift)
        nll=options.penalty;
        details.failure_reason=sprintf( ...
            'The local standardized drift exceeded the expansion limit %.4g.', ...
            options.max_standardized_drift);
        details.max_standardized_drift=max(standardizedDrift);
        return
    end
    H1=-z;
    H2=z.^2-1;
    eta1=-mu0.*sqrt(dt);
    eta2=0.5.*(mu0.^2+mu1).*dt;
    correction=1+eta1.*H1+eta2.*H2;

    if order==2
        eta1=eta1-0.25.*(2.*mu0.*mu1+mu2).*dt.^(3/2);
        eta2=eta2+(6.*mu0.^2.*mu1+4.*mu1.^2+ ...
            7.*mu0.*mu2+2.*mu3).*dt.^2./12;
        eta3=-(mu0.^3+3.*mu0.*mu1+mu2).*dt.^(3/2)./6;
        eta4=(mu0.^4+6.*mu0.^2.*mu1+3.*mu1.^2+ ...
            4.*mu0.*mu2+mu3).*dt.^2./24;
        H3=3.*z-z.^3;
        H4=z.^4-6.*z.^2+3;
        correction=1+eta1.*H1+eta2.*H2+eta3.*H3+eta4.*H4;
    else
        eta3=zeros(size(x0)); eta4=zeros(size(x0));
    end

% --- Guard against nonpositive truncated density corrections.
    invalid=~isfinite(correction) | correction<=options.trim_floor;
    trimFraction=mean(invalid);
    if trimFraction>options.max_trim_fraction
        nll=options.penalty;
        details.failure_reason=sprintf( ...
            'Hermite correction trimming fraction %.4g exceeded %.4g.', ...
            trimFraction,options.max_trim_fraction);
        details.n_trimmed=nnz(invalid);
        details.trim_fraction=trimFraction;
        details.correction=correction;
        return
    end
    correctionTrimmed=correction;
    correctionTrimmed(invalid)=options.trim_floor;
    logDensityY=-0.5.*(log(2*pi)+z.^2)-0.5.*log(dt)+log(correctionTrimmed);
    logDensityX=logDensityY-log(to.sigma);
    nll=-sum(logDensityX);
    if ~isfinite(nll)
        nll=options.penalty;
        details.failure_reason='The summed likelihood was nonfinite.';
        return
    end

% --- Preserve all expansion components needed for diagnostics/reproducibility.
    details.delta_y=deltaY;
    details.z=z;
    details.mu_y=mu0;
    details.max_standardized_drift=max(standardizedDrift);
    details.mu_y_derivatives=[mu1,mu2,mu3];
    details.eta=[eta1,eta2,eta3,eta4];
    details.correction=correction;
    details.n_trimmed=nnz(invalid);
    details.trim_fraction=trimFraction;
    details.log_density_y=logDensityY;
    details.log_jacobian=-log(to.sigma);
    details.log_density=logDensityX;
    details.density=exp(logDensityX);
    details.derivative_source= ...
        'Symbolic Math Toolbox; repeated d/dy = sigma(x)*d/dx';
end

% =========================================================================
% Symbolic derivative generation and persistent caching
% =========================================================================

function handles=symbolicDerivativeHandles(model)
    persistent cache
    if isempty(cache)
        cache=containers.Map('KeyType','char','ValueType','any');
    end
    gammaMode=char(string(model.gamma_mode));
    logisticMode=char(string(model.logistic_parameterization));
    key=sprintf('%s|%s|%s|%s',model.model_id,gammaMode,logisticMode, ...
        strjoin(model.parameter_names,','));
    if isKey(cache,key)
        handles=cache(key);
        return
    end
    assert(~isempty(which('sym')),'negLogLikAitSahalia:noSymbolicToolbox', ...
        'Symbolic Math Toolbox is required to generate mu_Y derivatives.');

    n=numel(model.parameter_names);
    x=sym('x','positive');
    p=sym('p',[1,n],'real');
    parameter=@(name) p(find(strcmp(model.parameter_names,name),1));
    r=parameter('r');
    if strcmp(model.growth_type,'logistic')
        if strcmp(logisticMode,'c')
            c=parameter('c');
        else
            K=parameter('K');
            c=r/K;
        end
        growth=x*(r-c*x);
    else
        growth=r*x;
    end
    switch model.allee_type
        case 'none'
            h=sym(1);
        case 'strong'
            h=x-parameter('A');
        case 'weak'
            h=x/(x+parameter('a'));
        case 'strong_weak'
            h=(x-parameter('A'))/(x+parameter('a'));
        case 'hyper'
            h=(parameter('A1')*x-1)*(parameter('A2')*x-1);
        otherwise
            error('negLogLikAitSahalia:badAlleeType', ...
                'Unknown Allee type %s.',model.allee_type);
    end
    drift=growth*h;
    tau=parameter('tau');
    if isfinite(model.fixed_gamma)
        gamma=sym(model.fixed_gamma);
    else
        gamma=parameter('gamma');
    end
    sigma=tau*x^gamma;
    mu=drift/sigma-sym(1)/2*diff(sigma,x);
    expressions=cell(1,4);
    expressions{1}=mu;
    for k=2:4
        expressions{k}=sigma*diff(expressions{k-1},x);
    end
    vars=[{x},num2cell(p)];
    handles=cell(1,4);
    for k=1:4
        handles{k}=matlabFunction(expressions{k},'Vars',vars);
    end
    cache(key)=handles;
end

function value=evaluateSymbolic(raw,x,theta)
    args=num2cell(double(theta(:).'));
    value=raw(x,args{:});
    if isscalar(value), value=repmat(value,size(x)); end
    assert(isnumeric(value) && isreal(value) && numel(value)==numel(x), ...
        'negLogLikAitSahalia:symbolicSize', ...
        'A symbolic derivative returned an invalid size.');
    value=double(value(:));
    assert(all(isfinite(value)),'negLogLikAitSahalia:symbolicValue', ...
        'A transformed-drift derivative was nonfinite.');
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
    if ~isfield(options,'trim_floor'), options.trim_floor=1e-12; end
    if ~isfield(options,'max_trim_fraction'), options.max_trim_fraction=0.01; end
    if ~isfield(options,'max_standardized_drift')
        options.max_standardized_drift=1;
    end
    if ~isfield(options,'penalty'), options.penalty=1e100; end
    validateattributes(options.trim_floor,{'numeric'},{'scalar','positive','finite'});
    validateattributes(options.max_trim_fraction,{'numeric'}, ...
        {'scalar','>=',0,'<=',1,'finite'});
    validateattributes(options.max_standardized_drift,{'numeric'}, ...
        {'scalar','positive','finite'});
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
            assert(~any(nonpositive),'negLogLikAitSahalia:nonpositiveEndpoint', ...
                'The Hermite likelihood requires positive endpoints.');
            keep=true(nTotal,1);
        case 'floor'
            keep=true(nTotal,1);
            x0=max(x0,options.state_floor); x1=max(x1,options.state_floor);
        otherwise
            error('negLogLikAitSahalia:badZeroPolicy', ...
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
    error('negLogLikAitSahalia:missingField', ...
        'Missing transition field %s.',strjoin(names,'/'));
end

function details=baseDetails(prep,order)
    details=prep;
    details.method='Ait-Sahalia Hermite transition-density expansion';
    details.expansion_order=order;
    details.delta_y=[]; details.z=[]; details.mu_y=[];
    details.max_standardized_drift=NaN;
    details.mu_y_derivatives=[]; details.eta=[]; details.correction=[];
    details.n_trimmed=0; details.trim_fraction=0;
    details.log_density_y=[]; details.log_jacobian=[];
    details.log_density=[]; details.density=[];
    details.derivative_source=''; details.failure_reason='';
end
