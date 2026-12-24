function fit = fitOneModel(model,trans,options)
%FITONEMODEL Estimate one registry model by bounded multistart likelihood fitting.
%
%   FIT = FITONEMODEL(MODEL,TRANS)
%   FIT = FITONEMODEL(MODEL,TRANS,OPTIONS)
%
% PURPOSE
%   FITONEMODEL is the central optimization wrapper for the SDE model-fitting
%   suite. It selects a transition likelihood, constructs reproducible start
%   points, enforces box and hyper-model ordering constraints, runs one local
%   optimization from each start, re-evaluates the best candidate, computes
%   AIC/AICc/BIC, and returns a complete audit record.
%
% INPUTS
%   model      Scalar model-registry structure. Required fields are:
%                model_id, model_name,
%                parameter_names,
%                lower_bounds, upper_bounds, default_initial_guess,
%                number_of_parameters,
%                drift_handle, diffusion_handle,
%                drift_derivative_handle,
%                gamma_mode, logistic_parameterization, allee_type.
%              Additional fields are required by Lamperti/Ait-Sahalia methods,
%              notably diffusion_derivative_handle, fixed_gamma, growth_type.
%
%   trans      Scalar transition structure. The likelihood routines accept
%              x_from/x_to/dt_hours or aliases xfrom/xto/dt. Entries are
%              interpreted as conditionally independent one-step transitions.
%
%   options    Optional structure. Main fields and defaults:
%                likelihood                'aitsahalia'
%                ait_order                 2 (valid: 1 or 2)
%                n_starts                  8
%                seed                      1
%                start_points              user-supplied rows of starts
%                initial_guess             overrides model default guess
%                use_fmincon               true
%                fallback_on_error         true
%                display                   'off'
%                max_iterations            1500
%                max_function_evaluations  10000
%                optimality_tolerance      1e-8 (fmincon)
%                step_tolerance            1e-10
%                function_tolerance        1e-8
%                ordering_gap              1e-8
%                penalty                   1e100
%                zero_policy               'exclude'
%                state_floor               0.5
%              Likelihood-specific fields such as variance_floor, trim_floor,
%              max_trim_fraction, and max_standardized_drift are passed on.
%
% LIKELIHOOD OPTIONS
%   'euler'      Euler Gaussian pseudo-likelihood.
%   'ozaki'      Ozaki local-linearization Gaussian pseudo-likelihood.
%   'logdomain'  Gaussian likelihood after a Lamperti transform; exact only
%                for the identified geometric-Brownian special case M01 with
%                gamma=1, otherwise a transformed Euler pseudo-likelihood.
%   'aitsahalia' Ait-Sahalia Hermite transition-density expansion.
%   Common aliases are accepted; see canonicalMethod below.
%
% OPTIMIZATION STRATEGY
%   * If fmincon is requested and available, the SQP algorithm is used with
%     explicit lower/upper bounds. Hyper models receive A1-A2 <= -gap.
%   * Otherwise, fminsearch works in unconstrained coordinates produced by
%     transformParameters; the transform enforces the same box/order rules.
%   * Starts consist of the selected initial guess, a half-scale transformed
%     guess, the center of transformed space, and random perturbations.
%   * Objective errors and nonfinite values are converted to options.penalty,
%     allowing the optimizer to continue through invalid parameter regions.
%
% OUTPUT
%   fit is a scalar structure with five groups of information:
%     Identity/model: model_id, model_name, gamma_mode,
%       logistic_parameterization, parameter_names.
%     Estimate/bounds: parameters, lower_bounds, upper_bounds, bound_hits.
%     Likelihood/model selection: nll, logLik, AIC, AICc, BIC, k,
%       n_transitions, likelihood_method, likelihood_class,
%       approximation_order, likelihood_details.
%     Optimization: optimizer, exitflag, output, converged, elapsed_seconds,
%       seed, n_starts, best_start_index.
%     Audit trail: start_points, all_nll, all_exitflags, all_parameters,
%       all_outputs, toolbox availability, MATLAB release.
%
% INTERPRETING CONVERGENCE
%   fit.converged is true only when exitflag>0 and the best objective is below
%   the penalty. Always also inspect bound_hits, all_nll, likelihood_details,
%   and sensitivity to starts before treating a fitted model as reliable.
%
% EXAMPLE
%   options = struct('likelihood','ozaki','n_starts',10,'seed',42);
%   fit = fitOneModel(models(1),trans,options);
%
% SEE ALSO
%   fitAllModels, transformParameters, negLogLikEuler, negLogLikOzaki,
%   negLogLikLogDomain, negLogLikAitSahalia, computeInformationCriteria.

% --- Validate inputs, resolve defaults, and choose the likelihood method.
    if nargin<3 || isempty(options), options=struct(); end
    options=defaults(options);
    validateModel(model);
    validateattributes(options.n_starts,{'numeric'},{'scalar','integer','positive'});
    method=canonicalMethod(options.likelihood);
    lb=double(model.lower_bounds(:).');
    ub=double(model.upper_bounds(:).');
    k=model.number_of_parameters;
    assert(numel(lb)==k && numel(ub)==k);

% --- Build constraints and reproducible multistart initial values.
    orderedPairs=hyperPairs(model);
    transformOptions=struct('ordered_pairs',orderedPairs, ...
        'ordering_gap',options.ordering_gap);
    starts=buildStarts(model,lb,ub,transformOptions,options);
    useFmincon=options.use_fmincon && ~isempty(which('fmincon'));
    optimizer='fminsearch';
    if useFmincon, optimizer='fmincon'; end
    objective=@(theta) safeObjective(theta,model,trans,method,options);
    [Aineq,bineq]=linearOrderingConstraint(k,orderedPairs,options.ordering_gap);

% --- Run one local optimizer from each start and retain the smallest NLL.
    nStarts=size(starts,1);
    allNLL=inf(nStarts,1);
    allExitFlags=zeros(nStarts,1);
    allParameters=nan(nStarts,k);
    allOutputs=cell(nStarts,1);
    bestNLL=Inf; bestTheta=starts(1,:); bestExit=-99; bestOutput=struct();
    bestStart=1;
    startClock=tic;
    for s=1:nStarts
        theta0=starts(s,:);
        try
            if useFmincon
                [thetaHat,fval,exitflag,output]=runFmincon( ...
                    objective,theta0,lb,ub,Aineq,bineq,options);
            else
                [thetaHat,fval,exitflag,output]=runFminsearch( ...
                    objective,theta0,lb,ub,transformOptions,options);
            end
        catch ME
            if useFmincon && options.fallback_on_error
                [thetaHat,fval,exitflag,output]=runFminsearch( ...
                    objective,theta0,lb,ub,transformOptions,options);
                output.fmincon_failure=ME.message;
                optimizer='fminsearch fallback';
            else
                thetaHat=theta0; fval=options.penalty; exitflag=-99;
                output=struct('failure',ME.message);
            end
        end
        allNLL(s)=fval;
        allExitFlags(s)=exitflag;
        allParameters(s,:)=thetaHat;
        allOutputs{s}=output;
        if isfinite(fval) && fval<bestNLL
            bestNLL=fval; bestTheta=thetaHat; bestExit=exitflag;
            bestOutput=output; bestStart=s;
        end
    end
% --- Re-evaluate the selected estimate and compute diagnostics/criteria.
    elapsed=toc(startClock);
    [finalNLL,likelihoodDetails]=evaluateObjective( ...
        bestTheta,model,trans,method,options);
    if isfinite(finalNLL), bestNLL=finalNLL; end
    logLik=-bestNLL;
    nUsed=likelihoodDetails.n_used;
    criteria=computeInformationCriteria(logLik,k,nUsed);
    boundTolerance=1e-6.*max(1,ub-lb);
    lowerHit=bestTheta-lb<=boundTolerance;
    upperHit=ub-bestTheta<=boundTolerance;

% --- Assemble a complete fit object and optimization audit trail.
    fit=struct();
    fit.model_id=model.model_id;
    fit.model_name=model.model_name;
    fit.gamma_mode=model.gamma_mode;
    fit.logistic_parameterization=model.logistic_parameterization;
    fit.parameter_names=model.parameter_names;
    fit.parameters=bestTheta;
    fit.lower_bounds=lb;
    fit.upper_bounds=ub;
    fit.bound_hits=struct('lower',lowerHit,'upper',upperHit, ...
        'any',any(lowerHit|upperHit));
    fit.nll=bestNLL;
    fit.logLik=criteria.logLik;
    fit.AIC=criteria.AIC;
    fit.AICc=criteria.AICc;
    fit.BIC=criteria.BIC;
    fit.k=k;
    fit.n_transitions=nUsed;
    fit.n_transitions_total=likelihoodDetails.n_total;
    fit.likelihood_method=method;
    fit.likelihood_class=likelihoodClass(method,likelihoodDetails);
    fit.approximation_order=orderForMethod(method,options);
    fit.zero_policy=likelihoodDetails.zero_policy;
    fit.n_excluded_nonpositive=likelihoodDetails.n_excluded_nonpositive;
    fit.likelihood_details=likelihoodDetails;
    fit.optimizer=optimizer;
    fit.optimization_toolbox_available=~isempty(which('fmincon'));
    fit.symbolic_toolbox_available=~isempty(which('sym'));
    fit.exitflag=bestExit;
    fit.output=bestOutput;
    fit.converged=bestExit>0 && bestNLL<options.penalty;
    fit.elapsed_seconds=elapsed;
    fit.seed=options.seed;
    fit.n_starts=nStarts;
    fit.best_start_index=bestStart;
    fit.start_points=starts;
    fit.all_nll=allNLL;
    fit.all_exitflags=allExitFlags;
    fit.all_parameters=allParameters;
    fit.all_outputs=allOutputs;
    fit.matlab_release=version('-release');
end

% =========================================================================
% Local helpers
% =========================================================================

function options=defaults(options)
    if ~isfield(options,'likelihood'), options.likelihood='aitsahalia'; end
    if ~isfield(options,'ait_order'), options.ait_order=2; end
    if ~isfield(options,'n_starts'), options.n_starts=8; end
    if ~isfield(options,'seed'), options.seed=1; end
    if ~isfield(options,'use_fmincon'), options.use_fmincon=true; end
    if ~isfield(options,'fallback_on_error'), options.fallback_on_error=true; end
    if ~isfield(options,'display'), options.display='off'; end
    if ~isfield(options,'max_iterations'), options.max_iterations=1500; end
    if ~isfield(options,'max_function_evaluations')
        options.max_function_evaluations=10000;
    end
    if ~isfield(options,'optimality_tolerance'), options.optimality_tolerance=1e-8; end
    if ~isfield(options,'step_tolerance'), options.step_tolerance=1e-10; end
    if ~isfield(options,'function_tolerance'), options.function_tolerance=1e-8; end
    if ~isfield(options,'ordering_gap'), options.ordering_gap=1e-8; end
    if ~isfield(options,'penalty'), options.penalty=1e100; end
    if ~isfield(options,'zero_policy'), options.zero_policy='exclude'; end
    if ~isfield(options,'state_floor'), options.state_floor=0.5; end
end

function validateModel(model)
    required={'model_id','model_name','parameter_names','lower_bounds', ...
        'upper_bounds','default_initial_guess','number_of_parameters', ...
        'drift_handle','diffusion_handle','drift_derivative_handle', ...
        'gamma_mode','logistic_parameterization','allee_type'};
    assert(isstruct(model) && isscalar(model) && all(isfield(model,required)), ...
        'fitOneModel:badModel','model is not a complete registry element.');
end

function method=canonicalMethod(value)
    key=lower(strrep(strrep(char(string(value)),'-',''),'_',''));
    switch key
        case {'euler','em'}, method='euler';
        case {'ozaki','locallinearization'}, method='ozaki';
        case {'logdomain','lamperti','transformed'}, method='logdomain';
        case {'aitsahalia','hermite','goldstandard'}, method='aitsahalia';
        otherwise
            error('fitOneModel:badLikelihood','Unknown likelihood method %s.',key);
    end
end

function pairs=hyperPairs(model)
    pairs=zeros(0,2);
    if strcmp(model.allee_type,'hyper')
        i=find(strcmp(model.parameter_names,'A1'),1);
        j=find(strcmp(model.parameter_names,'A2'),1);
        assert(~isempty(i) && ~isempty(j),'fitOneModel:missingHyperParameters', ...
            'A hyper model must contain A1 and A2.');
        pairs=[i,j];
    end
end

% BUILDSTARTS sanitizes user starts or creates starts in transformed space.
function starts=buildStarts(model,lb,ub,transformOptions,options)
    if isfield(options,'start_points') && ~isempty(options.start_points)
        starts=double(options.start_points);
        if isvector(starts), starts=starts(:).'; end
        assert(size(starts,2)==model.number_of_parameters, ...
            'fitOneModel:startSize','start_points has the wrong number of columns.');
        for s=1:size(starts,1)
            z=transformParameters(starts(s,:),lb,ub,'to_unbounded',transformOptions);
            starts(s,:)=transformParameters(z,lb,ub,'to_bounded',transformOptions);
        end
        return
    end
    theta0=double(model.default_initial_guess(:).');
    if isfield(options,'initial_guess') && ~isempty(options.initial_guess)
        theta0=double(options.initial_guess(:).');
    end
    z0=transformParameters(theta0,lb,ub,'to_unbounded',transformOptions);
    rng(options.seed,'twister');
    n=options.n_starts;
    zStarts=repmat(z0,n,1);
    if n>=2, zStarts(2,:)=0.5*z0; end
    if n>=3, zStarts(3,:)=0; end
    if n>3
        zStarts(4:end,:)=z0+2.*randn(n-3,numel(z0));
    end
    starts=zeros(size(zStarts));
    for s=1:n
        starts(s,:)=transformParameters(zStarts(s,:),lb,ub, ...
            'to_bounded',transformOptions);
    end
end

% SAFEOBJECTIVE converts exceptions/nonfinite values to a finite penalty.
function value=safeObjective(theta,model,trans,method,options)
    try
        value=evaluateObjective(theta,model,trans,method,options);
        if ~isfinite(value) || ~isreal(value), value=options.penalty; end
    catch
        value=options.penalty;
    end
end

% EVALUATEOBJECTIVE dispatches to the selected transition likelihood.
function [nll,details]=evaluateObjective(theta,model,trans,method,options)
    switch method
        case 'euler'
            [nll,details]=negLogLikEuler(theta,trans, ...
                model.drift_handle,model.diffusion_handle,options);
        case 'ozaki'
            [nll,details]=negLogLikOzaki(theta,trans, ...
                model.drift_handle,model.diffusion_handle, ...
                model.drift_derivative_handle,options);
        case 'logdomain'
            [nll,details]=negLogLikLogDomain(theta,trans,model,options);
        case 'aitsahalia'
            [nll,details]=negLogLikAitSahalia(theta,trans,model, ...
                options.ait_order,options);
    end
end

function [theta,fval,exitflag,output]=runFmincon( ...
        objective,theta0,lb,ub,Aineq,bineq,options)
    solverOptions=optimoptions('fmincon','Algorithm','sqp', ...
        'Display',options.display, ...
        'MaxIterations',options.max_iterations, ...
        'MaxFunctionEvaluations',options.max_function_evaluations, ...
        'OptimalityTolerance',options.optimality_tolerance, ...
        'StepTolerance',options.step_tolerance, ...
        'FunctionTolerance',options.function_tolerance);
    [theta,fval,exitflag,output]=fmincon(objective,theta0, ...
        Aineq,bineq,[],[],lb,ub,[],solverOptions);
    theta=theta(:).';
end

function [theta,fval,exitflag,output]=runFminsearch( ...
        objective,theta0,lb,ub,transformOptions,options)
    z0=transformParameters(theta0,lb,ub,'to_unbounded',transformOptions);
    objectiveZ=@(z) objective(transformParameters( ...
        z,lb,ub,'to_bounded',transformOptions));
    solverOptions=optimset('Display',options.display, ...
        'MaxIter',options.max_iterations, ...
        'MaxFunEvals',options.max_function_evaluations, ...
        'TolX',options.step_tolerance,'TolFun',options.function_tolerance);
    [z,fval,exitflag,output]=fminsearch(objectiveZ,z0,solverOptions);
    theta=transformParameters(z,lb,ub,'to_bounded',transformOptions);
end

function [A,b]=linearOrderingConstraint(k,pairs,gap)
    A=zeros(size(pairs,1),k);
    b=-gap.*ones(size(pairs,1),1);
    for q=1:size(pairs,1)
        A(q,pairs(q,1))=1;
        A(q,pairs(q,2))=-1;
    end
end

function value=likelihoodClass(method,details)
    switch method
        case {'euler','ozaki'}
            value='finite-step pseudo-likelihood';
        case 'logdomain'
            if isfield(details,'exact_transition') && details.exact_transition
                value='exact known transition likelihood';
            else
                value='Lamperti transformed pseudo-likelihood';
            end
        case 'aitsahalia'
            value='closed-form transition-density expansion';
    end
end

function value=orderForMethod(method,options)
    if strcmp(method,'aitsahalia'), value=options.ait_order; else, value=NaN; end
end
