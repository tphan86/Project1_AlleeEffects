function [prediction,details] = predictGroupedMoments(model,theta,momentData,options)
%PREDICTGROUPEDMOMENTS Predict SDE means/variances for grouped observations.
%
%   [PREDICTION,DETAILS] = PREDICTGROUPEDMOMENTS(MODEL,THETA,MOMENTDATA)
%   [...] = PREDICTGROUPEDMOMENTS(...,OPTIONS)
%
% OPTIONS.method is 'closure' (default) or 'monte_carlo'. The production
% closure is a second-order Gaussian closure for
%       dX=b(X)dt+tau*X^gamma*dW.
% With mean m and variance V,
%   dm/dt = b(m) + 0.5*b''(m)*V,
%   dV/dt = 2*b'(m)*V + q(m) + 0.5*q''(m)*V,
% where q(x)=tau^2*x^(2*gamma). A fixed-step RK4 solver makes the
% objective deterministic. The Monte Carlo mode uses common random numbers,
% Euler-Maruyama, and absorbing zero for validation only.

    if nargin<4 || isempty(options), options=struct(); end
    options=defaults(options);
    validateInputs(model,theta,momentData);
    method=lower(string(options.method));
    switch method
        case "closure"
            [meanPrediction,variancePrediction,valid,methodDetails]= ...
                closurePrediction(model,theta,momentData,options);
        case {"monte_carlo","mc"}
            [meanPrediction,variancePrediction,valid,methodDetails]= ...
                monteCarloPrediction(model,theta,momentData,options);
        otherwise
            error('predictGroupedMoments:method','Unknown method %s.',method);
    end
    prediction=table(momentData.group_id,momentData.N0, ...
        momentData.time_hours,meanPrediction,variancePrediction,valid, ...
        'VariableNames',{'group_id','N0','time_hours','predicted_mean', ...
        'predicted_variance','valid'});
    details=methodDetails;
    details.method=method;
    details.model_id=string(model.model_id);
    details.all_valid=all(valid(momentData.likelihood_eligible));
    details.n_invalid_rows=nnz(~valid & momentData.likelihood_eligible);
    details.options=options;
end

function options=defaults(options)
    defaults=struct('method','closure','closure_step_hours',1, ...
        'state_floor',1e-10,'variance_floor',0, ...
        'max_state',1e8,'max_variance',1e16, ...
        'mc_paths',2000,'mc_step_hours',0.5,'mc_seed',20260804, ...
        'mc_min_valid_fraction',0.9,'boundary_treatment','absorb_zero');
    names=fieldnames(defaults);
    for q=1:numel(names)
        if ~isfield(options,names{q}), options.(names{q})=defaults.(names{q}); end
    end
end

function validateInputs(model,theta,momentData)
    assert(isstruct(model) && isscalar(model));
    assert(istable(momentData));
    assert(numel(theta)==numel(model.parameter_names));
    required={'group_id','N0','time_hours','likelihood_eligible'};
    assert(all(ismember(required,momentData.Properties.VariableNames)));
end

function [predMean,predVariance,valid,details]=closurePrediction( ...
        model,theta,momentData,options)
    n=height(momentData); predMean=nan(n,1); predVariance=nan(n,1);
    valid=false(n,1); nClampMean=0; nClampVariance=0; nSteps=0;
    groups=unique(momentData.N0,'stable');
    for g=1:numel(groups)
        rows=find(momentData.N0==groups(g));
        [times,order]=sort(momentData.time_hours(rows));
        rows=rows(order); state=[groups(g);0]; current=0;
        groupFailed=false;
        for k=1:numel(times)
            target=times(k);
            if target<current-1e-10
                error('predictGroupedMoments:timeOrder','Times are not ordered.');
            end
            while ~groupFailed && current<target-1e-12
                h=min(options.closure_step_hours,target-current);
                [state,clampMean,clampVariance,stepValid]=rk4Step( ...
                    state,h,model,theta,options);
                nClampMean=nClampMean+clampMean;
                nClampVariance=nClampVariance+clampVariance;
                nSteps=nSteps+1; current=current+h;
                if ~stepValid, groupFailed=true; end
            end
            row=rows(k);
            rowValid=~groupFailed && all(isfinite(state)) && ...
                state(1)>=0 && state(2)>=0 && ...
                state(1)<=options.max_state && ...
                state(2)<=options.max_variance;
            if rowValid
                predMean(row)=state(1); predVariance(row)=state(2);
                valid(row)=true;
            else
                predMean(row)=NaN; predVariance(row)=NaN;
                valid(row)=false;
            end
        end
    end
    details=struct('solver','fixed-step RK4', ...
        'closure','second-order Gaussian delta closure', ...
        'step_hours',options.closure_step_hours,'n_steps',nSteps, ...
        'mean_clamps',nClampMean,'variance_clamps',nClampVariance);
end

function [next,clampMean,clampVariance,valid]=rk4Step( ...
        state,h,model,theta,options)
    if any(~isfinite(state)) || state(1)>options.max_state || ...
            state(2)>options.max_variance
        next=[NaN;NaN]; clampMean=0; clampVariance=0;
        valid=false; return
    end
    k1=closureRhs(state,model,theta,options);
    k2=closureRhs(state+0.5*h*k1,model,theta,options);
    k3=closureRhs(state+0.5*h*k2,model,theta,options);
    k4=closureRhs(state+h*k3,model,theta,options);
    next=state+(h/6)*(k1+2*k2+2*k3+k4);
    clampMean=next(1)<0; clampVariance=next(2)<options.variance_floor;
    if clampMean, next(1)=0; end
    if clampVariance, next(2)=options.variance_floor; end
    valid=all(isfinite(next)) && next(1)<=options.max_state && ...
        next(2)<=options.max_variance;
end

function derivative=closureRhs(state,model,theta,options)
    if any(~isfinite(state)) || abs(state(1))>options.max_state || ...
            abs(state(2))>options.max_variance
        derivative=[Inf;Inf]; return
    end
    mu=max(real(state(1)),options.state_floor);
    variance=max(real(state(2)),0);
    b=model.drift_handle(mu,theta);
    bx=model.drift_derivative_handle(mu,theta);
    bxx=driftSecondDerivative(mu,theta,model);
    tau=parameterValue(theta,model.parameter_names,'tau');
    gamma=gammaValue(theta,model);
    power=2*gamma;
    q=tau^2*mu^power;
    if abs(power-1)<1e-12
        qxx=0;
    else
        qxx=tau^2*power*(power-1)*mu^(power-2);
    end
    derivative=[b+0.5*bxx*variance; ...
        2*bx*variance+q+0.5*qxx*variance];
    if any(~isfinite(derivative)), derivative=[Inf;Inf]; end
end

function bxx=driftSecondDerivative(x,theta,model)
    r=parameterValue(theta,model.parameter_names,'r');
    if strcmp(model.growth_type,'logistic')
        c=parameterValue(theta,model.parameter_names,'c');
        G=x*(r-c*x); Gx=r-2*c*x; Gxx=-2*c;
    else
        G=r*x; Gx=r; Gxx=0;
    end
    switch model.allee_type
        case 'none'
            h=1; hx=0; hxx=0;
        case 'strong'
            A=parameterValue(theta,model.parameter_names,'A');
            h=x-A; hx=1; hxx=0;
        case 'weak'
            a=parameterValue(theta,model.parameter_names,'a');
            h=x/(x+a); hx=a/(x+a)^2; hxx=-2*a/(x+a)^3;
        case 'strong_weak'
            A=parameterValue(theta,model.parameter_names,'A');
            a=parameterValue(theta,model.parameter_names,'a');
            h=(x-A)/(x+a); hx=(a+A)/(x+a)^2;
            hxx=-2*(a+A)/(x+a)^3;
        case 'hyper'
            A1=parameterValue(theta,model.parameter_names,'A1');
            A2=parameterValue(theta,model.parameter_names,'A2');
            h=(A1*x-1)*(A2*x-1);
            hx=2*A1*A2*x-(A1+A2); hxx=2*A1*A2;
        otherwise
            error('predictGroupedMoments:alleeType','Unknown Allee type.');
    end
    bxx=Gxx*h+2*Gx*hx+G*hxx;
end

function [predMean,predVariance,valid,details]=monteCarloPrediction( ...
        model,theta,momentData,options)
    assert(strcmp(options.boundary_treatment,'absorb_zero'), ...
        'Monte Carlo validation uses absorb_zero.');
    n=height(momentData); predMean=nan(n,1); predVariance=nan(n,1);
    valid=false(n,1); groups=unique(momentData.N0,'stable');
    invalidFraction=zeros(numel(groups),1); totalSteps=0;
    for g=1:numel(groups)
        rows=find(momentData.N0==groups(g));
        [times,order]=sort(momentData.time_hours(rows)); rows=rows(order);
        x=groups(g)*ones(options.mc_paths,1); current=0;
        rng(options.mc_seed+g-1,'twister');
        for k=1:numel(times)
            target=times(k);
            while current<target-1e-12
                h=min(options.mc_step_hours,target-current);
                z=randn(options.mc_paths,1); active=isfinite(x);
                xa=x(active);
                drift=model.drift_handle(xa,theta);
                diffusion=model.diffusion_handle(xa,theta);
                proposal=xa+drift*h+diffusion.*sqrt(h).*z(active);
                proposal(proposal<=0)=0;
                proposal(~isfinite(proposal) | proposal>options.max_state)=NaN;
                x(active)=proposal; current=current+h; totalSteps=totalSteps+1;
            end
            finite=isfinite(x); fraction=nnz(finite)/options.mc_paths;
            row=rows(k);
            if fraction>=options.mc_min_valid_fraction
                values=x(finite); predMean(row)=mean(values);
                predVariance(row)=var(values,0); valid(row)=true;
            end
        end
        invalidFraction(g)=1-nnz(isfinite(x))/options.mc_paths;
    end
    details=struct('solver','Euler-Maruyama with common random numbers', ...
        'step_hours',options.mc_step_hours,'paths',options.mc_paths, ...
        'seed',options.mc_seed,'boundary_treatment','absorb_zero', ...
        'invalid_path_fraction_by_group',invalidFraction, ...
        'n_steps',totalSteps);
end

function value=parameterValue(theta,names,name)
    index=find(strcmp(names,name),1);
    assert(~isempty(index),'Parameter %s is missing.',name);
    value=theta(index);
end

function gamma=gammaValue(theta,model)
    index=find(strcmp(model.parameter_names,'gamma'),1);
    if ~isempty(index)
        gamma=theta(index);
    elseif isfield(model,'fixed_gamma') && isfinite(model.fixed_gamma)
        gamma=model.fixed_gamma;
    else
        error('predictGroupedMoments:gamma','Gamma is not specified.');
    end
end
