function result = sensitivityAnalysis(model,fit,transitions,options)
%SENSITIVITYANALYSIS Local likelihood and predicted-mean sensitivities.
%
%   RESULT = SENSITIVITYANALYSIS(MODEL,FIT,TRANSITIONS,OPTIONS)
%
% Likelihood sensitivity is measured by the likelihood-ratio increase after
% a one-at-a-time local perturbation, holding other fitted parameters fixed.
% Trajectory sensitivity is estimated by Monte Carlo finite differences of
% the SDE mean using common Brownian increments for the lower, fitted, and
% upper parameter values.  Common random numbers make the comparison local
% rather than adding independent Monte Carlo noise.
%
% These are local practical-sensitivity diagnostics, not causal importance
% measures and not substitutes for profile likelihood.

    if nargin<4 || isempty(options), options=struct(); end
    options=applyDefaults(options);
    assert(strcmp(model.model_id,fit.model_id));

    theta=fit.parameters(:).';
    lb=fit.lower_bounds(:).'; ub=fit.upper_bounds(:).';
    p=numel(theta);
    [lowTheta,highTheta,stepLow,stepHigh]=perturbations( ...
        model,theta,lb,ub,options);

    baseNLL=evaluateNLL(theta,model,transitions,options);
    lowNLL=nan(1,p); highNLL=nan(1,p);
    for j=1:p
        lowNLL(j)=evaluateNLL(lowTheta(j,:),model,transitions,options);
        highNLL(j)=evaluateNLL(highTheta(j,:),model,transitions,options);
    end
    lrLow=2.*max(0,lowNLL-baseNLL);
    lrHigh=2.*max(0,highNLL-baseNLL);
    likelihoodImportance=sqrt(max(lrLow,lrHigh)./fit.n_transitions);
    likelihoodValid=isfinite(lowNLL) & isfinite(highNLL) & ...
        lowNLL<options.penalty & highNLL<options.penalty;

    [meanBaseline,meanLow,meanHigh,simulationStatus,timeReported]= ...
        simulatedMeans(model,theta,lowTheta,highTheta,options);
    trajectorySensitivity=nan(1,p);
    for j=1:p
        denominator=stepHigh(j)+stepLow(j);
        if denominator<=0 || ~simulationStatus(j), continue; end
        derivative=(meanHigh(:,:,j)-meanLow(:,:,j))./denominator;
        parameterScale=max([abs(theta(j)), ...
            abs(model.default_initial_guess(j)),options.minimum_scale]);
        standardized=parameterScale.*derivative./ ...
            max(abs(meanBaseline),options.mean_floor);
        trajectorySensitivity(j)=sqrt(mean(standardized(:).^2,'omitnan'));
    end

    names=string(model.parameter_names(:));
    parameterTable=table(names,theta(:),stepLow(:),stepHigh(:), ...
        lrLow(:),lrHigh(:),likelihoodImportance(:), ...
        trajectorySensitivity(:),likelihoodValid(:),simulationStatus(:), ...
        'VariableNames',{'parameter','estimate','lower_step','upper_step', ...
        'LR_lower','LR_upper','likelihood_importance', ...
        'mean_trajectory_importance','likelihood_valid','simulation_valid'});
    parameterTable=sortrows(parameterTable,'likelihood_importance','descend');

    result=struct();
    result.model_id=model.model_id;
    result.parameter_table=parameterTable;
    result.base_nll=baseNLL;
    result.low_nll=lowNLL;
    result.high_nll=highNLL;
    result.mean_baseline=meanBaseline;
    result.mean_low=meanLow;
    result.mean_high=meanHigh;
    result.time=timeReported;
    result.initial_conditions=options.initial_conditions;
    result.common_random_numbers=true;
    result.options=options;
end

function options=applyDefaults(options)
    defaults=struct( ...
        'perturbation_fraction',0.05, ...
        'minimum_scale',1e-8, ...
        'n_paths',400, ...
        'initial_conditions',[2,4,10], ...
        'time_grid',0:0.5:96, ...
        'report_interval',4, ...
        'method','EM', ...
        'boundary_treatment','absorb_zero', ...
        'seed',20260801, ...
        'mean_floor',0.5, ...
        'ordering_gap',1e-8, ...
        'ait_order',2, ...
        'zero_policy','exclude', ...
        'state_floor',0.5, ...
        'max_trim_fraction',0.01, ...
        'max_standardized_drift',1, ...
        'trim_floor',1e-12, ...
        'penalty',1e100);
    names=fieldnames(defaults);
    for i=1:numel(names)
        if ~isfield(options,names{i})
            options.(names{i})=defaults.(names{i});
        end
    end
end

function [low,high,stepLow,stepHigh]=perturbations( ...
        model,theta,lb,ub,options)
    p=numel(theta);
    low=repmat(theta,p,1); high=low;
    for j=1:p
        scale=max([abs(theta(j)),abs(model.default_initial_guess(j)), ...
            options.minimum_scale]);
        step=options.perturbation_fraction.*scale;
        low(j,j)=max(lb(j),theta(j)-step);
        high(j,j)=min(ub(j),theta(j)+step);
    end
    if strcmp(model.allee_type,'hyper')
        i=find(strcmp(model.parameter_names,'A1'),1);
        j=find(strcmp(model.parameter_names,'A2'),1);
        high(i,i)=min(high(i,i),theta(j)-options.ordering_gap);
        low(j,j)=max(low(j,j),theta(i)+options.ordering_gap);
    end
    stepLow=theta-diag(low).';
    stepHigh=diag(high).'-theta;
end

function nll=evaluateNLL(theta,model,transitions,options)
    likelihoodOptions=struct('zero_policy',options.zero_policy, ...
        'state_floor',options.state_floor, ...
        'max_trim_fraction',options.max_trim_fraction, ...
        'max_standardized_drift',options.max_standardized_drift, ...
        'trim_floor',options.trim_floor,'penalty',options.penalty);
    try
        nll=negLogLikAitSahalia(theta,transitions,model, ...
            options.ait_order,likelihoodOptions);
    catch
        nll=options.penalty;
    end
end

function [baseline,low,high,status,timeReported]=simulatedMeans( ...
        model,theta,lowTheta,highTheta,options)
    t=options.time_grid(:).';
    reportIndex=find(abs(mod(t,options.report_interval))<1e-10);
    timeReported=t(reportIndex).';
    nTime=numel(reportIndex);
    nInitial=numel(options.initial_conditions);
    p=numel(theta);
    baseline=nan(nTime,nInitial);
    low=nan(nTime,nInitial,p);
    high=nan(nTime,nInitial,p);
    status=true(1,p);

    for q=1:nInitial
        rng(options.seed+q,'twister');
        dt=diff(t);
        dW=sqrt(dt(:)).*randn(numel(dt),options.n_paths);
        simulationOptions=struct('brownian_increments',dW, ...
            'store_brownian_increments',false);
        try
            base=simulateSDE(model.drift_handle,model.diffusion_handle, ...
                model.drift_derivative_handle, ...
                model.diffusion_derivative_handle, ...
                options.initial_conditions(q),t,theta,options.n_paths, ...
                options.method,options.seed+q,options.boundary_treatment, ...
                simulationOptions);
            baseline(:,q)=mean(base.paths(reportIndex,:),2,'omitnan');
        catch
            status(:)=false;
            continue
        end
        for j=1:p
            try
                lo=simulateSDE(model.drift_handle,model.diffusion_handle, ...
                    model.drift_derivative_handle, ...
                    model.diffusion_derivative_handle, ...
                    options.initial_conditions(q),t,lowTheta(j,:), ...
                    options.n_paths,options.method,options.seed+q, ...
                    options.boundary_treatment,simulationOptions);
                hi=simulateSDE(model.drift_handle,model.diffusion_handle, ...
                    model.drift_derivative_handle, ...
                    model.diffusion_derivative_handle, ...
                    options.initial_conditions(q),t,highTheta(j,:), ...
                    options.n_paths,options.method,options.seed+q, ...
                    options.boundary_treatment,simulationOptions);
                low(:,q,j)=mean(lo.paths(reportIndex,:),2,'omitnan');
                high(:,q,j)=mean(hi.paths(reportIndex,:),2,'omitnan');
                if any(~isfinite(low(:,q,j))) || any(~isfinite(high(:,q,j)))
                    status(j)=false;
                end
            catch
                status(j)=false;
            end
        end
    end
end
