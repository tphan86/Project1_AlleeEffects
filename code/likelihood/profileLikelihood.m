function profile = profileLikelihood(model,fit,transitions,target,options)
%PROFILELIKELIHOOD Profile one fitted parameter or the derived K=r/c.
%
%   PROFILE = PROFILELIKELIHOOD(MODEL,FIT,TRANSITIONS,TARGET)
%   PROFILE = PROFILELIKELIHOOD(...,OPTIONS)
%
% TARGET is a fitted parameter name in MODEL.parameter_names or the special
% derived target 'K'.  At each target value all nuisance parameters are
% reoptimized under the registry bounds and, for hyper models, A1<A2.
% The likelihood is the same order-2 Ait-Sahalia positive-state likelihood
% used by Layers 1--3 unless OPTIONS overrides its numerical safeguards.
%
% K is genuinely profiled: fixing K imposes c=r/K while r and all other
% nuisance parameters are reoptimized.  K=Inf is represented by c=0.  This
% is not the reciprocal of a marginal interval for c.
%
% Important OPTIONS fields:
%   grid, confidence, standard_error, points_per_side, expansion_factor,
%   profile_starts, max_iterations, max_function_evaluations,
%   optimality_tolerance, step_tolerance, function_tolerance,
%   ordering_gap, ait_order, zero_policy, state_floor,
%   max_trim_fraction, max_standardized_drift, penalty.
%
% The reported confidence set is the connected component containing the
% fitted estimate and satisfying
%       2*(NLL_profile-NLL_best) <= chi2inv(confidence,1).
% An unresolved side is returned as NaN; an unbounded K upper side is Inf.

    if nargin<5 || isempty(options), options=struct(); end
    options=applyDefaults(options);
    validateInputs(model,fit,transitions,target);

    target=char(string(target));
    isK=strcmpi(target,'K');
    if isK
        rIndex=find(strcmp(model.parameter_names,'r'),1);
        cIndex=find(strcmp(model.parameter_names,'c'),1);
        assert(~isempty(rIndex) && ~isempty(cIndex), ...
            'profileLikelihood:KRequiresC', ...
            'The derived K profile requires a logistic model fitted in c.');
        targetIndex=NaN;
        estimate=derivedK(fit.parameters,rIndex,cIndex);
    else
        targetIndex=find(strcmp(model.parameter_names,target),1);
        assert(~isempty(targetIndex),'profileLikelihood:unknownTarget', ...
            'Target %s is not a fitted parameter for %s.',target,model.model_id);
        rIndex=NaN; cIndex=NaN;
        estimate=fit.parameters(targetIndex);
    end

    if isfield(options,'grid') && ~isempty(options.grid)
        grid=double(options.grid(:));
    elseif isK
        grid=makeKGrid(estimate,options);
    else
        grid=makeDirectGrid(model,fit,targetIndex,estimate,options);
    end
    grid=cleanGrid(grid,isK,fit.lower_bounds,fit.upper_bounds,targetIndex);
    assert(~isempty(grid),'profileLikelihood:emptyGrid', ...
        'No admissible profile points were generated.');

    n=numel(grid);
    nll=options.penalty.*ones(n,1);
    thetaAtPoint=nan(n,numel(fit.parameters));
    exitflag=-99.*ones(n,1);
    failureReason=strings(n,1);
    maxStandardizedDrift=nan(n,1);
    trimFraction=nan(n,1);

    order=profileOrder(grid,estimate,isK);
    starts=profileStarts(fit,options.profile_starts);
    previousBest=fit.parameters;
    for q=1:n
        j=order(q);
        value=grid(j);
        if isBaselinePoint(value,estimate,isK)
            candidate=fit.parameters;
            candidateNLL=fit.nll;
            candidateExit=fit.exitflag;
        else
            localStarts=uniqueRows([previousBest;starts],1e-12);
            [candidate,candidateNLL,candidateExit]=optimizeAtTarget( ...
                model,transitions,targetIndex,value,isK,rIndex,cIndex, ...
                localStarts,options);
        end
        thetaAtPoint(j,:)=candidate;
        nll(j)=candidateNLL;
        exitflag(j)=candidateExit;
        if isfinite(candidateNLL) && candidateNLL<options.penalty
            previousBest=candidate;
            [~,details]=evaluateLikelihood(candidate,model,transitions,options);
            if isfield(details,'failure_reason')
                failureReason(j)=string(details.failure_reason);
            end
            if isfield(details,'max_standardized_drift')
                maxStandardizedDrift(j)=details.max_standardized_drift;
            end
            if isfield(details,'trim_fraction')
                trimFraction(j)=details.trim_fraction;
            end
        else
            failureReason(j)="invalid or penalized profile point";
        end
    end

    bestNLL=min([fit.nll;nll(isfinite(nll) & nll<options.penalty)]);
    if isempty(bestNLL), bestNLL=fit.nll; end
    likelihoodRatio=2.*(nll-bestNLL);
    critical=chiSquareOneCritical(options.confidence);
    [ciLow,ciHigh,sideStatus,componentMask]=connectedInterval( ...
        grid,likelihoodRatio,estimate,critical,isK);

    finiteLR=likelihoodRatio(isfinite(likelihoodRatio) & ...
        likelihoodRatio<2*options.penalty);
    flatProfile=~isempty(finiteLR) && max(finiteLR)<critical;
    validPoint=isfinite(nll) & nll<options.penalty;
    validityActive=maxStandardizedDrift >= ...
        options.validity_fraction.*options.max_standardized_drift;
    improved=bestNLL < fit.nll-options.improvement_tolerance;

    profile=struct();
    profile.model_id=model.model_id;
    profile.target=target;
    profile.is_derived_K=isK;
    profile.estimate=estimate;
    profile.confidence=options.confidence;
    profile.critical_likelihood_ratio=critical;
    profile.displaced_component_ci=[ciLow,ciHigh];
    if improved
        % A confidence interval is defined around the unrestricted optimum.
        % If profiling discovers a materially better objective, the saved fit
        % is not that optimum and a displaced component must not be reported
        % as its confidence interval.
        profile.ci_low=NaN;
        profile.ci_high=NaN;
    else
        profile.ci_low=ciLow;
        profile.ci_high=ciHigh;
    end
    profile.grid=grid;
    profile.nll=nll;
    profile.likelihood_ratio=likelihoodRatio;
    profile.parameters=thetaAtPoint;
    profile.exitflag=exitflag;
    profile.connected_component=componentMask;
    profile.valid_point=validPoint;
    profile.failure_reason=failureReason;
    profile.max_standardized_drift=maxStandardizedDrift;
    profile.trim_fraction=trimFraction;
    profile.validity_guard_active=validityActive;
    profile.flat_profile=flatProfile;
    profile.bound_hit=targetBoundHit(fit,targetIndex,isK,cIndex);
    profile.baseline_nll=fit.nll;
    profile.best_profile_nll=bestNLL;
    profile.improved_baseline=improved;
    profile.status=buildStatus(sideStatus,flatProfile,profile.bound_hit, ...
        any(validityActive & componentMask),improved);
    profile.options=options;
end

function options=applyDefaults(options)
    defaults=struct( ...
        'confidence',0.95, ...
        'standard_error',NaN, ...
        'points_per_side',5, ...
        'expansion_factor',1.8, ...
        'profile_starts',2, ...
        'max_iterations',300, ...
        'max_function_evaluations',3000, ...
        'optimality_tolerance',1e-8, ...
        'step_tolerance',1e-10, ...
        'function_tolerance',1e-8, ...
        'ordering_gap',1e-8, ...
        'ait_order',2, ...
        'zero_policy','exclude', ...
        'state_floor',0.5, ...
        'max_trim_fraction',0.01, ...
        'max_standardized_drift',1, ...
        'validity_fraction',0.999, ...
        'trim_floor',1e-12, ...
        'penalty',1e100, ...
        'improvement_tolerance',1e-4, ...
        'K_min',1, ...
        'K_max',1e9, ...
        'K_points',15);
    names=fieldnames(defaults);
    for i=1:numel(names)
        if ~isfield(options,names{i})
            options.(names{i})=defaults.(names{i});
        end
    end
end

function validateInputs(model,fit,transitions,target)
    assert(isstruct(model) && isscalar(model));
    assert(isstruct(fit) && isscalar(fit));
    assert(isstruct(transitions) && isscalar(transitions));
    assert(ischar(target) || (isstring(target) && isscalar(target)));
    assert(strcmp(model.model_id,fit.model_id), ...
        'profileLikelihood:modelMismatch','MODEL and FIT IDs differ.');
    assert(numel(fit.parameters)==numel(model.parameter_names));
end

function grid=makeDirectGrid(model,~,index,estimate,options)
    se=options.standard_error;
    initial=abs(model.default_initial_guess(index));
    localScale=max([abs(estimate),initial,1e-8]);
    if isfinite(se) && se>0
        step=max(0.45*se,0.005*localScale);
    else
        step=max(0.05*localScale,1e-8);
    end
    offsets=step.*options.expansion_factor.^(0:options.points_per_side-1);
    % Keep the default grid local and expand geometrically. Registry bounds
    % can be many orders of magnitude beyond the fitted biological region;
    % forcing an optimizer to those endpoints is both uninformative and very
    % expensive. If the estimate itself is on a bound, it is already present.
    grid=[estimate;estimate-offsets(:);estimate+offsets(:)];
end

function grid=makeKGrid(estimate,options)
    if isfinite(estimate) && estimate>0
        low=max(options.K_min,estimate/100);
        high=min(options.K_max,max(estimate*1e4,low*10));
    else
        low=options.K_min;
        high=options.K_max;
    end
    grid=[logspace(log10(low),log10(high),options.K_points-1).';Inf];
    if isfinite(estimate) && estimate>0, grid=[grid;estimate]; end
end

function grid=cleanGrid(grid,isK,lb,ub,index)
    if isK
        grid=grid((isfinite(grid) & grid>0) | isinf(grid));
    else
        grid=grid(isfinite(grid) & grid>=lb(index) & grid<=ub(index));
    end
    grid=unique(grid,'sorted');
end

function order=profileOrder(grid,estimate,isK)
    if isK
        if isinf(estimate)
            metric=-log10(max(grid,realmin));
            metric(isinf(grid))=-Inf;
        else
            metric=abs(log(max(grid,realmin)./estimate));
            metric(isinf(grid))=Inf;
        end
    else
        metric=abs(grid-estimate);
    end
    [~,order]=sort(metric,'ascend');
end

function starts=profileStarts(fit,count)
    starts=fit.parameters;
    if isfield(fit,'all_parameters') && ~isempty(fit.all_parameters)
        candidates=fit.all_parameters;
        if isfield(fit,'all_nll') && numel(fit.all_nll)==size(candidates,1)
            [~,order]=sort(fit.all_nll);
            candidates=candidates(order,:);
        end
        starts=[starts;candidates(1:min(size(candidates,1),count),:)];
    end
    starts=uniqueRows(starts,1e-12);
    starts=starts(1:min(size(starts,1),count),:);
end

function tf=isBaselinePoint(value,estimate,isK)
    if isK && isinf(value) && isinf(estimate)
        tf=true;
    elseif isfinite(value) && isfinite(estimate)
        tf=abs(value-estimate)<=1e-12*max(1,abs(estimate));
    else
        tf=false;
    end
end

function [thetaBest,nllBest,exitBest]=optimizeAtTarget( ...
        model,transitions,index,value,isK,rIndex,cIndex,starts,options)
    lb=model.lower_bounds(:).';
    ub=model.upper_bounds(:).';
    objective=@(theta) safeObjective(theta,model,transitions,options);
    [Aineq,bineq]=hyperConstraint(model,options.ordering_gap);
    thetaBest=starts(1,:); nllBest=options.penalty; exitBest=-99;
    useFmincon=~isempty(which('fmincon'));
    for s=1:size(starts,1)
        theta0=projectTarget(starts(s,:),index,value,isK,rIndex,cIndex,lb,ub);
        theta0=enforceOrderingStart(theta0,model,index,value,isK, ...
            options.ordering_gap,lb,ub);
        try
            if useFmincon
                [Aeq,beq,nonlcon]=targetConstraints( ...
                    numel(theta0),index,value,isK,rIndex,cIndex);
                solverOptions=optimoptions('fmincon','Algorithm','sqp', ...
                    'Display','off', ...
                    'MaxIterations',options.max_iterations, ...
                    'MaxFunctionEvaluations',options.max_function_evaluations, ...
                    'OptimalityTolerance',options.optimality_tolerance, ...
                    'StepTolerance',options.step_tolerance, ...
                    'FunctionTolerance',options.function_tolerance);
                [theta,nll,exitflag]=fmincon(objective,theta0, ...
                    Aineq,bineq,Aeq,beq,lb,ub,nonlcon,solverOptions);
            else
                orderedPairs=hyperPairs(model);
                transformOptions=struct('ordered_pairs',orderedPairs, ...
                    'ordering_gap',options.ordering_gap);
                z0=transformParameters(theta0,lb,ub,'to_unbounded', ...
                    transformOptions);
                zObjective=@(z) projectedObjective(z,objective,lb,ub, ...
                    transformOptions,index,value,isK,rIndex,cIndex,options);
                searchOptions=optimset('Display','off', ...
                    'MaxIter',options.max_iterations, ...
                    'MaxFunEvals',options.max_function_evaluations, ...
                    'TolX',options.step_tolerance, ...
                    'TolFun',options.function_tolerance);
                [z,~,exitflag]=fminsearch(zObjective,z0,searchOptions);
                theta=transformParameters(z,lb,ub,'to_bounded',transformOptions);
                theta=projectTarget(theta,index,value,isK,rIndex,cIndex,lb,ub);
                nll=objective(theta);
            end
        catch
            theta=theta0; nll=options.penalty; exitflag=-99;
        end
        theta=theta(:).';
        if isfinite(nll) && nll<nllBest
            thetaBest=theta; nllBest=nll; exitBest=exitflag;
        end
    end
end

function theta=projectTarget(theta,index,value,isK,rIndex,cIndex,lb,ub)
    theta=max(lb,min(ub,theta(:).'));
    if isK
        if isinf(value)
            theta(cIndex)=0;
        else
            theta(cIndex)=theta(rIndex)./value;
        end
    else
        theta(index)=value;
    end
    theta=max(lb,min(ub,theta));
end

function theta=enforceOrderingStart(theta,model,index,value,isK,gap,lb,ub)
    if ~strcmp(model.allee_type,'hyper'), return; end
    first=find(strcmp(model.parameter_names,'A1'),1);
    second=find(strcmp(model.parameter_names,'A2'),1);
    if theta(second)-theta(first)>gap, return; end
    if ~isK && index==first
        theta(second)=min(ub(second),value+max(gap,1e-6));
    elseif ~isK && index==second
        theta(first)=max(lb(first),value-max(gap,1e-6));
    else
        midpoint=0.5.*(theta(first)+theta(second));
        theta(first)=max(lb(first),midpoint-max(gap,1e-6));
        theta(second)=min(ub(second),midpoint+max(gap,1e-6));
    end
end

function [Aeq,beq,nonlcon]=targetConstraints(k,index,value,isK,rIndex,cIndex)
    Aeq=zeros(0,k); beq=zeros(0,1); nonlcon=[];
    if ~isK
        Aeq=zeros(1,k); Aeq(index)=1; beq=value;
    elseif isinf(value)
        Aeq=zeros(1,k); Aeq(cIndex)=1; beq=0;
    else
        nonlcon=@(theta) fixedKConstraint(theta,rIndex,cIndex,value);
    end
end

function [c,ceq]=fixedKConstraint(theta,rIndex,cIndex,K)
    c=zeros(0,1);
    ceq=theta(cIndex)-theta(rIndex)./K;
end

function value=projectedObjective(z,objective,lb,ub,transformOptions, ...
        index,target,isK,rIndex,cIndex,options)
    theta=transformParameters(z,lb,ub,'to_bounded',transformOptions);
    theta=projectTarget(theta,index,target,isK,rIndex,cIndex,lb,ub);
    if any(theta<lb) || any(theta>ub)
        value=options.penalty;
    else
        value=objective(theta);
    end
end

function value=safeObjective(theta,model,transitions,options)
    try
        value=evaluateLikelihood(theta,model,transitions,options);
        if ~isfinite(value) || ~isreal(value), value=options.penalty; end
    catch
        value=options.penalty;
    end
end

function [value,details]=evaluateLikelihood(theta,model,transitions,options)
    likelihoodOptions=struct( ...
        'zero_policy',options.zero_policy, ...
        'state_floor',options.state_floor, ...
        'max_trim_fraction',options.max_trim_fraction, ...
        'max_standardized_drift',options.max_standardized_drift, ...
        'trim_floor',options.trim_floor, ...
        'penalty',options.penalty);
    [value,details]=negLogLikAitSahalia(theta,transitions,model, ...
        options.ait_order,likelihoodOptions);
end

function [A,b]=hyperConstraint(model,gap)
    k=numel(model.parameter_names);
    A=zeros(0,k); b=zeros(0,1);
    pairs=hyperPairs(model);
    if ~isempty(pairs)
        A=zeros(size(pairs,1),k);
        b=-gap.*ones(size(pairs,1),1);
        for q=1:size(pairs,1)
            A(q,pairs(q,1))=1;
            A(q,pairs(q,2))=-1;
        end
    end
end

function pairs=hyperPairs(model)
    pairs=zeros(0,2);
    if strcmp(model.allee_type,'hyper')
        i=find(strcmp(model.parameter_names,'A1'),1);
        j=find(strcmp(model.parameter_names,'A2'),1);
        pairs=[i,j];
    end
end

function K=derivedK(theta,rIndex,cIndex)
    if theta(cIndex)<=0
        K=Inf;
    else
        K=theta(rIndex)./theta(cIndex);
    end
end

function hit=targetBoundHit(fit,index,isK,cIndex)
    if isK
        hit=fit.bound_hits.lower(cIndex);
    else
        hit=fit.bound_hits.lower(index) || fit.bound_hits.upper(index);
    end
end

function [low,high,status,mask]=connectedInterval(grid,LR,estimate,critical,isK)
    [grid,order]=sort(grid);
    LR=LR(order);
    inside=isfinite(LR) & LR<=critical;
    maskSorted=false(size(grid));
    if isK && isinf(estimate)
        center=find(isinf(grid),1,'last');
    else
        [~,center]=min(abs(grid-estimate));
    end
    if isempty(center) || ~inside(center)
        valid=find(inside);
        if isempty(valid)
            low=NaN; high=NaN; status="empty confidence set";
            mask=false(size(order)); return
        end
        [~,q]=min(LR(valid)); center=valid(q);
    end
    left=center; right=center;
    while left>1 && inside(left-1), left=left-1; end
    while right<numel(grid) && inside(right+1), right=right+1; end
    maskSorted(left:right)=true;

    if left==1
        if isK
            low=NaN;
        else
            low=grid(left);
        end
        leftText="lower side unresolved";
    else
        low=interpolateCrossing(grid(left-1:left),LR(left-1:left),critical,isK);
        leftText="lower side resolved";
    end
    if right==numel(grid)
        if isinf(grid(right))
            high=Inf;
            rightText="upper side unbounded";
        elseif isK
            high=NaN;
            rightText="upper side unresolved";
        else
            high=grid(right);
            rightText="upper side unresolved over evaluated grid";
        end
    else
        high=interpolateCrossing(grid(right:right+1),LR(right:right+1),critical,isK);
        rightText="upper side resolved";
    end
    status=leftText+"; "+rightText;
    mask=false(size(order));
    mask(order)=maskSorted;
end

function x=interpolateCrossing(xPair,yPair,target,isK)
    x1=xPair(1); x2=xPair(2); y1=yPair(1); y2=yPair(2);
    if ~all(isfinite([y1,y2])) || abs(y2-y1)<eps
        x=x2; return
    end
    fraction=(target-y1)./(y2-y1);
    fraction=max(0,min(1,fraction));
    if isK && all(isfinite([x1,x2])) && all([x1,x2]>0)
        x=exp(log(x1)+fraction.*(log(x2)-log(x1)));
    elseif isinf(x2)
        x=Inf;
    else
        x=x1+fraction.*(x2-x1);
    end
end

function critical=chiSquareOneCritical(confidence)
    critical=2.*gammaincinv(confidence,0.5,'lower');
end

function status=buildStatus(sideStatus,flat,bound,validity,improved)
    notes=string(sideStatus);
    if flat, notes(end+1)="flat over evaluated grid"; end
    if bound, notes(end+1)="estimate at parameter boundary"; end
    if validity, notes(end+1)="confidence component touches validity guard"; end
    if improved, notes(end+1)="profile found a lower NLL than saved fit"; end
    status=strjoin(notes,"; ");
end

function rows=uniqueRows(rows,tolerance)
    rows=double(rows);
    keep=true(size(rows,1),1);
    for i=2:size(rows,1)
        for j=1:i-1
            if keep(j) && max(abs(rows(i,:)-rows(j,:)))<= ...
                    tolerance*max(1,max(abs(rows(j,:))))
                keep(i)=false; break
            end
        end
    end
    rows=rows(keep,:);
end
