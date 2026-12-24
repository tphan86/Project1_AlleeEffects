function result = parameterUncertainty(model,fit,transitions,options)
%PARAMETERUNCERTAINTY Local Hessian uncertainty in bounded model coordinates.
%
%   RESULT = PARAMETERUNCERTAINTY(MODEL,FIT,TRANSITIONS,OPTIONS)
%
% The observed Hessian is computed by central finite differences in the
% unconstrained coordinates used by transformParameters.  Its generalized
% inverse is mapped back to fitted-parameter coordinates by a numerical
% Jacobian.  This construction respects finite registry bounds and A1<A2,
% but it does not restore regular asymptotics when an estimate is on a
% boundary.  Boundary hits, a non-positive Hessian, or severe conditioning
% therefore mark the Wald intervals as diagnostic rather than inferential.

    if nargin<4 || isempty(options), options=struct(); end
    options=applyDefaults(options);
    assert(strcmp(model.model_id,fit.model_id));

    theta=fit.parameters(:).';
    lb=fit.lower_bounds(:).'; ub=fit.upper_bounds(:).';
    pairs=hyperPairs(model);
    transformOptions=struct('ordered_pairs',pairs, ...
        'ordering_gap',options.ordering_gap);
    z=transformParameters(theta,lb,ub,'to_unbounded',transformOptions);
    objective=@(q) safeObjectiveZ(q,model,transitions,lb,ub, ...
        transformOptions,options);
    [H,gradient,evaluations]=finiteHessian(objective,z,options.hessian_step);
    H=(H+H')./2;

    eigenvalues=eig(H);
    positiveDefinite=all(isfinite(eigenvalues)) && ...
        all(eigenvalues>options.eigenvalue_tolerance);
    positiveEigen=eigenvalues(eigenvalues>options.eigenvalue_tolerance);
    if isempty(positiveEigen)
        conditionNumber=Inf;
    else
        conditionNumber=max(abs(eigenvalues))./min(positiveEigen);
    end

    covarianceZ=pinv(H,options.pinv_tolerance);
    J=transformJacobian(z,lb,ub,transformOptions,options.jacobian_step);
    covarianceTheta=J*covarianceZ*J';
    covarianceTheta=(covarianceTheta+covarianceTheta')./2;
    variance=diag(covarianceTheta);
    variance(variance<0)=NaN;
    standardError=sqrt(variance).';
    zCritical=sqrt(2).*erfinv(options.confidence);
    ciLow=max(lb,theta-zCritical.*standardError);
    ciHigh=min(ub,theta+zCritical.*standardError);
    correlation=covarianceToCorrelation(covarianceTheta);

    lowerDistance=(theta-lb)./max(1,ub-lb);
    upperDistance=(ub-theta)./max(1,ub-lb);
    boundHit=lowerDistance<=options.bound_tolerance | ...
        upperDistance<=options.bound_tolerance | ...
        fit.bound_hits.lower | fit.bound_hits.upper;
    reliable=positiveDefinite && isfinite(conditionNumber) && ...
        conditionNumber<=options.max_condition_number && ~any(boundHit) && ...
        all(isfinite(standardError));

    parameterTable=table(string(model.parameter_names(:)),theta(:), ...
        standardError(:),ciLow(:),ciHigh(:),boundHit(:), ...
        'VariableNames',{'parameter','estimate','hessian_se', ...
        'wald_ci_low','wald_ci_high','bound_hit'});

    result=struct();
    result.model_id=model.model_id;
    result.parameter_names=model.parameter_names;
    result.parameters=theta;
    result.hessian_unbounded=H;
    result.gradient_unbounded=gradient;
    result.covariance_unbounded=covarianceZ;
    result.transform_jacobian=J;
    result.covariance=covarianceTheta;
    result.correlation=correlation;
    result.standard_error=standardError;
    result.wald_ci=[ciLow(:),ciHigh(:)];
    result.eigenvalues=eigenvalues;
    result.positive_definite=positiveDefinite;
    result.condition_number=conditionNumber;
    result.bound_hit=boundHit;
    result.reliable=reliable;
    result.parameter_table=parameterTable;
    result.objective_evaluations=evaluations;
    result.options=options;
end

function options=applyDefaults(options)
    defaults=struct( ...
        'confidence',0.95, ...
        'hessian_step',2e-3, ...
        'jacobian_step',1e-4, ...
        'eigenvalue_tolerance',1e-8, ...
        'pinv_tolerance',1e-10, ...
        'max_condition_number',1e10, ...
        'bound_tolerance',1e-6, ...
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

function value=safeObjectiveZ(z,model,transitions,lb,ub,transformOptions,options)
    try
        theta=transformParameters(z,lb,ub,'to_bounded',transformOptions);
        likelihoodOptions=struct('zero_policy',options.zero_policy, ...
            'state_floor',options.state_floor, ...
            'max_trim_fraction',options.max_trim_fraction, ...
            'max_standardized_drift',options.max_standardized_drift, ...
            'trim_floor',options.trim_floor,'penalty',options.penalty);
        value=negLogLikAitSahalia(theta,transitions,model, ...
            options.ait_order,likelihoodOptions);
        if ~isfinite(value) || ~isreal(value), value=options.penalty; end
    catch
        value=options.penalty;
    end
end

function [H,g,evaluations]=finiteHessian(fun,z,h)
    z=z(:); k=numel(z); H=nan(k); g=nan(k,1);
    f0=fun(z.'); evaluations=1;
    fPlus=nan(k,1); fMinus=nan(k,1);
    for i=1:k
        ei=zeros(k,1); ei(i)=h;
        fPlus(i)=fun((z+ei).');
        fMinus(i)=fun((z-ei).');
        evaluations=evaluations+2;
        if all([fPlus(i),fMinus(i),f0]<1e90)
            H(i,i)=(fPlus(i)-2*f0+fMinus(i))./h.^2;
            g(i)=(fPlus(i)-fMinus(i))./(2*h);
        end
    end
    for i=1:k
        for j=i+1:k
            ei=zeros(k,1); ej=zeros(k,1);
            ei(i)=h; ej(j)=h;
            values=[fun((z+ei+ej).'),fun((z+ei-ej).'), ...
                fun((z-ei+ej).'),fun((z-ei-ej).')];
            evaluations=evaluations+4;
            if all(values<1e90)
                H(i,j)=(values(1)-values(2)-values(3)+values(4))./(4*h.^2);
                H(j,i)=H(i,j);
            end
        end
    end
    H(~isfinite(H))=0;
    g(~isfinite(g))=NaN;
end

function J=transformJacobian(z,lb,ub,transformOptions,h)
    k=numel(z); J=zeros(k);
    for i=1:k
        step=zeros(size(z)); step(i)=h;
        plus=transformParameters(z+step,lb,ub,'to_bounded',transformOptions);
        minus=transformParameters(z-step,lb,ub,'to_bounded',transformOptions);
        J(:,i)=(plus(:)-minus(:))./(2*h);
    end
end

function correlation=covarianceToCorrelation(covariance)
    scale=sqrt(max(0,diag(covariance)));
    denominator=scale*scale.';
    correlation=covariance./denominator;
    correlation(denominator==0)=NaN;
    correlation(1:size(correlation,1)+1:end)=1;
end

function pairs=hyperPairs(model)
    pairs=zeros(0,2);
    if strcmp(model.allee_type,'hyper')
        i=find(strcmp(model.parameter_names,'A1'),1);
        j=find(strcmp(model.parameter_names,'A2'),1);
        pairs=[i,j];
    end
end
