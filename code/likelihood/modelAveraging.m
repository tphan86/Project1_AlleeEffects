function result = modelAveraging(fits,criterion,options)
%MODELAVERAGING Information-theoretic weights and multimodel estimates.
%
%   RESULT = MODELAVERAGING(FITS,CRITERION,OPTIONS)
%
% FITS is a struct array or cell array of fit structures evaluated on the
% same data with the same likelihood definition. CRITERION is 'AIC', 'AICc',
% or 'BIC'. OPTIONS.parameter_names selects quantities to average.
%
% Missing parameters are handled by OPTIONS.missing_policy:
%   'conditional'     renormalize weights among models containing a quantity;
%   'structural_zero' insert zero for an absent nested coefficient;
%   'error'           reject a quantity that is not present in every model.
%
% OPTIONS.within_variance may be a model-by-parameter matrix. The reported
% unconditional variance follows Burnham and Anderson's revised estimator:
%   sum w_i * (V_i + (theta_i-theta_bar)^2).
% A future establishment threshold can be averaged by supplying it as a
% named scalar in OPTIONS.derived_values without changing this function.

    if nargin<2 || isempty(criterion), criterion='AICc'; end
    if nargin<3 || isempty(options), options=struct(); end
    fits=normalizeFits(fits);
    options=applyDefaults(options,fits);
    criterion=canonicalCriterion(criterion);
    validateCoherentSet(fits);

    values=arrayfun(@(f) f.(criterion),fits).';
    delta=values-min(values);
    raw=exp(-0.5.*delta);
    weights=raw./sum(raw);
    modelIDs=string({fits.model_id}).';
    weightTable=table(modelIDs,values,delta,weights, ...
        'VariableNames',{'model_id','criterion','delta','weight'});

    names=string(options.parameter_names(:));
    p=numel(names); m=numel(fits);
    estimates=nan(m,p);
    present=false(m,p);
    for i=1:m
        for j=1:p
            index=find(strcmp(fits(i).parameter_names,names(j)),1);
            if ~isempty(index)
                estimates(i,j)=fits(i).parameters(index);
                present(i,j)=true;
            elseif isfield(options,'derived_values') && ...
                    isfield(options.derived_values,char(names(j)))
                supplied=options.derived_values.(char(names(j)));
                estimates(i,j)=supplied(i);
                present(i,j)=isfinite(supplied(i));
            end
        end
    end

    within=options.within_variance;
    if isempty(within), within=zeros(m,p); end
    assert(isequal(size(within),[m,p]));
    average=nan(p,1); unconditionalVariance=nan(p,1);
    effectiveWeight=nan(p,1); nModels=zeros(p,1);
    for j=1:p
        [x,v,w]=handleMissing(estimates(:,j),within(:,j),present(:,j), ...
            weights,options.missing_policy,char(names(j)));
        average(j)=sum(w.*x);
        unconditionalVariance(j)=sum(w.*(v+(x-average(j)).^2));
        effectiveWeight(j)=sum(weights(present(:,j)));
        nModels(j)=nnz(present(:,j));
    end
    standardError=sqrt(unconditionalVariance);
    z=sqrt(2).*erfinv(options.confidence);
    summary=table(names,average,standardError, ...
        average-z.*standardError,average+z.*standardError, ...
        effectiveWeight,nModels, ...
        'VariableNames',{'quantity','estimate','unconditional_se', ...
        'ci_low','ci_high','original_weight_with_parameter','n_models'});

    result=struct('criterion',criterion,'model_ids',modelIDs, ...
        'weights',weights,'weight_table',weightTable, ...
        'parameter_summary',summary,'raw_estimates',estimates, ...
        'parameter_present',present,'missing_policy',options.missing_policy, ...
        'within_variance_supplied',~isempty(options.within_variance), ...
        'candidate_set_signature',candidateSignature(fits));
end

function fits=normalizeFits(fits)
    if iscell(fits), fits=[fits{:}]; end
    assert(isstruct(fits) && ~isempty(fits));
    fits=fits(:).';
end

function options=applyDefaults(options,fits)
    if ~isfield(options,'parameter_names') || isempty(options.parameter_names)
        common=fits(1).parameter_names;
        for i=2:numel(fits)
            common=intersect(common,fits(i).parameter_names,'stable');
        end
        options.parameter_names=common;
    end
    if ~isfield(options,'missing_policy'), options.missing_policy='conditional'; end
    if ~isfield(options,'within_variance'), options.within_variance=[]; end
    if ~isfield(options,'confidence'), options.confidence=0.95; end
end

function criterion=canonicalCriterion(value)
    key=lower(char(string(value)));
    switch key
        case 'aic', criterion='AIC';
        case 'aicc', criterion='AICc';
        case 'bic', criterion='BIC';
        otherwise, error('modelAveraging:criterion','Use AIC, AICc, or BIC.');
    end
end

function validateCoherentSet(fits)
    n=[fits.n_transitions];
    assert(all(n==n(1)),'modelAveraging:differentData', ...
        'All fits must use the same transition set.');
    methods=string({fits.likelihood_method});
    assert(all(methods==methods(1)),'modelAveraging:differentLikelihood', ...
        'Do not pool weights across likelihood definitions.');
    if isfield(fits,'zero_policy')
        policies=string({fits.zero_policy});
        assert(all(policies==policies(1)),'modelAveraging:differentZeroPolicy');
    end
end

function [x,v,w]=handleMissing(x,v,present,weights,policy,name)
    policy=lower(char(string(policy)));
    switch policy
        case 'conditional'
            keep=present;
            assert(any(keep),'modelAveraging:noParameter', ...
                'No model contains %s.',name);
            x=x(keep); v=v(keep); w=weights(keep); w=w./sum(w);
        case 'structural_zero'
            x(~present)=0; v(~present)=0; w=weights;
        case 'error'
            assert(all(present),'modelAveraging:missingParameter', ...
                '%s is absent from at least one candidate.',name);
            w=weights;
        otherwise
            error('modelAveraging:missingPolicy','Unknown missing policy.');
    end
end

function signature=candidateSignature(fits)
    signature=strjoin(sort(string({fits.model_id})),',')+"|"+ ...
        string(fits(1).likelihood_method)+"|n="+string(fits(1).n_transitions);
end
