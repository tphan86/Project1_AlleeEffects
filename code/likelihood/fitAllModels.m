function [fits,summary] = fitAllModels(models,trans,options)
%FITALLMODELS Fit every model in a registry and construct a comparison table.
%
%   [FITS,SUMMARY] = FITALLMODELS(MODELS,TRANS)
%   [FITS,SUMMARY] = FITALLMODELS(MODELS,TRANS,OPTIONS)
%
% PURPOSE
%   This is the top-level model-comparison driver. It calls fitOneModel once
%   for each registry element, gathers parameter estimates and diagnostics,
%   computes delta information criteria and normalized information weights,
%   and returns a sortable MATLAB table.
%
% INPUTS
%   models     Nonempty structure array. Every element must satisfy the model
%              registry contract required by fitOneModel. Models should be
%              fitted to the same transitions with the same likelihood and
%              endpoint policy if their AIC/AICc/BIC values are to be compared.
%
%   trans      Scalar transition-data structure passed unchanged to
%              fitOneModel. Supported transition fields are documented by the
%              likelihood functions; normally use:
%                trans.x_from   starting states,
%                trans.x_to     ending states,
%                trans.dt_hours positive observation intervals.
%
%   options    Optional structure. All fields are passed to fitOneModel.
%              Two fields are handled directly here:
%                sort_by : 'AIC', 'AICc' (default), or 'BIC'.
%                tag     : text printed above a compact console summary.
%              When options.seed is explicitly supplied, model m receives
%              seed + m - 1, giving reproducible but model-specific starts.
%
% OUTPUTS
%   fits       1-by-M structure array containing the complete fit returned by
%              fitOneModel for each input model, in original registry order.
%
%   summary    M-row table, sorted by options.sort_by. Columns include:
%                model_id, model_name, likelihood_method, likelihood_class,
%                k, n_transitions, logLik, AIC, AICc, BIC,
%                delta_AIC, delta_AICc, delta_BIC,
%                AIC_weight, AICc_weight, BIC_weight,
%                converged, bound_hit, optimizer, parameters.
%
% INFORMATION WEIGHTS
%   For finite criterion values IC_i, the code uses
%       Delta_i = IC_i - min(IC),
%       weight_i = exp(-Delta_i/2) / sum_j exp(-Delta_j/2).
%   These are relative weights within the supplied candidate set; they are not
%   absolute probabilities that a model is true.
%
% IMPORTANT COMPARABILITY RULE
%   Information criteria are meaningful across rows only when all models use
%   one coherent likelihood definition and the same effective data set. In
%   particular, keep likelihood, zero_policy, state_floor, and transition data
%   fixed within a call.
%
% EXAMPLE
%   options = struct('likelihood','aitsahalia','ait_order',2, ...
%                    'n_starts',12,'sort_by','AICc','tag','BT-474');
%   [fits,summary] = fitAllModels(models,trans,options);
%   bestFit = fits(strcmp({fits.model_id},summary.model_id(1)));
%
% SEE ALSO
%   fitOneModel, computeInformationCriteria.

    if nargin<3 || isempty(options), options=struct(); end
    assert(isstruct(models) && ~isempty(models),'fitAllModels:badModels', ...
        'models must be a nonempty registry array.');
    if ~isfield(options,'sort_by'), options.sort_by='AICc'; end
    if ~isfield(options,'tag'), options.tag=''; end
% --- Fit each model. The first result supplies the structure template.
    M=numel(models);
    first=fitOneModel(models(1),trans,options);
    fits=repmat(first,1,M);
    for m=2:M
        localOptions=options;
        if isfield(localOptions,'seed'), localOptions.seed=localOptions.seed+m-1; end
        fits(m)=fitOneModel(models(m),trans,localOptions);
    end

% --- Extract a compact, human-readable comparison record from each fit.
    model_id=strings(M,1); model_name=strings(M,1);
    likelihood_method=strings(M,1); likelihood_class=strings(M,1);
    k=zeros(M,1); n_transitions=zeros(M,1); logLik=zeros(M,1);
    AIC=zeros(M,1); AICc=zeros(M,1); BIC=zeros(M,1);
    converged=false(M,1); bound_hit=false(M,1);
    optimizer=strings(M,1); parameters=strings(M,1);
    for m=1:M
        f=fits(m);
        model_id(m)=f.model_id; model_name(m)=f.model_name;
        likelihood_method(m)=f.likelihood_method;
        likelihood_class(m)=f.likelihood_class;
        k(m)=f.k; n_transitions(m)=f.n_transitions;
        logLik(m)=f.logLik; AIC(m)=f.AIC; AICc(m)=f.AICc; BIC(m)=f.BIC;
        converged(m)=f.converged; bound_hit(m)=f.bound_hits.any;
        optimizer(m)=f.optimizer;
        parameters(m)=formatParameters(f.parameter_names,f.parameters);
    end
% --- Convert raw criteria to deltas and within-candidate-set weights.
    delta_AIC=AIC-min(AIC);
    delta_AICc=AICc-min(AICc);
    delta_BIC=BIC-min(BIC);
    AIC_weight=informationWeights(AIC);
    AICc_weight=informationWeights(AICc);
    BIC_weight=informationWeights(BIC);
    summary=table(model_id,model_name,likelihood_method,likelihood_class, ...
        k,n_transitions,logLik,AIC,AICc,BIC,delta_AIC,delta_AICc,delta_BIC, ...
        AIC_weight,AICc_weight,BIC_weight,converged,bound_hit,optimizer,parameters);
    sortName=validSortName(options.sort_by);
    summary=sortrows(summary,sortName);
    if strlength(string(options.tag))>0
        fprintf('\n=== %s: %s (%d transitions) ===\n', ...
            char(string(options.tag)),first.likelihood_method,first.n_transitions);
        disp(summary(:,{'model_id','k','logLik','AIC','AICc','BIC', ...
            'delta_AICc','AICc_weight','converged','bound_hit'}));
    end
end

function weights=informationWeights(IC)
    finite=isfinite(IC);
    weights=zeros(size(IC));
    if any(finite)
        delta=IC(finite)-min(IC(finite));
        raw=exp(-0.5.*delta);
        weights(finite)=raw./sum(raw);
    end
end

function name=validSortName(value)
    key=upper(char(string(value)));
    switch key
        case 'AIC', name='AIC';
        case 'AICC', name='AICc';
        case 'BIC', name='BIC';
        otherwise
            error('fitAllModels:badSort','sort_by must be AIC, AICc, or BIC.');
    end
end

function value=formatParameters(names,theta)
    pieces=cell(1,numel(theta));
    for k=1:numel(theta)
        pieces{k}=sprintf('%s=%.6g',names{k},theta(k));
    end
    value=string(strjoin(pieces,', '));
end
